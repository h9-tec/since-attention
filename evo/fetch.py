"""Fetch each open release's config.json from Hugging Face, pinned to a commit SHA."""
from __future__ import annotations

import glob
import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import requests
import yaml
from pydantic import ValidationError

from evo.schema import ModelRelease

Access = Literal["ok", "refused", "missing"]
HF = "https://huggingface.co"
TIMEOUT = 20
RETRIES = 3
USER_AGENT = "transformer-evolution/0.1"


def load_models(path: Path) -> list[ModelRelease]:
    path = Path(path)
    try:
        entries = yaml.safe_load(path.read_text()) or []
    except yaml.YAMLError as err:
        raise ValueError(f"{path.name}: invalid YAML: {err}") from err
    models: list[ModelRelease] = []
    for i, e in enumerate(entries):
        ident = e.get("id", f"#{i}") if isinstance(e, dict) else f"#{i}"
        try:
            models.append(ModelRelease.model_validate(e))
        except ValidationError as err:
            raise ValueError(f"{path.name}: model {ident!r}: {err}") from err
    return models


def _get(session: requests.Session, url: str, headers: dict
         ) -> tuple[requests.Response | None, int | None]:
    """GET with timeout; retry 5xx/429 and connection errors with backoff.
    Returns (response, None) on a usable response, (None, last status) when every attempt
    failed (last status None when the last attempt was a network error)."""
    last: int | None = None
    for attempt in range(RETRIES + 1):
        try:
            r = session.get(url, headers=headers, timeout=TIMEOUT)
            if r.status_code < 500 and r.status_code != 429:
                return r, None
            last = r.status_code
        except requests.RequestException:
            last = None
        if attempt < RETRIES:
            time.sleep(2 ** attempt)
    return None, last


Reason = Literal["gated", "not_found", "no_config", "retries_exhausted", "malformed"]
_SHA_RE = re.compile(r"[0-9a-f]{40}")
NOTES: dict[str, str] = {
    "gated": "401/403: gated or private; no mirror used",
    "not_found": "repo not found (404); no mirror used",
    "no_config": "repo exists but config.json not found at the pinned sha (404)",
    "retries_exhausted": "5xx/429 or network error on every attempt; no mirror used",
    "malformed": "response was not the expected JSON shape (object / 40-hex sha)",
}
# Failures that say nothing about the repo itself: the last known ok row is kept (stale).
TRANSIENT: frozenset[str] = frozenset({"retries_exhausted", "malformed"})


def _status(code: int, missing: Reason) -> tuple[Access, Reason] | None:
    """(access, reason) for an HTTP error status, None for success codes."""
    if code in (401, 403):
        return "refused", "gated"
    if code == 404:
        return "missing", missing
    if code >= 400:
        return "missing", "malformed"  # unexpected client error: unusable response
    return None


def _json_object(r: requests.Response) -> dict | None:
    try:
        body = r.json()
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


def fetch_config_detail(
    repo: str, session: requests.Session, token: str | None,
    *, cached: Callable[[str], dict | None] | None = None,
) -> tuple[dict | None, str | None, Access, Reason | None, int | None]:
    """Return (config, sha, access, reason, http_status). `sha` is kept whenever the
    metadata call resolved one, even if the config download then failed. `reason` is None
    only for "ok"; `http_status` is the failing response's status (None for "ok", network
    errors and malformed bodies). `cached(sha)` may return a config dict to skip the
    download (cache keyed by SHA)."""
    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    r, last = _get(session, f"{HF}/api/models/{repo}", headers)
    if r is None:
        return None, None, "missing", "retries_exhausted", last
    if (st := _status(r.status_code, "not_found")):
        return None, None, *st, r.status_code
    meta = _json_object(r)
    sha = meta.get("sha") if meta is not None else None
    if not isinstance(sha, str) or not _SHA_RE.fullmatch(sha):
        return None, None, "missing", "malformed", None
    if cached is not None and (hit := cached(sha)) is not None:
        return hit, sha, "ok", None, None
    r, last = _get(session, f"{HF}/{repo}/resolve/{sha}/config.json", headers)
    if r is None:
        return None, sha, "missing", "retries_exhausted", last
    if (st := _status(r.status_code, "no_config")):
        return None, sha, *st, r.status_code
    cfg = _json_object(r)
    if cfg is None:
        return None, sha, "missing", "malformed", None
    return cfg, sha, "ok", None, None


def fetch_config(
    repo: str, session: requests.Session, token: str | None,
    *, cached: Callable[[str], dict | None] | None = None,
) -> tuple[dict | None, str | None, Access]:
    """(config, sha, access); see :func:`fetch_config_detail`."""
    return fetch_config_detail(repo, session, token, cached=cached)[:3]


def raw_path(raw_dir: Path, repo: str, sha: str) -> Path:
    return Path(raw_dir) / f"{repo.replace('/', '__')}@{sha}.json"


def _prune(raw_dir: Path, repo: str, keep_sha: str) -> None:
    """Delete raw files of `repo` pinned to any SHA other than `keep_sha`."""
    prefix = repo.replace("/", "__") + "@"
    keep = raw_path(raw_dir, repo, keep_sha).name
    for p in Path(raw_dir).glob(glob.escape(prefix) + "*.json"):
        if p.name != keep:
            p.unlink()


def fetch_all(models: list[ModelRelease], raw_dir: Path, token: str | None,
              previous: list[dict] | None = None) -> list[dict]:
    """Fetch every release. `previous` is the last committed fetch report: on a transient
    failure (:data:`TRANSIENT`) a release whose previous row was ok and whose raw file is
    still present keeps that row's SHA, with ``stale: true`` and the new reason. A fresh ok
    SHA prunes the release's raw files pinned to older SHAs."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    prev = {r["id"]: r for r in previous or [] if isinstance(r, dict) and "id" in r}
    session = requests.Session()
    rows: list[dict] = []
    for m in models:
        def cached(sha: str, m: ModelRelease = m) -> dict | None:
            p = raw_path(raw_dir, m.hf_repo, sha)
            try:
                cfg = json.loads(p.read_text()) if p.exists() else None
            except (ValueError, OSError):
                return None  # unreadable cache entry: re-download
            return cfg if isinstance(cfg, dict) else None  # wrong shape: re-download

        cfg, sha, access, reason, status = fetch_config_detail(
            m.hf_repo, session, token, cached=cached)
        note = NOTES[reason] if reason else None
        stale = False
        if access == "ok":
            p = raw_path(raw_dir, m.hf_repo, sha)
            if cached(sha) is None:
                tmp = p.with_name(p.name + ".tmp")
                tmp.write_text(json.dumps(cfg, indent=1, sort_keys=True) + "\n")
                os.replace(tmp, p)
            _prune(raw_dir, m.hf_repo, sha)
        elif reason in TRANSIENT:
            old = prev.get(m.id)
            old_sha = old.get("config_sha") if old and old.get("access") == "ok" else None
            if (old_sha and old.get("hf_repo") == m.hf_repo
                    and cached(old_sha) is not None):
                access, sha, stale = "ok", old_sha, True
                note = f"{note}; kept last known ok sha from the previous report"
        rows.append({"id": m.id, "hf_repo": m.hf_repo, "access": access, "reason": reason,
                     "config_sha": sha, "note": note, "http_status": status, "stale": stale})
    return rows
