"""Fetch each open release's config.json from Hugging Face, pinned to a commit SHA."""
from __future__ import annotations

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


def _get(session: requests.Session, url: str, headers: dict) -> requests.Response | None:
    """GET with timeout; retry 5xx/429 and connection errors with backoff.
    Returns None when every attempt failed."""
    for attempt in range(RETRIES + 1):
        try:
            r = session.get(url, headers=headers, timeout=TIMEOUT)
            if r.status_code < 500 and r.status_code != 429:
                return r
        except requests.RequestException:
            pass
        if attempt < RETRIES:
            time.sleep(2 ** attempt)
    return None


Reason = Literal["gated", "not_found", "no_config", "retries_exhausted", "malformed"]
_SHA_RE = re.compile(r"[0-9a-f]{40}")
NOTES: dict[str, str] = {
    "gated": "401/403: gated or private; no mirror used",
    "not_found": "repo not found (404); no mirror used",
    "no_config": "repo exists but config.json not found at the pinned sha (404)",
    "retries_exhausted": "5xx/429 or network error on every attempt; no mirror used",
    "malformed": "response was not the expected JSON shape (object / 40-hex sha)",
}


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
) -> tuple[dict | None, str | None, Access, Reason | None]:
    """Return (config, sha, access, reason). `sha` is kept whenever the metadata call
    resolved one, even if the config download then failed. `reason` is None only for
    "ok". `cached(sha)` may return a config dict to skip the download (cache keyed by SHA)."""
    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    r = _get(session, f"{HF}/api/models/{repo}", headers)
    if r is None:
        return None, None, "missing", "retries_exhausted"
    if (st := _status(r.status_code, "not_found")):
        return None, None, *st
    meta = _json_object(r)
    sha = meta.get("sha") if meta is not None else None
    if not isinstance(sha, str) or not _SHA_RE.fullmatch(sha):
        return None, None, "missing", "malformed"
    if cached is not None and (hit := cached(sha)) is not None:
        return hit, sha, "ok", None
    r = _get(session, f"{HF}/{repo}/resolve/{sha}/config.json", headers)
    if r is None:
        return None, sha, "missing", "retries_exhausted"
    if (st := _status(r.status_code, "no_config")):
        return None, sha, *st
    cfg = _json_object(r)
    if cfg is None:
        return None, sha, "missing", "malformed"
    return cfg, sha, "ok", None


def fetch_config(
    repo: str, session: requests.Session, token: str | None,
    *, cached: Callable[[str], dict | None] | None = None,
) -> tuple[dict | None, str | None, Access]:
    """(config, sha, access); see :func:`fetch_config_detail`."""
    return fetch_config_detail(repo, session, token, cached=cached)[:3]


def raw_path(raw_dir: Path, repo: str, sha: str) -> Path:
    return Path(raw_dir) / f"{repo.replace('/', '__')}@{sha}.json"


def fetch_all(models: list[ModelRelease], raw_dir: Path, token: str | None) -> list[dict]:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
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

        cfg, sha, access, reason = fetch_config_detail(m.hf_repo, session, token, cached=cached)
        note = NOTES[reason] if reason else None
        if access == "ok":
            p = raw_path(raw_dir, m.hf_repo, sha)
            if cached(sha) is None:
                tmp = p.with_name(p.name + ".tmp")
                tmp.write_text(json.dumps(cfg, indent=1, sort_keys=True) + "\n")
                os.replace(tmp, p)
        rows.append({"id": m.id, "hf_repo": m.hf_repo, "access": access, "reason": reason,
                     "config_sha": sha, "note": note})
    return rows
