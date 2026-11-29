"""Fetch each open release's config.json from Hugging Face, pinned to a commit SHA."""
from __future__ import annotations

import json
import os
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


def _status(code: int) -> Access | None:
    if code in (401, 403):
        return "refused"
    if code == 404:
        return "missing"
    return None


def fetch_config(
    repo: str, session: requests.Session, token: str | None,
    *, cached: Callable[[str], dict | None] | None = None,
) -> tuple[dict | None, str | None, Access]:
    """Return (config, sha, access). `cached(sha)` may return a config dict to skip
    the config download (cache keyed by SHA)."""
    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    r = _get(session, f"{HF}/api/models/{repo}", headers)
    if r is None:
        return None, None, "missing"
    if (s := _status(r.status_code)):
        return None, None, s
    try:
        r.raise_for_status()
        sha = r.json()["sha"]
    except (requests.HTTPError, KeyError, ValueError):
        return None, None, "missing"
    if cached is not None and (hit := cached(sha)) is not None:
        return hit, sha, "ok"
    r = _get(session, f"{HF}/{repo}/resolve/{sha}/config.json", headers)
    if r is None:
        return None, None, "missing"
    if (s := _status(r.status_code)):
        return None, None, s
    try:
        r.raise_for_status()
        return r.json(), sha, "ok"
    except (requests.HTTPError, ValueError):
        return None, None, "missing"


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
                return json.loads(p.read_text()) if p.exists() else None
            except (ValueError, OSError):
                return None  # unreadable cache entry: re-download

        cfg, sha, access = fetch_config(m.hf_repo, session, token, cached=cached)
        note = None
        if access == "ok":
            p = raw_path(raw_dir, m.hf_repo, sha)
            if cached(sha) is None:
                tmp = p.with_name(p.name + ".tmp")
                tmp.write_text(json.dumps(cfg, indent=1, sort_keys=True) + "\n")
                os.replace(tmp, p)
        elif access == "refused":
            note = "401/403: gated or private; no mirror used"
        else:
            note = "404 or no usable response after retries; no mirror used"
        rows.append({"id": m.id, "hf_repo": m.hf_repo, "access": access,
                     "config_sha": sha, "note": note})
    return rows
