"""Find recent Hugging Face releases for maintainers to review."""
from __future__ import annotations

import re
import sys
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlencode

import requests

from evo.fetch import HF, TIMEOUT, USER_AGENT
from evo.schema import ModelRelease, PartialDate

_REPO_ID = re.compile(r"[a-z0-9_.-]+/[a-z0-9_.-]+", re.IGNORECASE | re.ASCII)
_DERIVATIVE = re.compile(r"-(?:gguf|awq|gptq|fp8|instruct)")


def candidates(models: list[ModelRelease], session: requests.Session, orgs: list[str],
               since: PartialDate) -> list[dict]:
    """Return untracked repos created on or after ``since`` with at least 1,000 downloads.

    A month-only cutoff starts on its first day. Check for base repos in both the
    model inventory and the unfiltered listings, including older or less popular repos.
    """
    cutoff = date.fromisoformat(f"{since}-01" if len(since) == 7 else since)
    known = {model.hf_repo.casefold() for model in models}
    listings: dict[str, dict] = {}
    unique = list(dict.fromkeys(orgs))
    failed: list[requests.RequestException] = []
    for org in unique:
        query = urlencode({"author": org, "sort": "createdAt", "direction": -1, "limit": 50})
        try:
            response = session.get(f"{HF}/api/models?{query}",
                                   headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
            response.raise_for_status()
            rows = response.json()
        except requests.RequestException as e:  # one org down must not lose the others
            print(f"candidates: skipped {org}: {e}", file=sys.stderr)
            failed.append(e)
            continue
        if not isinstance(rows, list):
            raise ValueError(f"Hugging Face returned an invalid model listing for {org}")
        for row in rows:
            repo = row.get("id") if isinstance(row, dict) else None
            if isinstance(repo, str) and _REPO_ID.fullmatch(repo):
                listings.setdefault(repo.casefold(), row)
    if unique and len(failed) == len(unique):
        raise failed[-1]  # nothing was listed: an empty report would read as "no candidates"

    existing = known | listings.keys()
    result = []
    for repo, row in listings.items():
        if repo in known:
            continue
        downloads = row.get("downloads")
        created = row.get("createdAt")
        if not isinstance(downloads, int) or downloads < 1000 or not isinstance(created, str):
            continue
        try:
            created_date = datetime.fromisoformat(created).date()
        except ValueError:
            continue
        if created_date < cutoff:
            continue
        org, name = repo.split("/", 1)
        if any(f"{org}/{name[:match.start()]}" in existing for match in _DERIVATIVE.finditer(name)):
            continue
        result.append(row)
    return result


def write_report(rows: list[dict], out: Path, since: PartialDate) -> None:
    """Write issue-ready Markdown, or an empty file when there are no candidates."""
    lines = []
    if rows:
        lines = [f"Hugging Face repos created on or after {since} with at least 1,000 downloads.", ""]
        for row in rows:
            repo = row["id"]
            created = datetime.fromisoformat(row["createdAt"]).date().isoformat()
            lines.append(f"- [{repo}]({HF}/{repo}) · {created} · {row['downloads']:,} downloads")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n" if lines else "", encoding="utf-8")
