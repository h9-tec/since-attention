"""Reported layer: sourced claims about closed models, kept apart from the config-derived data.

Claims never enter adoption: `evo build` does not read data/reported/.
data/reported/<id>.yaml holds one closed model's claims; data/reported/_models.yaml holds each
closed model's display name, maker and release month ({id: {family, org, released}}).
"""
from __future__ import annotations

import sys
from pathlib import Path
from urllib.parse import urlparse

import yaml
from pydantic import ValidationError

from evo.schema import Claim

# Vendor domains by organisation keyword (matched against the row's org, lower-case).
VENDOR_HOSTS = {
    "openai": ("openai.com",),
    "anthropic": ("anthropic.com",),
    "deepmind": ("deepmind.google", "deepmind.com", "storage.googleapis.com/deepmind-media"),
    "google": ("google", "deepmind.google", "deepmind.com", "storage.googleapis.com/deepmind-media"),
    "microsoft": ("microsoft.com",),
    "nvidia": ("nvidia.com",),
}
# The vendor's own GitHub organisations by the same keyword: a repo there is vendor-authored code.
VENDOR_GITHUB_ORGS = {
    "openai": ("openai",),
    "anthropic": ("anthropics",),
    "deepmind": ("google-deepmind", "deepmind"),
    "google": ("google", "google-deepmind", "google-research", "deepmind"),
    "microsoft": ("microsoft",),
    "nvidia": ("nvidia",),
}
# Facts held on the row itself, not in `facts`; claimed only when fact_sources names them.
ROW_FIELDS = ("arch_family", "params_b")


def _is_vendor(org: str, host: str, url: str) -> bool:
    bare = url.split("://", 1)[-1]
    for key, domains in VENDOR_HOSTS.items():
        if key in org.lower():
            if any(host == d or host.endswith("." + d) or bare.startswith(d) for d in domains):
                return True
    return False


def _vendor_github(org: str, host: str, path: str) -> bool:
    owner = path.strip("/").split("/", 1)[0]
    return host == "github.com" and any(
        owner in orgs for key, orgs in VENDOR_GITHUB_ORGS.items() if key in org.lower())


def source_type_for(org: str, url: str) -> str:
    """vendor domain -> vendor-blog (model-card / report PDFs aside), arXiv -> vendor-report,
    the vendor's own GitHub org -> vendor-repo, anything else -> third-party."""
    host = (urlparse(url).hostname or "").lower()
    path = urlparse(url).path.lower()
    if host.endswith("arxiv.org"):
        return "vendor-report"
    if _vendor_github(org, host, path):
        return "vendor-repo"
    if _is_vendor(org, host, url):
        if "model-card" in path or "model_card" in path:
            return "model-card"
        return "vendor-report" if path.endswith(".pdf") else "vendor-blog"
    return "third-party"


def import_reported(src: Path) -> dict[str, list[Claim]]:
    rows = yaml.safe_load(Path(src).read_text()) or []
    out: dict[str, list[Claim]] = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("open") is not False:
            continue
        ident = str(row.get("id", "?"))
        org = str(row.get("org", ""))
        sources = row.get("fact_sources") or {}
        facts = dict(row.get("facts") or {})
        for k in ROW_FIELDS:
            if k in sources and k not in facts:
                facts[k] = row.get(k)
        claims: list[Claim] = []
        for field, value in facts.items():
            if value is None:
                continue
            src_row = sources.get(field) or sources.get("all")
            url = src_row.get("url") if isinstance(src_row, dict) else None
            if not url:
                print(f"dropped: {ident}.{field}: no source URL (not imported unsourced)",
                      file=sys.stderr)
                continue
            try:
                claims.append(Claim(
                    field=field, value=str(value), source_url=str(url),
                    source_type=src_row.get("source_type") or source_type_for(org, str(url)),
                    date=str(src_row.get("date") or row["released"]),
                    date_basis="source" if src_row.get("date") else "model-release",
                    confidence=src_row.get("confidence")))
            except ValidationError as e:
                er = e.errors()[0]
                print(f"dropped: {ident}.{field}: {er['msg']} ({er['loc']})", file=sys.stderr)
        out[ident] = claims
    return out


MODELS_FILE = "_models.yaml"


def import_reported_models(src: Path) -> dict[str, dict[str, str]]:
    """{id: {family, org, released}} for the closed rows (open: false) of the inventory."""
    rows = yaml.safe_load(Path(src).read_text()) or []
    return {str(r["id"]): {"family": str(r.get("family") or r["id"]), "org": str(r.get("org") or ""),
                           "released": str(r.get("released") or "")}
            for r in rows if isinstance(r, dict) and r.get("open") is False and r.get("id")}


def write_reported_models(models: dict[str, dict[str, str]], dst: Path) -> None:
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    header = "# GENERATED by `evo import-reported` from the research inventory. Do not hand-edit.\n"
    (dst / MODELS_FILE).write_text(header + yaml.safe_dump(dict(sorted(models.items())), sort_keys=False,
                                                           allow_unicode=True, width=100))


def load_reported_models(root: Path) -> dict[str, dict[str, str]]:
    p = Path(root) / MODELS_FILE
    return (yaml.safe_load(p.read_text()) or {}) if p.exists() else {}


def write_reported(claims: dict[str, list[Claim]], dst: Path) -> int:
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    header = "# GENERATED by `evo import-reported` from the research inventory. Do not hand-edit.\n"
    for ident, cs in claims.items():
        rows = [c.model_dump(mode="json") for c in cs]
        (dst / f"{ident}.yaml").write_text(
            header + yaml.safe_dump(rows, sort_keys=False, allow_unicode=True, width=100))
    return sum(len(c) for c in claims.values())


def load_reported(root: Path) -> dict[str, list[Claim]]:
    root = Path(root)
    out: dict[str, list[Claim]] = {}
    for f in sorted(root.glob("*.yaml")):
        if f.name.startswith("_"):
            continue
        out[f.stem] = [Claim.model_validate(r) for r in (yaml.safe_load(f.read_text()) or [])]
    return out
