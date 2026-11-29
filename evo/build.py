"""`evo build`: offline build of dist/ from data/models.yaml, data/raw/ and data/papers/.

Access per release comes from the committed data/fetch_report.json when it exists: the raw
file is the one pinned to the SHA the report names (several SHAs on disk are no ambiguity),
and a row kept from an earlier fetch after a transient failure carries ``stale``. A release
the report calls "ok" whose raw file is absent becomes "missing" (with a build warning).
The report is copied to dist/fetch_report.json. Without a
report, access is derived from data/raw/: exactly one `{org}__{name}@{sha}.json` for the
release's repo means "ok" at that SHA, none means "missing" (refused and missing cannot be
told apart offline), and more than one is ambiguous, so "missing" with a warning.
"""
from __future__ import annotations

import csv
import glob
import json
import re
from pathlib import Path
from typing import get_args

from evo.adoption import LANE_FIELDS, adoption, variants_of
from evo.arxiv import ArxivMeta, bibkey, bibtex, load_cache
from evo.fetch import load_models, raw_path
from evo.normalize import normalize, unknown_fields
from evo.papers import load_papers
from evo.trends import trends
from evo.schema import Arch, ArchFamily, ModelRelease, Paper, ShippedRecord

FAMILIES: tuple[str, ...] = get_args(ArchFamily)
BOOL_SERIES = ("qk_norm", "ffn_gated", "moe")  # a "true" value joins papers by field name


def config_url(repo: str, sha: str) -> str:
    return f"https://huggingface.co/{repo}/blob/{sha}/config.json"


def _resolve(m: ModelRelease, raw_dir: Path, report: dict[str, dict] | None,
             warnings: list[str]) -> tuple[str, str | None, Path | None]:
    """(access, sha, raw file) for one release."""
    row = report.get(m.id) if report is not None else None
    if row is not None:
        if row["access"] != "ok":
            return row["access"], None, None
        p = raw_path(raw_dir, m.hf_repo, row["config_sha"])
        if p.exists():
            return "ok", row["config_sha"], p
        warnings.append(f"{m.id}: fetch report says ok but {p.name} is absent; marked missing")
        return "missing", None, None
    if report is not None:
        warnings.append(f"{m.id}: not in fetch report; access derived from raw files")
    prefix = m.hf_repo.replace("/", "__") + "@"
    hits = sorted(glob.glob(glob.escape(str(Path(raw_dir) / prefix)) + "*.json"))
    if len(hits) == 1:
        return "ok", Path(hits[0]).name[len(prefix):-len(".json")], Path(hits[0])
    if len(hits) > 1:
        warnings.append(f"{m.id}: {len(hits)} raw files for {m.hf_repo}; ambiguous, marked missing")
    return "missing", None, None


def shipped_records(models_file: Path, raw_dir: Path, report_file: Path | None
                    ) -> tuple[list[ShippedRecord], list[dict], str, list[str]]:
    """Records, their JSON rows (record + config_url + normalizer notes), access source, warnings."""
    report = None
    if report_file is not None and Path(report_file).exists():
        report = {r["id"]: r for r in json.loads(Path(report_file).read_text())}
    warnings: list[str] = []
    records, rows = [], []
    for m in load_models(models_file):
        access, sha, path = _resolve(m, raw_dir, report, warnings)
        arch, notes = None, []
        if path is not None:
            arch, notes = normalize(json.loads(path.read_text()))
        r = ShippedRecord(release=m, arch=arch, config_sha=sha, access=access)
        records.append(r)
        rrow = report.get(m.id) if report is not None else None
        rows.append(r.model_dump(mode="json") | {
            "config_url": config_url(m.hf_repo, sha) if sha else None,
            "fetch_stale": bool(rrow.get("stale")) if rrow else False,
            "normalize_warnings": notes,
            "unknown_fields": unknown_fields(arch, m.arch_family) if arch else [],
        })
    return records, rows, "fetch-report" if report is not None else "raw-files", warnings


def adoption_tree(records: list[ShippedRecord]) -> dict:
    """{lane: {field: {family: {"year"|"quarter": [points]}}}}."""
    return {
        lane: {
            field: {
                fam: {per: [p.model_dump() for p in adoption(records, field, per, fam)]
                      for per in ("year", "quarter")}
                for fam in FAMILIES
            }
            for field in fields
        }
        for lane, fields in LANE_FIELDS.items()
    }


def build_bib(papers: list[Paper], meta: dict[str, ArxivMeta]) -> tuple[dict[str, str], str]:
    """({paper id: bibkey}, papers.bib text). Papers sharing a source share one entry; two
    different sources that produce the same key get a, b, ... suffixes (in source order)."""
    by_source: dict[str, list[Paper]] = {}
    for p in papers:
        by_source.setdefault(p.source, []).append(p)
    taken: dict[str, str] = {}  # key -> source
    entries: list[tuple[str, str]] = []
    keys: dict[str, str] = {}
    for src in sorted(by_source):
        first = by_source[src][0]
        m = meta.get(src)
        base = key = bibkey(first, m)
        n = 0
        while key in taken:
            key = base + "abcdefghijklmnopqrstuvwxyz"[n % 26] * (n // 26 + 1)
            n += 1
        taken[key] = src
        entries.append((key, bibtex(first, m, key)))
        for p in by_source[src]:
            keys[p.id] = key
    return keys, "\n\n".join(e for _, e in sorted(entries)) + "\n"


def _key(s: str) -> str:
    return re.sub(r"[\s\-]+", "_", s.strip().lower())


def variant_join(papers: list[Paper], records: list[ShippedRecord]) -> dict:
    """Which paper `variant` values name a value the normalizer emits (report only)."""
    emitted: dict[str, set[str]] = {}
    ok = [r for r in records if r.access == "ok"]
    for field in dict.fromkeys(f for fs in LANE_FIELDS.values() for f in fs):
        for r in ok:
            for v in variants_of(r, field):
                if v == "unknown":
                    continue
                if field in BOOL_SERIES:
                    if v == "true":
                        emitted.setdefault(_key(field), set()).add(field)
                    continue
                emitted.setdefault(_key(v), set()).add(field)
    matched, mismatched = [], []
    for p in papers:
        if p.variant is None:
            continue
        row = {"id": p.id, "lane": p.lane, "variant": p.variant}
        fields = emitted.get(_key(p.variant))
        (matched if fields else mismatched).append(row | ({"fields": sorted(fields)} if fields else {}))
    return {"emitted": {k: sorted(v) for k, v in sorted(emitted.items())},
            "papers_with_variant": len(matched) + len(mismatched),
            "matched": matched, "mismatched": mismatched}


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _cell(v: object) -> object:
    if isinstance(v, (dict, list)):
        return json.dumps(v, sort_keys=True) if isinstance(v, dict) else ";".join(map(str, v))
    return "" if v is None else v


def build(models_file: Path, raw_dir: Path, papers_dir: Path, dist: Path,
          report_file: Path | None, meta_file: Path | None = None) -> dict:
    dist = Path(dist)
    dist.mkdir(parents=True, exist_ok=True)
    records, rows, source, warnings = shipped_records(models_file, raw_dir, report_file)
    if report_file is not None and Path(report_file).exists():
        copy = dist / "fetch_report.json"
        if Path(report_file).resolve() != copy.resolve():
            copy.write_text(Path(report_file).read_text())
    (dist / "shipped.json").write_text(json.dumps(
        {"access_source": source, "build_warnings": warnings, "records": rows}, indent=1) + "\n")

    tree = adoption_tree(records)
    (dist / "adoption.json").write_text(json.dumps(tree, indent=1) + "\n")

    papers = load_papers(papers_dir)
    meta = load_cache(meta_file) if meta_file is not None else {}
    keys, bib = build_bib(papers, meta)
    (dist / "papers.bib").write_text(bib)
    entries = {re.match(r"@\w+\{([^,]+),", e).group(1): e for e in bib.strip().split("\n\n")}
    prow = [p.model_dump(mode="json") | {"bibkey": keys[p.id], "bibtex": entries[keys[p.id]]}
            for p in papers]
    (dist / "papers.json").write_text(json.dumps(prow, indent=1, ensure_ascii=False) + "\n")
    (dist / "trends.json").write_text(
        json.dumps(trends(records, papers), indent=1, ensure_ascii=False) + "\n")
    join = variant_join(papers, records)
    (dist / "variant_join.json").write_text(json.dumps(join, indent=1) + "\n")

    rel_cols = list(ModelRelease.model_fields)
    arch_cols = list(Arch.model_fields)
    _write_csv(dist / "shipped.csv", rel_cols + ["access", "config_sha", "config_url"] + arch_cols,
               [[_cell(r["release"][c]) for c in rel_cols]
                + [r["access"], _cell(r["config_sha"]), _cell(r["config_url"])]
                + [_cell((r["arch"] or {}).get(c)) for c in arch_cols] for r in rows])
    _write_csv(dist / "adoption.csv",
               ["lane", "field", "arch_family", "granularity", "period", "variant",
                "count", "total", "share", "model_ids"],
               [[lane, field, fam, per, p["period"], p["variant"], p["count"], p["total"],
                 p["share"], ";".join(p["model_ids"])]
                for lane, fs in tree.items() for field, fams in fs.items()
                for fam, pers in fams.items() for per, pts in pers.items() for p in pts])
    pcols = [c for c in Paper.model_fields]
    _write_csv(dist / "papers.csv", pcols + ["has_bibtex"],
               [[_cell(r[c]) for c in pcols] + [r["bibtex"] is not None] for r in prow])

    counts = {a: sum(r.access == a for r in records) for a in ("ok", "refused", "missing")}
    return {"records": len(records), "access": counts, "access_source": source,
            "papers": len(papers), "bib_entries": len(entries), "variant_matched": len(join["matched"]),
            "variant_mismatched": len(join["mismatched"]), "warnings": warnings}
