"""Command line: `evo validate`, `evo check-arxiv`, `evo import-models`, `evo import-papers`, `evo import-reported`, `evo fetch`, `evo build`, `evo export-site`, `evo candidates`."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from evo.papers import check_graph, load_papers
from evo.schema import PartialDate

PAPERS_DIR = Path("data/papers")
REPORTED_DIR = Path("data/reported")
MODELS_FILE = Path("data/models.yaml")
RAW_DIR = Path("data/raw")
OVERRIDES = Path("data/model_overrides.yaml")
REPORT = Path("data/fetch_report.json")  # committed: the next fetch falls back on it
DIST = Path("dist")
META_FILE = Path("data/arxiv_meta.json")  # committed arXiv metadata cache


def _load(root: Path):
    root = Path(root)
    if not root.is_dir():
        return [], [f"papers directory {root} does not exist"]
    try:
        papers = load_papers(root)
    except (ValidationError, ValueError) as e:
        return [], [str(e)]
    if not papers:
        return [], [f"no papers found in {root}"]
    return papers, []


def _reported_errors(root: Path) -> list[str]:
    """Every claim in data/reported must load (schema: http(s) source_url, known types)."""
    from evo.schema import Claim

    errors = []
    for f in sorted(Path(root).glob("*.yaml")):
        if f.name.startswith("_"):
            continue
        for i, row in enumerate(yaml.safe_load(f.read_text()) or []):
            try:
                Claim.model_validate(row)
            except ValidationError as e:
                er = e.errors()[0]
                errors.append(f"{f.name}[{i}]: {er['msg']} ({'.'.join(map(str, er['loc']))})")
    return errors


def cmd_validate(root: Path, reported: Path = REPORTED_DIR) -> int:
    papers, errors = _load(root)
    errors += check_graph(papers)
    errors += _reported_errors(reported)
    for e in errors:
        print(f"error: {e}", file=sys.stderr)
    if not errors:
        print(f"ok: {len(papers)} papers")
    return 1 if errors else 0


def cmd_check_arxiv(root: Path, write_cache: Path | None = None) -> int:
    from evo.arxiv import check_arxiv, polite_fetch

    papers, errors = _load(root)
    if errors:
        for e in errors:
            print(f"error: {e}", file=sys.stderr)
        return 1
    import requests

    try:
        if write_cache is not None:
            from evo.arxiv import write_cache as build_cache

            cache = build_cache(papers, polite_fetch(3.0))
            write_cache.write_text(json.dumps(cache, indent=1, ensure_ascii=False) + "\n")
            wanted = {p.source for p in papers if re.match(r"^\d{4}\.\d{4,5}$", p.source)}
            missing = sorted(wanted - set(cache))
            print(f"wrote {len(cache)} entries to {write_cache}; not returned: {missing or 'none'}")
            return 1 if missing else 0
        errors = check_arxiv(papers, polite_fetch(3.0))
    except requests.RequestException as e:
        print(f"error: arXiv API unreachable after retries: {e}", file=sys.stderr)
        return 1
    for e in errors:
        print(f"mismatch: {e}", file=sys.stderr)
    if not errors:
        print("ok: arXiv metadata matches")
    return 1 if errors else 0


def cmd_import_models(src: Path, dst: Path) -> int:
    from evo.importer import import_models

    try:
        n = import_models(src, dst, overrides=OVERRIDES)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"ok: wrote {n} releases to {dst}")
    return 0


def cmd_import_papers(src: Path, dst: Path) -> int:
    from evo.importer import import_papers_report, write_lanes

    papers, collisions = import_papers_report(src)
    if collisions:
        print(f"error: {len(collisions)} id collision(s) with different sources; "
              f"nothing written to {dst}", file=sys.stderr)
        return 1
    counts = write_lanes(papers, dst)
    print(f"ok: wrote {len(papers)} papers to {dst}: {counts}")
    return 0


def cmd_import_reported(src: Path, dst: Path) -> int:
    from evo.reported import (import_reported, import_reported_models, write_reported,
                              write_reported_models)

    claims = import_reported(src)
    n = write_reported(claims, dst)
    write_reported_models(import_reported_models(src), dst)
    print(f"ok: wrote {n} claims for {len(claims)} closed models to {dst}")
    return 0


def cmd_fetch(models_file: Path, raw_dir: Path, report: Path) -> int:
    from evo.fetch import fetch_all, load_models

    try:
        models = load_models(models_file)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    previous = None
    if report.exists():
        try:
            previous = json.loads(report.read_text())
        except ValueError as e:
            print(f"error: {report}: {e}", file=sys.stderr)
            return 1
    rows = fetch_all(models, raw_dir, os.environ.get("HF_TOKEN") or None, previous=previous)
    report.parent.mkdir(parents=True, exist_ok=True)
    tmp = report.with_name(report.name + ".tmp")
    tmp.write_text(json.dumps(rows, indent=1) + "\n")
    os.replace(tmp, report)
    counts = {a: sum(r["access"] == a for r in rows) for a in ("ok", "refused", "missing")}
    stale = sum(bool(r.get("stale")) for r in rows)
    print(f"fetched {len(rows)} releases: {counts}, {stale} kept from the last ok fetch (stale)")
    return 0


def cmd_build(models_file: Path, raw_dir: Path, papers_dir: Path, dist: Path, report: Path,
              meta_file: Path | None = None) -> int:
    from evo.build import build

    try:
        s = build(models_file, raw_dir, papers_dir, dist, report, meta_file)
    except (ValidationError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for w in s["warnings"]:
        print(f"warning: {w}", file=sys.stderr)
    print(f"built {dist}/: {s['records']} releases {s['access']} (access from {s['access_source']}), "
          f"{s['papers']} papers, variant join {s['variant_matched']} matched / "
          f"{s['variant_mismatched']} mismatched")
    return 0


def cmd_export_site(out_dir: Path) -> int:
    from evo.export import export_site

    try:
        s = export_site(out_dir)
    except (ValidationError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for w in s["warnings"]:
        print(f"warning: {w}", file=sys.stderr)
    print(f"exported {len(s['files'])} files to {s['out']}/: {s['counts']}")
    return 0


def cmd_readme(data: Path, template: Path, out: Path) -> int:
    from evo.readme import render_readme

    try:
        text = render_readme(data, template)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    out.write_text(text)
    print(f"wrote {out}")
    return 0


def cmd_candidates(models_file: Path, since: PartialDate, out: Path) -> int:
    import requests

    from evo.candidates import candidates, write_report
    from evo.fetch import load_models

    try:
        models = load_models(models_file)
        orgs = sorted({model.hf_repo.split("/", 1)[0] for model in models if "/" in model.hf_repo})
        with requests.Session() as session:
            rows = candidates(models, session, orgs, since)
        write_report(rows, out, since)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {len(rows)} candidates to {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="evo")
    ap.add_argument("--papers", type=Path, default=PAPERS_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)
    va = sub.add_parser("validate", help="schema + graph checks, papers and reported claims (offline)")
    va.add_argument("--reported", type=Path, default=REPORTED_DIR)
    ca = sub.add_parser("check-arxiv", help="verify against the arXiv API (network)")
    ca.add_argument("--write-cache", type=Path, default=None,
                    help="instead of checking, store title/authors/v1_date/primary_category per id")
    imp = sub.add_parser("import-models", help="generate models.yaml from the inventory")
    imp.add_argument("src", type=Path)
    imp.add_argument("dst", type=Path)
    ip = sub.add_parser("import-papers", help="generate data/papers/<lane>.yaml from the inventory")
    ip.add_argument("src", type=Path)
    ip.add_argument("dst", type=Path)
    ir = sub.add_parser("import-reported", help="generate data/reported/<model>.yaml (closed models)")
    ir.add_argument("src", type=Path)
    ir.add_argument("dst", type=Path)
    sub.add_parser("fetch", help="fetch SHA-pinned config.json files (network)")
    sub.add_parser("build", help="write dist/ shipped, adoption, papers JSON + CSV (offline)")
    ex = sub.add_parser("export-site", help="write the site's JSON, CSV and BibTeX files (offline)")
    ex.add_argument("out_dir", type=Path, nargs="?", default=Path("site/public/data"))
    rd = sub.add_parser("readme", help="fill README.template.md from the site data (offline)")
    rd.add_argument("--data", type=Path, default=Path("site/public/data"))
    rd.add_argument("--template", type=Path, default=Path("README.template.md"))
    rd.add_argument("--out", type=Path, default=Path("README.md"))
    cand = sub.add_parser("candidates", help="write new Hugging Face release candidates (network)")
    cand.add_argument("--since", required=True, type=PartialDate, metavar="YYYY-MM[-DD]",
                      help="inclusive repository creation date cutoff")
    cand.add_argument("out", type=Path, nargs="?", default=DIST / "candidates.md")
    args = ap.parse_args(argv)
    if args.cmd == "candidates":
        return cmd_candidates(MODELS_FILE, args.since, args.out)
    if args.cmd == "readme":
        return cmd_readme(args.data, args.template, args.out)
    if args.cmd == "export-site":
        return cmd_export_site(args.out_dir)
    if args.cmd == "build":
        return cmd_build(MODELS_FILE, RAW_DIR, args.papers, DIST, REPORT, META_FILE)
    if args.cmd == "import-models":
        return cmd_import_models(args.src, args.dst)
    if args.cmd == "import-papers":
        return cmd_import_papers(args.src, args.dst)
    if args.cmd == "import-reported":
        return cmd_import_reported(args.src, args.dst)
    if args.cmd == "fetch":
        return cmd_fetch(MODELS_FILE, RAW_DIR, REPORT)
    if args.cmd == "check-arxiv":
        return cmd_check_arxiv(args.papers, args.write_cache)
    return cmd_validate(args.papers, args.reported)


if __name__ == "__main__":
    sys.exit(main())
