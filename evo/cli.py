"""Command line: `evo validate`, `evo check-arxiv`."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pydantic import ValidationError

from evo.papers import check_graph, load_papers

PAPERS_DIR = Path("data/papers")


def _load(root: Path):
    try:
        return load_papers(root), []
    except (ValidationError, ValueError) as e:
        return [], [str(e)]


def cmd_validate(root: Path) -> int:
    papers, errors = _load(root)
    errors += check_graph(papers)
    for e in errors:
        print(f"error: {e}", file=sys.stderr)
    if not errors:
        print(f"ok: {len(papers)} papers")
    return 1 if errors else 0


def cmd_check_arxiv(root: Path) -> int:
    from evo.arxiv import check_arxiv, polite_fetch

    papers, errors = _load(root)
    if not errors:
        errors = check_arxiv(papers, polite_fetch(3.0))
    for e in errors:
        print(f"mismatch: {e}", file=sys.stderr)
    if not errors:
        print("ok: arXiv metadata matches")
    return 1 if errors else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="evo")
    ap.add_argument("--papers", type=Path, default=PAPERS_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate", help="schema + graph checks (offline)")
    sub.add_parser("check-arxiv", help="verify against the arXiv API (network)")
    args = ap.parse_args(argv)
    fn = cmd_validate if args.cmd == "validate" else cmd_check_arxiv
    return fn(args.papers)


if __name__ == "__main__":
    sys.exit(main())
