"""Load paper YAML files and check the citation graph."""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from evo.schema import Paper


def load_papers(dir: Path) -> list[Paper]:
    papers: list[Paper] = []
    for f in sorted(Path(dir).glob("*.yaml")):
        try:
            entries = yaml.safe_load(f.read_text()) or []
        except yaml.YAMLError as err:
            raise ValueError(f"{f.name}: invalid YAML: {err}") from err
        for i, e in enumerate(entries):
            ident = e.get("id", f"#{i}") if isinstance(e, dict) else f"#{i}"
            try:
                p = Paper.model_validate(e)
            except ValidationError as err:
                raise ValueError(f"{f.name}: paper {ident!r}: {err}") from err
            if p.lane != f.stem:
                raise ValueError(
                    f"{f.name}: paper {p.id!r} has lane {p.lane!r}, expected {f.stem!r}")
            papers.append(p)
    return papers


def check_graph(papers: list[Paper]) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for p in papers:
        if p.id in seen:
            errors.append(f"duplicate id: {p.id}")
        seen.add(p.id)
    for p in papers:
        for field in ("builds_on", "replaces"):
            for ref in getattr(p, field):
                if ref not in seen:
                    errors.append(f"{p.id}: {field} references unknown id {ref!r}")
    edges = {p.id: [r for r in p.builds_on if r in seen] for p in papers}
    state: dict[str, int] = {}
    reported: set[frozenset[str]] = set()

    def visit(n: str, stack: list[str]) -> None:
        state[n] = 1
        stack.append(n)
        for m in edges.get(n, []):
            if state.get(m) == 1:
                cyc = stack[stack.index(m):]
                key = frozenset(cyc)
                if key not in reported:
                    reported.add(key)
                    errors.append("cycle in builds_on: " + " -> ".join(cyc + [m]))
            elif m not in state:
                visit(m, stack)
        stack.pop()
        state[n] = 2

    for n in list(edges):
        if n not in state:
            visit(n, [])
    return errors
