"""`evo readme`: fill README.template.md from the site's exported data (site/public/data).

Every number in the README comes from the exported JSON files (meta, lanes, adoption, papers,
reference, trends) and data/arxiv_meta.json; none is typed into the template. The output depends
only on those inputs (no dates or commit ids from the build), so the same data gives the same
bytes. tests/test_readme.py checks that the committed README is the one the data renders.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

YEARS = tuple(range(2021, 2027))

# (row label, lane, adoption field, variant, inverse). inverse: 1 - share(variant) - share(unknown),
# the site's "hybrid share" for the block lane (lanes.json headline show_as "inverse").
HEADLINE_ROWS = (
    ("Grouped-query attention (GQA)", "attention", "attention", "GQA", False),
    ("Multi-head latent attention (MLA)", "attention", "attention", "MLA", False),
    ("Rotary positions (RoPE)", "positional", "positional", "rope", False),
    ("RMSNorm", "normalization", "norm", "rmsnorm", False),
    ("QK-norm", "normalization", "qk_norm", "true", False),
    ("Gated feed-forward (GLU family)", "ffn", "ffn_gated", "true", False),
    ("Mixture of experts", "ffn", "moe", "true", False),
    ("Hybrid layer stack (not all one layer type)", "block", "layer_mix", "homogeneous", True),
)

_TOKEN = re.compile(r"\{\{(\w+)\}\}")


def _pct(x: float) -> str:
    return f"{round(x * 100)}%"


def _year_points(adoption: dict, lane: str, field: str) -> dict[int, dict[str, int]]:
    """{year: {"total": n, variant: count, ...}} for decoder releases."""
    out: dict[int, dict[str, int]] = {}
    for r in adoption.get(lane, {}).get(field, {}).get("decoder", {}).get("year", []):
        y = out.setdefault(int(r["period"]), {"total": r["total"]})
        y[str(r["variant"])] = r["count"]
    return out


def _share(points: dict, year: int, variant: str, inverse: bool) -> tuple[float | None, int]:
    p = points.get(year)
    if not p or not p["total"]:
        return None, 0
    k = p["total"] - p.get(variant, 0) - p.get("unknown", 0) if inverse else p.get(variant, 0)
    return k / p["total"], p["total"]


def headline_table(adoption: dict, as_of: str | None) -> str:
    head = ["Share of open decoder releases"] + [
        f"{y} to date" if as_of and as_of.startswith(str(y)) else str(y) for y in YEARS]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" + "---:|" * len(YEARS)]
    totals = None
    for label, lane, field, variant, inverse in HEADLINE_ROWS:
        pts = _year_points(adoption, lane, field)
        cells = []
        row_totals = []
        for y in YEARS:
            s, n = _share(pts, y, variant, inverse)
            cells.append("no releases" if s is None else _pct(s))
            row_totals.append(n)
        if totals is None:
            totals = row_totals
        elif row_totals != totals:
            raise ValueError(f"adoption.json: {field} counts a different n per year than attention")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("| n (releases) | " + " | ".join(str(n) for n in totals) + " |")
    return "\n".join(lines)


def latest_headline(adoption: dict, lane: dict) -> tuple[float, int, int] | None:
    """(share, n, year) of the lane's headline variant in the latest year with releases."""
    h = lane.get("headline")
    if not lane.get("fields") or not h:
        return None
    inverse = h["show_as"] == "inverse"
    pts = _year_points(adoption, lane["id"], h["field"])
    for y in sorted(pts, reverse=True):
        s, n = _share(pts, y, h["variant"], inverse)
        if s is not None:
            return s, n, y
    return None


def _headline_now(adoption: dict, lane: dict) -> str:
    h = lane.get("headline")
    if not lane.get("fields") or not h:
        return "not visible in config.json"
    hit = latest_headline(adoption, lane)
    if hit is None:
        return "unknown"
    s, n, y = hit
    label = "hybrid share" if h["show_as"] == "inverse" else h["label"]
    return f"{label} {_pct(s)} (n={n}, {y})"


def lane_table(lanes: dict, papers: list, adoption: dict) -> str:
    lines = ["| Part | Papers | Headline share, latest year | Papers file | Chart |",
             "|---|---:|---|---|---|"]
    for lane in lanes["lanes"]:
        n = sum(1 for p in papers if p["lane"] == lane["id"])
        chart = (f"[adoption-{lane['id']}.svg](assets/adoption-{lane['id']}.svg)"
                 if lane.get("fields") and lane.get("headline") else "none")
        lines.append(f"| {lane['name']} | {n} | {_headline_now(adoption, lane)} | "
                     f"[`data/papers/{lane['id']}.yaml`](data/papers/{lane['id']}.yaml) | {chart} |")
    return "\n".join(lines)


def charts_block(lanes: dict) -> str:
    out = []
    for lane in lanes["lanes"]:
        if lane.get("fields") and lane.get("headline"):
            out.append(f"**{lane['name']}**\n\n<img src=\"assets/adoption-{lane['id']}.svg\" "
                       f"width=\"720\" alt=\"{lane['name']}: share of open decoder releases by "
                       f"year, n under each year\">")
    return "\n\n".join(out)


_WEB = re.compile(r"https?:")


def is_unchecked(p: dict) -> bool:
    """The site's "source not machine-checked" rule (site/src/lib/provenance.js isUnchecked):
    no verified flag, or a web source, which cannot be checked against arXiv."""
    return p.get("verified") is not True or bool(_WEB.match(p["source"]))


def values(data_dir: Path, arxiv_meta: Path = Path("data/arxiv_meta.json")) -> dict[str, str]:
    d = Path(data_dir)
    load = lambda n: json.loads((d / f"{n}.json").read_text())  # noqa: E731
    meta, lanes, adoption, papers = load("meta"), load("lanes"), load("adoption"), load("papers")
    reference, trends = load("reference"), load("trends")
    c = meta["counts"]
    ref = {r["year"]: r for r in reference}
    arxiv_ids = {p["source"] for p in papers if re.fullmatch(r"\d{4}\.\d{4,5}", p["source"])}
    unchecked = sum(1 for p in papers if is_unchecked(p))
    used_lanes = sum(1 for l in lanes["lanes"] if any(p["lane"] == l["id"] for p in papers))
    config_lanes = [l for l in lanes["lanes"] if l.get("fields")]
    return {
        "papers": f"{c['papers']:,}",
        "lanes": str(used_lanes),
        "releases": f"{c['releases']:,}",
        "configs": f"{c['access']['ok']:,}",
        "refused": str(c["access"]["refused"]),
        "missing": str(c["access"]["missing"]),
        "reported_models": str(c["reported_models"]),
        "reported_claims": str(c["reported_claims"]),
        "config_lanes": str(len(config_lanes)),
        "other_lanes": str(len(lanes["lanes"]) - len(config_lanes)),
        "other_lane_names": ", ".join(l["name"] for l in lanes["lanes"] if not l.get("fields")),
        "ref_2017": f"{ref[2017]['label']} ({ref[2017]['cite']})",
        "ref_2026": f"{ref[2026]['label']} ({ref[2026]['cite']})",
        "as_of": str(trends.get("as_of") or "unknown"),
        "verified": f"{len(papers) - unchecked:,}",
        "unchecked": f"{unchecked:,}",
        "web_sources": str(sum(1 for p in papers if _WEB.match(p["source"]))),
        "arxiv_ids": f"{len(arxiv_ids):,}",
        "arxiv_cached": f"{len(json.loads(Path(arxiv_meta).read_text())):,}",
        "lane_table": lane_table(lanes, papers, adoption),
        "headline_table": headline_table(adoption, trends.get("as_of")),
        "charts": charts_block(lanes),
    }


def render_readme(data_dir: Path, template: Path = Path("README.template.md")) -> str:
    v = values(data_dir)
    text = Path(template).read_text()
    missing = sorted({m for m in _TOKEN.findall(text) if m not in v})
    if missing:
        raise ValueError(f"README.template.md: no value for {missing}")
    return _TOKEN.sub(lambda m: v[m.group(1)], text)
