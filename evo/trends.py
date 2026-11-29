"""Trends: what is rising and fading, from two 12-month windows of open decoder releases.

Windows are by month: "now" is the 12 months ending at `as_of` inclusive, "before" the 12
before that. Counting reuses `evo.adoption.variants_of` (same multi-label and "unknown"
rules, `access == "ok"` only), so a trend counts exactly like an adoption share. A variant
needs n >= MIN_N in both windows to be ranked; otherwise it is listed under `thin`.
"""
from __future__ import annotations

from collections import defaultdict
from typing import get_args

from evo.adoption import LANE_FIELDS, variants_of
from evo.schema import Lane, Paper, PartialDate, ShippedRecord

MIN_N = 5
TOP = 5
# A series whose variants are also counted in an earlier series ranks only the rest.
DUPLICATE_OF = {("block", "layer_mix"): ("attention", "attention_mix")}
NEWEST = 10


def _idx(d: str) -> int:
    return int(d[:4]) * 12 + int(d[5:7]) - 1


def _ym(i: int) -> str:
    return f"{i // 12:04d}-{i % 12 + 1:02d}"


def _share(n: int, total: int) -> float:
    return round(n / total, 4) if total else 0.0


def trends(records: list[ShippedRecord], papers: list[Paper],
           as_of: PartialDate | str | None = None) -> dict:
    decoders = [r for r in records if r.access == "ok" and r.release.arch_family == "decoder"]
    if as_of is None:
        if not decoders:  # nothing open to window: an empty, dated-null result
            return {"as_of": None, "windows": None, "n_releases": {"now": 0, "before": 0},
                    "min_n": MIN_N, "lanes": {}}
        as_of = max(r.release.released[:7] for r in decoders)
    end = _idx(as_of)
    now = (end - 11, end)
    before = (end - 23, end - 12)

    def window(d: str) -> str | None:
        i = _idx(d)
        return "now" if now[0] <= i <= now[1] else "before" if before[0] <= i <= before[1] else None

    inw = [(w, r) for r in decoders if (w := window(r.release.released)) is not None]
    n_rel = {"now": 0, "before": 0}
    for w, _ in inw:
        n_rel[w] += 1

    lanes: dict[str, dict] = {}
    for lane in get_args(Lane):
        fields: dict[str, dict] = {}
        for field in LANE_FIELDS.get(lane, []):
            counts: dict[str, dict[str, int]] = defaultdict(lambda: {"now": 0, "before": 0})
            for w, r in inw:
                for v in dict.fromkeys(variants_of(r, field)):
                    counts[v][w] += 1
            rows = []
            for v, c in sorted(counts.items()):
                s_now, s_before = _share(c["now"], n_rel["now"]), _share(c["before"], n_rel["before"])
                rows.append({"variant": v, "share_now": s_now, "share_before": s_before,
                             "n_now": c["now"], "n_before": c["before"],
                             "delta": round(s_now - s_before, 4)})
            unknown = [x for x in rows if x["variant"] == "unknown"]
            dup_of = DUPLICATE_OF.get((lane, field))
            dup = {x["variant"] for x in lanes[dup_of[0]]["fields"][dup_of[1]]["variants"]} \
                if dup_of else set()
            cand = [x for x in rows if x not in unknown and x["variant"] not in dup]
            ranked = [x for x in cand if x["n_now"] >= MIN_N and x["n_before"] >= MIN_N]
            thin = [{k: x[k] for k in ("variant", "n_now", "n_before")}
                    for x in cand if x not in ranked]
            ranked.sort(key=lambda x: (-x["delta"], x["variant"]))
            fields[field] = {
                "variants": rows,
                "rising": [x for x in ranked if x["delta"] > 0][:TOP],
                "fading": [x for x in reversed(ranked) if x["delta"] < 0][:TOP],
                "thin": thin,
                # "unknown" is shown, never ranked: its share moving is not a trend.
                "unknown": [{k: x[k] for k in ("n_now", "n_before", "share_now", "share_before")}
                            for x in unknown],
                "duplicate_of": f"{dup_of[0]}.{dup_of[1]}" if dup_of else None,
            }
        lp = [p for p in papers if p.lane == lane]
        newest = sorted(lp, key=lambda p: (p.date, p.id), reverse=True)[:NEWEST]
        lanes[lane] = {
            "fields": fields,
            "papers": {
                "n_now": sum(window(p.date) == "now" for p in lp),
                "n_before": sum(window(p.date) == "before" for p in lp),
                "newest": [{"id": p.id, "name": p.name, "date": str(p.date),
                            "source": p.source, "verified": p.verified} for p in newest],
            },
        }
    return {
        "as_of": str(as_of)[:7],
        "windows": {"now": {"from": _ym(now[0]), "to": _ym(now[1])},
                    "before": {"from": _ym(before[0]), "to": _ym(before[1])}},
        "n_releases": n_rel,
        "min_n": MIN_N,
        "lanes": lanes,
    }
