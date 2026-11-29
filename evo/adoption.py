"""Adoption shares: per period, what share of open releases used each variant of a field.

Counting rules (spec §10b): only `access == "ok"` records; one denominator per
`arch_family`; `"unknown"` is its own variant and is never dropped; multi-label fields
(`layer_mix`) add one count per variant a release uses while `total` stays the number
of releases in the period. Derived series (`moe`, `layer_mix`, `attention_mix`) read
"unknown" for a record no adapter read (`Arch.adapter is None`), never "false" /
"homogeneous".

dist/adoption.json shape (written by evo.build): one series per (lane, field), so
`{lane: {field: {arch_family: {"year"|"quarter": [AdoptionPoint, ...]}}}}`.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Literal

from pydantic import BaseModel

from evo.schema import Arch, ArchFamily, ShippedRecord

# Lane -> series; the first field is the lane's primary series. `moe`, `layer_mix` and
# `attention_mix` are derived (see `variants_of`); every other name is an `Arch` attribute.
# `attention_mix` is `layer_mix` without the kinds that are not token mixers (`ffn_only`).
LANE_FIELDS: dict[str, list[str]] = {
    "attention": ["attention", "attention_mix"],
    "positional": ["positional", "rope_scaling"],
    "normalization": ["norm", "norm_position", "qk_norm"],
    "ffn": ["ffn_gated", "activation", "moe"],
    "block": ["layer_mix"],
}

DERIVED = ("moe", "layer_mix", "attention_mix")
NOT_ATTENTION_KINDS = frozenset({"ffn_only"})
Period = Literal["year", "quarter"]


class AdoptionPoint(BaseModel):
    period: str
    variant: str
    count: int
    total: int
    share: float
    model_ids: list[str]


def _check_field(field: str) -> None:
    if field not in DERIVED and field not in Arch.model_fields:
        raise ValueError(f"unknown adoption field {field!r}")


def _str(v: object) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return "unknown" if v is None else str(v)


def variants_of(record: ShippedRecord, field: str) -> list[str]:
    """The variant labels a release contributes for `field` (several for multi-label)."""
    _check_field(field)
    a = record.arch
    if a is None:
        return ["unknown"]
    if field in DERIVED and a.adapter is None:
        return ["unknown"]  # no adapter read this config: absence of facts is not "dense"
    if field == "moe":
        if a.moe_experts is not None:
            return ["true"]
        # A top-k without an expert count: the adapter cannot tell dense from MoE.
        return ["unknown"] if a.moe_active is not None else ["false"]
    if field == "layer_mix":
        return sorted(a.layer_mix) if a.layer_mix else ["homogeneous"]
    if field == "attention_mix":
        kinds = sorted(set(a.layer_mix or ()) - NOT_ATTENTION_KINDS)
        return kinds if len(kinds) > 1 else ["homogeneous"]  # one kind left: as normalize's _mix
    return [_str(getattr(a, field))]


def period_of(record: ShippedRecord, period: Period) -> str:
    d = record.release.released
    return str(d.year) if period == "year" else d.quarter


def adoption(records: list[ShippedRecord], field: str, period: Period,
             arch_family: ArchFamily) -> list[AdoptionPoint]:
    _check_field(field)
    totals: dict[str, int] = defaultdict(int)
    hits: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in records:
        if r.access != "ok" or r.release.arch_family != arch_family:
            continue
        p = period_of(r, period)
        totals[p] += 1
        for v in dict.fromkeys(variants_of(r, field)):  # a release counts once per variant
            hits[(p, v)].append(r.release.id)
    return [
        AdoptionPoint(period=p, variant=v, count=len(ids), total=totals[p],
                      share=round(len(ids) / totals[p], 4), model_ids=sorted(ids))
        for (p, v), ids in sorted(hits.items())
    ]
