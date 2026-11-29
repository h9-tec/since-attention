import pytest
from pydantic import ValidationError

from evo.schema import Arch, Paper, PartialDate, ModelRelease


def paper(**kw):
    base = dict(
        id="gqa", name="GQA", lane="attention", source="2305.13245",
        date="2023-05", authors_short="Ainslie et al.", org="Google",
        problem="p", fix="f",
    )
    base.update(kw)
    return Paper(**base)


def test_partial_date_month_only():
    d = PartialDate("2023-07")
    assert d.quarter == "2023Q3"
    assert d.year == 2023


def test_partial_date_full_day():
    assert PartialDate("2024-12-31").quarter == "2024Q4"


@pytest.mark.parametrize("bad", ["2023-13", "July 2023"])
def test_partial_date_rejects_garbage(bad):
    with pytest.raises(ValidationError):
        paper(date=bad)
    with pytest.raises(ValueError):
        PartialDate(bad)


def test_paper_rejects_bad_source():
    with pytest.raises(ValidationError):
        paper(source="arxiv 1706")


def test_paper_accepts_url_source():
    p = paper(source="https://kellerjordan.github.io/posts/muon/")
    assert p.source.startswith("https://")


def test_paper_forbids_unknown_keys_and_accepts_inventory_fields():
    with pytest.raises(ValidationError):
        paper(typo="x")
    p = paper(title="t", topic="x", kind="kernel", shipped_in=["a"],
              also_lanes=["kernels"], verified=False, verify_notes="n")
    assert p.kind == "kernel" and p.builds_on == []
    assert p.date.quarter == "2023Q2"


def test_paper_rejects_bad_id():
    with pytest.raises(ValidationError):
        paper(id="Bad_ID")


def test_model_release_params_optional():
    r = ModelRelease(id="l2", family="Llama 2", hf_repo="meta-llama/Llama-2-7b",
                     org="Meta", released="2023-07", release_source="https://x.y",
                     arch_family="decoder", params_b=None)
    assert r.released.quarter == "2023Q3"


def _arch(**kw):
    base = dict(
        attention="unknown", kv_heads=None, positional="rope", rope_theta=1e4,
        rope_scaling="none", norm="rmsnorm", norm_position="pre", qk_norm="unknown",
        activation="silu", moe_experts=None, moe_active=None, moe_shared=None,
        sliding_window=None, layers=None, hidden=None, heads=None, head_dim=None,
        vocab=None, max_context=4096, tied_embeddings="unknown", kv_bytes_per_token=None,
        kv_bytes_growing=None, ffn_gated="unknown", adapter="llama",
    )
    base.update(kw)
    return Arch(**base)


def test_arch_unknown_literal():
    a = _arch()
    assert Arch.model_validate_json(a.model_dump_json()) == a
    assert a.attention == "unknown"


@pytest.mark.parametrize("bad", ["2025-02-29", "2024-04-31", "2023-02-30", "0000-01", "1899-12",
                                 "２０２３-01", "2023-0１"])
def test_partial_date_rejects_impossible_days(bad):
    with pytest.raises(ValueError):
        PartialDate(bad)
    with pytest.raises(ValidationError):
        paper(date=bad)


def test_partial_date_accepts_leap_day():
    assert PartialDate("2024-02-29").quarter == "2024Q1"
    assert PartialDate("1900-01").year == 1900


@pytest.mark.parametrize("bad", ["2023-07\n", "2023-07-01\n", " 2023-07", "2023-07 "])
def test_partial_date_rejects_trailing_newline(bad):
    with pytest.raises(ValueError):
        PartialDate(bad)


def test_paper_verified_defaults_to_none():
    assert paper().verified is None
    assert paper(verified=True).verified is True
