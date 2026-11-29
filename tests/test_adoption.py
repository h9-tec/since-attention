"""Tests for evo.adoption (synthetic records, no files) and evo.build (tmp dirs, no network)."""
import json
from pathlib import Path

import pytest

from evo.adoption import LANE_FIELDS, AdoptionPoint, adoption, variants_of
from evo.schema import Arch, ModelRelease, ShippedRecord

BASE = dict(
    attention="MHA", kv_heads=8, positional="rope", rope_theta=10000.0, rope_scaling="none",
    norm="rmsnorm", norm_position="pre", qk_norm=False, activation="silu", ffn_gated=True,
    moe_experts=None, moe_active=None, moe_shared=None, sliding_window=None, layers=32,
    hidden=4096, heads=32, head_dim=128, vocab=32000, max_context=4096,
    tied_embeddings=False, kv_bytes_per_token=None, kv_bytes_growing=None, layer_mix=None,
    adapter="llama",
)


def rec(id: str, released: str = "2023-05", family: str = "decoder",
        access: str = "ok", **arch) -> ShippedRecord:
    rel = ModelRelease(id=id, family=id, hf_repo=f"org/{id}", org="Org", released=released,
                       release_source="https://example.org", arch_family=family, params_b=1.0)
    return ShippedRecord(release=rel, arch=Arch(**(BASE | arch)) if access == "ok" else None,
                         config_sha="abc" if access == "ok" else None, access=access)


def point(points: list[AdoptionPoint], period: str, variant: str) -> AdoptionPoint:
    (p,) = [p for p in points if p.period == period and p.variant == variant]
    return p


def test_share_per_year():
    rs = [rec("a", attention="GQA"), rec("b", attention="GQA"), rec("c", attention="MHA")]
    pts = adoption(rs, "attention", "year", "decoder")
    gqa = point(pts, "2023", "GQA")
    assert (gqa.count, gqa.total, gqa.share) == (2, 3, 0.6667)
    assert point(pts, "2023", "MHA").share == 0.3333


def test_encoder_separate_denominator():
    rs = [rec("a", attention="GQA"), rec("b"), rec("bert", family="encoder")]
    dec = adoption(rs, "attention", "year", "decoder")
    assert {p.total for p in dec} == {2}
    assert all("bert" not in p.model_ids for p in dec)
    enc = adoption(rs, "attention", "year", "encoder")
    assert [(p.variant, p.total, p.model_ids) for p in enc] == [("MHA", 1, ["bert"])]


def test_refused_excluded():
    rs = [rec("a", attention="GQA"), rec("gated", access="refused"), rec("gone", access="missing")]
    pts = adoption(rs, "attention", "year", "decoder")
    assert [(p.variant, p.count, p.total) for p in pts] == [("GQA", 1, 1)]


def test_unknown_kept_as_variant():
    rs = [rec("a", attention="GQA"), rec("b", attention="unknown")]
    pts = adoption(rs, "attention", "year", "decoder")
    unk = point(pts, "2023", "unknown")
    assert (unk.count, unk.total, unk.share, unk.model_ids) == (1, 2, 0.5, ["b"])


def test_multilabel_hybrid():
    rs = [rec("jamba", layer_mix={"mamba": 28, "full": 4})]
    pts = adoption(rs, "layer_mix", "year", "decoder")
    assert {(p.variant, p.count, p.total) for p in pts} == {("mamba", 1, 1), ("full", 1, 1)}


def test_ffn_only_not_in_attention_series():
    r = rec("nemotron-3", layer_mix={"mamba2": 23, "ffn_only": 23, "full": 6})
    att = adoption([r], "attention_mix", "year", "decoder")
    assert {p.variant for p in att} == {"mamba2", "full"}
    assert {p.variant for p in adoption([r], "layer_mix", "year", "decoder")} == {
        "mamba2", "ffn_only", "full"}
    assert variants_of(rec("x", layer_mix={"ffn_only": 4, "full": 4}), "attention_mix") == ["homogeneous"]


def test_homogeneous_layer_mix_variant():
    pts = adoption([rec("llama")], "layer_mix", "year", "decoder")
    assert [(p.variant, p.share) for p in pts] == [("homogeneous", 1.0)]


def test_quarter_bucket_from_month_date():
    pts = adoption([rec("a", released="2023-07")], "attention", "quarter", "decoder")
    assert [p.period for p in pts] == ["2023Q3"]


def test_model_ids_listed():
    rs = [rec("b", attention="GQA"), rec("a", attention="GQA"), rec("c", released="2024-01")]
    pts = adoption(rs, "attention", "year", "decoder")
    assert point(pts, "2023", "GQA").model_ids == ["a", "b"]
    assert point(pts, "2024", "MHA").model_ids == ["c"]


def test_derived_and_bool_variants():
    moe = rec("m", moe_experts=8, qk_norm=True)
    dense = rec("d", ffn_gated="unknown")
    assert variants_of(moe, "moe") == ["true"] and variants_of(dense, "moe") == ["false"]
    assert variants_of(moe, "qk_norm") == ["true"]
    assert variants_of(dense, "ffn_gated") == ["unknown"]


NO_ADAPTER_MOE = {  # made-up model_type with no adapter: everything must read "unknown"
    "model_type": "zzz_moe", "architectures": ["ZzzMoeForConditionalGeneration"],
    "text_config": {"model_type": "zzz_moe_text", "hidden_size": 5120, "num_attention_heads": 40,
                    "num_key_value_heads": 8, "num_hidden_layers": 48, "num_local_experts": 128,
                    "num_experts_per_tok": 1, "vocab_size": 202048},
}


def test_no_adapter_record_is_unknown_not_dense_or_homogeneous():
    from evo.normalize import normalize

    a, warnings = normalize(NO_ADAPTER_MOE)
    assert a.adapter is None and any("no adapter" in w for w in warnings)
    r = rec("zzz-moe").model_copy(update={"arch": a})
    for field in ("moe", "layer_mix", "attention_mix"):
        assert variants_of(r, field) == ["unknown"], field
    pts = adoption([r], "moe", "year", "decoder")
    assert [(p.variant, p.count) for p in pts] == [("unknown", 1)]


def test_moe_unknown_when_adapter_cannot_tell():
    # A routing top-k with no expert count: the adapter cannot tell dense from MoE.
    assert variants_of(rec("x", moe_active=2), "moe") == ["unknown"]
    assert variants_of(rec("y"), "moe") == ["false"]


def test_lane_fields_cover_five_lanes():
    assert LANE_FIELDS == {
        "attention": ["attention", "attention_mix"],
        "positional": ["positional", "rope_scaling"],
        "normalization": ["norm", "norm_position", "qk_norm"],
        "ffn": ["ffn_gated", "activation", "moe"],
        "block": ["layer_mix"],
    }


def test_unknown_field_rejected():
    with pytest.raises(ValueError, match="nope_field"):
        adoption([rec("a")], "nope_field", "year", "decoder")


# ---- build (offline, tmp dirs) ----

LLAMA_CFG = {"model_type": "llama", "architectures": ["LlamaForCausalLM"],
             "hidden_size": 4096, "num_attention_heads": 32, "num_key_value_heads": 8,
             "num_hidden_layers": 32, "intermediate_size": 11008, "hidden_act": "silu",
             "vocab_size": 32000, "max_position_embeddings": 4096, "rope_theta": 10000.0,
             "rms_norm_eps": 1e-5, "tie_word_embeddings": False}

MODELS_YAML = """\
- {id: m1, family: M1, hf_repo: org/m1, org: Org, released: 2023-07,
   release_source: https://example.org, arch_family: decoder, params_b: 7}
- {id: m2, family: M2, hf_repo: org/m2, org: Org, released: 2024-02,
   release_source: https://example.org, arch_family: decoder, params_b: null}
"""

PAPERS_YAML = """\
- {id: gqa, name: GQA, lane: attention, source: "2305.13245", date: 2023-05,
   authors_short: Ainslie et al., org: Google, problem: p, fix: f, variant: GQA,
   title: "GQA: Training Generalized Multi-Query Transformer Models"}
- {id: odd, name: Odd, lane: attention, source: "https://example.org/odd", date: 2024-01,
   authors_short: X, org: Y, problem: p, fix: f, variant: wibble}
"""


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    (tmp_path / "data/raw").mkdir(parents=True)
    (tmp_path / "data/papers").mkdir()
    (tmp_path / "data/models.yaml").write_text(MODELS_YAML)
    (tmp_path / "data/papers/attention.yaml").write_text(PAPERS_YAML)
    (tmp_path / "data/raw/org__m1@sha1.json").write_text(json.dumps(LLAMA_CFG))
    return tmp_path


def run_build(root: Path, report: bool):
    from evo.build import build

    if report:
        rows = [{"id": "m1", "hf_repo": "org/m1", "access": "ok", "config_sha": "sha1", "note": None},
                {"id": "m2", "hf_repo": "org/m2", "access": "refused", "config_sha": None,
                 "note": "401"}]
        (root / "dist").mkdir()
        (root / "dist/fetch_report.json").write_text(json.dumps(rows))
    return build(root / "data/models.yaml", root / "data/raw", root / "data/papers",
                 root / "dist", root / "dist/fetch_report.json")


def test_build_writes_outputs_with_report(tree: Path):
    run_build(tree, report=True)
    dist = tree / "dist"
    shipped = json.loads((dist / "shipped.json").read_text())
    by = {r["release"]["id"]: r for r in shipped["records"]}
    assert by["m1"]["access"] == "ok" and by["m1"]["arch"]["attention"] == "GQA"
    assert by["m1"]["config_url"] == "https://huggingface.co/org/m1/blob/sha1/config.json"
    assert by["m2"]["access"] == "refused" and by["m2"]["arch"] is None
    assert by["m2"]["config_url"] is None
    ad = json.loads((dist / "adoption.json").read_text())
    (p,) = ad["attention"]["attention"]["decoder"]["year"]
    assert (p["period"], p["variant"], p["total"], p["model_ids"]) == ("2023", "GQA", 1, ["m1"])
    assert ad["attention"]["attention"]["decoder"]["quarter"][0]["period"] == "2023Q3"
    papers = {p["id"]: p for p in json.loads((dist / "papers.json").read_text())}
    assert "eprint = {2305.13245}" in papers["gqa"]["bibtex"]
    assert papers["odd"]["bibtex"].startswith("@misc{")
    join = json.loads((dist / "variant_join.json").read_text())
    assert [m["id"] for m in join["mismatched"]] == ["odd"]
    assert [m["id"] for m in join["matched"]] == ["gqa"]
    for name in ("shipped.csv", "adoption.csv", "papers.csv"):
        assert (dist / name).read_text().count("\n") >= 2


def test_build_without_report_derives_access_from_raw(tree: Path):
    run_build(tree, report=False)
    shipped = json.loads((tree / "dist/shipped.json").read_text())
    by = {r["release"]["id"]: r for r in shipped["records"]}
    assert by["m1"]["access"] == "ok" and by["m1"]["config_sha"] == "sha1"
    assert by["m2"]["access"] == "missing"
    assert shipped["access_source"] == "raw-files"


def test_build_report_ok_but_raw_absent_is_missing(tree: Path):
    (tree / "data/raw/org__m1@sha1.json").unlink()
    run_build(tree, report=True)
    shipped = json.loads((tree / "dist/shipped.json").read_text())
    m1 = next(r for r in shipped["records"] if r["release"]["id"] == "m1")
    assert m1["access"] == "missing"
    assert any("m1" in w for w in shipped["build_warnings"])


def test_build_csv_has_both_kv_columns_and_encoder_kv_not_unknown(tree: Path):
    import csv
    (tree / "data/models.yaml").write_text(MODELS_YAML + """\
- {id: enc, family: E, hf_repo: org/enc, org: Org, released: 2019-01,
   release_source: https://example.org, arch_family: encoder, params_b: 0.3}
""")
    (tree / "data/raw/org__enc@sha2.json").write_text(json.dumps(
        {"model_type": "bert", "hidden_size": 1024, "num_attention_heads": 16,
         "num_hidden_layers": 24, "vocab_size": 30522, "max_position_embeddings": 512}))
    run_build(tree, report=False)
    rows = list(csv.DictReader((tree / "dist/shipped.csv").open()))
    by = {r["id"]: r for r in rows}
    assert by["m1"]["kv_bytes_per_token"] == by["m1"]["kv_bytes_growing"] == str(32 * 8 * 256 * 2)
    assert by["enc"]["kv_bytes_per_token"] == by["enc"]["kv_bytes_growing"] == ""
    shipped = json.loads((tree / "dist/shipped.json").read_text())
    enc = next(r for r in shipped["records"] if r["release"]["id"] == "enc")
    assert not {"kv_bytes_per_token", "kv_bytes_growing"} & set(enc["unknown_fields"])


def test_build_uses_report_sha_when_multiple_raw(tree: Path):
    from evo.build import build

    (tree / "data/raw/org__m1@sha2.json").write_text(json.dumps(LLAMA_CFG | {"num_key_value_heads": 32}))
    report = tree / "data/fetch_report.json"
    for sha, attention in (("sha2", "MHA"), ("sha1", "GQA")):
        report.write_text(json.dumps([{"id": "m1", "hf_repo": "org/m1", "access": "ok",
                                       "config_sha": sha, "stale": sha == "sha1"}]))
        build(tree / "data/models.yaml", tree / "data/raw", tree / "data/papers",
              tree / "dist", report)
        shipped = json.loads((tree / "dist/shipped.json").read_text())
        m1 = next(r for r in shipped["records"] if r["release"]["id"] == "m1")
        assert (m1["access"], m1["config_sha"], m1["arch"]["attention"]) == ("ok", sha, attention)
        assert m1["fetch_stale"] is (sha == "sha1")
        assert not any("ambiguous" in w for w in shipped["build_warnings"])
    # the committed report is copied next to the build outputs
    assert json.loads((tree / "dist/fetch_report.json").read_text()) == json.loads(report.read_text())
