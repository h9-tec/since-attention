"""Tests for evo.reported: the closed-model reported layer (offline, tmp dirs)."""
from pathlib import Path

import yaml

from evo.build import build
from evo.reported import (import_reported, import_reported_models, load_reported,
                          load_reported_models, write_reported, write_reported_models)

SRC_ROWS = [
    {"id": "open-one", "family": "O", "org": "Org", "released": "2024-01", "open": True,
     "hf_repo": "o/r", "arch_family": "decoder", "facts": {"context": 4096},
     "fact_sources": {"context": {"url": "https://x.y/a", "confidence": "confirmed"}}},
    {"id": "closed-one", "family": "C", "org": "OpenAI", "released": "2023-03", "open": False,
     "hf_repo": None, "arch_family": "decoder",
     "facts": {"context": 8192, "vocab": 100000, "attention": "MHA", "moe_experts": None,
               "activation": "gelu"},
     "fact_sources": {
         "context": {"url": "https://openai.com/index/gpt-4-research/", "confidence": "confirmed"},
         "vocab": {"url": "https://github.com/foo/bar", "confidence": "strongly-reported"},
         "moe_experts": {"url": "https://semianalysis.com/x", "confidence": "speculative"},
         "activation": {"url": "https://arxiv.org/abs/2303.08774", "confidence": "speculative"}}},
]


def _src(tmp_path, rows=SRC_ROWS):
    p = tmp_path / "inv.yaml"
    p.write_text(yaml.safe_dump(rows))
    return p


def test_closed_rows_only(tmp_path):
    out = import_reported(_src(tmp_path))
    assert set(out) == {"closed-one"}
    assert {c.field for c in out["closed-one"]} == {"context", "vocab", "activation"}  # null skipped
    assert all(str(c.date) == "2023-03" for c in out["closed-one"])  # row's released


def test_fact_without_source_dropped(tmp_path, capsys):
    out = import_reported(_src(tmp_path))
    assert "attention" not in {c.field for c in out["closed-one"]}
    err = capsys.readouterr().err
    assert "closed-one" in err and "attention" in err


def test_confidence_preserved(tmp_path):
    by = {c.field: c for c in import_reported(_src(tmp_path))["closed-one"]}
    assert by["context"].confidence == "confirmed"
    assert by["vocab"].confidence == "strongly-reported"
    assert by["activation"].confidence == "speculative"
    assert by["context"].value == "8192"


def test_source_type_from_host_and_override(tmp_path):
    rows = [dict(SRC_ROWS[1])]
    rows[0]["fact_sources"] = dict(rows[0]["fact_sources"])
    rows[0]["fact_sources"]["vocab"] = {"url": "https://github.com/foo/bar",
                                        "confidence": "confirmed", "source_type": "credible-leak"}
    by = {c.field: c for c in import_reported(_src(tmp_path, rows))["closed-one"]}
    assert by["context"].source_type == "vendor-blog"
    assert by["activation"].source_type == "vendor-report"
    assert by["vocab"].source_type == "credible-leak"


def test_all_key_covers_unsourced_facts(tmp_path):
    rows = [{"id": "m", "family": "M", "org": "NVIDIA", "released": "2019-09", "open": False,
             "facts": {"attention": "MHA", "context": 1024},
             "fact_sources": {"all": {"url": "https://arxiv.org/abs/1909.08053",
                                      "confidence": "confirmed"}}}]
    out = import_reported(_src(tmp_path, rows))["m"]
    assert {c.field for c in out} == {"attention", "context"}
    assert {c.source_type for c in out} == {"vendor-report"}


def test_write_load_roundtrip_and_cli(tmp_path):
    from evo.cli import main
    dst = tmp_path / "rep"
    assert main(["import-reported", str(_src(tmp_path)), str(dst)]) == 0
    assert (dst / "closed-one.yaml").exists() and not (dst / "open-one.yaml").exists()
    assert load_reported(dst) == import_reported(_src(tmp_path))
    write_reported({}, dst)  # no crash on empty


def test_reported_never_in_adoption(tmp_path):
    data = tmp_path / "data"
    (data / "raw").mkdir(parents=True)
    (data / "papers").mkdir()
    (data / "models.yaml").write_text(yaml.safe_dump([{
        "id": "m1", "family": "m1", "hf_repo": "org/m1", "org": "Org", "released": "2023-05",
        "release_source": "https://e.org", "arch_family": "decoder", "params_b": 1.0}]))
    (data / "papers" / "attention.yaml").write_text(yaml.safe_dump([{
        "id": "p", "name": "P", "lane": "attention", "source": "1706.03762", "date": "2017-06",
        "authors_short": "A", "org": "O", "problem": "x", "fix": "y"}]))
    write_reported(import_reported(_src(tmp_path)), data / "reported")
    build(data / "models.yaml", data / "raw", data / "papers", tmp_path / "dist", None)
    for f in (tmp_path / "dist").iterdir():
        assert "closed-one" not in f.read_text(), f.name


def test_closed_model_names_kept(tmp_path):
    models = import_reported_models(_src(tmp_path))
    assert models == {"closed-one": {"family": "C", "org": "OpenAI", "released": "2023-03"}}


def test_models_file_roundtrip_and_not_a_model(tmp_path):
    from evo.cli import main
    dst = tmp_path / "rep"
    assert main(["import-reported", str(_src(tmp_path)), str(dst)]) == 0
    assert (dst / "_models.yaml").exists()
    assert load_reported_models(dst) == import_reported_models(_src(tmp_path))
    assert "_models" not in load_reported(dst)  # the names file is not a closed model
    assert load_reported_models(tmp_path / "nowhere") == {}
    write_reported_models({}, dst)


def test_date_basis_labels_the_fallback(tmp_path):
    rows = [dict(SRC_ROWS[1])]
    rows[0]["fact_sources"] = dict(rows[0]["fact_sources"])
    rows[0]["fact_sources"]["context"] = {"url": "https://openai.com/index/gpt-4-research/",
                                          "confidence": "confirmed", "date": "2023-05"}
    by = {c.field: c for c in import_reported(_src(tmp_path, rows))["closed-one"]}
    assert (str(by["context"].date), by["context"].date_basis) == ("2023-05", "source")
    assert (str(by["vocab"].date), by["vocab"].date_basis) == ("2023-03", "model-release")
    assert by["vocab"].model_dump(mode="json")["date_basis"] == "model-release"


def test_vendor_github_org_is_vendor_repo():
    from evo.reported import source_type_for
    assert source_type_for("OpenAI", "https://github.com/openai/tiktoken") == "vendor-repo"
    assert source_type_for("Google DeepMind", "https://github.com/google-deepmind/gemma") == "vendor-repo"
    assert source_type_for("OpenAI", "https://github.com/someone/tiktoken-fork") == "third-party"
    assert source_type_for("Anthropic", "https://github.com/openai/tiktoken") == "third-party"


def test_committed_tiktoken_claims_are_vendor_repo():
    claims = load_reported(Path("data/reported"))
    tik = [c for cs in claims.values() for c in cs if "github.com/openai/tiktoken" in c.source_url]
    assert tik and {c.source_type for c in tik} == {"vendor-repo"}
    assert all(c.date_basis in ("source", "model-release") for cs in claims.values() for c in cs)


def test_claim_requires_http_url():
    import pytest
    from pydantic import ValidationError
    from evo.schema import Claim
    ok = dict(field="context", value="1", source_url="https://a.b/c", source_type="vendor-blog",
              date="2023-03", confidence="confirmed")
    Claim(**ok)
    for bad in ("", "ftp://a.b", "javascript:alert(1)", "a.b/c"):
        with pytest.raises(ValidationError):
            Claim(**{**ok, "source_url": bad})


def test_validate_fails_on_a_bad_reported_claim(tmp_path, capsys):
    from evo.cli import main
    rep = tmp_path / "rep"
    rep.mkdir()
    assert main(["validate", "--reported", str(rep)]) == 0
    (rep / "m.yaml").write_text(yaml.safe_dump([dict(
        field="context", value="1", source_url="not-a-url", source_type="vendor-blog",
        date="2023-03", confidence="confirmed")]))
    assert main(["validate", "--reported", str(rep)]) == 1
    assert "m.yaml" in capsys.readouterr().err


def test_validate_checks_committed_reported():
    from evo.cli import main
    assert main(["validate"]) == 0
