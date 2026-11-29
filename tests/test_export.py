"""Tests for evo.export (repo data on disk, tmp output dirs, no network)."""
import json
from pathlib import Path

import pytest

from evo.adoption import LANE_FIELDS
from evo.export import (EXPORT_FILES, LANES, export_site, lanes_json, load_reference,
                        reference_json)
from evo.papers import load_papers
from evo.reported import load_reported
from evo.build import shipped_records

DATA = Path("data")
REF = DATA / "reference_models.yaml"


@pytest.fixture(scope="module")
def ref():
    _, rows, _, _ = shipped_records(DATA / "models.yaml", DATA / "raw", DATA / "fetch_report.json")
    return {y["year"]: y for y in reference_json(load_reference(REF), rows,
                                                  load_reported(DATA / "reported"), DATA / "raw")}


def test_reference_years_cover_2017_to_2026():
    assert [r["year"] for r in load_reference(REF)] == list(range(2017, 2027))


def test_reference_paper_ids_exist():
    ids = {p.id for p in load_papers(DATA / "papers")}
    missing = [(r["year"], c["paper_id"]) for r in load_reference(REF)
               for c in r["changes"] if c["paper_id"] not in ids]
    assert missing == []


def test_reference_models_exist():
    _, rows, _, _ = shipped_records(DATA / "models.yaml", DATA / "raw", DATA / "fetch_report.json")
    known = {r["release"]["id"] for r in rows} | set(load_reported(DATA / "reported"))
    for r in load_reference(REF):
        assert r["model"] == "transformer-2017" or r["model"] in known, r["model"]


def test_reference_basis_config_when_fetched(ref):
    y = ref[2023]
    assert y["model"] == "llama-2" and y["basis"] == "config"
    assert y["config_url"].startswith("https://huggingface.co/meta-llama/Llama-2-70b-hf/blob/")
    assert y["facts"]["layers"]["value"] == 80 and y["facts"]["layers"]["basis"] == "config"
    assert y["facts"]["experts"]["display"] == "none"


def test_reference_basis_reported_for_closed(ref):
    y = ref[2020]
    assert y["model"] == "gpt-3" and y["basis"] in ("reported", "paper")
    assert y["config_url"] is None
    for name, f in y["facts"].items():
        assert f["basis"] in ("reported", "paper"), name
        assert f["source"], name
    assert y["facts"]["context"]["basis"] == "reported"
    assert y["facts"]["context"]["confidence"] == "confirmed"


def test_reference_2017_paper_facts(ref):
    y = ref[2017]
    assert y["basis"] == "paper"
    assert {f["source"] for f in y["facts"].values()} == {"1706.03762"}


def test_reference_layer_notes(ref):
    assert ref[2024]["facts"]["layers"]["display"] == "61 (3 dense, 58 MoE)"
    assert ref[2026]["facts"]["layers"]["display"] == "60: 45 Gated DeltaNet, 15 full"  # short_display
    assert ref[2024]["facts"]["experts"]["display"] == "256 routed + 1 shared, 8 active"


def test_lanes_without_fields_empty():
    lanes = {l["id"]: l for l in lanes_json()["lanes"]}
    assert len(lanes) == 12
    for lane_id, lane in lanes.items():
        assert lane["fields"] == LANE_FIELDS.get(lane_id, [])
        assert lane["name"] and lane["color"].startswith("--color-") and lane["lead"]
        assert (lane["headline"] is None) == (lane_id not in LANE_FIELDS)
    assert lanes["tokenization"]["fields"] == [] and lanes["tokenization"]["headline"] is None
    assert lanes["block"]["headline"]["show_as"] == "inverse"


def test_labels_cover_examples():
    labels = lanes_json()["labels"]
    assert labels["attention_mix"]["homogeneous"] == "single attention type"
    assert labels["attention_mix"]["gated_deltanet"] == "Gated DeltaNet"
    assert labels["positional"]["nope"] == "no positional encoding"


def test_export_writes_all_files(tmp_path):
    out = tmp_path / "site-data"
    summary = export_site(out)
    names = {p.name for p in out.iterdir()}
    assert set(EXPORT_FILES) <= names
    for n in EXPORT_FILES:
        if n.endswith(".json"):
            json.loads((out / n).read_text())
    papers = json.loads((out / "papers.json").read_text())
    assert all("bibkey" in p and "lane" in p for p in papers)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["counts"]["reference_years"] == 10
    assert meta["counts"]["papers"] == len(papers)
    assert set(meta) >= {"build_date", "git_sha", "counts"}
    trends = json.loads((out / "trends.json").read_text())
    assert meta["data_as_of"] == trends["as_of"]  # the data's own month, not the build clock
    assert len(json.loads((out / "lanes.json").read_text())["lanes"]) == len(LANES)
    reported = json.loads((out / "reported.json").read_text())
    assert set(reported) == {"models", "claims"}
    assert reported["claims"]["gpt-3"][0]["source_url"]
    assert set(reported["models"]) == set(reported["claims"])
    assert reported["models"]["gpt-4"] == {"family": "GPT-4", "org": "OpenAI", "released": "2023-03"}
    assert summary["files"] == sorted(EXPORT_FILES)


def test_every_adoption_value_has_label(tmp_path):
    out = tmp_path / "site-data"
    export_site(out)
    adoption = json.loads((out / "adoption.json").read_text())
    labels = lanes_json()["labels"]
    missing = set()
    for lane, fields in adoption.items():
        for field, fams in fields.items():
            for fam, series in fams.items():
                for rows in series.values():
                    for row in rows:
                        v = row["variant"]
                        v = str(v).lower() if isinstance(v, bool) else str(v)
                        if v not in labels.get(field, {}):
                            missing.add((field, v))
    assert not missing, sorted(missing)
    for field, m in labels.items():
        assert m["unknown"] == "not stated", field
    assert labels["rope_scaling"]["proportional"] == "proportional (partial rotary)"
    assert labels["activation"]["situ"] == "SITU (Kimi-K3 activation)"


def test_config_facts_name_source_field(ref):
    f = ref[2024]["facts"]
    assert f["context"]["source_field"] == "max_position_embeddings"
    assert f["vocab"]["source_field"] == "vocab_size"
    assert f["layers"]["source_field"] == "num_hidden_layers"
    assert f["experts"]["source_field"] == "n_routed_experts"


def test_2017_context_is_not_sentence_pairs(ref):
    assert ref[2017]["facts"]["context"]["display"] == "n/a (sentence-level translation)"


def test_reference_changes_carry_paper_lane():
    _, rows, _, _ = shipped_records(DATA / "models.yaml", DATA / "raw", DATA / "fetch_report.json")
    lanes = {p.id: p.lane for p in load_papers(DATA / "papers")}
    out = reference_json(load_reference(REF), rows, load_reported(DATA / "reported"), DATA / "raw",
                         lanes_by_paper=lanes)
    changes = [c for y in out for c in y["changes"]]
    assert changes and all(c["lane"] == lanes[c["paper_id"]] for c in changes)
    assert {c["paper_id"]: c["lane"] for c in changes}["mha"] == "attention"


def test_reference_caption_from_yaml(ref):
    assert ref[2017]["caption"] == "The Transformer, model architecture (2017)."
    assert ref[2024]["caption"] is None


def test_reference_short_display_keeps_config_value(ref):
    layers = ref[2026]["facts"]["layers"]
    assert layers["value"] == 60 and layers["basis"] == "config"
    assert layers["display"] == "60: 45 Gated DeltaNet, 15 full"


def test_short_display_must_start_with_value(tmp_path):
    _, rows, _, _ = shipped_records(DATA / "models.yaml", DATA / "raw", DATA / "fetch_report.json")
    bad = [dict(r) for r in load_reference(REF)]
    y = next(r for r in bad if r["year"] == 2026)
    y["short_display"] = {"layers": "61: drifted"}
    with pytest.raises(ValueError, match="short_display"):
        reference_json(bad, rows, load_reported(DATA / "reported"), DATA / "raw")


def test_reference_hybrid_and_mtp_text_in_figure(ref):
    f = ref[2026]["figure"]
    assert (f["linName"], f["linSub"], f["innerLabel"], f["innerTop"]) == (
        "Gated DeltaNet", "linear attention, fixed state", "3×", "l-ffn")
    assert (ref[2024]["figure"]["mtpName"], ref[2024]["figure"]["mtpSub"]) == (
        "MTP module", "predicts token t+2")


def test_2023_sequential_change_points_to_llama_paper(ref):
    c = next(c for c in ref[2023]["changes"] if c["text"] == "Back to sequential sublayers")
    assert c["paper_id"] == "llama-recipe"
