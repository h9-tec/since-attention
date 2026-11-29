"""Tests for evo.trends (synthetic records, no files)."""
from evo.schema import Paper, PartialDate
from evo.trends import trends
from tests.test_adoption import rec


def many(prefix, n, released, **arch):
    return [rec(f"{prefix}{i}", released=released, **arch) for i in range(n)]


def variant(t, lane, field, v):
    (row,) = [x for x in t["lanes"][lane]["fields"][field]["variants"] if x["variant"] == v]
    return row


def test_delta_and_windows():
    rs = (many("gn", 6, "2025-07", attention="GQA") + many("mn", 5, "2025-12", attention="MHA")
          + many("gb", 5, "2024-07", attention="GQA") + many("mb", 5, "2024-12", attention="MHA")
          + many("old", 5, "2023-06", attention="MLA") + many("fut", 5, "2026-01", attention="MLA"))
    t = trends(rs, [], PartialDate("2025-12"))
    assert t["windows"]["now"] == {"from": "2025-01", "to": "2025-12"}
    assert t["windows"]["before"] == {"from": "2024-01", "to": "2024-12"}
    g = variant(t, "attention", "attention", "GQA")
    assert (g["n_now"], g["n_before"], g["share_now"], g["share_before"]) == (6, 5, 0.5455, 0.5)
    assert g["delta"] == 0.0455
    f = t["lanes"]["attention"]["fields"]["attention"]
    assert f["rising"][0]["variant"] == "GQA" and f["fading"][0]["variant"] == "MHA"
    assert "MLA" not in [x["variant"] for x in f["variants"]]  # outside both windows


def test_thin_when_n_below_5():
    rs = many("a", 6, "2025-07", attention="GQA") + many("b", 6, "2024-07", attention="GQA") \
        + many("c", 4, "2025-08", attention="MLA") + many("d", 5, "2024-08", attention="MHA")
    f = trends(rs, [], PartialDate("2025-12"))["lanes"]["attention"]["fields"]["attention"]
    ranked = {x["variant"] for x in f["rising"] + f["fading"]}
    assert "MLA" not in ranked
    thin = {x["variant"]: x for x in f["thin"]}
    assert thin["MLA"]["n_now"] == 4 and thin["MLA"]["n_before"] == 0
    assert thin["MHA"]["n_before"] == 5 and thin["MHA"]["n_now"] == 0


def test_as_of_defaults_to_latest_release():
    rs = many("a", 5, "2025-03") + many("b", 5, "2025-09-15")
    t = trends(rs, [])
    assert t["as_of"] == "2025-09"
    assert t["windows"]["now"] == {"from": "2024-10", "to": "2025-09"}


def test_closed_models_excluded():
    rs = many("a", 5, "2025-07") + [rec("gone", released="2025-08", access="refused"),
                                    rec("enc", released="2025-08", family="encoder")]
    t = trends(rs, [], PartialDate("2025-12"))
    assert t["n_releases"]["now"] == 5


def test_papers_counts_and_newest():
    def paper(i, lane, date):
        return Paper(id=f"p{i}", name=f"P{i}", lane=lane, source="2301.00001", date=date,
                     authors_short="X", org="O", problem="p", fix="f")
    ps = [paper(i, "attention", f"2025-{i:02d}") for i in range(1, 12)] + [paper(20, "attention", "2024-05")]
    t = trends(many("a", 5, "2025-12"), ps, PartialDate("2025-12"))["lanes"]["attention"]["papers"]
    assert (t["n_now"], t["n_before"]) == (11, 1)
    assert len(t["newest"]) == 10 and t["newest"][0]["id"] == "p11"


def test_unknown_not_ranked():
    rs = many("a", 6, "2025-07", attention="GQA") + many("b", 6, "2024-07", attention="GQA") \
        + many("u", 8, "2025-08", adapter=None, attention="MHA") \
        + many("v", 5, "2024-08", attention="MHA")
    f = trends(rs, [], PartialDate("2025-12"))["lanes"]["ffn"]["fields"]["moe"]
    assert "unknown" not in [x["variant"] for x in f["rising"] + f["fading"] + f["thin"]]
    assert f["unknown"][0]["n_now"] == 8
    assert any(x["variant"] == "unknown" for x in f["variants"])


def test_no_duplicate_series_in_ranking():
    mix = {"full": 3, "sliding": 1}
    rs = many("a", 6, "2025-07", layer_mix=mix) \
        + many("b", 6, "2024-07", layer_mix={"full": 1, "linear": 1}) + many("c", 6, "2024-08")
    t = trends(rs, [], PartialDate("2025-12"))["lanes"]
    am = t["attention"]["fields"]["attention_mix"]
    lm = t["block"]["fields"]["layer_mix"]
    assert am["rising"] and lm["duplicate_of"] == "attention.attention_mix"
    assert not lm["rising"] and not lm["fading"] and not lm["thin"]
