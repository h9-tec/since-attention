from pathlib import Path

import yaml

from evo.importer import import_papers, write_lanes
from evo.papers import check_graph, load_papers


def _e(id, lane, **kw):
    base = {"id": id, "name": id.upper(), "lane": lane, "source": "1706.03762",
            "date": "2020-01", "authors_short": "A et al.", "org": "O",
            "problem": "p", "fix": "f", "builds_on": []}
    return {**base, **kw}


def _write(d: Path, name: str, entries):
    (d / name).write_text(yaml.safe_dump(entries))


def _fixture(tmp_path):
    _write(tmp_path, "attention.yaml", [
        _e("switch", "attention"),
        _e("shared", "attention", shipped_in=["A"], builds_on=["switch"]),
    ])
    _write(tmp_path, "ffn.yaml", [
        _e("shared", "ffn", shipped_in=["B"], builds_on=["switch-transformer"]),
        _e("rl", "ffn", builds_on=['"rloo"', " shared ", "ghost", "rl"]),
    ])
    _write(tmp_path, "training.yaml", [_e("rloo", "training"),
                                       _e("qk-user", "training", builds_on=["qk-norm"]),
                                       _e("qk-norm-henry", "training")])
    _write(tmp_path, "models.yaml", [{"id": "llama", "nothing": 1}])
    return tmp_path


def test_duplicate_id_merges_with_also_lanes(tmp_path):
    papers = {p.id: p for p in import_papers(_fixture(tmp_path))}
    s = papers["shared"]
    assert s.lane == "attention" and s.also_lanes == ["ffn"]
    assert s.shipped_in == ["A", "B"]
    assert s.builds_on == ["switch"]


def test_alias_switch_transformer(tmp_path):
    papers = {p.id: p for p in import_papers(_fixture(tmp_path))}
    assert "switch-transformer" not in papers["shared"].builds_on
    assert papers["qk-user"].builds_on == ["qk-norm-henry"]


def test_quoted_builds_on_stripped(tmp_path):
    papers = {p.id: p for p in import_papers(_fixture(tmp_path))}
    assert papers["rl"].builds_on == ["rloo", "shared"]


def test_dangling_edge_dropped_and_reported(tmp_path, capsys):
    papers = import_papers(_fixture(tmp_path))
    err = capsys.readouterr().err
    assert "ghost" in err and "rl" in err
    assert check_graph(papers) == []


def test_models_yaml_ignored(tmp_path):
    ids = {p.id for p in import_papers(_fixture(tmp_path))}
    assert "llama" not in ids


def test_unknown_keys_dropped_and_reported(tmp_path, capsys):
    _write(tmp_path, "attention.yaml", [_e("x", "attention", fact_basis="z")])
    assert [p.id for p in import_papers(tmp_path)] == ["x"]
    assert "fact_basis" in capsys.readouterr().err


def test_invalid_entry_rejected_and_reported(tmp_path, capsys):
    _write(tmp_path, "attention.yaml", [_e("x", "attention"), _e("bad", "attention", date="nope")])
    assert [p.id for p in import_papers(tmp_path)] == ["x"]
    err = capsys.readouterr().err
    assert "bad" in err and "attention.yaml" in err


def test_write_lanes_roundtrip(tmp_path):
    papers = import_papers(_fixture(tmp_path))
    dst = tmp_path / "out"
    write_lanes(papers, dst)
    back = load_papers(dst)
    assert {p.id for p in back} == {p.id for p in papers}
    assert check_graph(back) == []


def test_missing_verified_stays_none(tmp_path):
    _write(tmp_path, "attention.yaml", [_e("a", "attention"),
                                        _e("b", "attention", verified=True),
                                        _e("c", "attention", verified=False)])
    papers = {p.id: p for p in import_papers(tmp_path)}
    assert papers["a"].verified is None
    assert (papers["b"].verified, papers["c"].verified) == (True, False)
    dst = tmp_path / "out"
    write_lanes(list(papers.values()), dst)
    back = {p.id: p for p in load_papers(dst)}
    assert back["a"].verified is None


def test_same_id_different_source_is_rejected(tmp_path, capsys):
    from evo.cli import main
    _write(tmp_path, "attention.yaml", [_e("dup", "attention", source="2001.00001"),
                                        _e("ok", "attention")])
    _write(tmp_path, "ffn.yaml", [_e("dup", "ffn", source="https://example.org/x"),
                                  _e("ok", "ffn")])
    papers = {p.id: p for p in import_papers(tmp_path)}
    err = capsys.readouterr().err
    assert "dup" not in papers  # not merged
    assert papers["ok"].also_lanes == ["ffn"]  # same id + same source still merges
    line = next(l for l in err.splitlines() if "dup" in l and "collision" in l)
    for s in ("attention.yaml", "ffn.yaml", "2001.00001", "https://example.org/x"):
        assert s in line
    assert main(["import-papers", str(tmp_path), str(tmp_path / "out")]) == 1
