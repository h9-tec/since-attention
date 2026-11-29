from pathlib import Path

import pytest
import yaml

from evo.papers import check_graph, load_papers
from evo.schema import Paper


def mk(id, lane="attention", **kw):
    base = dict(id=id, name=id, lane=lane, source="1706.03762", date="2017-06",
                authors_short="A", org="O", problem="p", fix="f")
    base.update(kw)
    return Paper(**base)


def test_dangling_builds_on():
    errs = check_graph([mk("a", builds_on=["nope"])])
    assert any("nope" in e for e in errs)


def test_dangling_replaces():
    assert any("ghost" in e for e in check_graph([mk("a", replaces=["ghost"])]))


def test_duplicate_id():
    assert any("dup" in e for e in check_graph([mk("dup"), mk("dup")]))


def test_cycle_detected():
    errs = check_graph([mk("a", builds_on=["b"]), mk("b", builds_on=["a"])])
    assert any("cycle" in e for e in errs)


def test_clean_graph():
    assert check_graph([mk("a"), mk("b", builds_on=["a"])]) == []


def test_lane_file_mismatch(tmp_path: Path):
    (tmp_path / "positional.yaml").write_text(
        yaml.safe_dump([mk("gqa", lane="attention").model_dump(mode="json")]))
    with pytest.raises(ValueError, match="gqa"):
        load_papers(tmp_path)


def test_load_ok(tmp_path: Path):
    (tmp_path / "attention.yaml").write_text(
        yaml.safe_dump([mk("a").model_dump(mode="json")]))
    assert [p.id for p in load_papers(tmp_path)] == ["a"]
