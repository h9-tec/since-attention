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


def test_bad_date_names_file_and_id(tmp_path: Path):
    bad = mk("x").model_dump(mode="json")
    bad["date"] = "2023-13"
    (tmp_path / "attention.yaml").write_text(yaml.safe_dump([bad]))
    with pytest.raises(ValueError) as ei:
        load_papers(tmp_path)
    assert "attention.yaml" in str(ei.value) and "x" in str(ei.value)


def test_bad_yaml_names_file(tmp_path: Path):
    (tmp_path / "attention.yaml").write_text("- id: [unclosed\n")
    with pytest.raises(ValueError, match="attention.yaml"):
        load_papers(tmp_path)


def test_cli_validate_bad_date_exits_1(tmp_path: Path, capsys):
    from evo.cli import main
    bad = mk("x").model_dump(mode="json")
    bad["date"] = "2023-13"
    (tmp_path / "attention.yaml").write_text(yaml.safe_dump([bad]))
    assert main(["--papers", str(tmp_path), "validate"]) == 1
    assert "attention.yaml" in capsys.readouterr().err


def test_validate_missing_dir_exits_1(tmp_path: Path, capsys):
    from evo.cli import main
    missing = tmp_path / "nope"
    assert main(["--papers", str(missing), "validate"]) == 1
    err = capsys.readouterr().err
    assert "does not exist" in err and str(missing) in err
    assert main(["--papers", str(missing), "check-arxiv"]) == 1
    assert "does not exist" in capsys.readouterr().err


def test_validate_empty_dir_exits_1(tmp_path: Path, capsys):
    from evo.cli import main
    assert main(["--papers", str(tmp_path), "validate"]) == 1
    assert "no papers" in capsys.readouterr().err
    (tmp_path / "attention.yaml").write_text("[]\n")
    assert main(["--papers", str(tmp_path), "validate"]) == 1
    assert main(["--papers", str(tmp_path), "check-arxiv"]) == 1
    assert "no papers" in capsys.readouterr().err


def test_validate_ok_counts_papers(tmp_path: Path, capsys):
    from evo.cli import main
    (tmp_path / "attention.yaml").write_text(yaml.safe_dump([mk("a").model_dump(mode="json")]))
    assert main(["--papers", str(tmp_path), "validate"]) == 0
    assert "ok: 1 papers" in capsys.readouterr().out
