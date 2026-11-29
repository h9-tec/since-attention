from pathlib import Path

from evo.papers import check_graph, load_papers

ROOT = Path(__file__).resolve().parent.parent / "data" / "papers"
MINIMUMS = {"attention": 80, "positional": 50, "normalization": 45, "ffn": 50,
            "block": 60, "tokenization": 40, "training": 75, "context": 45,
            "kernels": 60, "posttraining": 70, "multimodal": 50, "data": 40}


def test_validate_clean():
    assert check_graph(load_papers(ROOT)) == []


def test_lane_minimums():
    papers = load_papers(ROOT)
    for lane, n in MINIMUMS.items():
        assert sum(p.lane == lane for p in papers) >= n, lane


def test_anchor_papers_present():
    ids = {p.id for p in load_papers(ROOT)}
    for a in ("mha", "mqa", "gqa", "mla", "rope", "yarn", "rmsnorm", "swiglu", "gated-deltanet"):
        assert a in ids, a


def test_every_paper_has_source_and_problem_fix():
    for p in load_papers(ROOT):
        assert p.source and p.problem.strip() and p.fix.strip(), p.id
