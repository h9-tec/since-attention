from pathlib import Path

from evo.arxiv import ArxivMeta, bibtex, check_arxiv, parse_arxiv_atom
from evo.schema import Paper

XML = (Path(__file__).parent / "fixtures" / "arxiv_1706.03762.xml").read_text()


def mk(date, source="1706.03762"):
    return Paper(id="transformer", name="T", lane="block", source=source, date=date,
                 authors_short="Vaswani et al.", org="Google", problem="p", fix="f",
                 title="Attention Is All You Need")


def test_parse_atom_fixture():
    meta = parse_arxiv_atom(XML)["1706.03762"]
    assert meta.v1_date == "2017-06-12"
    assert meta.title.startswith("Attention Is All You Need")


def test_check_arxiv_date_mismatch():
    errs = check_arxiv([mk("2017-07")], lambda ids: XML)
    assert len(errs) == 1


def test_check_arxiv_month_precision_ok():
    assert check_arxiv([mk("2017-06")], lambda ids: XML) == []


def test_check_arxiv_day_precision():
    assert check_arxiv([mk("2017-06-12")], lambda ids: XML) == []
    assert len(check_arxiv([mk("2017-06-13")], lambda ids: XML)) == 1


def test_check_arxiv_not_found_and_url_skipped():
    p = mk("2017-06", source="1999.00001")
    assert any("1999.00001" in e for e in check_arxiv([p], lambda ids: XML))
    called = []
    assert check_arxiv([mk("2017-06", source="https://example.com/x")],
                       lambda ids: called.append(ids) or XML) == []
    assert called == []


def test_title_mismatch():
    p = mk("2017-06").model_copy(update={"title": "Completely different words here"})
    assert any("title" in e for e in check_arxiv([p], lambda ids: XML))


def test_bibtex_has_eprint():
    meta = ArxivMeta(title="Attention Is All You Need", v1_date="2017-06-12",
                     authors=["Ashish Vaswani"])
    assert "eprint = {1706.03762}" in bibtex(mk("2017-06"), meta)


def test_check_arxiv_batches_of_50():
    papers = [mk("2017-06").model_copy(update={"id": f"p{i}", "source": f"2001.{i:05d}"})
              for i in range(120)]
    calls = []
    check_arxiv(papers, lambda ids: calls.append(list(ids)) or XML)
    assert len(calls) == 3 and all(len(c) <= 50 for c in calls)
