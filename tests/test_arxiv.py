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


import pytest
import requests

from evo import arxiv

EMPTY_FEED = '<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><title>q</title></feed>'


class R:
    def __init__(self, status, text="<feed/>"):
        self.status_code, self.text = status, text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code), response=self)


def patch_get(monkeypatch, seq):
    calls = []

    def get(url, **kw):
        calls.append(kw)
        r = seq.pop(0) if len(seq) > 1 else seq[0]
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(arxiv.requests, "get", get)
    monkeypatch.setattr(arxiv.time, "sleep", lambda s: None)
    return calls


def test_http_fetch_retries_5xx_and_network_errors(monkeypatch):
    calls = patch_get(monkeypatch, [R(503), requests.ConnectionError("x"), R(200, XML)])
    assert arxiv.http_fetch(["1706.03762"]) == XML
    assert len(calls) == 3


def test_http_fetch_gives_up_after_3_retries(monkeypatch):
    calls = patch_get(monkeypatch, [R(502)])
    with pytest.raises(requests.HTTPError):
        arxiv.http_fetch(["1706.03762"])
    assert len(calls) == 4  # first try + 3 retries


def test_http_fetch_does_not_retry_4xx(monkeypatch):
    calls = patch_get(monkeypatch, [R(400)])
    with pytest.raises(requests.HTTPError):
        arxiv.http_fetch(["1706.03762"])
    assert len(calls) == 1


def test_empty_feed_for_ids_is_error_not_not_found():
    papers = [mk("2017-06"), mk("2017-06").model_copy(update={"id": "p2", "source": "2001.00001"})]
    errs = check_arxiv(papers, lambda ids: EMPTY_FEED)
    assert len(errs) == 1 and "no entries" in errs[0]
    assert not any("not found" in e for e in errs)
