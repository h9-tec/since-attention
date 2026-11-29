import json
from pathlib import Path

from evo.arxiv import ArxivMeta, bibkey, bibtex
from evo.build import build_bib
from evo.schema import Paper


def mk(pid="transformer", source="1706.03762", date="2017-06"):
    return Paper(id=pid, name="T", lane="block", source=source, date=date,
                 authors_short="Vaswani et al.", org="Google", problem="p", fix="f",
                 title="Attention Is All You Need")


META = ArxivMeta(title="Attention Is All You Need", v1_date="2017-06-12",
                 authors=["Ashish Vaswani", "Noam Shazeer", "Łukasz Kaiser"],
                 primary_category="cs.CL")


def test_full_authors_joined_with_and():
    b = bibtex(mk(), META)
    assert "author = {Ashish Vaswani and Noam Shazeer and Łukasz Kaiser}" in b
    assert "eprint = {1706.03762}" in b and "archivePrefix = {arXiv}" in b
    assert "primaryClass = {cs.CL}" in b
    assert b.startswith("@article{vaswani2017attention,")


def test_shared_source_single_entry(tmp_path: Path):
    papers = [mk("a"), mk("b"), mk("c", source="1706.99999")]
    meta = {"1706.03762": META,
            "1706.99999": ArxivMeta("Other Work", "2017-06-20", ["Jane Roe"], "cs.LG")}
    keys, text = build_bib(papers, meta)
    assert keys["a"] == keys["b"] != keys["c"]
    assert text.count("@article{") == 2 and text.count("@misc{") == 0


def test_url_source_misc():
    p = mk("w", source="https://example.com/blog/x", date="2023-05")
    b = bibtex(p, None)
    assert b.startswith("@misc{") and "howpublished = {\\url{https://example.com/blog/x}}" in b
    assert "eprint" not in b


def test_key_stable():
    assert bibkey(mk(), META) == bibkey(mk(), META) == "vaswani2017attention"
    assert bibkey(mk(), None) == bibkey(mk(), None)


def test_key_collision_gets_suffix():
    m2 = ArxivMeta("Attention Is Everywhere", "2017-07-01", ["Ashish Vaswani"], "cs.LG")
    keys, text = build_bib([mk("a"), mk("b", source="1707.00001")],
                           {"1706.03762": META, "1707.00001": m2})
    assert keys["a"] != keys["b"] and text.count("@article{") == 2


def test_parse_primary_category():
    from evo.arxiv import parse_arxiv_atom
    xml = (Path(__file__).parent / "fixtures" / "arxiv_1706.03762.xml").read_text()
    assert parse_arxiv_atom(xml)["1706.03762"].primary_category


def _title_of(title, authors=("A B",)):
    return bibtex(mk(), ArxivMeta(title, "2017-06-12", list(authors), "cs.CL"))


def test_math_title_kept():
    b = _title_of(r"$O(n^2)$ Memory and H$_2$O & $\text{Memory}^3$ 100% u-$μ$P")
    assert r"title = {$O(n^2)$ Memory and H$_2$O \& $\text{Memory}^3$ 100\% u-$μ$P}" in b


def test_braces_backslash_escaped():
    b = _title_of(r"A {B} \ C")
    assert r"title = {A \{B\} \textbackslash{} C}" in b


def test_author_ampersand_escaped():
    assert r"author = {AT\&T Labs and Jo_e}".replace("Jo_e", r"Jo\_e") in _title_of(
        "T", ("AT&T Labs", "Jo_e"))


def test_empty_authors_key():
    m = ArxivMeta("Some Title", "2020-01-01", [], None)
    assert bibkey(mk(), m) == "anon2020some"
    assert "author = {}" in bibtex(mk(), m)
