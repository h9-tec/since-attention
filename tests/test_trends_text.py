"""The written trend analysis (data/trends/*.md) checked against the data it describes.

Every share written as `N%` must be a share (or a share change) in trends.json or
adoption.json, every count must be tagged `[n=N]` and be a count in those files, and any
other numeral outside a link, a code span or a year fails. Links must resolve: papers to
`lane.html?l=<lane>#<id>` with the paper's own lane, models to `model.html?m=<id>` with an id
from adoption.json model_ids. Offline: the data is rebuilt from the repo into tmp.
"""
import json
import math
import re
from pathlib import Path

import pytest

from evo.build import build
from evo.export import analysis_json, md_to_html

DATA = Path("data")
TEXT = DATA / "trends"
HYPE = ("revolutionary", "game-changing", "game changing", "unprecedented", "groundbreaking",
        "paradigm shift", "cutting-edge", "cutting edge", "skyrocket", "explosive", "massive",
        "dramatic", "incredible", "remarkable", "seismic", "unleash", "supercharge")
LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
NTAG = re.compile(r"\[n=(\d+)\]")
PCT = re.compile(r"(\d+(?:\.\d+)?)%")
CODE = re.compile(r"`[^`]+`")


@pytest.fixture(scope="module")
def dist(tmp_path_factory):
    out = tmp_path_factory.mktemp("dist")
    build(DATA / "models.yaml", DATA / "raw", DATA / "papers", out,
          DATA / "fetch_report.json", DATA / "arxiv_meta.json")
    return {n: json.loads((out / f"{n}.json").read_text())
            for n in ("trends", "adoption", "papers", "shipped")}


def files():
    return sorted(TEXT.glob("*.md"))


def parse(path: Path) -> tuple[str, list[str]]:
    lines = path.read_text().strip().split("\n\n")
    head, *paras = [b.strip() for b in lines]
    assert head.startswith("# ") and "\n" not in head, f"{path.name}: first block is '# Title'"
    return head[2:], [" ".join(p.split()) for p in paras]


def pct(x: float) -> int:
    return math.floor(abs(x) * 100 + 0.5)


def walk(o):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from walk(v)


def known(dist) -> tuple[set[int], set[int]]:
    shares, counts = set(), set()
    t = dist["trends"]
    counts |= set(t["n_releases"].values()) | {t["min_n"]}
    for d in walk(t["lanes"]):
        for k in ("share_now", "share_before", "delta"):
            if k in d:
                shares.add(pct(d[k]))
        for k in ("n_now", "n_before"):
            if isinstance(d.get(k), int):
                counts.add(d[k])
    for d in walk(dist["adoption"]):
        if "share" in d and "count" in d:
            shares.add(pct(d["share"]))
            counts |= {d["count"], d["total"]}
    return shares, counts


def words(p: str) -> int:
    p = LINK.sub(lambda m: m.group(1), p)
    p = NTAG.sub(lambda m: m.group(1), p)
    return len(p.split())


def test_four_to_six_trend_files():
    assert 4 <= len(files()) <= 6, [f.name for f in files()]


def test_titles_and_paragraph_lengths():
    for f in files():
        title, paras = parse(f)
        assert title and len(title) <= 80, f.name
        assert paras, f.name
        for p in paras:
            assert 60 <= words(p) <= 110, (f.name, words(p), p[:60])


def test_no_hype_words():
    for f in files():
        low = f.read_text().lower()
        assert [w for w in HYPE if w in low] == [], f.name


def test_every_number_is_from_the_data(dist):
    shares, counts = known(dist)
    for f in files():
        _, paras = parse(f)
        text = " ".join(paras)
        tags = [int(n) for n in NTAG.findall(text)]
        assert tags, f"{f.name}: no [n=] count"
        assert [n for n in tags if n not in counts] == [], f.name
        rest = CODE.sub(" ", LINK.sub(" ", NTAG.sub(" ", text)))
        bad_pct = [x for x in PCT.findall(rest) if float(x) != int(float(x)) or int(float(x)) not in shares]
        assert bad_pct == [], f"{f.name}: shares not in the data: {bad_pct}"
        rest = PCT.sub(" ", rest)
        stray = [n for n in re.findall(r"\d+(?:[.,]\d+)*", rest)
                 if not (len(n) == 4 and 2017 <= int(n) <= 2026)]
        assert stray == [], f"{f.name}: untagged numbers {stray}"


def test_links_resolve(dist):
    papers = {p["id"]: p for p in dist["papers"]}
    model_ids = {m for d in walk(dist["adoption"]) for m in d.get("model_ids", [])}
    for f in files():
        links = LINK.findall(f.read_text())
        assert all(not t.startswith("n=") for t, _ in links)
        paper_links = 0
        for text, href in links:
            if m := re.fullmatch(r"lane\.html\?l=([a-z]+)#([a-z0-9-]+)", href):
                lane, pid = m.groups()
                assert pid in papers, (f.name, pid)
                assert lane == papers[pid]["lane"], (f.name, pid, lane)
                paper_links += 1
            elif m := re.fullmatch(r"model\.html\?m=([a-z0-9-]+)", href):
                assert m.group(1) in model_ids, (f.name, m.group(1))
            else:
                pytest.fail(f"{f.name}: link must go to a paper or a model: {href}")
        assert paper_links >= 1, f"{f.name}: cite at least one paper"


def test_topics_covered():
    text = " ".join(f.read_text().lower() for f in files())
    for t in ("hybrid", "linear", "mla", "sparse", "experts", "qk-norm", "nope", "rewrit"):
        assert t in text, t


def test_windows_stated_honestly(dist):
    # the page states the window size; the text must not claim more than the data holds
    t = dist["trends"]
    assert t["windows"]["now"]["to"] == t["as_of"]
    assert 15 <= t["n_releases"]["now"] <= 25 and 15 <= t["n_releases"]["before"] <= 25


def test_md_to_html_is_safe():
    html = md_to_html('a <b>&"x" [n=7] of [n=21], see [Kimi Linear](lane.html?l=attention#kimi-linear) '
                      'and `Mamba-2` [bad](javascript:alert(1))')
    assert "<b>" not in html and "&lt;b&gt;&amp;&quot;x&quot;" in html
    assert '<span class="n" title="count of releases or papers from the data">7</span>' in html
    assert '33% <span class="n-of">(n=7)</span>' in md_to_html("33% [n=7]")
    assert '<a href="lane.html?l=attention#kimi-linear">Kimi Linear</a>' in html
    assert "<code>Mamba-2</code>" in html
    assert "javascript:" not in html and "bad" in html


def test_analysis_json_reads_every_file():
    a = analysis_json(TEXT)
    assert [x["id"] for x in a] == [f.stem for f in files()]
    for x in a:
        assert x["title"] and x["paragraphs"]
        assert all("[n=" not in p for p in x["paragraphs"])


def test_export_puts_analysis_in_trends(tmp_path):
    from evo.export import export_site
    export_site(tmp_path)
    t = json.loads((tmp_path / "trends.json").read_text())
    assert [x["id"] for x in t["analysis"]] == [f.stem for f in files()]
