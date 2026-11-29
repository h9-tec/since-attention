"""Tests for evo.readme: the committed README is the one the data renders (no network)."""
import json
import re
from pathlib import Path

import pytest

from evo.export import export_site
from evo.readme import HEADLINE_ROWS, render_readme

README = Path("README.md")
TEMPLATE = Path("README.template.md")


@pytest.fixture(scope="module")
def site_data(tmp_path_factory):
    out = tmp_path_factory.mktemp("site-data")
    export_site(out)
    return out


@pytest.fixture(scope="module")
def rendered(site_data):
    return render_readme(site_data, TEMPLATE)


def _load(d, name):
    return json.loads((Path(d) / f"{name}.json").read_text())


def test_committed_readme_is_current(rendered):
    assert README.read_text() == rendered, "README.md is stale: run `uv run evo readme`"


def test_render_is_idempotent(site_data, rendered):
    assert render_readme(site_data, TEMPLATE) == rendered


def test_cli_writes_the_same_bytes_twice(site_data, tmp_path):
    from evo.cli import main

    out = tmp_path / "README.md"
    assert main(["readme", "--data", str(site_data), "--out", str(out)]) == 0
    first = out.read_bytes()
    assert main(["readme", "--data", str(site_data), "--out", str(out)]) == 0
    assert out.read_bytes() == first


def test_counts_equal_meta(site_data, rendered):
    c = _load(site_data, "meta")["counts"]
    line = next(l for l in rendered.splitlines() if l.startswith("**") and "papers" in l)
    for n, word in [(c["papers"], "papers"), (c["releases"], "open releases"),
                    (c["access"]["ok"], "pinned configs"), (c["reported_models"], "closed models")]:
        assert f"**{n:,}** {word}" in line, (n, word, line)


def test_lane_index_counts_papers_per_lane(site_data, rendered):
    papers = _load(site_data, "papers")
    for lane in _load(site_data, "lanes")["lanes"]:
        n = sum(1 for p in papers if p["lane"] == lane["id"])
        row = next(l for l in rendered.splitlines() if l.startswith(f"| {lane['name']} |"))
        assert f"| {n} |" in row, (lane["id"], n, row)


def _share(adoption, lane, field, variant, year, inverse=False):
    rows = [r for r in adoption[lane][field]["decoder"]["year"] if r["period"] == str(year)]
    if not rows:
        return None, 0
    total = rows[0]["total"]
    cnt = {r["variant"]: r["count"] for r in rows}
    k = total - cnt.get(variant, 0) - cnt.get("unknown", 0) if inverse else cnt.get(variant, 0)
    return k / total, total


def test_headline_table_equals_adoption(site_data, rendered):
    adoption = _load(site_data, "adoption")
    lines = rendered.splitlines()
    head = next(i for i, l in enumerate(lines) if l.startswith("| Share of open decoder releases |"))
    table = lines[head:head + 2 + len(HEADLINE_ROWS) + 1]
    years = [int(re.match(r"\d{4}", c.strip()).group()) for c in table[0].strip("|").split("|")[1:]]
    assert years == list(range(2021, 2027))
    for (label, lane, field, variant, inverse), line in zip(HEADLINE_ROWS, table[2:]):
        cells = [c.strip() for c in line.strip("|").split("|")]
        assert cells[0] == label
        for y, cell in zip(years, cells[1:]):
            share, _ = _share(adoption, lane, field, variant, y, inverse)
            assert cell == ("no releases" if share is None else f"{round(share * 100)}%"), (label, y)
    ncells = [c.strip() for c in table[-1].strip("|").split("|")]
    assert ncells[0] == "n (releases)"
    for y, cell in zip(years, ncells[1:]):
        assert cell == str(_share(adoption, "attention", "attention", "GQA", y)[1])


def _refs(text):
    refs = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'src="([^"]+)"', text)
    return [r.split("#")[0] for r in refs if not re.match(r"[a-z]+:", r) and not r.startswith("#")]


def test_every_referenced_file_exists():
    refs = _refs(README.read_text())
    assert any(r.startswith("assets/") for r in refs)
    missing = [r for r in refs if not Path(r).exists()]
    assert missing == []


def test_every_asset_is_an_svg_with_title_and_desc():
    for r in {r for r in _refs(README.read_text()) if r.endswith(".svg")}:
        s = Path(r).read_text()
        assert s.startswith("<svg") and 'xmlns="http://www.w3.org/2000/svg"' in s[:300], r
        assert re.search(r"<title[ >]", s) and re.search(r"<desc[ >]", s), r
        assert "tabindex" not in s and not re.search(r"\son[a-z]+=", s), r
        assert "var(--" not in s, r


def test_no_absolute_local_paths():
    text = README.read_text()
    assert not re.search(r"(?<![\w.:/])/(home|tmp|Users|mnt|data)/", text)
    assert "file://" not in text and "localhost" not in text and "127.0.0.1" not in text


def test_home_noscript_uses_the_exported_figure():
    html = Path("site/index.html").read_text()
    m = re.search(r"<noscript><img[^>]*src=\"([^\"]+)\"", html)
    assert m and m.group(1).endswith("figure-2017.svg")
    assert Path("site/public", m.group(1)).read_bytes() == Path("assets/figure-2017.svg").read_bytes()


def test_svgs_agree_with_data(site_data):
    from evo.readme import latest_headline

    meta, lanes, adoption = (_load(site_data, n) for n in ("meta", "lanes", "adoption"))
    reference = {r["year"]: r for r in _load(site_data, "reference")}
    m = re.search(r"<title[^>]*>([^<]*)</title>", Path("assets/map-overview.svg").read_text())
    assert m and str(meta["counts"]["papers"]) in m.group(1)
    fig = Path("assets/figure-2026.svg").read_text()
    assert reference[2026]["label"] in fig
    for lane in lanes["lanes"]:
        if not (lane["fields"] and lane["headline"]):
            continue
        share, n, year = latest_headline(adoption, lane)
        svg = Path(f"assets/adoption-{lane['id']}.svg").read_text()
        assert re.search(rf"[\s>]{round(share * 100)}%", svg), (lane["id"], share)
        assert f">{n}<" in svg, (lane["id"], n)


def test_configs_bullet_counts(site_data, rendered):
    a = _load(site_data, "meta")["counts"]["access"]
    assert f"{a['refused']} gated and {a['missing']} missing releases have no config" in rendered


def test_unchecked_count_follows_the_site_rule(site_data, rendered):
    """Same rule as site/src/lib/provenance.js isUnchecked: not verified, or any web source."""
    papers = _load(site_data, "papers")
    unchecked = sum(1 for p in papers if p.get("verified") is not True or re.match(r"https?:", p["source"]))
    web = sum(1 for p in papers if re.match(r"https?:", p["source"]))
    assert f"The other {unchecked:,}, including the {web} with a web source" in rendered
    assert f"{len(papers) - unchecked:,} papers have an arXiv id that passes" in rendered
