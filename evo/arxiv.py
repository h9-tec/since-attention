"""Verify papers against the arXiv API (network only via the injected fetch)."""
from __future__ import annotations

import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher

import requests

from evo.schema import Paper

NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
USER_AGENT = "transformer-evolution/0.1"
API = "https://export.arxiv.org/api/query"
_ID_RE = re.compile(r"^\d{4}\.\d{4,5}$")
RETRIES = 3


@dataclass
class ArxivMeta:
    title: str
    v1_date: str
    authors: list[str]
    primary_category: str | None = None


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def parse_arxiv_atom(xml: str) -> dict[str, ArxivMeta]:
    out: dict[str, ArxivMeta] = {}
    for e in ET.fromstring(xml).findall("a:entry", NS):
        url = (e.findtext("a:id", "", NS) or "").strip()
        m = re.search(r"/abs/(.+?)(?:v\d+)?$", url)
        if not m:
            continue
        out[m.group(1)] = ArxivMeta(
            title=" ".join((e.findtext("a:title", "", NS) or "").split()),
            v1_date=(e.findtext("a:published", "", NS) or "")[:10],
            authors=[" ".join((a.findtext("a:name", "", NS) or "").split())
                     for a in e.findall("a:author", NS)],
            primary_category=(e.find("x:primary_category", NS).get("term")
                              if e.find("x:primary_category", NS) is not None else None),
        )
    return out


def check_arxiv(papers: list[Paper], fetch: Callable[[list[str]], str]) -> list[str]:
    targets = [p for p in papers if _ID_RE.match(p.source)]
    errors: list[str] = []
    meta: dict[str, ArxivMeta] = {}
    ids = sorted({p.source for p in targets})
    failed: set[str] = set()
    for i in range(0, len(ids), 50):
        batch = ids[i:i + 50]
        got = parse_arxiv_atom(fetch(batch))
        if not got:
            # An empty feed for a non-empty id list is an API failure, not "every id is gone".
            errors.append(f"arXiv returned no entries for {len(batch)} id(s) "
                          f"({batch[0]} .. {batch[-1]}); not checked")
            failed.update(batch)
        meta.update(got)
    for p in targets:
        if p.source in failed:
            continue
        m = meta.get(p.source)
        if m is None:
            errors.append(f"{p.id}: arXiv id {p.source} not found")
            continue
        if m.v1_date[:len(p.date)] != str(p.date):
            errors.append(f"{p.id}: date {p.date} != arXiv v1 date {m.v1_date}")
        if p.title:
            ratio = SequenceMatcher(None, _norm(p.title), _norm(m.title)).ratio()
            if ratio < 0.8:
                errors.append(
                    f"{p.id}: title mismatch ({ratio:.2f}): {p.title!r} vs {m.title!r}")
    return errors


_STOP = {"a", "an", "the", "on", "of", "in", "for", "to", "and", "with", "is", "are"}


def _ascii(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", s).encode(
        "ascii", "ignore").decode().lower())


def _lastname(author: str) -> str:
    author = re.sub(r"\bet al\.?", "", author).strip()
    return _ascii(author.split()[-1]) if author.split() else "anon"


def _first_word(title: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", unicodedata.normalize("NFKD", title))
    for w in words:
        if w.lower() not in _STOP:
            return w.lower()
    return words[0].lower() if words else "untitled"


def _fields(paper: Paper, meta: ArxivMeta | None) -> tuple[str, list[str], str]:
    """(title, authors, year); falls back to the paper's own fields without metadata."""
    if meta is not None:
        return meta.title, meta.authors, meta.v1_date[:4]
    return (paper.title or paper.name), [paper.authors_short], str(paper.date)[:4]


def bibkey(paper: Paper, meta: ArxivMeta | None) -> str:
    """{firstauthorlastname}{year}{firsttitleword}, ASCII-folded and lowercase."""
    title, authors, year = _fields(paper, meta)
    return f"{_lastname(authors[0]) if authors else 'anon'}{year}{_first_word(title)}"


_MATH = re.compile(r"(\$[^$]*\$)")
_SPECIAL = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "&": r"\&", "%": r"\%",
            "#": r"\#", "_": r"\_", "$": r"\$"}


def _esc(s: str) -> str:
    """Escape LaTeX specials outside $...$ spans; math spans are kept raw."""
    return "".join(part if i % 2 else re.sub(r"[\\{}&%#_$]", lambda m: _SPECIAL[m.group()], part)
                   for i, part in enumerate(_MATH.split(s)))


def bibtex(paper: Paper, meta: ArxivMeta | None, key: str | None = None) -> str:
    """One BibTeX entry. Non-ASCII names stay UTF-8 (for biber/biblatex)."""
    title, authors, year = _fields(paper, meta)
    key = key or bibkey(paper, meta)
    head = [f"  title = {{{_esc(title)}}},", f"  author = {{{' and '.join(_esc(a) for a in authors)}}},",
            f"  year = {{{year}}},"]
    if _ID_RE.match(paper.source):
        tail = [f"  eprint = {{{paper.source}}},", "  archivePrefix = {arXiv},"]
        if meta is not None and meta.primary_category:
            tail.append(f"  primaryClass = {{{meta.primary_category}}},")
        kind = "article"
    else:
        tail = [f"  howpublished = {{\\url{{{paper.source}}}}},"]
        kind = "misc"
    body = "\n".join(head + tail).rstrip(",")
    return f"@{kind}{{{key},\n{body}\n}}"


def write_cache(papers: list[Paper], fetch: Callable[[list[str]], str]) -> dict[str, dict]:
    """{arxiv id: {title, authors, v1_date, primary_category}} for every arXiv-sourced paper."""
    ids = sorted({p.source for p in papers if _ID_RE.match(p.source)})
    out: dict[str, dict] = {}
    for i in range(0, len(ids), 50):
        for k, m in parse_arxiv_atom(fetch(ids[i:i + 50])).items():
            out[k] = {"title": m.title, "authors": m.authors, "v1_date": m.v1_date,
                      "primary_category": m.primary_category}
    return dict(sorted(out.items()))


def load_cache(path) -> dict[str, ArxivMeta]:
    import json
    from pathlib import Path
    path = Path(path)
    if not path.exists():
        return {}
    return {k: ArxivMeta(**v) for k, v in json.loads(path.read_text()).items()}


def http_fetch(ids: list[str]) -> str:
    """One arXiv API query; network errors and 5xx/429 are retried RETRIES times with
    backoff (2, 4, 8 s), then the last error is raised. Other 4xx raise at once."""
    for attempt in range(RETRIES + 1):
        try:
            r = requests.get(API, params={"id_list": ",".join(ids), "max_results": len(ids)},
                             headers={"User-Agent": USER_AGENT}, timeout=60)
            if r.status_code < 500 and r.status_code != 429:
                r.raise_for_status()
                return r.text
            if attempt == RETRIES:
                r.raise_for_status()
        except requests.HTTPError:
            raise
        except requests.RequestException:
            if attempt == RETRIES:
                raise
        time.sleep(2 ** (attempt + 1))
    raise AssertionError("unreachable")


def polite_fetch(delay: float = 3.0) -> Callable[[list[str]], str]:
    """http_fetch that waits `delay` seconds between calls (arXiv API policy)."""
    last = [0.0]

    def fetch(ids: list[str]) -> str:
        wait = last[0] + delay - time.monotonic()
        if last[0] and wait > 0:
            time.sleep(wait)
        try:
            return http_fetch(ids)
        finally:
            last[0] = time.monotonic()

    return fetch
