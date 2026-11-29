"""Verify papers against the arXiv API (network only via the injected fetch)."""
from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher

import requests

from evo.schema import Paper

NS = {"a": "http://www.w3.org/2005/Atom"}
USER_AGENT = "transformer-evolution/0.1"
API = "https://export.arxiv.org/api/query"
_ID_RE = re.compile(r"^\d{4}\.\d{4,5}$")


@dataclass
class ArxivMeta:
    title: str
    v1_date: str
    authors: list[str]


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
        )
    return out


def check_arxiv(papers: list[Paper], fetch: Callable[[list[str]], str]) -> list[str]:
    targets = [p for p in papers if _ID_RE.match(p.source)]
    errors: list[str] = []
    meta: dict[str, ArxivMeta] = {}
    ids = sorted({p.source for p in targets})
    for i in range(0, len(ids), 50):
        meta.update(parse_arxiv_atom(fetch(ids[i:i + 50])))
    for p in targets:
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


def bibtex(paper: Paper, meta: ArxivMeta) -> str:
    authors = " and ".join(meta.authors)
    return (
        f"@article{{{paper.id.replace('-', '_')},\n"
        f"  title = {{{meta.title}}},\n"
        f"  author = {{{authors}}},\n"
        f"  year = {{{meta.v1_date[:4]}}},\n"
        f"  eprint = {{{paper.source}}},\n"
        f"  archivePrefix = {{arXiv}}\n"
        f"}}"
    )


def http_fetch(ids: list[str]) -> str:
    r = requests.get(API, params={"id_list": ",".join(ids), "max_results": len(ids)},
                     headers={"User-Agent": USER_AGENT}, timeout=60)
    r.raise_for_status()
    return r.text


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
