"""`evo export-site [OUT_DIR]`: the static site's data files and downloads.

The site reads only these files, so the shapes below are its contract. OUT_DIR defaults to
site/public/data/ (gitignored, regenerated). Everything is offline: it reruns `evo build`
into a temporary directory and copies the site's files out.

shipped.json    {access_source, build_warnings: [str], records: [row]} where a row is
                {release: ModelRelease, arch: Arch | null, config_sha, access: "ok"|"refused"|
                "missing", config_url | null, fetch_stale, normalize_warnings, unknown_fields}.
                Open releases only; arch is null whenever access != "ok".
adoption.json   {lane: {field: {arch_family: {"year"|"quarter": [{period, variant, count,
                total, share, model_ids}]}}}}. Config-derived lanes only (see lanes.json
                `fields`); closed-model claims never enter it. `total` is the n to show.
trends.json     as written by evo.trends: {as_of, n_releases, min_n, windows: {now, before},
                lanes: {lane: {fields:
                {field: {variants, rising, fading, thin}}}}}, plus
                analysis: [{id (file stem), title, paragraphs: [HTML-safe string]}] from
                data/trends/*.md in file order (see `md_to_html` for the markup allowed).
papers.json     [Paper + {bibkey, bibtex}]; every Paper field (id, name, lane, also_lanes,
                source, date, problem, fix, builds_on, replaces, variant, verified, ...).
papers.bib      all BibTeX entries (download link).
shipped.csv     flat release and architecture rows with config pins and access status.
adoption.csv    flat adoption points with lane, field, architecture family and granularity.
papers.csv      flat paper records with a has_bibtex column.
reported.json   {models: {model_id: {family, org, released (YYYY-MM)}},
                 claims: {model_id: [{field, value, source_url, source_type, date, date_basis ("source"|"model-release"), confidence}]}}
                for closed models. Shown only on the closed-models page and spec sheets.
reference.json  [one row per year, 2017-2026]:
                {year, model, label, cite, caption | null (figure caption; null means the site
                   writes "<label>. Numbers mark what changed in <year>."),
                 access: "ok"|"refused"|"missing" (models.yaml release) | "closed" (reported
                   only) | "paper" (transformer-2017),
                 basis: "config"|"reported"|"paper"|"unknown" (config when the pinned config
                   was read; else reported when any fact is a claim; else paper),
                 config_url | null,
                 facts: {context, vocab, layers, experts: {value, display, basis, source, source_field? (config key used),
                   confidence?, source_type?}} (fact basis: config -> reported -> paper ->
                   unknown; value is an int when numeric, display is always a string and is
                   "unknown" when nothing gives the fact; a reference `short_display` replaces
                   display and must start with the value),
                 figure: {encdec, norm, normName, attn, q, kv, ffn, moe, moeNote, nLabel,
                   shared, pos, ropeTag, parallel, hybrid, mtp, qk, gated, tag, linName,
                   linSub, innerLabel, innerTop, mtpName, mtpSub} (keys present
                   only when set; the figure code reads them),
                 changes: [{text, paper_id, lane (the paper's lane id, for the
                   lane.html?l=<lane>#<paper_id> link), boxes: [figure box keys]}]}.
lanes.json      {lanes: [{id, name, color (CSS custom property name), lead (one sentence),
                 fields: [adoption field] or [] when config.json shows nothing for the lane,
                 headline: {field, variant, label, show_as: "share"|"inverse", note} | null}],
                 labels: {field: {variant value: human label}}}. Site order = list order.
                 show_as "inverse" (block lane) means plot 1 - share(variant) - share
                 ("unknown") and call it `label`. A value missing from `labels` displays as is.
meta.json       {build_date (UTC ISO 8601), git_sha | null, git_dirty, data_as_of (YYYY-MM:
                 trends as_of, else the latest release month), counts: {releases,
                 access: {ok, refused, missing}, papers, reported_models, reported_claims,
                 reference_years}, files: [file names]}.
"""
from __future__ import annotations

import datetime as _dt
import html
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml

from evo.adoption import LANE_FIELDS
from evo.fetch import raw_path
from evo.reported import load_reported, load_reported_models
from evo.schema import Claim

FROM_BUILD = ("shipped.json", "shipped.csv", "adoption.json", "adoption.csv", "trends.json",
              "papers.json", "papers.csv", "papers.bib")
EXPORT_FILES = (*FROM_BUILD, "reported.json", "reference.json", "lanes.json", "meta.json")
SITE_DATA = Path("site/public/data")
FACTS = ("context", "vocab", "layers", "experts")
CLAIM_FIELD = {"context": "context", "vocab": "vocab", "layers": "layers",
               "experts": "moe_experts"}

# (id, display name, colour token, lead). Order is the site's lane order.
LANES: list[tuple[str, str, str, str]] = [
    ("positional", "Positions", "--color-fig-embed",
     "How a model knows where each token sits in the sequence, from fixed sinusoids to "
     "rotary embeddings applied inside attention."),
    ("attention", "Attention", "--color-fig-attn",
     "How each token gathers information from the others, and how the key/value cache "
     "that makes this costly has been shrunk."),
    ("normalization", "Normalization", "--color-fig-norm",
     "Where and how activations are rescaled so that deep stacks of layers train stably."),
    ("ffn", "Feed-forward and MoE", "--color-fig-ffn",
     "The per-token feed-forward network, from a plain ReLU MLP to gated units and "
     "mixtures of experts that run only a few experts per token."),
    ("block", "Block and model shape", "--color-fig-linear",
     "How sublayers are arranged inside a block and how blocks stack into a model, "
     "including hybrids that mix attention with recurrent or linear-attention layers."),
    ("context", "Long context and memory", "--color-lane-context",
     "Methods for reading longer inputs than the model was trained on and for carrying "
     "memory across them."),
    ("tokenization", "Tokens and embeddings", "--color-lane-tokenization",
     "How text becomes token ids and vectors, from word pieces to byte-level BPE "
     "vocabularies."),
    ("training", "Training recipe", "--color-lane-training",
     "The optimizers, schedules, precision and scaling rules used to pretrain a model."),
    ("kernels", "Kernels and serving", "--color-lane-kernels",
     "Kernels and serving systems that run the same maths faster or cheaper, such as "
     "fused attention and paged KV caches."),
    ("posttraining", "Post-training and reasoning", "--color-lane-posttraining",
     "What happens after pretraining: instruction tuning, preference optimisation and "
     "reinforcement learning for reasoning."),
    ("multimodal", "Multimodal", "--color-lane-multimodal",
     "How images, audio and video are turned into tokens a Transformer reads alongside "
     "text."),
    ("data", "Pretraining data", "--color-lane-data",
     "How pretraining corpora are collected, filtered, deduplicated and mixed."),
]

HEADLINES: dict[str, dict] = {
    "attention": {"field": "attention", "variant": "GQA", "label": "grouped-query attention share",
                  "show_as": "share", "note": "share of open releases whose full-attention "
                  "layers use GQA"},
    "positional": {"field": "positional", "variant": "rope", "label": "RoPE share",
                   "show_as": "share", "note": "share of open releases using rotary positions"},
    "normalization": {"field": "norm", "variant": "rmsnorm", "label": "RMSNorm share",
                      "show_as": "share", "note": "share of open releases using RMSNorm"},
    "ffn": {"field": "moe", "variant": "true", "label": "mixture-of-experts share",
            "show_as": "share", "note": "share of open releases whose config names experts"},
    "block": {"field": "layer_mix", "variant": "homogeneous", "label": "hybrid share",
              "show_as": "inverse", "note": "plotted inversely: hybrid share = (total - "
              "count(homogeneous) - count(unknown)) / total, i.e. releases whose layers are "
              "not all one kind"},
}

_MIX = {
    "full": "full attention", "sliding": "sliding-window attention",
    "chunked": "chunked local attention",
    "gated_deltanet": "Gated DeltaNet", "kda": "Kimi Delta Attention",
    "lightning": "lightning attention", "linear": "linear attention", "mamba": "Mamba",
    "mamba2": "Mamba-2", "block_sparse": "block-sparse attention",
    "compressed_sparse": "compressed sparse attention",
    "heavily_compressed": "heavily compressed attention", "ffn_only": "feed-forward only",
}
LABELS: dict[str, dict[str, str]] = {
    "attention": {"MHA": "multi-head attention", "MQA": "multi-query attention",
                  "GQA": "grouped-query attention", "MLA": "multi-head latent attention"},
    "attention_mix": {"homogeneous": "single attention type"} | _MIX,
    "layer_mix": {"homogeneous": "single layer type"} | _MIX,
    "positional": {"sinusoidal": "sinusoidal", "learned": "learned absolute",
                   "relative-bias": "relative position bias", "alibi": "ALiBi",
                   "rope": "RoPE (rotary)", "nope": "no positional encoding",
                   "nope-mixed": "RoPE in some layers, none in others"},
    "rope_scaling": {"none": "no scaling", "linear": "linear interpolation", "yarn": "YaRN",
                     "llama3": "Llama 3 scaling",
                     "proportional": "proportional (partial rotary)"},
    "norm": {"layernorm": "LayerNorm", "rmsnorm": "RMSNorm"},
    "norm_position": {"post": "post-norm (after the residual add)",
                      "post-sublayer": "post-sublayer norm (inside the residual branch)",
                      "pre": "pre-norm", "sandwich": "sandwich norm (before and after)"},
    "qk_norm": {"true": "QK-norm", "false": "no QK-norm"},
    "ffn_gated": {"true": "gated (GLU family)", "false": "plain MLP"},
    "activation": {"gelu": "GELU", "gelu_tanh": "GELU (tanh approximation)", "relu": "ReLU",
                   "relu2": "squared ReLU", "silu": "SiLU",
                   "swigluoai": "clamped SwiGLU (gpt-oss)",
                   "situ": "SITU (Kimi-K3 activation)"},
    "moe": {"true": "mixture of experts", "false": "dense"},
}
for _m in LABELS.values():
    _m["unknown"] = "not stated"


def lanes_json() -> dict:
    lanes = [{"id": i, "name": n, "color": c, "lead": lead, "fields": list(LANE_FIELDS.get(i, [])),
              "headline": HEADLINES.get(i)} for i, n, c, lead in LANES]
    return {"lanes": lanes, "labels": LABELS}


def load_reference(path: Path) -> list[dict]:
    rows = yaml.safe_load(Path(path).read_text()) or []
    for r in rows:
        for k in ("year", "model", "label", "cite", "changes"):
            if k not in r:
                raise ValueError(f"reference year {r.get('year')}: missing {k!r}")
    return rows


def _num(v: object) -> str:
    return f"{v:,}" if isinstance(v, int) else str(v)


# Config keys each fact may come from (union of the normalizer's lookups, in its order).
SOURCE_KEYS = {
    "context": ("max_position_embeddings", "n_positions", "max_sequence_length", "seq_length",
                "model_max_length"),
    "vocab": ("vocab_size", "padded_vocab_size"),
    "layers": ("num_hidden_layers", "n_layer", "num_layers", "n_layers"),
    "experts": ("num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts"),
}


def _source_field(raw: dict | None, name: str) -> str | None:
    if not raw:
        return None
    inner = raw.get("text_config")
    c = inner if isinstance(inner, dict) else raw
    return next((k for k in SOURCE_KEYS[name] if c.get(k) is not None), None)


def _config_facts(arch: dict, url: str, raw: dict | None = None) -> dict:
    def fact(value, display=None, name=None):
        if value is None and display is None:
            return None
        f = {"value": value, "display": display or _num(value), "basis": "config",
             "source": url}
        sf = _source_field(raw, name) if name else None
        if sf:
            f["source_field"] = sf
        return f

    out = {"context": fact(arch.get("max_context"), name="context"),
           "vocab": fact(arch.get("vocab"), name="vocab")}
    layers, mix = arch.get("layers"), arch.get("layer_mix")
    if layers is not None and mix:
        parts = ", ".join(f"{n} {_MIX.get(k, k)}" for k, n in
                          sorted(mix.items(), key=lambda kv: -kv[1]))
        out["layers"] = fact(layers, f"{_num(layers)} ({parts})", "layers")
    else:
        out["layers"] = fact(layers, name="layers")
    e, act, shared = arch.get("moe_experts"), arch.get("moe_active"), arch.get("moe_shared")
    if e is not None:
        d = f"{_num(e)} routed"
        if shared:
            d += f" + {shared} shared"
        if act is not None:
            d += f", {act} active"
        if shared == 0:
            d += ", no shared"
        out["experts"] = fact(e, d, "experts")
    elif arch.get("adapter") is not None and act is None:
        out["experts"] = fact(0, "none")
    else:
        out["experts"] = None
    return out


def _claim_fact(c: Claim) -> dict:
    v: object = int(c.value) if c.value.isdigit() else c.value
    return {"value": v, "display": _num(v), "basis": "reported", "source": c.source_url,
            "confidence": c.confidence, "source_type": c.source_type}


def reference_json(ref: list[dict], shipped_rows: list[dict],
                   reported: dict[str, list[Claim]], raw_dir: Path | None = None,
                   lanes_by_paper: dict[str, str] | None = None) -> list[dict]:
    by_id = {r["release"]["id"]: r for r in shipped_rows}
    out = []
    for r in ref:
        row = by_id.get(r["model"])
        if row is not None:
            access = row["access"]
        elif r["model"] in reported:
            access = "closed"
        elif r["model"] == "transformer-2017":
            access = "paper"
        else:
            raise ValueError(f"reference {r['year']}: unknown model {r['model']!r}")
        raw = None
        if raw_dir is not None and row is not None and row.get("config_sha"):
            p = raw_path(raw_dir, row["release"]["hf_repo"], row["config_sha"])
            raw = json.loads(p.read_text()) if p.exists() else None
        config = (_config_facts(row["arch"], row["config_url"], raw)
                  if row is not None and access == "ok" and row["arch"] else {})
        claims = {c.field: c for c in reported.get(r["model"], [])}
        pf = r.get("paper_facts") or {}
        notes = r.get("notes") or {}
        facts = {}
        for name in FACTS:
            f = config.get(name)
            if f is None and CLAIM_FIELD[name] in claims:
                f = _claim_fact(claims[CLAIM_FIELD[name]])
            if f is None and name in pf:
                v = pf[name]
                f = {"value": v, "display": _num(v), "basis": "paper", "source": str(pf["source"])}
            if f is None:
                f = {"value": None, "display": "unknown", "basis": "unknown", "source": None}
            if name in notes:
                f["display"] = f"{f['display']} ({notes[name]})"
            facts[name] = f
        for name, short in (r.get("short_display") or {}).items():
            v = facts[name]["value"]
            if v is None or not str(short).startswith(_num(v)):
                raise ValueError(f"reference {r['year']}: short_display {name!r} {short!r} "
                                 f"does not start with the fact's value {v!r}")
            facts[name]["display"] = str(short)
        bases = {f["basis"] for f in facts.values()}
        basis = ("config" if config else "reported" if "reported" in bases
                 else "paper" if "paper" in bases else "unknown")
        out.append({"year": r["year"], "model": r["model"], "label": r["label"],
                    "cite": r["cite"], "caption": r.get("caption"), "access": access, "basis": basis,
                    "config_url": row["config_url"] if config else None, "facts": facts,
                    "figure": r.get("figure") or {},
                    "changes": [{**c, "lane": (lanes_by_paper or {}).get(c["paper_id"])}
                                for c in r["changes"]]})
    return out


_TOKEN = re.compile(r"\[n=(\d+)\]|`([^`]+)`|\[([^\]]+)\]\(([^)\s]+)\)")
_SAFE_HREF = re.compile(r"(lane\.html\?l=[a-z]+#[a-z0-9-]+|model\.html\?m=[a-z0-9-]+)")


def md_to_html(text: str) -> str:
    """One paragraph of the trend analysis as HTML. Everything is escaped except three marks:
    `[n=7]` (a count from the data: right after a share, "33% [n=7]", it renders as
    "33% (n=7)", elsewhere as the number), `` `code` `` and
    `[text](href)` links, kept only for lane.html?l=<lane>#<id> and model.html?m=<id>; any
    other href drops to its text."""
    out, pos = [], 0
    for m in _TOKEN.finditer(text):
        out.append(html.escape(text[pos:m.start()]))
        n, code, label, href = m.groups()
        if n is not None and text[:m.start()].rstrip().endswith("%"):
            out.append(f'<span class="n-of">(n={n})</span>')
        elif n is not None:
            out.append(f'<span class="n" title="count of releases or papers from the data">{n}</span>')
        elif code is not None:
            out.append(f"<code>{html.escape(code)}</code>")
        elif _SAFE_HREF.fullmatch(href):
            out.append(f'<a href="{html.escape(href)}">{html.escape(label)}</a>')
        else:
            out.append(html.escape(label))
        pos = m.end()
    out.append(html.escape(text[pos:]))
    return "".join(out)


def analysis_json(text_dir: Path) -> list[dict]:
    """data/trends/*.md, one trend each: '# Title' then blank-line separated paragraphs."""
    rows = []
    for f in sorted(Path(text_dir).glob("*.md")):
        head, *paras = [b.strip() for b in f.read_text().strip().split("\n\n")]
        if not head.startswith("# "):
            raise ValueError(f"{f}: the first line must be '# Title'")
        rows.append({"id": f.stem, "title": head[2:].strip(),
                     "paragraphs": [md_to_html(" ".join(p.split())) for p in paras if p]})
    return rows


def _git() -> tuple[str | None, bool]:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True, check=True).stdout.strip())
        return sha, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, False


def _dump(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


def export_site(out_dir: Path = SITE_DATA, data: Path = Path("data")) -> dict:
    from evo.build import build

    data = Path(data)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        s = build(data / "models.yaml", data / "raw", data / "papers", Path(tmp),
                  data / "fetch_report.json", data / "arxiv_meta.json")
        for n in FROM_BUILD:
            shutil.copyfile(Path(tmp) / n, out / n)
    tr = json.loads((out / "trends.json").read_text())
    tr["analysis"] = analysis_json(data / "trends")
    _dump(out / "trends.json", tr)
    rows = json.loads((out / "shipped.json").read_text())["records"]
    reported = load_reported(data / "reported")
    names = load_reported_models(data / "reported")
    _dump(out / "reported.json", {
        "models": {k: names[k] for k in sorted(reported) if k in names},
        "claims": {k: [c.model_dump(mode="json") for c in v] for k, v in sorted(reported.items())}})
    lanes_by_paper = {p["id"]: p["lane"] for p in json.loads((out / "papers.json").read_text())}
    ref = reference_json(load_reference(data / "reference_models.yaml"), rows, reported,
                         data / "raw", lanes_by_paper)
    _dump(out / "reference.json", ref)
    _dump(out / "lanes.json", lanes_json())
    sha, dirty = _git()
    released = [str(r["release"].get("released") or "")[:7] for r in rows]
    meta = {"build_date": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "git_sha": sha, "git_dirty": dirty,
            # the month the data reaches (trends as_of, else the latest release): the site calls
            # that year partial ("to date"), never the build machine's clock year
            "data_as_of": tr.get("as_of") or max(filter(None, released), default=None),
            "counts": {"releases": s["records"], "access": s["access"], "papers": s["papers"],
                       "reported_models": len(reported),
                       "reported_claims": sum(len(v) for v in reported.values()),
                       "reference_years": len(ref)},
            "files": sorted(EXPORT_FILES)}
    _dump(out / "meta.json", meta)
    return {"out": str(out), "files": sorted(EXPORT_FILES), "warnings": s["warnings"],
            "counts": meta["counts"]}
