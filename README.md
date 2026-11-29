# Since Attention

Live site: https://h9-tec.github.io/since-attention/

How each part of the 2017 Transformer changed, which paper changed it, and how many open models ship each change, read from their own `config.json` files.

<table>
<tr>
<td width="50%" valign="bottom"><img src="assets/figure-2017.svg" alt="Figure 1 as drawn for Transformer (base) (Vaswani et al., 2017)"></td>
<td width="50%" valign="bottom"><img src="assets/figure-2026.svg" alt="Figure 1 redrawn for Qwen3.5, 397B (Qwen Team, 2026)"></td>
</tr>
<tr>
<td align="center">2017: Transformer (base) (Vaswani et al., 2017)</td>
<td align="center">2026: Qwen3.5, 397B (Qwen Team, 2026)</td>
</tr>
</table>

**931** papers in 12 lanes · **89** open releases, **81** pinned configs read (2 gated, 6 with no `config.json`) · **18** closed models, kept out of every count

Figure 1 is redrawn from data for each year from 2017 to 2026, one reference model per year. The numbered marks point to the papers behind each change.

## What changed, part by part

Each part of the block is one lane: its papers with the problem each one names and the fix it proposes, and, where `config.json` shows the part, how many open releases use each variant. The latest year is partial.

| Part | Papers | Headline share, latest year | Papers file | Chart |
|---|---:|---|---|---|
| Positions | 60 | RoPE share 71% (n=14, 2026) | [`data/papers/positional.yaml`](data/papers/positional.yaml) | [adoption-positional.svg](assets/adoption-positional.svg) |
| Attention | 105 | grouped-query attention share 50% (n=14, 2026) | [`data/papers/attention.yaml`](data/papers/attention.yaml) | [adoption-attention.svg](assets/adoption-attention.svg) |
| Normalization | 52 | RMSNorm share 93% (n=14, 2026) | [`data/papers/normalization.yaml`](data/papers/normalization.yaml) | [adoption-normalization.svg](assets/adoption-normalization.svg) |
| Feed-forward and MoE | 68 | mixture-of-experts share 86% (n=14, 2026) | [`data/papers/ffn.yaml`](data/papers/ffn.yaml) | [adoption-ffn.svg](assets/adoption-ffn.svg) |
| Block and model shape | 88 | hybrid share 71% (n=14, 2026) | [`data/papers/block.yaml`](data/papers/block.yaml) | [adoption-block.svg](assets/adoption-block.svg) |
| Long context and memory | 70 | not visible in config.json | [`data/papers/context.yaml`](data/papers/context.yaml) | none |
| Tokens and embeddings | 43 | not visible in config.json | [`data/papers/tokenization.yaml`](data/papers/tokenization.yaml) | none |
| Training recipe | 101 | not visible in config.json | [`data/papers/training.yaml`](data/papers/training.yaml) | none |
| Kernels and serving | 93 | not visible in config.json | [`data/papers/kernels.yaml`](data/papers/kernels.yaml) | none |
| Post-training and reasoning | 92 | not visible in config.json | [`data/papers/posttraining.yaml`](data/papers/posttraining.yaml) | none |
| Multimodal | 63 | not visible in config.json | [`data/papers/multimodal.yaml`](data/papers/multimodal.yaml) | none |
| Pretraining data | 96 | not visible in config.json | [`data/papers/data.yaml`](data/papers/data.yaml) | none |

The other 7 lanes (Long context and memory, Tokens and embeddings, Training recipe, Kernels and serving, Post-training and reasoning, Multimodal, Pretraining data) do not show up in `config.json`, so they have papers but no adoption counts.

## Adoption in open decoder releases

| Share of open decoder releases | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 to date |
|---|---:|---:|---:|---:|---:|---:|
| Grouped-query attention (GQA) | 0% | 0% | 60% | 55% | 83% | 50% |
| Multi-head latent attention (MLA) | 0% | 0% | 0% | 10% | 17% | 36% |
| Rotary positions (RoPE) | 100% | 33% | 100% | 90% | 78% | 71% |
| RMSNorm | 0% | 0% | 60% | 90% | 96% | 93% |
| QK-norm | 0% | 0% | 0% | 5% | 35% | 64% |
| Gated feed-forward (GLU family) | 0% | 0% | 60% | 100% | 91% | 100% |
| Mixture of experts | 0% | 0% | 10% | 30% | 74% | 86% |
| Hybrid layer stack (not all one layer type) | 0% | 0% | 0% | 15% | 57% | 71% |
| n (releases) | 1 | 3 | 10 | 20 | 23 | 14 |

Each cell is the share of that year's open decoder releases whose pinned `config.json` shows the variant. A release with a field that cannot be read counts as "unknown" for it, which stays in n. Where n is small, one model moves a cell a long way; read n before the share. The latest release counted is from 2026-09.

<details>
<summary>Adoption charts for the 5 parts that <code>config.json</code> shows</summary>

**Positions**

<img src="assets/adoption-positional.svg" width="720" alt="Positions: share of open decoder releases by year, n under each year">

**Attention**

<img src="assets/adoption-attention.svg" width="720" alt="Attention: share of open decoder releases by year, n under each year">

**Normalization**

<img src="assets/adoption-normalization.svg" width="720" alt="Normalization: share of open decoder releases by year, n under each year">

**Feed-forward and MoE**

<img src="assets/adoption-ffn.svg" width="720" alt="Feed-forward and MoE: share of open decoder releases by year, n under each year">

**Block and model shape**

<img src="assets/adoption-block.svg" width="720" alt="Block and model shape: share of open decoder releases by year, n under each year">

</details>

## Every paper on one map

<img src="assets/map-overview.svg" alt="Figure 2: one line per part of the block, one station per paper at its arXiv v1 month; filled stations shipped in a flagship model">

One line per part, one station per paper at its arXiv v1 month. Filled stations shipped in a flagship model. The shaded band on the left holds the papers older than 2017.

## How this is verified

- **Papers.** 833 distinct arXiv ids, with title, authors and v1 date cached from the arXiv API in [`data/arxiv_meta.json`](data/arxiv_meta.json) (833 entries). `uv run evo check-arxiv` compares every paper record against the API. 542 papers have an arXiv id that passes that check. The other 389, including the 38 with a web source and no arXiv id, are flagged "source not machine-checked" wherever they appear.
- **Configs.** Every fetched config is pinned to a commit and stored as `data/raw/<repo>@<sha>.json`, so the counts can be rebuilt offline and checked against the exact file. 2 gated and 6 missing releases have no config and are left out of the charts.
- **Normalizer.** One function turns each config into the same fields (attention type, positions, norm, feed-forward, experts, layer mix). Unit tests cover it in [`tests/test_normalize.py`](tests/test_normalize.py).
- **Three layers, never mixed.** *Shipped*: what an open config shows; only this layer feeds the adoption numbers. *Reported*: what a lab says about a closed model (60 claims on 18 models), each with its source and a confidence level, shown only on the closed-models page. *Paper*: what the paper proposes.
- **Unknown is never guessed.** A field the config does not state is "unknown". A config that cannot be fetched is marked gated or missing, never filled in.

## Data

| Path | What it holds |
|---|---|
| [`data/papers/`](data/papers) | one YAML file per part: each paper's problem, fix, lineage and source |
| [`data/models.yaml`](data/models.yaml) | open releases and their Hugging Face repo |
| [`data/fetch_report.json`](data/fetch_report.json) | fetch result and pinned commit per release |
| [`data/raw/`](data/raw) | pinned `config.json` files |
| [`data/reported/`](data/reported) | closed-model claims, each with source and confidence |
| [`data/reference_models.yaml`](data/reference_models.yaml) | the reference model drawn in Figure 1 for each year |
| [`data/trends/`](data/trends) | written analysis of what is rising and fading |

`uv run evo build` writes `dist/` (shipped, adoption and papers as JSON and CSV, plus `papers.bib`). `uv run evo export-site` writes the JSON files the site reads. Both run offline.

Code is MIT ([`LICENSE`](LICENSE)). Data and text are CC BY 4.0 ([`LICENSE-DATA`](LICENSE-DATA)).

**Licence notes:** the model configs in `data/raw/` are copied from their Hugging Face repos and stay under those repos' own licences (some are gated, e.g. Llama, the Mistral Research License, Cohere non-commercial). Only `config.json` files are included, no weights.

## Develop

```sh
uv run pytest                      # Python tests
uv run evo export-site             # site data into site/public/data
cd site && npm install && npm run dev   # the site, served by Vite
node scripts/export-svgs.mjs       # (in site/) redraw assets/*.svg
uv run evo readme                  # rewrite this README from README.template.md
```

## Cite

See [`CITATION.cff`](CITATION.cff). GitHub's "Cite this repository" button reads it.
