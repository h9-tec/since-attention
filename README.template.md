# Since Attention

Live site: https://h9-tec.github.io/since-attention/

How each part of the 2017 Transformer changed, which paper changed it, and how many open models ship each change, read from their own `config.json` files.

<table>
<tr>
<td width="50%" valign="bottom"><img src="assets/figure-2017.svg" alt="Figure 1 as drawn for {{ref_2017}}"></td>
<td width="50%" valign="bottom"><img src="assets/figure-2026.svg" alt="Figure 1 redrawn for {{ref_2026}}"></td>
</tr>
<tr>
<td align="center">2017: {{ref_2017}}</td>
<td align="center">2026: {{ref_2026}}</td>
</tr>
</table>

**{{papers}}** papers in {{lanes}} lanes · **{{releases}}** open releases, **{{configs}}** pinned configs read ({{refused}} gated, {{missing}} with no `config.json`) · **{{reported_models}}** closed models, kept out of every count

Figure 1 is redrawn from data for each year from 2017 to 2026, one reference model per year. The numbered marks point to the papers behind each change.

## What changed, part by part

Each part of the block is one lane: its papers with the problem each one names and the fix it proposes, and, where `config.json` shows the part, how many open releases use each variant. The latest year is partial.

{{lane_table}}

The other {{other_lanes}} lanes ({{other_lane_names}}) do not show up in `config.json`, so they have papers but no adoption counts.

## Adoption in open decoder releases

{{headline_table}}

Each cell is the share of that year's open decoder releases whose pinned `config.json` shows the variant. A release with a field that cannot be read counts as "unknown" for it, which stays in n. Where n is small, one model moves a cell a long way; read n before the share. The latest release counted is from {{as_of}}.

<details>
<summary>Adoption charts for the {{config_lanes}} parts that <code>config.json</code> shows</summary>

{{charts}}

</details>

## Every paper on one map

<img src="assets/map-overview.svg" alt="Figure 2: one line per part of the block, one station per paper at its arXiv v1 month; filled stations shipped in a flagship model">

One line per part, one station per paper at its arXiv v1 month. Filled stations shipped in a flagship model. The shaded band on the left holds the papers older than 2017.

## How this is verified

- **Papers.** {{arxiv_ids}} distinct arXiv ids, with title, authors and v1 date cached from the arXiv API in [`data/arxiv_meta.json`](data/arxiv_meta.json) ({{arxiv_cached}} entries). `uv run evo check-arxiv` compares every paper record against the API. {{verified}} papers have an arXiv id that passes that check. The other {{unchecked}}, including the {{web_sources}} with a web source and no arXiv id, are flagged "source not machine-checked" wherever they appear.
- **Configs.** Every fetched config is pinned to a commit and stored as `data/raw/<repo>@<sha>.json`, so the counts can be rebuilt offline and checked against the exact file. {{refused}} gated and {{missing}} missing releases have no config and are left out of the charts.
- **Normalizer.** One function turns each config into the same fields (attention type, positions, norm, feed-forward, experts, layer mix). Unit tests cover it in [`tests/test_normalize.py`](tests/test_normalize.py).
- **Three layers, never mixed.** *Shipped*: what an open config shows; only this layer feeds the adoption numbers. *Reported*: what a lab says about a closed model ({{reported_claims}} claims on {{reported_models}} models), each with its source and a confidence level, shown only on the closed-models page. *Paper*: what the paper proposes.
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
