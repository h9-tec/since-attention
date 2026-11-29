# Method and limitations

## Three layers of evidence

- **Papers** document technical proposals, their dates, and their relationships. The curated lane files record which prior work a paper builds on or replaces. A paper can belong to more than one lane.
- **Shipped releases** are catalogued open-weight releases. Architecture fields come from the listed Hugging Face checkpoint's `config.json` at a pinned commit. Checkpoint notes identify cases where the accessible checkpoint differs from the announced flagship.
- **Reported claims** are sourced statements about closed models. Each has a date, a source type, and a confidence level. These claims appear on the closed-models page and spec sheets and are excluded from adoption and trends.

## Counting releases

One catalogued release with a fetched config is one observation. For each year or quarter and architecture family (decoder, encoder, or encoder–decoder), a variant's share is the number of releases using it divided by the number of releases with fetched configs in that group. The denominator is shown as *n*. The inventory is a curated sample of releases.

`layer_mix` counts a release once per layer kind present. `attention_mix` applies the same rule to token mixers, excluding feed-forward-only layers. A stack with a single relevant kind is classified as homogeneous. These multi-label shares use the same release denominator and may sum to more than 100%, so they are shown as separate series.

Undeterminable values are `unknown` in categorical data and `null` in nullable JSON fields. In adoption, `unknown` is its own variant and those releases stay in the denominator. Configs without a supported adapter contribute unknown values. A gated or missing config leaves the release in the inventory with its access status and excludes it from adoption counts.

The trends export compares consecutive 12-month windows of fetched decoder releases, ending at the latest release month. A ranked variant needs at least five releases using it in each window.

## Key/value cache fields

- `kv_bytes_per_token` is the BF16 key/value (KV) storage cost per token summed across layers that cache it, including global, sliding-window and supported sparse-selection layers. An ordinary attention layer uses two bytes per element for each of its keys and values. Multi-head latent attention stores one compressed KV latent and the rotary key dimensions per token.
- `kv_bytes_growing` counts the portion that grows with each additional context token. It includes global and sparse-selection layers that retain every token. Sliding-window layers add zero to this field because their caches are bounded by the window.

Layers that reuse another layer's cache and recurrent or linear-attention states add zero to these totals. Auxiliary caches such as sparse attention indexes are excluded. Both fields are `null` for a stack without an autoregressive KV cache or a cache layout whose cost cannot be determined, such as an unsupported compressed cache.

## Fetch and verification

The fetcher resolves the listed Hugging Face repository to a commit SHA and fetches only its `config.json`, reusing a cached file at the same SHA. Access refusals and missing configs are recorded without using mirrors. After a transient failure the previous pinned config can be retained, with a stale flag. The committed fetch report and raw configs feed the offline build.

`evo validate` checks the paper schema and citation graph. The arXiv check matches source IDs, verifies first-version dates to the precision recorded, and compares titles where supplied. URL sources and paper entries without a passed check are marked *source not machine-checked*. The offline bibliography uses cached arXiv metadata where available. Shipped records identify the pinned config and include normalization warnings and unknown fields.

Run `uv run evo export-site` from the repository root to regenerate the site's JSON, CSV and BibTeX from the committed data. `site/public/data/meta.json` lists the exported files, counts, build time and git revision.

## Known limitations

- Gated models are absent from adoption until their licences are accepted and their configs are fetched.
- Early periods have small sample sizes. A single release can move a share substantially.
- Encoder rows describe the encoder stack, including for encoder–decoder releases such as BART and T5.
- Some architecture details for 2026 models rely on Transformers ports. The resulting fields reflect what the ports and configs expose.
- The positional taxonomy groups DeBERTa under `relative-bias`. Its disentangled attention adds content-dependent relative-position terms to the logits.

Data and text are licensed under CC BY 4.0 ([LICENSE-DATA](../LICENSE-DATA)). Code is licensed under MIT ([LICENSE](../LICENSE)). The project citation is in [CITATION.cff](../CITATION.cff).
