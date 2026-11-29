# Method and limitations

## Three layers of evidence

- **Papers** record proposals, dates and which prior work each builds on or replaces. A paper can belong to more than one lane.
- **Shipped releases** are open-weight models. Architecture fields come from the listed checkpoint’s `config.json` at a pinned commit.
- **Reported claims** are sourced statements about closed models, with a date, source type and confidence. They appear only on the closed-models page and spec sheets. They never enter adoption or trends.

## Counting unit

One release per family announcement, represented by one flagship checkpoint. When the accessible checkpoint differs from the announced flagship, a checkpoint note says so, for example OPT 66B standing in for OPT-175B.

Decoder, encoder and encoder-decoder releases have separate denominators. A variant's share is its releases divided by the releases with a fetched config in that group and period, shown as *n*. The inventory is a curated sample.

## Multi-label and unknown values

`layer_mix` counts a release once per layer kind present. `attention_mix` does the same for token mixers, leaving out feed-forward-only layers. These shares can sum to more than 100%, so they are drawn as separate series.

Undeterminable values are `unknown`, a variant of its own that stays in the denominator. In nullable JSON fields they are `null`.

## Missing configs

A gated or missing config leaves the release in the inventory with its access status. It is excluded from adoption counts.

After a transient fetch failure, the last known-good pinned config is kept and marked stale. The release stays counted.

## Trend windows

The trends export covers the 12 months ending at the latest decoder release month with a fetched config, and the 12 months before. A ranked variant needs at least five releases in each window.

## Key/value cache fields

- `kv_bytes_per_token` is the BF16 key/value (KV) cost per token, summed across layers that cache it. Multi-head latent attention stores one compressed latent plus the rotary key dimensions.
- `kv_bytes_growing` is the part that grows with context. Sliding-window layers add zero.

Layers that reuse another layer’s cache, recurrent states and auxiliary indexes add zero. Both fields are `null` when the stack has no autoregressive KV cache or its layout cannot be costed.

## Fetch and verification

The fetcher resolves each repository to a commit SHA and fetches only `config.json`, reusing a cached file at the same SHA. Refusals and missing configs are recorded without using mirrors. The committed fetch report and raw configs feed the offline build.

`evo validate` checks the paper schema and citation graph. The arXiv check matches IDs, first-version dates and supplied titles. URL sources and unchecked papers are marked *source not machine-checked* on the part pages.

Run `uv run evo export-site` from the repository root to regenerate the site's JSON, CSV and BibTeX. `site/public/data/meta.json` lists the files, counts, build time and git revision.

## Known limitations

- Gated models are absent from adoption until their licences are accepted and their configs fetched.
- Early periods have small samples; one release can move a share.
- Encoder rows describe the encoder stack, also for encoder-decoder releases such as BART and T5.
- Some 2026 details rely on Transformers ports.
- DeBERTa is grouped under `relative-bias` for its content-dependent relative-position terms.

## Licences

Data and text are licensed under CC BY 4.0 ([LICENSE-DATA](../LICENSE-DATA)). Code is licensed under MIT ([LICENSE](../LICENSE)). The project citation is in [CITATION.cff](../CITATION.cff).
