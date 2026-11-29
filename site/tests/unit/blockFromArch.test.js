import { describe, it, expect } from 'vitest';
import { readFileSync, existsSync } from 'node:fs';
import { blockFromArch } from '../../src/model/blockFromArch.js';
import { fieldRows, summaryLine, diffRows, closedMeta, allModels, safeHref } from '../../src/model/sheet.js';

// Arch rows as shipped.json writes them (copied from the pinned configs).
const LLAMA2 = {
  attention: 'GQA', kv_heads: 8, positional: 'rope', rope_theta: 10000.0, rope_scaling: 'none', norm: 'rmsnorm',
  norm_position: 'pre', qk_norm: false, activation: 'silu', ffn_gated: true, moe_experts: null, moe_active: null,
  moe_shared: null, sliding_window: null, layers: 80, hidden: 8192, heads: 64, head_dim: 128, vocab: 32000,
  max_context: 4096, tied_embeddings: false, kv_bytes_per_token: 327680, kv_bytes_growing: 327680, layer_mix: null, adapter: 'llama',
};
const QWEN35 = {
  ...LLAMA2, kv_heads: 2, rope_theta: 10000000.0, qk_norm: true, moe_experts: 512, moe_active: 10, moe_shared: 1,
  layers: 60, hidden: 4096, heads: 32, head_dim: 256, vocab: 248320, max_context: 262144,
  layer_mix: { gated_deltanet: 45, full: 15 }, adapter: 'qwen3_5_moe_text',
};
const keys = (s) => s.rows.enc.concat(s.rows.dec).map((r) => r.key);

describe('blockFromArch', () => {
  it('blockFromArch(llama2) has GQA 64/8 and rmsnorm pre', () => {
    const s = blockFromArch(LLAMA2);
    expect(s.fig.attn).toBe('gqa');
    expect(s.fig.q).toBe(64);
    expect(s.fig.kv).toBe(8);
    expect(s.fig.norm).toBe('pre');
    expect(s.fig.normName).toBe('RMSNorm');
    expect(s.fig.ffn).toBe('swiglu');
    expect(s.fig.pos).toBe('rope');
    expect(keys(s)).toEqual(['d-n1', 'd-attn', 'd-n2', 'd-ffn']);
    expect(s.rows.dec[0].kind).toBe('norm'); // pre-norm: the norm sits below attention
    expect(s.inner).toBeNull();
    expect(s.fig.nLabel).toBe('80×');
    expect(s.changes).toEqual([]);
    expect(s.marks).toEqual({});
  });

  it('hybrid arch gives inner frame', () => {
    const s = blockFromArch(QWEN35);
    expect(s.fig.hybrid).toBe(true);
    expect(s.inner).toEqual({ label: '3×', top: 'l-ffn' });
    const lin = s.rows.dec.find((r) => r.key === 'l-lin');
    expect(lin.label).toBe('Gated DeltaNet');
    expect(s.fig.nLabel).toBe('15×');
    expect(s.fig.ffn).toBe('moe');
    expect(s.fig.moe).toBe('512 routed + 1 shared, 10 active');
    expect(s.fig.shared).toBe(true);
    expect(s.fig.qk).toBe(true);
  });

  it('names other hybrids from layer_mix', () => {
    expect(blockFromArch({ ...LLAMA2, layer_mix: { mamba2: 36, full: 4 } }).rows.dec.find((r) => r.key === 'l-lin').label).toBe('Mamba-2');
    const kda = blockFromArch({ ...LLAMA2, layer_mix: { kda: 20, full: 7 } });
    expect(kda.rows.dec.find((r) => r.key === 'l-lin').label).toBe('Kimi Delta Attention');
    expect(kda.inner.label).toBe('≈3×');
    const sw = blockFromArch({ ...LLAMA2, sliding_window: 4096, layer_mix: { sliding: 52, full: 10 } });
    const row = sw.rows.dec.find((r) => r.key === 'l-lin');
    expect(row.label).toBe('Sliding-window attention');
    expect(row.sub).toContain('4,096');
    const lightning = blockFromArch({ ...LLAMA2, layer_mix: { lightning: 70, full: 10 } });
    expect(lightning.rows.dec.find((r) => r.key === 'l-lin').label).toBe('Lightning attention');
    expect(lightning.inner.label).toBe('7×');
  });

  it('post-norm, encoder-only and encoder-decoder shapes', () => {
    const bert = blockFromArch({ ...LLAMA2, attention: 'MHA', norm: 'layernorm', norm_position: 'post', positional: 'learned', activation: 'gelu', ffn_gated: false }, { archFamily: 'encoder' });
    expect(keys(bert)).toEqual(['d-attn', 'd-n1', 'd-ffn', 'd-n2']);
    expect(bert.rows.dec[0].masked).toBe(false);
    expect(bert.fig.normName).toBe('Add & LayerNorm');
    const t5 = blockFromArch({ ...LLAMA2, attention: 'MHA', positional: 'relative-bias', ffn_gated: false, activation: 'relu' }, { archFamily: 'encoder-decoder' });
    expect(t5.fig.encdec).toBe(true);
    expect(t5.rows.enc.map((r) => r.key)).toEqual(['e-n1', 'e-attn', 'e-n2', 'e-ffn']);
    expect(keys(t5)).toContain('d-cross');
    expect(t5.fig.ropeTag).toBe('relative bias');
  });

  it('unknowns are not drawn as guesses', () => {
    const s = blockFromArch({ ...LLAMA2, norm_position: 'unknown', activation: 'unknown', ffn_gated: null });
    expect(s.fig.normName).toContain('unknown');
    expect(s.fig.ffn).toBe('unknown');
  });

  it('reference figure fields override the derived ones', () => {
    const s = blockFromArch(QWEN35, { figure: { gated: true, ropeTag: 'partial RoPE' } });
    expect(s.fig.gated).toBe(true);
    expect(s.fig.ropeTag).toBe('partial RoPE');
    expect(s.fig.hybrid).toBe(true);
  });
});

describe('sheet rows', () => {
  it('field rows read "not stated" for unknowns and label values', () => {
    const rows = fieldRows({ ...LLAMA2, activation: 'unknown', rope_theta: null }, ['activation', 'rope_theta']);
    const by = Object.fromEntries(rows.map((r) => [r.key, r.value]));
    expect(by.attention).toBe('grouped-query attention, 64 query heads, 8 KV heads');
    expect(by.ffn).toContain('not stated');
    expect(by.moe).toBe('dense');
    expect(by.layer_mix).toBe('single layer type');
    expect(rows.every((r) => r.value && !/undefined|null/.test(r.value))).toBe(true);
  });

  it('summary line names attention, positions and MoE', () => {
    expect(summaryLine(LLAMA2)).toBe('GQA · RoPE · dense');
    expect(summaryLine(QWEN35)).toBe('GQA · RoPE · MoE ×512 · hybrid');
  });

  it('diff marks differing rows', () => {
    const d = diffRows(fieldRows(LLAMA2, []), fieldRows(QWEN35, []));
    const by = Object.fromEntries(d.map((r) => [r.key, r.differs]));
    expect(by.attention).toBe(true);
    expect(by.moe).toBe(true);
    expect(by.norm).toBe(false);
  });
});

const SHIPPED = new URL('../../public/data/shipped.json', import.meta.url);
describe.skipIf(!existsSync(SHIPPED))('every fetched release', () => {
  it('builds a drawable state', () => {
    const { records } = JSON.parse(readFileSync(SHIPPED));
    for (const r of records.filter((x) => x.arch)) {
      const s = blockFromArch(r.arch, { archFamily: r.release.arch_family });
      expect(s.rows.dec.length, r.release.id).toBeGreaterThanOrEqual(2);
      expect(JSON.stringify(s), r.release.id).not.toMatch(/undefined|NaN/);
    }
  });
});

describe('closed models', () => {
  const reported = { models: { 'gpt-4': { family: 'GPT-4', org: 'OpenAI', released: '2023-03' } }, claims: { 'gpt-4': [], x: [] } };
  it('take name, maker and month from reported.json models', () => {
    expect(closedMeta('gpt-4', reported)).toEqual({ id: 'gpt-4', name: 'GPT-4', org: 'OpenAI', date: '2023-03' });
    expect(closedMeta('x', reported).org).toBe('maker not recorded');
    expect(allModels({ records: [] }, reported).map((m) => m.id)).toEqual(['gpt-4', 'x']);
  });
});

describe('review round: parallel hybrids, FFN-only layers, provenance', () => {
  const FALCON_H1 = { ...LLAMA2, layers: 72, layer_mix: { full: 72, mamba2: 72 } };
  it('falcon-h1 (mix sums to 2x layers) is one parallel block, no inner frame', () => {
    const s = blockFromArch(FALCON_H1);
    expect(s.inner).toBeNull();
    expect(s.fig.hybrid).toBeFalsy();
    expect(keys(s)).toEqual(['d-n1', 'd-pair', 'd-n2', 'd-ffn']);
    const pair = s.rows.dec.find((r) => r.key === 'd-pair');
    expect(pair.pair.map((p) => p[0])).toEqual(['Attention', 'Mamba-2']);
    expect(s.fig.nLabel).toBe('72×');
    expect(s.spec.find((f) => f.key === 'layers').display).toBe('72 layers, each attention + Mamba-2 in parallel');
    expect(fieldRows(FALCON_H1, []).find((r) => r.key === 'layer_mix').value).toBe('72 layers, each attention + Mamba-2 in parallel');
  });

  it('nemotron-3: FFN-only layers mean the attention block has no FFN of its own; Mamba-2 keeps its subtitle', () => {
    const s = blockFromArch({ ...LLAMA2, layers: 52, layer_mix: { mamba2: 23, ffn_only: 23, full: 6 } });
    expect(keys(s)).not.toContain('d-ffn');
    expect(keys(s)).toContain('l-ffn');
    const lin = s.rows.dec.find((r) => r.key === 'l-lin');
    expect(lin.label).toBe('Mamba-2');
    expect(lin.sub).toBe('state-space layer, fixed state');
  });

  it('caption names the reference-list features that do not come from the config', () => {
    const s = blockFromArch(LLAMA2, { label: 'DeepSeek-V3', figure: { nLabel: '58×', moeNote: 'layers 4 to 61; first 3 dense', mtp: true, ropeTag: 'decoupled RoPE' } });
    expect(s.caption).toMatch(/58×/);
    expect(s.caption).toMatch(/first 3 dense/);
    expect(s.caption).toMatch(/MTP/);
    expect(s.caption).toMatch(/decoupled RoPE/);
    expect(s.caption).toMatch(/reports, not the config/);
    expect(blockFromArch(LLAMA2, { label: 'X' }).caption).not.toMatch(/reports/);
  });
});

describe('safeHref', () => {
  it('keeps http(s) and drops other schemes', () => {
    expect(safeHref('https://huggingface.co/x')).toBe('https://huggingface.co/x');
    expect(safeHref('http://e.org')).toBe('http://e.org');
    expect(safeHref('javascript:alert(1)')).toBeNull();
    expect(safeHref('data:text/html,x')).toBeNull();
    expect(safeHref(null)).toBeNull();
  });
});
