import { describe, it, expect } from 'vitest';
import { readFileSync, existsSync } from 'node:fs';
import { stateFor, rowsFor } from '../../src/hero/state.js';

const REF = new URL('../../public/data/reference.json', import.meta.url);
const hasData = existsSync(REF);
if (!hasData) console.warn('figure.test.js: public/data/reference.json is missing, so the reference tests are skipped. Run `npm run data` (uv run evo export-site) first.');
const reference = hasData ? JSON.parse(readFileSync(REF)) : [];
const keys = (s) => s.rows.enc.concat(s.rows.dec).map((r) => r.key);

describe.skipIf(!hasData)('stateFor on reference.json', () => {
  it('2026 rows include the linear-attention layer and the full attention layer', () => {
    const s = stateFor(reference, 2026);
    expect(keys(s)).toContain('l-lin');
    expect(keys(s)).toContain('d-attn');
    expect(s.rows.dec).toHaveLength(8);
    expect(s.rows.enc).toHaveLength(0);
  });

  it('2024 layers label says 3 dense and 58 MoE, with its basis', () => {
    const s = stateFor(reference, 2024);
    const layers = s.spec.find((f) => f.key === 'layers');
    expect(layers.display).toContain('3 dense');
    expect(layers.display).toContain('58 MoE');
    expect(layers.basis).toBe('config');
    expect(layers.href).toMatch(/^https:\/\/huggingface\.co\/deepseek-ai\/.+\/blob\/[0-9a-f]{40}\/config\.json$/);
    expect(s.fig.nLabel).toBe('58×');
  });

  it('2017 is the encoder-decoder with post-norm and paper basis', () => {
    const s = stateFor(reference, 2017);
    expect(s.rows.enc.map((r) => r.key)).toEqual(['e-attn', 'e-n1', 'e-ffn', 'e-n2']);
    expect(s.rows.dec.map((r) => r.key)).toContain('d-cross');
    expect(s.spec.every((f) => f.basis === 'paper')).toBe(true);
    expect(s.spec[0].href).toBe('https://arxiv.org/abs/1706.03762');
    expect(s.caption).toBe('The Transformer, model architecture (2017).');
  });

  it('every change links to lane.html?l=<lane>#<paper_id> and numbers its boxes', () => {
    const s = stateFor(reference, 2017);
    expect(s.changes[0]).toMatchObject({ n: 1, text: 'Attention replaces recurrence', href: 'lane.html?l=attention#mha' });
    expect(s.marks).toEqual({ 'd-attn': 1, 'e-attn': 1, pe: 2, 'd-n1': 3 });
    for (const y of reference) for (const c of stateFor(reference, y.year).changes) expect(c.href).toMatch(/^lane\.html\?l=[a-z]+#[a-z0-9-]+$/);
  });

  it('reported facts keep their basis and confidence', () => {
    const s = stateFor(reference, 2020);
    const ctx = s.spec.find((f) => f.key === 'context');
    expect(ctx.basis).toBe('reported');
    expect(ctx.confidence).toBe('confirmed');
    expect(s.access).toBe('closed');
  });

  it('2026 hybrid text comes from the data', () => {
    const s = stateFor(reference, 2026);
    expect(s.rows.dec.find((r) => r.key === 'l-lin')).toMatchObject({ label: 'Gated DeltaNet', sub: 'linear attention, fixed state' });
    expect(s.inner).toEqual({ label: '3×', top: 'l-ffn' });
    expect(s.spec.find((f) => f.key === 'layers').display).toBe('60: 45 Gated DeltaNet, 15 full');
  });

  it('2024 MTP box text comes from the data', () => {
    expect(stateFor(reference, 2024).mtp).toEqual({ name: 'MTP module', sub: 'predicts token t+2' });
  });

  it('2023 sequential sublayers points at the LLaMA block recipe', () => {
    expect(stateFor(reference, 2023).changes.find((c) => c.text === 'Back to sequential sublayers').href).toBe('lane.html?l=block#llama-recipe');
  });
});

describe('stateFor on hand-made rows', () => {
  const base = { year: 2030, model: 'x', label: 'X', cite: 'c', access: 'missing', basis: 'unknown', config_url: null, facts: {}, changes: [] };

  it('a hybrid with a different linear layer draws its own name and frame label', () => {
    const fig = { norm: 'pre', normName: 'RMSNorm', attn: 'gqa', q: 32, kv: 4, ffn: 'swiglu', pos: 'rope', hybrid: true, linName: 'Kimi Delta Attention', linSub: 'delta rule, fixed state', innerLabel: '2×', innerTop: 'l-n2' };
    const s = stateFor([{ ...base, figure: fig }], 2030);
    expect(s.rows.dec.find((r) => r.key === 'l-lin')).toMatchObject({ label: 'Kimi Delta Attention', sub: 'delta rule, fixed state' });
    expect(s.inner).toEqual({ label: '2×', top: 'l-n2' });
  });

  it('falls back to the Qwen3.5 strings and the default caption', () => {
    const s = stateFor([{ ...base, figure: { norm: 'pre', normName: 'RMSNorm', attn: 'gqa', ffn: 'moe', pos: 'rope', hybrid: true, mtp: true } }], 2030);
    expect(s.rows.dec.find((r) => r.key === 'l-lin')).toMatchObject({ label: 'Gated DeltaNet', sub: 'linear attention, fixed state' });
    expect(s.inner).toEqual({ label: '3×', top: 'l-ffn' });
    expect(s.mtp).toEqual({ name: 'MTP module', sub: 'predicts token t+2' });
    expect(s.caption).toBe('X. Numbers mark what changed in 2030.');
    expect(stateFor([{ ...base, caption: 'Custom.', figure: {} }], 2030).caption).toBe('Custom.');
  });

  it('missing facts read "unknown", unknown years give null', () => {
    const r = [{ year: 2030, model: 'x', label: 'X', cite: 'c', access: 'missing', basis: 'unknown', config_url: null, facts: {}, figure: { norm: 'pre', normName: 'RMSNorm', attn: 'mha', ffn: 'gelu', pos: 'rope' }, changes: [{ text: 't', paper_id: 'p', lane: null, boxes: [] }] }];
    const s = stateFor(r, 2030);
    expect(s.spec.map((f) => f.display)).toEqual(['unknown', 'unknown', 'unknown', 'unknown']);
    expect(s.spec.map((f) => f.basis)).toEqual(['unknown', 'unknown', 'unknown', 'unknown']);
    expect(s.changes[0].href).toBeNull();
    expect(stateFor(r, 2031)).toBeNull();
  });

  it('rowsFor builds the parallel pair and the plain pre-norm block', () => {
    expect(rowsFor({ norm: 'pre', parallel: true, attn: 'mha', ffn: 'gelu' }).dec.map((r) => r.key)).toEqual(['d-n1', 'd-pair']);
    expect(rowsFor({ norm: 'pre', attn: 'gqa', ffn: 'swiglu' }).dec.map((r) => r.key)).toEqual(['d-n1', 'd-attn', 'd-n2', 'd-ffn']);
  });
});
