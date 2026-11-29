import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { stateFor, rowsFor } from '../../src/hero/state.js';

const reference = JSON.parse(readFileSync(new URL('../../public/data/reference.json', import.meta.url)));
const keys = (s) => s.rows.enc.concat(s.rows.dec).map((r) => r.key);

describe('stateFor', () => {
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
