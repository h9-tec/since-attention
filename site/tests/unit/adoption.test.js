import { describe, it, expect } from 'vitest';
import { existsSync, readFileSync } from 'node:fs';
import { chartModel, chartTitle, dodge, wrapLabel } from '../../src/charts/adoption.js';
import { headlineSeries } from '../../src/charts/sparkline.js';

const pt = (period, variant, count, total, ids = []) => ({ period, variant, count, total, share: count / total, model_ids: ids });
const rows = [
  pt('2025', 'homogeneous', 10, 22), pt('2025', 'full', 12, 22, ['a', 'b']), pt('2025', 'mamba', 4, 22, ['b', 'c']),
  pt('2026', 'homogeneous', 4, 14), pt('2026', 'full', 9, 14, ['d']), pt('2026', 'gated_deltanet', 3, 14, ['d', 'e']),
];

describe('block lane hybrid series', () => {
  it('leads with hybrid models = 1 - homogeneous share, n unchanged, per-kind lines muted', () => {
    const m = chartModel(rows, { field: 'layer_mix', labels: {}, inverse: { variant: 'homogeneous', label: 'hybrid models' } });
    const [h, ...rest] = m.series;
    expect(h).toMatchObject({ label: 'hybrid models', accent: true });
    const y26 = h.points.find((p) => p.year === 2026);
    expect(y26.share).toBeCloseTo(1 - 4 / 14, 10);
    expect(y26.total).toBe(14);
    expect(y26.model_ids).toEqual(['d', 'e']);
    expect(rest.every((s) => !s.accent)).toBe(true);
    expect(rest.map((s) => s.variant)).toContain('homogeneous');
    expect(m.multiLabel).toBe(true);
  });

  it('matches the home strip headline on the exported data', () => {
    const p = new URL('../../public/data/adoption.json', import.meta.url);
    if (!existsSync(p)) return;
    const adoption = JSON.parse(readFileSync(p, 'utf8'));
    const lanes = JSON.parse(readFileSync(new URL('../../public/data/lanes.json', import.meta.url), 'utf8'));
    const block = lanes.lanes.find((l) => l.id === 'block');
    const strip = headlineSeries(adoption, block);
    const m = chartModel(adoption.block.layer_mix.decoder.year, { field: 'layer_mix', labels: lanes.labels, inverse: { variant: block.headline.variant, label: 'hybrid models' } });
    expect(m.series[0].points.map((q) => [q.year, q.total, q.share])).toEqual(strip.points.map((q) => [q.year, q.total, q.share]));
    const homog = adoption.block.layer_mix.decoder.year.find((r) => r.period === '2026' && r.variant === 'homogeneous');
    expect(m.series[0].points.at(-1).share).toBeCloseTo(1 - homog.share, 4);
  });
});

describe('chartTitle', () => {
  it('uses the lanes.json label of a yes/no field, else the hand-written title', () => {
    const labels = { qk_norm: { true: 'QK-norm' }, moe: { true: 'mixture of experts' }, attention: { GQA: 'grouped-query attention' } };
    expect(chartTitle('moe', labels)).toBe('Mixture of experts');
    expect(chartTitle('qk_norm', labels)).toBe('QK-norm');
    expect(chartTitle('attention', labels)).toBe('Attention type');
  });
});

describe('direct labels', () => {
  it('wrapLabel keeps short labels on one line and wraps long ones at a word', () => {
    expect(wrapLabel('RoPE (rotary)', '71%', 32)).toEqual(['RoPE (rotary) 71%']);
    expect(wrapLabel('RoPE in some layers, none in others', '14%', 32)).toEqual(['RoPE in some layers, none in', 'others 14%']);
  });
  it('dodge keeps two equal shares apart and above the bound, counting wrapped lines', () => {
    const [a, b] = dodge([{ y: 200 }, { y: 200, lines: 2 }], 17, 10, 230);
    expect(b.y - a.y).toBeGreaterThanOrEqual(17);
    expect(b.y + 17).toBeLessThanOrEqual(230);
  });
});
