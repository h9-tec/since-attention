import { describe, it, expect, vi } from 'vitest';
import { dataYear } from '../../src/lib/provenance.js';
import { headlineSeries, sparklineSvg, stripHtml } from '../../src/charts/sparkline.js';

const pt = (period, variant, count, total) => ({ period, variant, count, total, share: count / total, model_ids: [] });
const adoption = {
  attention: { attention: { decoder: { year: [pt('2018', 'MHA', 1, 1), pt('2023', 'GQA', 6, 10), pt('2023', 'MHA', 4, 10), pt('2024', 'GQA', 10, 18), pt('2024', 'MLA', 8, 18)] } } },
  block: { layer_mix: { decoder: { year: [pt('2023', 'homogeneous', 10, 10), pt('2024', 'homogeneous', 15, 18), pt('2024', 'full', 3, 18), pt('2024', 'mamba', 2, 18), pt('2024', 'unknown', 1, 18)] } } },
  ffn: { moe: { decoder: { year: [pt('2023', 'false', 9, 10), pt('2023', 'true', 1, 10)] } } },
};
const lanes = {
  lanes: [
    { id: 'attention', name: 'Attention', color: '--color-fig-attn', headline: { field: 'attention', variant: 'GQA', label: 'grouped-query attention share', show_as: 'share' } },
    { id: 'block', name: 'Block and model shape', color: '--color-fig-linear', headline: { field: 'layer_mix', variant: 'homogeneous', label: 'hybrid share', show_as: 'inverse' } },
    { id: 'ffn', name: 'Feed-forward and MoE', color: '--color-fig-ffn', headline: { field: 'moe', variant: 'true', label: 'mixture-of-experts share', show_as: 'share' } },
    { id: 'data', name: 'Pretraining data', color: '--color-lane-data', headline: null },
  ],
};

describe('headlineSeries', () => {
  it('zero-fills years where the variant is absent and leaves empty years empty', () => {
    const s = headlineSeries(adoption, lanes.lanes[0]);
    expect(s.points.map((p) => p.year)).toEqual([2018, 2019, 2020, 2021, 2022, 2023, 2024]);
    expect(s.points[0]).toEqual({ year: 2018, count: 0, total: 1, share: 0 });
    expect(s.points[1]).toEqual({ year: 2019, count: 0, total: 0, share: null });
    expect(s.points[5]).toEqual({ year: 2023, count: 6, total: 10, share: 0.6 });
    expect(s.last).toEqual({ year: 2024, count: 10, total: 18, share: 10 / 18 });
  });

  it('plots the block lane as the hybrid share, 1 - homogeneous - unknown, labelled hybrid models', () => {
    const s = headlineSeries(adoption, lanes.lanes[1]);
    expect(s.label).toBe('hybrid models');
    expect(s.points.find((p) => p.year === 2023)).toEqual({ year: 2023, count: 0, total: 10, share: 0 });
    expect(s.last).toEqual({ year: 2024, count: 2, total: 18, share: 2 / 18 });
  });

  it('matches variants as strings (moe "true")', () => {
    expect(headlineSeries(adoption, lanes.lanes[2]).last.count).toBe(1);
  });
});

describe('sparklineSvg and stripHtml', () => {
  it('prints n under every point and labels the last value with share and n', () => {
    const svg = sparklineSvg(headlineSeries(adoption, lanes.lanes[0]));
    expect(svg).toMatch(/^<svg/);
    expect((svg.match(/class="n"/g) || []).length).toBe(7);
    expect(svg).toContain('<title>2024: 10 of 18 releases (56%)</title>');
    expect(svg).toContain('<title>2019: no releases</title>');
  });

  it('marks the current year as partial ("to date") on the axis and in its title', () => {
    const svg = sparklineSvg(headlineSeries(adoption, lanes.lanes[0]), { asOfYear: 2024 });
    expect(svg).toContain('>2024 to date</text>');
    expect(svg).toContain('<title>2024 to date: 10 of 18 releases (56%)</title>');
    expect(sparklineSvg(headlineSeries(adoption, lanes.lanes[0]), { asOfYear: 2026 })).not.toContain('to date');
    expect(stripHtml(lanes, adoption, { asOfYear: 2024 })).toContain('2024 to date');
  });

  it('has one item per lane with a headline, linked to its lane page', () => {
    const html = stripHtml(lanes, adoption);
    expect((html.match(/<li[ >]/g) || []).length).toBe(3);
    expect(html).toContain('href="lane.html?l=block"');
    expect(html).toContain('hybrid models');
    expect(html).toMatch(/56%<\/span> <span class="last-n">n=18<\/span>/);
    expect(html).not.toContain('Pretraining data');
  });
});

describe('partial year', () => {
  it('comes from the data, never the build clock', () => {
    expect(dataYear({ data_as_of: '2025-07', build_date: '2026-11-29T00:00:00+00:00' })).toBe(2025);
    expect(dataYear({ build_date: '2026-11-29T00:00:00+00:00' })).toBeNull();
    expect(dataYear(null)).toBeNull();
    // without an as-of year no year is called partial, whatever today is
    vi.useFakeTimers(); vi.setSystemTime(new Date('2024-06-01T00:00:00Z'));
    try {
      expect(sparklineSvg(headlineSeries(adoption, lanes.lanes[0]))).not.toContain('to date');
      expect(stripHtml(lanes, adoption)).not.toContain('to date');
    } finally { vi.useRealTimers(); }
  });
});
