import { describe, it, expect } from 'vitest';
import { trendRows, barHtml, trendsSections } from '../../src/charts/deltas.js';

const v = (variant, n_before, n_now, tb = 19, tn = 21) => {
  const share_before = Math.round((n_before / tb) * 1e4) / 1e4, share_now = Math.round((n_now / tn) * 1e4) / 1e4;
  return { variant, n_before, n_now, share_before, share_now, delta: Math.round((share_now - share_before) * 1e4) / 1e4 };
};
const trends = {
  as_of: '2026-09', min_n: 5, n_releases: { now: 21, before: 19 },
  windows: { now: { from: '2025-10', to: '2026-09' }, before: { from: '2024-10', to: '2025-09' } },
  lanes: {
    attention: {
      fields: {
        attention: { variants: [], rising: [], fading: [v('GQA', 15, 12)], thin: [{ variant: 'MLA', n_now: 7, n_before: 3 }], unknown: [], duplicate_of: null },
        attention_mix: { variants: [], rising: [v('full', 7, 14)], fading: [v('homogeneous', 12, 6)], thin: [], unknown: [], duplicate_of: null },
      },
      papers: { n_now: 9, n_before: 31, newest: [{ id: 'kimi-linear', name: 'Kimi <Delta>', date: '2025-10', source: '2510.26692', verified: true }, { id: 'qwen3-next', name: 'Qwen3-Next', date: '2025-09', source: 'https://x.example/blog', verified: true }] },
    },
    ffn: {
      fields: { moe: { variants: [], rising: [v('true', 12, 18)], fading: [], thin: [], unknown: [{ n_now: 0, n_before: 1, share_now: 0, share_before: 0.0526 }], duplicate_of: null } },
      papers: { n_now: 3, n_before: 17, newest: [{ id: 'expert-threshold', name: 'Expert Threshold routing', date: '2026-03', source: '2603.11535', verified: null }] },
    },
    block: { fields: { layer_mix: { variants: [], rising: [], fading: [], thin: [{ variant: 'ffn_only', n_now: 1, n_before: 0 }], unknown: [], duplicate_of: 'attention.attention_mix' } }, papers: { n_now: 0, n_before: 0, newest: [] } },
  },
  analysis: [{ id: '1-hybrid', title: 'Hybrid stacks', paragraphs: ['Text with <span class="n">7</span>.'] }],
};
const lanes = {
  lanes: [
    { id: 'attention', name: 'Attention', color: '--color-fig-attn' },
    { id: 'ffn', name: 'Feed-forward and MoE', color: '--color-fig-ffn' },
    { id: 'block', name: 'Block and model shape', color: '--color-fig-linear' },
  ],
  labels: { attention: { GQA: 'grouped-query attention', MLA: 'multi-head latent attention' }, attention_mix: { full: 'full attention', homogeneous: 'single attention type' }, moe: { true: 'mixture of experts' }, layer_mix: { ffn_only: 'feed-forward only' } },
};

describe('trendRows', () => {
  it('sorts rising by delta and fading by most negative, with labels and lanes', () => {
    const { rising, fading } = trendRows(trends, lanes);
    expect(rising.map((r) => r.variant)).toEqual(['full', 'true']);
    expect(fading.map((r) => r.variant)).toEqual(['homogeneous', 'GQA']);
    expect(rising[1]).toMatchObject({ lane: 'ffn', laneName: 'Feed-forward and MoE', field: 'moe', label: 'mixture of experts', n_now: 18, n_before: 12 });
  });
  it('leaves a change smaller than one release in the latest window unranked', () => {
    const t = structuredClone(trends);
    t.lanes.ffn.fields.moe.rising.push(v('false', 18, 20)); // 95% -> 95%: +0.5 points, under 1/21
    const r = trendRows(t, lanes);
    expect(r.rising.map((x) => x.variant)).toEqual(['full', 'true']);
    expect(r.withinOne.map((x) => x.variant)).toEqual(['false']);
  });
  it('phrases a fading single attention type as hybrid models rising', () => {
    const h = trendRows(trends, lanes).fading[0];
    expect(h.label).toBe('single attention type');
    expect(h.note).toMatch(/hybrid models are rising/);
  });
});

describe('barHtml', () => {
  it('prints n at both ends and both shares', () => {
    const r = trendRows(trends, lanes).rising[0];
    const html = barHtml(r);
    expect(html).toContain('n=7');
    expect(html).toContain('n=14');
    expect(html).toContain('37%');
    expect(html).toContain('67%');
    expect(html).toMatch(/\+30 points/);
    expect(html).toMatch(/aria-label="[^"]*7 of 19[^"]*14 of 21/);
  });
});

describe('trendsSections', () => {
  const s = trendsSections(trends, lanes);
  it('states window sizes and that deltas are indicative', () => {
    expect(s.method).toContain('2025-10');
    expect(s.method).toMatch(/about 20 releases/);
    expect(s.method).toMatch(/indicative/);
    expect(s.method).toContain('21');
    expect(s.method).toContain('19');
  });
  it('lists thin variants with their n, skipping none, and unknown as never ranked', () => {
    expect(s.thin).toContain('multi-head latent attention');
    expect(s.thin).toContain('feed-forward only');
    expect(s.thin).toMatch(/not stated/);
  });
  it('lists newest papers per lane, escaped, linked, marked when not machine-checked', () => {
    expect(s.papers).toContain('href="lane.html?l=attention#kimi-linear"');
    expect(s.papers).toContain('Kimi &lt;Delta&gt;');
    expect((s.papers.match(/source not machine-checked/g) || []).length).toBe(2); // URL source + verified null
    expect(s.papers).not.toContain('Block and model shape'); // a lane with no papers is skipped
  });
  it('renders the analysis paragraphs as given (already HTML-safe from the export)', () => {
    expect(s.analysis).toContain('<h3 id="t-1-hybrid">Hybrid stacks</h3>');
    expect(s.analysis).toContain('<span class="n">7</span>');
  });
  it('says so when there is no trend data', () => {
    const e = trendsSections({ as_of: null, windows: null, n_releases: { now: 0, before: 0 }, min_n: 5, lanes: {} }, lanes);
    expect(e.rising).toMatch(/No open decoder releases/);
  });
});
