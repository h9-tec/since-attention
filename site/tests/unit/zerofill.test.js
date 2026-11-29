import { describe, it, expect } from 'vitest';
import { zerofill } from '../../src/charts/zerofill.js';

const pt = (period, variant, count, total, ids = []) => ({ period, variant, count, total, share: count / total, model_ids: ids });

describe('zerofill', () => {
  it('zerofill fills missing years', () => {
    const rows = [pt('2018', 'MHA', 1, 1, ['gpt-1']), pt('2021', 'MHA', 1, 2), pt('2021', 'GQA', 1, 2)];
    const out = zerofill(rows, ['2018', '2019', '2020', '2021'], ['MHA', 'GQA']);
    expect(out).toHaveLength(8);
    expect(out.map((p) => `${p.period}:${p.variant}`)).toEqual(['2018:MHA', '2018:GQA', '2019:MHA', '2019:GQA', '2020:MHA', '2020:GQA', '2021:MHA', '2021:GQA']);
    // the variant absent in a year with releases counts 0 of that year's total
    expect(out[1]).toEqual({ period: '2018', variant: 'GQA', count: 0, total: 1, share: 0, model_ids: [] });
    // a year with no releases at all has total 0 and no share: drawn as a gap, never 0%
    expect(out[2]).toEqual({ period: '2019', variant: 'MHA', count: 0, total: 0, share: null, model_ids: [] });
    // existing points pass through unchanged
    expect(out[0]).toEqual(rows[0]);
    expect(out[7].count).toBe(1);
  });

  it('matches periods and variants as strings and does not mutate its input', () => {
    const rows = [pt('2023', true, 2, 4), pt('2023', 'false', 2, 4)];
    const copy = JSON.parse(JSON.stringify(rows));
    const out = zerofill(rows, [2023], ['true', 'false', 'unknown']);
    expect(out.map((p) => p.count)).toEqual([2, 2, 0]);
    expect(out[2]).toMatchObject({ variant: 'unknown', total: 4, share: 0 });
    expect(rows).toEqual(copy);
  });

  it('keeps multi-label counts as they are: shares may sum past 1', () => {
    const rows = [pt('2025', 'full', 3, 4), pt('2025', 'sliding', 3, 4)];
    const out = zerofill(rows, ['2025'], ['full', 'sliding', 'mamba']);
    expect(out.reduce((a, p) => a + p.share, 0)).toBe(1.5);
  });
});
