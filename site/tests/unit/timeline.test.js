import { describe, it, expect } from 'vitest';
import { topPapers, SHOWN } from '../../src/map/timeline.js';

const p = (id, date, weight) => ({ id, name: id, date, weight });

describe('topPapers', () => {
  it('keeps the heaviest papers and lists them oldest first', () => {
    const ps = [p('a', '2017-06', 1), p('b', '2019-01', 9), p('c', '2018-03', 5), p('d', '2024-02', 7)];
    expect(topPapers(ps, 3).map((x) => x.id)).toEqual(['c', 'b', 'd']);
  });
  it('shows 8 by default and all when there are fewer', () => {
    const ps = Array.from({ length: 12 }, (_, i) => p(`p${i}`, `20${10 + i}-01`, i));
    expect(SHOWN).toBe(8);
    expect(topPapers(ps)).toHaveLength(8);
    expect(topPapers(ps.slice(0, 3))).toHaveLength(3);
  });
});
