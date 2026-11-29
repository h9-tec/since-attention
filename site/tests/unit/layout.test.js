import { describe, it, expect } from 'vitest';
import { readFileSync, existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { annotate, radius, mapGeometry, placeStations, placeLabels } from '../../src/map/layout.js';

const dataDir = resolve(import.meta.dirname, '../../public/data');
const need = (n) => {
  const p = resolve(dataDir, n);
  if (!existsSync(p)) throw new Error(`${p} missing: run \`uv run evo export-site\` first`);
  return JSON.parse(readFileSync(p, 'utf8'));
};
const PAPERS = need('papers.json');
const LANES = need('lanes.json');

const setup = (papers = PAPERS) => {
  const ps = annotate(papers);
  const g = mapGeometry(ps, LANES);
  return { ps, g, st: placeStations(ps, g.x0, g.laneY) };
};

// test_no_two_stations_overlap
describe('placeStations', () => {
  it('keeps every pair of stations apart at k=1 (no two circles overlap)', () => {
    const { ps, g, st } = setup();
    expect(ps.length).toBeGreaterThanOrEqual(921);
    expect(st.size).toBe(ps.length);
    let worst = Infinity, bad = 0;
    for (let i = 0; i < ps.length; i++) {
      for (let j = i + 1; j < ps.length; j++) {
        const a = ps[i], b = ps[j];
        if (a.lane !== b.lane) continue;
        const pa = st.get(a.id), pb = st.get(b.id);
        const d = Math.hypot(pa.x - pb.x, pa.y - pb.y);
        const slack = d - (radius(a) + radius(b));
        worst = Math.min(worst, slack);
        if (slack < 2 - 1e-9) bad++;
      }
    }
    expect(bad).toBe(0); // centre distance >= r_a + r_b + 2, so >= 2r for any pair
    expect(worst).toBeGreaterThanOrEqual(2 - 1e-9);
    // stagger stays inside +-18 px of the lane line
    for (const p of ps) expect(Math.abs(st.get(p.id).y - g.laneY[p.lane])).toBeLessThanOrEqual(18);
  });

  it('weights a paper by what built on it, what shipped it, and whether it is a method', () => {
    const mha = annotate(PAPERS).find((p) => p.id === 'mha');
    expect(mha.weight).toBe(2 * mha.kids.length + 3 * mha.shipped_in.length + 2);
  });

  // test_layout_deterministic
  it('is deterministic whatever the input order', () => {
    const a = setup().st;
    const shuffled = PAPERS.slice().reverse();
    shuffled.push(shuffled.shift());
    const b = setup(shuffled).st;
    for (const [id, p] of a) expect(b.get(id)).toEqual(p);
    expect(setup().st).toEqual(a);
  });

  it('leaves a lone station on its lane line at its month', () => {
    const ps = annotate([{ id: 'x', name: 'X', lane: 'attention', date: '2020-03', builds_on: [], shipped_in: [], kind: 'method' }]);
    const g = mapGeometry(ps, LANES);
    const p = placeStations(ps, g.x0, g.laneY).get('x');
    expect(p.y).toBe(g.laneY.attention);
    expect(p.x).toBeCloseTo(g.x0(ps[0].t), 6);
  });
});

describe('placeLabels', () => {
  const overlap = (a, b) => a.x1 < b.x2 && b.x1 < a.x2 && a.y1 < b.y2 && b.y1 < a.y2;
  for (const k of [1, 4]) {
    it(`places labels with no overlaps at k=${k}`, () => {
      const { ps, g } = setup();
      // zoom by k around mid-2023, as d3's transform does: x' = k*x + tx
      const st = new Map([...placeStations(ps, g.x0, g.laneY)].map(([id, p]) => [id, { x: p.x * k - (k - 1) * g.x0(2023.5), y: p.y }]));
      const placed = placeLabels(st, ps, k, Math.round(3 * k * k), { selected: 'rope', geom: g });
      expect(placed.length).toBeGreaterThan(k === 1 ? 10 : 60);
      for (let i = 0; i < placed.length; i++) for (let j = i + 1; j < placed.length; j++) expect(overlap(placed[i].box, placed[j].box)).toBe(false);
      // no label covers a visible station circle
      for (const l of placed) {
        for (const p of ps) {
          const s = st.get(p.id);
          if (s.x < g.X0 - 10 || s.x > g.X1 + 10) continue;
          const r = radius(p) + 1;
          expect(overlap(l.box, { x1: s.x - r, x2: s.x + r, y1: s.y - r, y2: s.y + r }), `${l.id} covers ${p.id}`).toBe(false);
        }
        expect(Math.abs(l.box.y1 - g.laneY[l.lane]) <= g.LANE_H / 2 && Math.abs(l.box.y2 - g.laneY[l.lane]) <= g.LANE_H / 2).toBe(true);
      }
      if (k === 1) expect(placed[0].id).toBe('rope'); // the selected paper is labelled first
    });
  }

  it('respects the per-lane cap except for the selected paper', () => {
    const { ps, g, st } = setup();
    const placed = placeLabels(st, ps, 1, 1, { selected: 'rope', geom: g });
    const per = {};
    for (const l of placed) per[l.lane] = (per[l.lane] || 0) + (l.id === 'rope' ? 0 : 1);
    for (const n of Object.values(per)) expect(n).toBeLessThanOrEqual(1);
  });
});
