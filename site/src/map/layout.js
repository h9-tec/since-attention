// Figure 2 layout: pure functions (no DOM), so the geometry is unit-tested.
// Coordinates are SVG viewBox units at zoom k=1; d3's zoom maps them with x' = k*x + tx,
// which only stretches horizontal gaps, so a layout free of overlaps at k=1 stays free at any k.
import { scaleLinear } from 'd3';

export const GEOM = { LANE_H: 138, TOP: 64, W: 1640, X0: 310, X1: 1610, STAGGER: 18, GAP: 2, ROOTS_W: 100 };
// Label type in viewBox units: the map draws at 0.8 to 1 scale, so names render at 13.5px or more.
export const LABEL = { name: 17, date: 14, dateDy: 18 };

/** "2021-04" -> 2021.29 (middle of the month). */
export const toT = (d) => { const [y, m] = String(d).split('-').map(Number); return y + ((m || 1) - 1) / 12 + 1 / 24; };

const byWeight = (a, b) => (b.weight || 0) - (a.weight || 0) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);

/**
 * Copies of the papers with t (fractional year), kids (ids that build on it) and weight:
 * 2 per paper built on it, 3 per flagship model that shipped it, 2 for a method paper.
 */
export function annotate(papers) {
  const ps = papers.map((p) => ({ ...p, builds_on: p.builds_on || [], shipped_in: p.shipped_in || [], t: toT(p.date), kids: [] }));
  const byId = new Map(ps.map((p) => [p.id, p]));
  for (const p of ps) for (const b of p.builds_on) byId.get(b)?.kids.push(p.id);
  for (const p of ps) {
    p.kids.sort();
    p.weight = 2 * p.kids.length + 3 * p.shipped_in.length + (p.kind === 'method' ? 2 : 0);
  }
  return ps;
}

// Slightly larger than the first build (2.5 + min(5, 0.8 sqrt w)) for legibility; still smaller than the spike's 3 + min(6, 1.3*sqrt(w)): at that size the 2023-2025 stretch of a lane
// cannot hold its stations apart within +-18 px without pushing some of them a year or more off
// their month. At this size the worst displacement is under 3 months (see the Task 6 report).
export const radius = (p) => 3 + Math.min(5.5, Math.sqrt(p.weight || 0) * 0.85);

/**
 * Lanes that hold papers (lanes.json order), their line y, the k=1 time scale and the height.
 * The time scale is piecewise: the handful of papers before 2017 share a narrow band (ROOTS_W px)
 * so the decade since the 2017 paper, where nearly every paper sits, gets the width.
 */
export function mapGeometry(papers, lanesJson) {
  const { LANE_H, TOP, X0, X1 } = GEOM;
  const lanes = lanesJson.lanes.filter((l) => papers.some((p) => p.lane === l.id));
  const laneY = {};
  lanes.forEach((l, i) => { laneY[l.id] = TOP + LANE_H * i + LANE_H / 2; });
  const ts = papers.map((p) => p.t ?? toT(p.date));
  const minT = Math.min(2017.2, ...ts), maxT = Math.max(2026.95, ...ts);
  const lo = minT - 0.1, hi = maxT + 0.1;
  const x0 = lo < 2016.5
    ? scaleLinear().domain([lo, 2017, hi]).range([X0, X0 + GEOM.ROOTS_W, X1])
    : scaleLinear().domain([lo, hi]).range([X0, X1]);
  return { ...GEOM, lanes, laneY, x0, minT, maxT, H: TOP + LANE_H * lanes.length + 10 };
}

// Offsets tried for a station, cheapest first. Vertical stagger costs less than horizontal
// displacement (which moves a paper off its month); ties break the same way every time.
function candidates(maxDx, stagger) {
  const out = [];
  for (let dx = -maxDx; dx <= maxDx; dx++) {
    for (let dy = -stagger; dy <= stagger; dy += 3) out.push([dx, dy, 2.5 * dx * dx + dy * dy]);
  }
  return out.sort((a, b) => a[2] - b[2] || Math.abs(a[1]) - Math.abs(b[1]) || a[1] - b[1] || a[0] - b[0]);
}
const NEAR = candidates(40, GEOM.STAGGER);

/**
 * Station centres at the given scale. Heavier papers are placed first on their own month and
 * lane line; each later one takes the cheapest nearby offset (within +-stagger px vertically)
 * whose centre is at least r_a + r_b + gap from every station already placed in its lane.
 * Deterministic: order is weight desc, then id. Returns Map<id, {x, y}>.
 */
export function placeStations(papers, xScale, laneY, { gap = GEOM.GAP, stagger = GEOM.STAGGER } = {}) {
  const order = papers.slice().sort(byWeight);
  const CELL = 24; // >= the largest centre distance that can collide (9 + 9 + gap)
  const grids = new Map();
  const out = new Map();
  for (const p of order) {
    const r = radius(p), bx = xScale(p.t ?? toT(p.date)), by = laneY[p.lane];
    if (by == null) continue;
    if (!grids.has(p.lane)) grids.set(p.lane, new Map());
    const grid = grids.get(p.lane);
    const fits = (x, y) => {
      const cx = Math.floor(x / CELL);
      for (let i = cx - 1; i <= cx + 1; i++) {
        for (const q of grid.get(i) || []) {
          const need = r + q.r + gap;
          if ((x - q.x) ** 2 + (y - q.y) ** 2 < need * need - 1e-9) return false;
        }
      }
      return true;
    };
    let pos = null;
    for (const [dx, dy] of NEAR) if (fits(bx + dx, by + dy)) { pos = [bx + dx, by + dy]; break; }
    for (let d = 41; !pos; d++) { // a month too crowded for the near offsets: walk further out
      for (const s of [-1, 1]) for (let dy = 0; !pos && dy <= stagger; dy += 3) {
        for (const yy of dy ? [-dy, dy] : [0]) if (!pos && fits(bx + s * d, by + yy)) pos = [bx + s * d, by + yy];
      }
    }
    const c = Math.floor(pos[0] / CELL);
    if (!grid.has(c)) grid.set(c, []);
    grid.get(c).push({ x: pos[0], y: pos[1], r });
    out.set(p.id, { x: pos[0], y: pos[1] });
  }
  return out;
}

/** Width of a label in viewBox px; the browser passes a canvas measurer, tests use this estimate. */
export const estimate = (text, bold) => String(text).length * LABEL.name * (bold ? 0.55 : 0.51);
const DATE_W = (d) => String(d).length * LABEL.date * 0.525;

/**
 * Semantic zoom labels, greedy by importance (the selected paper first, then weight, then id).
 * A label sits just above or below its station, or in the clear band above or below the
 * staggered stations, only where it overlaps no other label, no station circle, no lane line
 * and nothing in opts.obstacles, and stays inside its lane's band. At most `cap` per lane
 * (the selected paper does not count). Returns [{id, lane, x, y (text baseline), date, box}].
 */
export function placeLabels(stations, papers, zoomK, cap, { selected = null, geom, measure = estimate, obstacles = [], total = Infinity, topReserve = 0 } = {}) {
  const { X0, X1, LANE_H, laneY, STAGGER } = geom;
  const vis = papers.filter((p) => { const s = stations.get(p.id); return s && laneY[p.lane] != null && s.x > X0 - 4 && s.x < X1 + 4; });
  const blocks = obstacles.slice();
  // the selected station is drawn 1.2x (CSS .st.on); keep labels clear of its larger circle
  const rad = (p) => radius(p) * (p.id === selected ? 1.2 : 1);
  for (const p of vis) {
    const s = stations.get(p.id), r = rad(p) + 1;
    blocks.push({ x1: s.x - r, x2: s.x + r, y1: s.y - r, y2: s.y + r });
  }
  for (const id of Object.keys(laneY)) blocks.push({ x1: X0 - 12, x2: X1 + 12, y1: laneY[id] - 9, y2: laneY[id] + 9 });
  const hits = (b) => blocks.some((o) => o.x1 < b.x2 && b.x1 < o.x2 && o.y1 < b.y2 && b.y1 < o.y2);
  const order = vis.sort((a, b) => (b.id === selected) - (a.id === selected) || byWeight(a, b));
  const placed = [], perLane = {};
  for (const p of order) {
    const sel = p.id === selected;
    if (!sel && ((perLane[p.lane] || 0) >= cap || placed.length - (selected && placed.some((l) => l.id === selected) ? 1 : 0) >= total)) continue;
    const s = stations.get(p.id), ly = laneY[p.lane], r = rad(p);
    const date = zoomK > 2 || sel;
    const w = Math.max(measure(p.name, sel), date ? DATE_W(p.date) : 0) + 6;
    const up = Math.ceil(LABEL.name * 0.75), down = date ? LABEL.dateDy + 4 : 5; // glyph extent above and below the name's baseline
    const clear = STAGGER + 9 + 2;
    const ys = [
      s.y - r - 2 - down, s.y + r + 2 + up, // touching its own station
      ly - clear - down, ly + clear + up, // the clear band beyond the staggered rows
      ly - clear - down - (up + down + 3), ly + clear + up + (up + down + 3),
    ];
    for (const y of ys) {
      const b = { x1: s.x - w / 2, x2: s.x + w / 2, y1: y - up, y2: y + down };
      if (b.x1 < X0 - 20 || b.x2 > X1 + 26) continue;
      if (b.y1 < ly - LANE_H / 2 + 1 + topReserve || b.y2 > ly + LANE_H / 2 - 1) continue;
      if (hits(b)) continue;
      blocks.push(b);
      placed.push({ id: p.id, lane: p.lane, x: s.x, y, date, box: b });
      if (!sel) perLane[p.lane] = (perLane[p.lane] || 0) + 1;
      break;
    }
  }
  return placed;
}
