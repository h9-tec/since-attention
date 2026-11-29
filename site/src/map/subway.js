// Figure 2: every paper, one lane per part of the block. Labels appear by importance as you zoom
// (semantic zoom). Ported from the approved spike; the geometry lives in layout.js.
import { select, zoom as d3zoom, zoomIdentity, zoomTransform, range } from 'd3';
import 'd3-transition'; // d3's sideEffects:false would tree-shake selection.transition away
import { annotate, mapGeometry, placeStations, placeLabels, radius, estimate, LABEL } from './layout.js';
import { isUnchecked } from '../lib/provenance.js';

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

function measurer() {
  const ctx = document.createElement('canvas').getContext('2d');
  if (!ctx) return estimate;
  const cache = new Map();
  return (text, bold) => {
    const k = (bold ? 'b' : 'n') + text;
    if (!cache.has(k)) {
      ctx.font = `${bold ? 700 : 400} ${LABEL.name}px "STIX Two Text", serif`;
      cache.set(k, ctx.measureText(text).width);
    }
    return cache.get(k);
  };
}

/** Draws the map into #map and wires #detail, #find and the zoom buttons. Returns a small API. */
export function mountMap(rawPapers, lanesJson, { reduced = matchMedia('(prefers-reduced-motion: reduce)').matches } = {}) {
  const papers = annotate(rawPapers);
  const G = mapGeometry(papers, lanesJson);
  const { LANE_H, TOP, W: Wd, X0, X1, H, laneY, x0 } = G;
  const LANES = G.lanes.map((l) => [l.id, l.name, `var(${l.color})`]);
  const laneName = Object.fromEntries(G.lanes.map((l) => [l.id, l.name]));
  const byId = new Map(papers.map((p) => [p.id, p]));
  const pos = placeStations(papers, x0, laneY); // k=1 centres; zoom maps x with the transform
  let measure = measurer();
  const dur = (ms) => (reduced ? 0 : ms);

  const svg = select('#map');
  svg.attr('viewBox', `0 0 ${Wd} ${H}`).selectAll('*').remove();
  let T = zoomIdentity;
  let x = x0.copy();
  const sx = (p) => T.applyX(pos.get(p.id).x), sy = (p) => pos.get(p.id).y;

  // edges, stations and labels stay inside the lanes' span, clear of the lane names, when zoomed
  const clipId = 'map-clip';
  svg.append('clipPath').attr('id', clipId).append('rect').attr('x', X0 - 16).attr('y', 0).attr('width', X1 - X0 + 46).attr('height', H);
  const gRoots = svg.append('g').attr('class', 'roots');
  const gYears = svg.append('g').attr('class', 'yr');
  const gLanes = svg.append('g');
  const gX = svg.append('g').attr('clip-path', `url(#${clipId})`);
  const gSt = svg.append('g');
  const gLab = svg.append('g').attr('clip-path', `url(#${clipId})`);
  const gNames = svg.append('g').attr('class', 'lane-names');
  // Phones scroll the map strip sideways: the lane names then ride along at the top of each lane
  // band (labels keep that band clear), and the map opens on 2019 to 2026.
  const narrow = matchMedia('(max-width: 40rem)').matches;
  const NAME_BAND = narrow ? 26 : 0;

  LANES.forEach(([id, name, fill]) => {
    const y = laneY[id];
    gLanes.append('line').attr('class', 'lane-edge').attr('x1', X0 - 12).attr('x2', X1 + 12).attr('y1', y).attr('y2', y);
    gLanes.append('line').attr('class', 'lane-fill').style('--lane', fill).attr('x1', X0 - 12).attr('x2', X1 + 12).attr('y1', y).attr('y2', y);
    const n = String(papers.filter((p) => p.lane === id).length);
    if (narrow) {
      gNames.append('text').attr('class', 'lane-name').attr('x', 12).attr('y', y - LANE_H / 2 + 22)
        .text(name).append('tspan').attr('class', 'lane-count').attr('dx', 8).text(`${n} papers`);
    } else {
      gLanes.append('text').attr('class', 'lane-name').attr('x', 16).attr('y', y + 8).text(name);
      gLanes.append('text').attr('class', 'lane-count').attr('x', 16).attr('y', y + 32).text(`${n} papers`);
    }
  });

  const edges = [];
  papers.forEach((p) => p.builds_on.forEach((b) => { const q = byId.get(b); if (q && q.lane !== p.lane) edges.push({ s: q, t: p }); }));

  const st = gSt.selectAll('g.st').data(papers, (p) => p.id).enter().append('g')
    .attr('class', (p) => 'st' + (p.shipped_in.length ? ' shipped' : ''))
    .attr('data-id', (p) => p.id)
    .attr('tabindex', -1).attr('role', 'button')
    .attr('aria-label', (p) => `${p.name}, ${p.authors_short}, ${p.date}. ${p.fix}`);
  st.append('circle').attr('r', radius);
  st.sort((a, b) => (a.weight || 0) - (b.weight || 0)).order(); // lighter stations draw on top so no centre is buried

  // Keyboard: the map is one Tab stop (roving tabindex). Within it, Left/Right walk a lane by date,
  // Up/Down jump to the nearest-dated station in the lane above/below, Home/End go to a lane's
  // ends, Enter/Space select, Escape clears the selection. Each station announces its aria-label.
  const laneOrder = G.lanes.map((l) => l.id);
  const inLane = new Map(laneOrder.map((id) => [id, papers.filter((p) => p.lane === id)
    .sort((a, b) => a.t - b.t || pos.get(a.id).x - pos.get(b.id).x || (a.id < b.id ? -1 : 1))]));
  const stEl = new Map();
  st.each(function (p) { stEl.set(p.id, this); });
  let current = inLane.get(laneOrder[0])[0];
  const setCurrent = (p) => {
    stEl.get(current.id)?.setAttribute('tabindex', '-1');
    current = p;
    stEl.get(p.id).setAttribute('tabindex', '0');
  };
  setCurrent(current);
  function neighbour(p, key) {
    const lane = inLane.get(p.lane), i = lane.indexOf(p);
    if (key === 'ArrowLeft') return lane[i - 1];
    if (key === 'ArrowRight') return lane[i + 1];
    if (key === 'Home') return lane[0];
    if (key === 'End') return lane[lane.length - 1];
    const li = laneOrder.indexOf(p.lane) + (key === 'ArrowUp' ? -1 : 1);
    const other = inLane.get(laneOrder[li]);
    if (!other) return null;
    const x0p = pos.get(p.id).x;
    return other.reduce((best, q) => {
      const d = Math.abs(q.t - p.t), bd = Math.abs(best.t - p.t);
      return d < bd || (d === bd && Math.abs(pos.get(q.id).x - x0p) < Math.abs(pos.get(best.id).x - x0p)) ? q : best;
    });
  }
  function focusStation(p) {
    setCurrent(p);
    const px = sx(p);
    if (px < X0 || px > X1) svg.call(zoom.transform, zoomIdentity.translate(Wd / 2 - pos.get(p.id).x * T.k, 0).scale(T.k));
    stEl.get(p.id).focus();
  }
  // After a zoom or pan the roving station may be off-screen (display:none), which would drop the
  // map out of the Tab order: hand the tab stop to the nearest visible station by x, same lane first.
  const visible = (p) => { const px = sx(p); return px >= X0 - 10 && px <= X1 + 10; };
  function keepCurrentVisible() {
    if (visible(current)) return;
    const cx = sx(current);
    const near = (list) => list.filter(visible).reduce((b, q) => (!b || Math.abs(sx(q) - cx) < Math.abs(sx(b) - cx) ? q : b), null);
    const q = near(inLane.get(current.lane)) || near(papers);
    if (q) setCurrent(q);
  }
  function clearSelection() {
    selected = null;
    detail.dataset.empty = '';
    restore();
    if (document.activeElement?.matches?.('#map g.st')) highlight(select(document.activeElement).datum());
    drawLabels();
  }

  let selected = null;
  let rootsBox = null;

  function drawLabels() {
    const k = T.k || 1;
    const now = new Map(papers.map((p) => [p.id, { x: sx(p), y: sy(p) }]));
    // at the opening zoom only the ~25 heaviest papers are named; the rest appear as you zoom in
    const placed = placeLabels(now, papers, k, Math.round(3 * k * k), { selected, geom: G, measure, obstacles: rootsBox ? [rootsBox] : [], total: k < 1.6 ? 25 : Infinity, topReserve: NAME_BAND });
    const lb = gLab.selectAll('g.lb').data(placed, (d) => d.id);
    const li = lb.enter().append('g').attr('class', 'lb');
    li.append('text').attr('class', 'n');
    li.append('text').attr('class', 'y');
    lb.exit().remove();
    li.merge(lb).attr('transform', (d) => `translate(${d.x},${d.y})`)
      .classed('on', (d) => d.id === selected)
      .call((g) => g.select('text.n').text((d) => byId.get(d.id).name))
      .call((g) => g.select('text.y').attr('y', LABEL.dateDy).text((d) => (d.date ? byId.get(d.id).date : '')));
  }

  function draw() {
    const rx1 = Math.max(X0 - 12, Math.min(X1 + 12, x(2017 + 5.5 / 12)));
    const rr = gRoots.selectAll('rect').data([0]);
    rr.enter().append('rect').merge(rr).attr('x', X0 - 12).attr('y', TOP - 14).attr('width', Math.max(0, rx1 - (X0 - 12))).attr('height', H - TOP + 8);
    const rootsOn = rx1 - X0 > 120;
    const rt = gRoots.selectAll('text').data([0]);
    const rte = rt.enter().append('text');
    rte.append('tspan').attr('class', 'r1').text('before the 2017 paper');
    rte.append('tspan').attr('class', 'r2').attr('dy', 18).text('(not to scale)');
    rte.merge(rt).attr('y', H - 32).style('display', rootsOn ? null : 'none')
      .call((t) => t.selectAll('tspan').attr('x', rx1 - 8));
    rootsBox = rootsOn ? { x1: rx1 - 8 - 170, x2: rx1 - 4, y1: H - 48, y2: H - 8 } : null;
    // year ticks: every year gets a rule; labels are thinned where years crowd (the roots band)
    let lastX = -Infinity;
    const years = range(Math.floor(G.minT), 2027).map((yv) => {
      const px = x(yv), inView = px >= X0 - 30 && px <= X1 + 30;
      const label = inView && px - lastX >= 52;
      if (label) lastX = px;
      return { yv, px, inView, label };
    });
    const yr = gYears.selectAll('g').data(years, (d) => d.yv);
    const yi = yr.enter().append('g'); yi.append('line'); yi.append('text');
    yi.merge(yr).attr('transform', (d) => `translate(${d.px},0)`).style('opacity', (d) => (d.inView ? 1 : 0))
      .call((g) => g.select('line').attr('y1', TOP - 14).attr('y2', H - 6))
      .call((g) => g.select('text').attr('y', TOP - 26).text((d) => (d.label ? d.yv : '')));
    st.attr('transform', (p) => `translate(${sx(p)},${sy(p)})`)
      .style('display', (p) => (sx(p) < X0 - 10 || sx(p) > X1 + 10 ? 'none' : null));
    const xp = gX.selectAll('path.xfer').data(edges);
    xp.enter().append('path').attr('class', 'xfer').merge(xp).attr('d', (e) => {
      const ax = sx(e.s), ay = sy(e.s), bx = sx(e.t), by = sy(e.t), my = (ay + by) / 2;
      return `M${ax},${ay} C${ax},${my} ${bx},${my} ${bx},${by}`;
    });
    drawLabels();
  }

  const link = (id) => { const q = byId.get(id); return q ? `<button type="button" class="jump" data-id="${esc(q.id)}">${esc(q.name)}</button>` : ''; };
  function highlight(p) {
    const rel = new Set([...p.builds_on, ...p.kids]);
    svg.classed('map-dim', true);
    st.classed('on', (q) => q.id === p.id).classed('rel', (q) => rel.has(q.id));
    gX.selectAll('path.xfer').classed('on', (e) => e.s.id === p.id || e.t.id === p.id);
  }
  const detail = document.getElementById('detail');
  function select_(p, scroll) {
    if (!p) return;
    selected = p.id;
    highlight(p);
    delete detail.dataset.empty;
    setCurrent(p); // Tab back into the map lands on the selected station
    // only arXiv ids and http(s) URLs become links; any other source prints as plain text
    const src = /^\d{4}\.\d{4,5}$/.test(p.source) ? `https://arxiv.org/abs/${p.source}` : /^https?:\/\//i.test(p.source || '') ? p.source : null;
    const titleHtml = src ? `<a href="${esc(src)}" rel="noopener" target="_blank">${esc(p.title || p.source)}</a>` : esc(p.title || p.source || 'unknown');
    select('#d-name').text(p.name);
    const unchecked = !isUnchecked(p) ? '' : ' <span class="unchecked">source not machine-checked</span>';
    select('#d-cite').html(`${esc(p.authors_short)}${p.org ? `, ${esc(p.org)}` : ''} (${esc(p.date)}). ${titleHtml}${unchecked}`);
    select('#d-open').attr('href', `lane.html?l=${encodeURIComponent(p.lane)}#${encodeURIComponent(p.id)}`).text(`Open part: ${laneName[p.lane] || p.lane}`);
    select('#d-problem').text(p.problem || 'unknown');
    select('#d-fix').text(p.fix || 'unknown');
    const builds = p.builds_on.filter((b) => byId.has(b));
    select('#d-builds').html(builds.length ? builds.map(link).join(' ') : 'None in the inventory');
    const kids = p.kids.slice().sort((a, b) => (byId.get(b).weight || 0) - (byId.get(a).weight || 0) || (a < b ? -1 : 1));
    select('#d-kids').html(kids.length ? kids.slice(0, 8).map(link).join(' ') + (kids.length > 8 ? ` <button type="button" class="more" data-more="${esc(p.id)}">${kids.length - 8} more</button>` : '') : 'Nothing tracked yet');
    select('#d-shipped').text(p.shipped_in.length ? p.shipped_in.join(', ') : 'Not in a tracked flagship model');
    if (scroll) {
      const k = Math.max(T.k, 3);
      svg.transition().duration(dur(420)).call(zoom.transform, zoomIdentity.translate(Wd / 2 - pos.get(p.id).x * k, 0).scale(k));
    } else drawLabels();
  }
  function restore() {
    const p = byId.get(selected);
    if (p) highlight(p);
    else { svg.classed('map-dim', false); st.classed('on', false).classed('rel', false); gX.selectAll('path.xfer').classed('on', false); }
  }
  st.on('click', (ev, p) => select_(p, false))
    .on('keydown', (ev, p) => {
      if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); select_(p, false); return; }
      if (ev.key === 'Escape') { if (selected) { ev.preventDefault(); clearSelection(); } return; }
      if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End'].includes(ev.key)) return;
      ev.preventDefault();
      const q = neighbour(p, ev.key);
      if (q && q !== p) focusStation(q);
    })
    .on('focus', (ev, p) => { setCurrent(p); highlight(p); })
    .on('blur', restore)
    .on('mouseenter', (ev, p) => highlight(p))
    .on('mouseleave', restore);
  detail.addEventListener('click', (ev) => {
    const m = ev.target.closest('button.more');
    if (m) { const p = byId.get(m.dataset.more); select('#d-kids').html(p.kids.map(link).join(' ')); return; }
    const b = ev.target.closest('button.jump');
    if (b) select_(byId.get(b.dataset.id), true);
  });

  // Ctrl/Cmd + wheel zooms, a plain wheel scrolls the page; drag pans. Touch is left to the
  // browser (one finger scrolls the page and the map strip); the zoom buttons work everywhere.
  const zoom = d3zoom().scaleExtent([1, 14]).translateExtent([[0, 0], [Wd, H]]).extent([[0, 0], [Wd, H]])
    .filter((ev) => (ev.type.startsWith('touch') ? false : ev.type === 'wheel' ? ev.ctrlKey || ev.metaKey : !ev.button))
    .on('zoom', (ev) => { T = ev.transform; x = T.rescaleX(x0); draw(); keepCurrentVisible(); });
  svg.call(zoom).on('dblclick.zoom', null);
  document.getElementById('zoom-in').onclick = () => svg.transition().duration(dur(220)).call(zoom.scaleBy, 1.8);
  document.getElementById('zoom-out').onclick = () => svg.transition().duration(dur(220)).call(zoom.scaleBy, 1 / 1.8);
  document.getElementById('zoom-reset').onclick = () => svg.transition().duration(dur(220)).call(zoom.transform, zoomIdentity);

  const input = document.getElementById('find');
  const list = document.getElementById('find-list');
  list.replaceChildren(...papers.slice().sort((a, b) => a.name.localeCompare(b.name)).map((p) => {
    const o = document.createElement('option'); o.value = p.name; return o;
  }));
  input.addEventListener('change', () => {
    const q = input.value.trim().toLowerCase();
    if (!q) return;
    const p = papers.find((r) => r.name.toLowerCase() === q) || papers.find((r) => r.name.toLowerCase().includes(q) || (r.title || '').toLowerCase().includes(q));
    if (p) select_(p, true);
  });

  draw();
  if (narrow) {
    // open on 2019 to 2026, scrolled to 2019; the names follow the sideways scroll
    const wrap = document.getElementById('map-wrap');
    const k0 = (X1 - X0) / (x0(2027) - x0(2019));
    svg.call(zoom.transform, zoomIdentity.translate(X0 - x0(2019) * k0, 0).scale(k0));
    const scale = () => svg.node().getBoundingClientRect().width / Wd;
    const follow = () => gNames.attr('transform', `translate(${wrap.scrollLeft / (scale() || 1)},0)`);
    wrap.addEventListener('scroll', follow, { passive: true });
    requestAnimationFrame(() => { wrap.scrollLeft = (X0 - 4) * scale(); follow(); });
  }
  detail.hidden = false; // shows its prompt until a station is selected
  // labels were placed with the fallback fonts' widths if the webfont was still loading
  document.fonts?.ready.then(() => { measure = measurer(); drawLabels(); });
  return {
    select: (id) => select_(byId.get(id), true),
    transform: () => zoomTransform(svg.node()),
    /** zoom to scale k centred on a paper (screenshots and tests) */
    zoomTo: (k, id) => svg.call(zoom.transform, zoomIdentity.translate(Wd / 2 - pos.get(id).x * k, 0).scale(k)),
    /** back to every year at k=1 (the "Show all years" button) */
    reset: () => svg.call(zoom.transform, zoomIdentity),
  };
}
