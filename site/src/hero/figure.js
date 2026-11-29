// Figure 1, redrawn from a state object (see state.js). Port of the approved spike hero.js.
// Kept from the spike review: queued exits are interrupted when a key comes back (fast scrub keeps
// every row), DeepSeek-V3 draws its 58 MoE layers with the 3 dense ones noted, and under reduced
// motion every change is applied synchronously with no transition.
import { select, easeCubicInOut } from 'd3';
import 'd3-transition'; // side effect: selection.transition (the d3 bundle's sideEffects:false drops it)
import { stateFor } from './state.js';

const W = 200, GAP = 18, PAD = 16, FB = 700; // FB: frame bottom
const FFN_SUB = { relu: 'ReLU', gelu: 'GELU', swiglu: 'SwiGLU' };
const tf = (x, y) => `translate(${x}px, ${y}px)`;
const reduced = () => typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;

function stack(rs, cx) {
  let cur = FB - PAD;
  rs.forEach((r) => { r.y = cur - r.h; r.x = cx - W / 2; r.cx = cx; cur = r.y - GAP; });
  return cur + GAP - PAD;
}

function attnLabel(d) {
  const s = d.s;
  if (d.cross) return 'Multi-Head Attention';
  if (s.attnName) return s.attnName;
  if (s.gated) return 'Gated Attention';
  const base = { mha: 'Multi-Head Attention', mqa: 'Multi-Query Attention', gqa: 'Grouped-Query Attention', mla: 'Multi-head Latent Attention' }[s.attn] || 'Attention';
  return d.masked && s.attn === 'mha' ? 'Masked ' + base : base;
}

function fnMark(g, n, x, y) {
  g.selectAll(':scope > text.fn').data(n ? [n] : []).join('text').attr('class', 'fn').attr('x', x).attr('y', y).text((d) => d);
}

const tagW = (text) => text.length * 6.2 + 14;

// The tags on an attention box: positions on the left, the rest packed from the right along the top
// edge. A right tag that would run into the left one wraps to the bottom edge (packed from the right
// again), and the box grows by TAG_WRAP so the tab clears the head-sharing note.
const TAG_WRAP = 14;
export function attnTags(s) {
  const out = [];
  const left = s.ropeTag ? { text: s.ropeTag, cls: 'f-embed', x: 8, edge: 'top', side: 'L' } : null;
  if (left) out.push(left);
  const stop = left ? 8 + tagW(left.text) + 4 : 8;
  let topX = W - 8, botX = W - 8;
  for (const [on, text, cls] of [[s.qk, 'QK-norm', 'f-norm'], [s.tag, s.tag, 'f-linear'], [s.gated, 'output gate', 'f-softmax']]) {
    if (!on) continue;
    const w = tagW(text);
    if (topX - w >= stop) { out.push({ text, cls, x: topX - w, edge: 'top', side: 'R' }); topX -= w + 4; } else { out.push({ text, cls, x: botX - w, edge: 'bottom', side: 'R' }); botX -= w + 4; }
  }
  return out;
}
// a top-edge tag pushes the box's contents down by TAG_TOP so the pill clears the title
const TAG_TOP = 7;
export const attnTagTop = (s) => (attnTags(s).some((t) => t.edge === 'top') ? TAG_TOP : 0);
export const attnTagGrow = (s) => (attnTags(s).some((t) => t.edge === 'bottom') ? TAG_WRAP : 0) + attnTagTop(s);

function tag(g, text, cls, x, y = -10, side = x == null ? 'R' : 'L') {
  const w = tagW(text);
  const gg = g.append('g').attr('class', `bx tag${side}`).attr('data-w', w).attr('transform', `translate(${x},${y})`);
  gg.append('rect').attr('width', w).attr('height', 18).attr('class', cls).style('rx', 9);
  gg.append('text').attr('class', 'sub').attr('x', w / 2).attr('y', 9).text(text);
}

function heads(b, s) {
  // top row: query heads; bottom row: the key/value heads they read, drawn under the queries that share them
  const Q = 16, step = 9, sz = 6, x0 = (W - Q * step + (step - sz)) / 2, y = 24;
  for (let i = 0; i < Q; i++) b.append('rect').attr('class', 'head-q').attr('x', x0 + i * step).attr('y', y).attr('width', sz).attr('height', sz).attr('rx', 1);
  let groups = Q;
  if (s.attn === 'mqa' || s.attn === 'mla') groups = 1;
  if (s.attn === 'gqa' && s.q && s.kv) groups = Math.max(1, Math.round(Q / (s.q / s.kv)));
  const gw = Q / groups;
  for (let gi = 0; gi < groups; gi++) {
    b.append('rect').attr('class', s.attn === 'mla' ? 'head-kv latent' : 'head-kv')
      .attr('x', x0 + gi * gw * step).attr('y', y + 10).attr('width', gw * step - (step - sz)).attr('height', sz).attr('rx', 1);
  }
  const note = s.attn === 'mla' ? 'one compressed latent per token'
    : s.attn === 'gqa' ? (s.q && s.kv ? `${s.q} query heads, ${s.kv} KV heads` : 'query heads share grouped KV heads')
      : s.attn === 'mqa' ? 'all query heads share one KV head' : 'one KV head per query head';
  b.append('text').attr('class', 'sub').attr('x', W / 2).attr('y', 51).text(note);
}

let markX = W + 6; // footnote marks sit right of the box; further out when a dashed inner frame runs there

function drawRow(g, d, mark) {
  g.selectAll('*').remove();
  g.classed('changed', !!mark);
  if (d.kind === 'pair') {
    const bw = (W - 8) / 2, s = d.s;
    const two = d.pair ?? [['Attention', String(s.attn || '').toUpperCase(), 'f-attn'], ['Feed Forward', FFN_SUB[s.ffn] || s.ffn, 'f-ffn']];
    two.map(([lab, sub, cls], i) => [lab, sub, cls, i ? bw + 8 : 0]).forEach(([lab, sub, cls, x]) => {
      const b = g.append('g').attr('class', 'bx').attr('transform', `translate(${x},0)`);
      b.append('rect').attr('width', bw).attr('height', d.h).attr('class', cls);
      b.append('text').attr('x', bw / 2).attr('y', 22).style('font-size', '13.5px').text(lab);
      b.append('text').attr('class', 'sub').attr('x', bw / 2).attr('y', 42).text(sub);
    });
    if (s.ropeTag) tag(g, s.ropeTag, 'f-embed', 8);
    fnMark(g, mark, markX, 4);
    return;
  }
  const b = g.append('g').attr('class', 'bx');
  const cls = { norm: 'f-norm', attn: 'f-attn', ffn: 'f-ffn', lin: 'f-attn hatch' }[d.kind];
  b.append('rect').attr('width', W).attr('height', d.h).attr('class', cls);
  if (d.kind === 'norm') b.append('text').attr('x', W / 2).attr('y', d.h / 2).text(d.label);
  if (d.kind === 'lin') {
    b.append('text').attr('x', W / 2).attr('y', 18).style('font-size', d.label.length > 24 ? '13.5px' : null).text(d.label);
    b.append('text').attr('class', 'sub').attr('x', W / 2).attr('y', 36).text(d.sub);
  }
  if (d.kind === 'attn') {
    const s = d.s, lab = attnLabel(d), dy = d.cross ? 0 : attnTagTop(s);
    const inner = b.append('g').attr('transform', dy ? `translate(0,${dy})` : null);
    inner.append('text').attr('x', W / 2).attr('y', 15).style('font-size', lab.length > 24 ? '13.5px' : null).text(lab);
    heads(inner, d.cross ? { attn: 'mha' } : s);
    if (!d.cross) {
      for (const t of attnTags(s)) tag(g, t.text, t.cls, t.x, t.edge === 'top' ? -10 : d.h - 9, t.side);
    }
  }
  if (d.kind === 'ffn') {
    const s = d.s;
    if (s.ffn === 'moe') {
      b.append('text').attr('x', W / 2).attr('y', 15).text('Mixture of Experts');
      const n = 12, ew = 11, gp = 3, extra = s.shared ? ew + 10 : 0, x0 = (W - (n * ew + (n - 1) * gp) - extra) / 2;
      if (s.shared) b.append('rect').attr('class', 'expert shared').attr('x', x0).attr('y', 26).attr('width', ew).attr('height', 14).attr('rx', 2);
      for (let i = 0; i < n; i++) b.append('rect').attr('class', i === 2 || i === 7 ? 'expert on' : 'expert').attr('x', x0 + extra + i * (ew + gp)).attr('y', 26).attr('width', ew).attr('height', 14).attr('rx', 2);
      if (s.moe) b.append('text').attr('class', 'sub').attr('x', W / 2).attr('y', 54).text(s.moe);
      if (s.moeNote) b.append('text').attr('class', 'sub').attr('x', W / 2).attr('y', 68).text(s.moeNote);
    } else {
      b.append('text').attr('x', W / 2).attr('y', 16).text('Feed Forward');
      b.append('text').attr('class', 'sub').attr('x', W / 2).attr('y', 32).text(FFN_SUB[s.ffn] || s.ffn || 'unknown');
    }
  }
  fnMark(g, mark, markX, 4);
}

let last = null;

/** Draws Figure 1 into svgEl. Returns {setYear, render(state), state()}. */
export function mountFigure(svgEl, reference, { onYear, markerId = 'arr', fit = false } = {}) {
  const svg = select(svgEl);
  svg.selectAll(':scope > :not(title):not(desc)').remove();
  const defs = svg.append('defs');
  defs.append('marker').attr('id', markerId).attr('viewBox', '0 0 10 10').attr('refX', 9).attr('refY', 5)
    .attr('markerWidth', 7).attr('markerHeight', 7).attr('orient', 'auto-start-reverse')
    .append('path').attr('d', 'M0,0 L10,5 L0,10 z').attr('class', 'wire-arrow');
  const gWire = svg.append('g'), gFrame = svg.append('g'), gRes = svg.append('g'), gBox = svg.append('g'), gTop = svg.append('g'), gBottom = svg.append('g');
  let current = null, currentState = null;

  function render(st) {
    const reduce = reduced();
    const DUR = reduce ? 0 : 420;
    const s = st.fig;
    const t = { enc: st.rows.enc.map((r) => ({ ...r })), dec: st.rows.dec.map((r) => ({ ...r })) };
    for (const r of t.enc.concat(t.dec)) if (r.kind === 'attn' && !r.cross) r.h += attnTagGrow(r.s);
    const decCx = s.encdec ? 410 : 300, encCx = 150;
    const decTop = stack(t.dec, decCx);
    const encTop = t.enc.length ? stack(t.enc, encCx) : FB;
    const all = t.enc.concat(t.dec);
    const T = reduce ? null : svg.transition().duration(DUR).ease(easeCubicInOut);
    const tr = (sel) => (reduce ? sel : sel.transition(T));
    const later = (fn) => (reduce ? fn() : requestAnimationFrame(fn)); // let entering rows paint once before they move
    const exitNow = (sel) => (reduce ? sel.remove() : sel.transition(T).style('opacity', 0).remove());
    const exitLater = (sel) => (reduce ? sel.remove() : sel.style('opacity', 0).transition().delay(DUR).remove());
    const marks = new Map(Object.entries(st.marks));

    // labels on the left are end-anchored 6px outside the frame, on the right start 8px outside it
    const top = st.inner && t.dec.find((r) => r.key === st.inner.top);
    const wide = top ? 8 : 0; // room on the right for the marks between the dashed inner frame and the outer one
    markX = W + 6 + (top ? 8 : 0);
    const frames = [{ key: 'dec', x: decCx - W / 2 - 18, y: decTop, w: W + 36 + wide, h: FB - decTop, nx: decCx + W / 2 + 26 + wide, label: s.nLabel || 'N×', anchor: 'start' }];
    if (s.encdec) frames.push({ key: 'enc', x: encCx - W / 2 - 18, y: encTop, w: W + 36, h: FB - encTop, nx: encCx - W / 2 - 24, label: 'N×', anchor: 'end' });
    if (top) frames.push({ key: 'inner', x: decCx - W / 2 - 10, y: top.y - 8, w: W + 20, h: FB - PAD + 8 - (top.y - 8), nx: decCx - W / 2 - 24, label: st.inner.label, inner: true, anchor: 'end' });
    const fr = gFrame.selectAll('g.fr').data(frames, (d) => d.key);
    fr.interrupt();
    const frIn = fr.enter().append('g').attr('class', 'fr').style('opacity', 0);
    frIn.append('rect'); frIn.append('text').attr('class', 'lbl-n');
    const frAll = frIn.merge(fr);
    frAll.select('rect').attr('class', (d) => (d.inner ? 'frame inner' : 'frame'));
    tr(frAll).style('opacity', 1).select('rect').attr('x', (d) => d.x).attr('y', (d) => d.y).attr('width', (d) => d.w).attr('height', (d) => d.h);
    tr(frAll.select('text').text((d) => d.label).style('text-anchor', (d) => d.anchor)).attr('x', (d) => d.nx).attr('y', (d) => d.y + (d.inner ? 22 : d.h / 2));
    exitNow(fr.exit());

    const bx = gBox.selectAll('g.row').data(all, (d) => d.key);
    bx.interrupt(); // cancel a queued exit removal for keys that came back
    const bIn = bx.enter().append('g').attr('class', 'row morph').attr('data-key', (d) => d.key).style('opacity', 0).style('transform', (d) => tf(d.x, d.y));
    const bAll = bIn.merge(bx);
    later(() => bAll.style('opacity', 1).style('transform', (d) => tf(d.x, d.y)));
    bAll.each(function (d) { drawRow(select(this), d, marks.get(d.key)); });
    exitLater(bx.exit());

    const wires = [{ key: 'dec', x: decCx, y1: FB + 94, y2: decTop - 92 }];
    if (s.encdec) wires.push({ key: 'enc', x: encCx, y1: FB + 94, y2: encTop });
    const wi = gWire.selectAll('line.wire').data(wires, (d) => d.key);
    wi.interrupt();
    tr(wi.enter().append('line').attr('class', 'wire').attr('x1', (d) => d.x).attr('x2', (d) => d.x).attr('y1', (d) => d.y1).attr('y2', (d) => d.y1).merge(wi))
      .style('opacity', 1).attr('x1', (d) => d.x).attr('x2', (d) => d.x).attr('y1', (d) => d.y1).attr('y2', (d) => d.y2);
    exitNow(wi.exit());
    const crossRow = t.dec.find((r) => r.key === 'd-cross');
    const cw = gWire.selectAll('path.cross').data(crossRow ? [crossRow] : []);
    cw.enter().append('path').attr('class', 'wire cross').attr('marker-end', `url(#${markerId})`).merge(cw)
      .attr('d', (r) => `M${encCx},${encTop} V${encTop - 26} H${(encCx + decCx) / 2} V${r.y + r.h / 2} H${r.x - 2}`);
    cw.exit().remove();

    const res = [], adds = [];
    [t.enc, t.dec].forEach((tw) => tw.forEach((r, i) => {
      if (r.kind === 'norm') return;
      if (s.norm === 'post') { const nt = tw[i + 1]; if (nt) res.push({ key: r.key, d: `M${r.cx},${r.y + r.h + 7} H${r.x - 12} V${nt.y + nt.h / 2} H${nt.x - 2}` }); }
      else {
        // the skip starts under the norm below (pre, sandwich) or under the sublayer itself (post-sublayer)
        // and lands above the sublayer, or above its output norm when it has one
        const nb = tw[i - 1], up = tw[i + 1];
        const from = nb && nb.kind === 'norm' && !nb.post ? nb : r, to = up && up.post ? up : r;
        const y2 = to.y - 8;
        res.push({ key: r.key, d: `M${r.cx},${from.y + from.h + 7} H${r.x - 12} V${y2} H${r.cx - 8}` });
        adds.push({ key: r.key, x: r.cx, y: y2 });
      }
    }));
    const rp = gRes.selectAll('path.res').data(res, (d) => d.key);
    rp.interrupt();
    tr(rp.enter().append('path').attr('class', 'wire res').attr('marker-end', `url(#${markerId})`).style('opacity', 0).attr('d', (d) => d.d).merge(rp))
      .style('opacity', 1).attr('d', (d) => d.d);
    exitNow(rp.exit());
    const ad = gRes.selectAll('g.add').data(adds, (d) => d.key);
    ad.interrupt();
    const adIn = ad.enter().append('g').attr('class', 'add morph').style('opacity', 0).style('transform', (d) => tf(d.x, d.y));
    adIn.append('circle').attr('r', 6); adIn.append('path').attr('d', 'M-3.5,0 H3.5 M0,-3.5 V3.5');
    const adAll = adIn.merge(ad);
    later(() => adAll.style('opacity', 1).style('transform', (d) => tf(d.x, d.y)));
    exitLater(ad.exit());

    const minY = Math.min(0, decTop - 156);
    // fit (spec sheets): crop to the drawing, with the same width for every decoder-only model so two
    // sheets side by side share a scale; the home hero keeps the fixed 560-wide frame
    const [vx, vw] = !fit || s.encdec ? [0, 560] : st.mtp ? [40, 440] : [130, 360];
    const vy = fit ? decTop - 156 : minY, vh = fit ? FB + 136 - vy : 900 - minY;
    tr(svg).attr('viewBox', `${vx} ${vy} ${vw} ${vh}`);
    drawTop(st, decCx, decTop, marks, later, exitLater);
    drawBottom(s, encCx, decCx, marks, later, exitLater);
    currentState = st;
  }

  function drawTop(st, decCx, decTop, marks, later, exitLater) {
    const items = [
      { key: 'lin', cls: 'f-linear', label: 'Linear', x: decCx - W / 2, y: decTop - 70, w: W },
      { key: 'soft', cls: 'f-softmax', label: 'Softmax', x: decCx - W / 2, y: decTop - 118, w: W },
      { key: 'out', label: 'Output probabilities', x: decCx - W / 2, y: decTop - 136, w: W },
    ];
    if (st.mtp) items.push({ key: 'mtp', cls: 'f-linear', label: st.mtp.name, sub: st.mtp.sub, x: decCx - W / 2 - 150, y: decTop - 76, w: 132 });
    const g = gTop.selectAll('g.top').data(items, (d) => d.key);
    g.interrupt();
    const gi = g.enter().append('g').attr('class', 'top morph').attr('data-key', (d) => d.key).style('opacity', 0).style('transform', (d) => tf(d.x, d.y));
    gi.each(function (d) {
      const e = select(this);
      if (d.cls) {
        const b = e.append('g').attr('class', 'bx');
        b.append('rect').attr('width', d.w).attr('height', d.sub ? 42 : 30).attr('class', d.cls);
        b.append('text').attr('x', d.w / 2).attr('y', d.sub ? 14 : 15).text(d.label);
        if (d.sub) b.append('text').attr('class', 'sub').attr('x', d.w / 2).attr('y', 31).text(d.sub);
      } else e.append('text').attr('class', 'lbl').attr('x', d.w / 2).attr('y', 0).text(d.label);
    });
    const ga = gi.merge(g);
    ga.select('.bx > text:not(.sub)').text((d) => d.label); // a kept key (mtp) may change model
    ga.select('.bx > text.sub').text((d) => d.sub);
    later(() => ga.style('opacity', 1).style('transform', (d) => tf(d.x, d.y)));
    ga.each(function (d) { fnMark(select(this), marks.get(d.key), d.w + 6, 4); });
    exitLater(g.exit());
  }

  function drawBottom(s, encCx, decCx, marks, later, exitLater) {
    const items = [{ key: 'd-emb', cx: decCx, label: s.encdec ? 'Output Embedding' : 'Token Embedding', inLabel: s.encdec ? 'Outputs (shifted right)' : 'Tokens' }];
    if (s.encdec) items.push({ key: 'e-emb', cx: encCx, label: 'Input Embedding', inLabel: 'Inputs' });
    const g = gBottom.selectAll('g.emb').data(items, (d) => d.key);
    g.interrupt();
    const gi = g.enter().append('g').attr('class', 'emb morph').attr('data-key', (d) => d.key).style('opacity', 0).style('transform', (d) => tf(d.cx - W / 2, FB + 62));
    const b = gi.append('g').attr('class', 'bx');
    b.append('rect').attr('width', W).attr('height', 32).attr('class', 'f-embed');
    b.append('text').attr('class', 'main').attr('x', W / 2).attr('y', 16);
    gi.append('text').attr('class', 'lbl in').attr('x', W / 2).attr('y', 56);
    const pe = gi.append('g').attr('class', 'pe morph');
    pe.append('circle').attr('cx', W / 2).attr('cy', -30).attr('r', 12);
    pe.append('path').attr('d', `M${W / 2 - 8},-30 q4,-9 8,0 t8,0`);
    pe.append('text').attr('class', 'pe-l').attr('x', W / 2 - 22).attr('y', -26).style('text-anchor', 'end');
    const ga = gi.merge(g);
    later(() => ga.style('opacity', 1).style('transform', (d) => tf(d.cx - W / 2, FB + 62)));
    ga.select('text.main').text((d) => d.label);
    ga.select('text.in').text((d) => d.inLabel);
    const additive = s.pos === 'sinusoid' || s.pos === 'learned'; // added to the embedding; RoPE, ALiBi, biases and NoPE are not
    ga.select('g.pe').style('opacity', additive ? 1 : 0).style('transform', additive ? 'translateY(0px)' : 'translateY(10px)');
    ga.select('text.pe-l').text(s.pos === 'sinusoid' ? 'Positional Encoding' : 'Learned positions');
    ga.each(function (d) {
      const e = select(this);
      fnMark(e, d.key === 'd-emb' ? marks.get('emb') : null, W + 6, 4);
      fnMark(e.select('g.pe'), marks.get('pe'), W / 2 + 18, -38);
    });
    exitLater(g.exit());
  }

  const years = reference.map((r) => r.year);
  const lo = Math.min(...years), hi = Math.max(...years);
  function setYear(y) {
    y = Math.max(lo, Math.min(hi, Math.round(y)));
    if (y === current) return currentState;
    const st = stateFor(reference, y);
    if (!st) return currentState;
    current = y;
    render(st);
    if (onYear) onYear(st);
    return st;
  }

  const ctl = { setYear, render, state: () => currentState, range: [lo, hi] };
  last = ctl;
  return ctl;
}

/** Sets the year on the most recently mounted figure. */
export function setYear(year) { return last ? last.setYear(year) : null; }
