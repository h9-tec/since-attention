// Figure 1, redrawn from a state object (see state.js). Port of the approved spike hero.js.
// Kept from the spike review: queued exits are interrupted when a key comes back (fast scrub keeps
// every row), DeepSeek-V3 draws its 58 MoE layers with the 3 dense ones noted, and under reduced
// motion every change is applied synchronously with no transition.
import { select, easeCubicInOut } from 'd3';
import 'd3-transition'; // side effect: selection.transition (the d3 bundle's sideEffects:false drops it)
import { stateFor } from './state.js';

// Geometry (SVG user units). The hero's viewBox is a fixed 450 wide, so on a 390px phone the figure
// draws at about 0.87 scale: box labels (18u) render near 16px, mono sub-labels (15u) near 13px.
// W (box width) is 150 for the side-by-side encoder-decoder and 166 for a decoder-only block, which
// has the frame to itself; render() sets it before laying out a state.
let W = 166, IN = W - 14; // IN: text measure inside a full-width box
const setW = (w) => { W = w; IN = w - 14; };
// Phones (the home hero at 40rem or less) draw one tower at 1:1 scale: the viewBox is as wide as the
// SVG's own pixel width, so every label renders at its CSS size. The head-glyph and expert-cell rows
// and their mono sub-labels are left out there (the year's facts and changes are listed as text).
let PHONE = false;
const GAP = 18, PAD = 16, FB = 700; // FB: frame bottom
const VW = 460; // hero viewBox width: the 2017 encoder-decoder fits it edge to edge
const FS = 18, FS_SUB = 15, FS_TAG = 15, LH = 20, LH_SUB = 16.5; // label, mono sub-label, tag pill sizes
const FFN_SUB = { relu: 'ReLU', gelu: 'GELU', swiglu: 'SwiGLU' };
const tf = (x, y) => `translate(${x}px, ${y}px)`;
const reduced = () => typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;

// Text width: measured with the page's own fonts when a canvas exists, else a per-character estimate.
let ctx2d;
function textW(t, size, mono) {
  if (ctx2d === undefined) ctx2d = typeof document !== 'undefined' ? document.createElement('canvas').getContext?.('2d') ?? null : null;
  if (ctx2d) {
    ctx2d.font = `${size}px ${mono ? '"Computer Modern Typewriter", ui-monospace, monospace' : '"STIX Two Text", Georgia, serif'}`;
    return ctx2d.measureText(t).width;
  }
  return t.length * size * (mono ? 0.525 : 0.5);
}
// Greedy word wrap into lines no wider than maxW (a single long word keeps its own line).
function wrap(text, size, mono, maxW) {
  const words = String(text ?? '').split(/\s+/).filter(Boolean);
  const out = [];
  for (const w of words) {
    const cur = out.length ? `${out[out.length - 1]} ${w}` : null;
    if (cur && textW(cur, size, mono) <= maxW) out[out.length - 1] = cur; else out.push(w);
  }
  return out.length ? out : [''];
}
// Draws wrapped text as one <text> of tspans centred on x; y is the first line's centre. A hidden
// tspan holds the space between lines, so the element's textContent still reads as the full phrase.
function lines(g, text, { x, y, size = FS, mono = false, cls = null, maxW, lh, anchor = null, nowrap = false }) {
  const ls = nowrap ? [String(text ?? '')] : wrap(text, size, mono, maxW);
  const widest = Math.max(...ls.map((l) => textW(l, size, mono)));
  const fs = widest > maxW ? Math.floor((size * maxW) / widest * 10) / 10 : null; // shrink a lone long word to fit
  const t = g.append('text').attr('class', cls).attr('x', x).attr('y', y);
  if (fs) t.style('font-size', `${fs}px`);
  if (anchor) t.style('text-anchor', anchor);
  ls.forEach((l, i) => {
    if (i) t.append('tspan').attr('class', 'sp').style('display', 'none').text(' ');
    t.append('tspan').attr('x', x).attr('y', y + i * (lh ?? (mono ? LH_SUB : LH))).text(l);
  });
  return ls.length;
}
const nLines = (text, size, mono, maxW) => wrap(text, size, mono, maxW).length;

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

function headsNote(s) {
  return s.attn === 'mla' ? 'one compressed latent per token'
    : s.attn === 'gqa' ? (s.q && s.kv ? `${s.q} query heads, ${s.kv} KV heads` : 'query heads share grouped KV heads')
      : s.attn === 'mqa' ? 'all query heads share one KV head' : 'one KV head per query head';
}

function fnMark(g, n, x, y) {
  g.selectAll(':scope > text.fn').data(n ? [n] : []).join('text').attr('class', 'fn').attr('x', x).attr('y', y).text((d) => d);
}

const tagW = (text) => textW(text, FS_TAG, true) + 14;
const TAG_H = 24;

// The tags on an attention box: positions on the left, the rest packed from the right along the top
// edge. A right tag that would run into the left one wraps to the bottom edge (packed from the right
// again), and the box grows by TAG_WRAP so the tab clears the head-sharing note.
const TAG_WRAP = 16;
export function attnTags(s) {
  const out = [];
  const left = s.ropeTag ? { text: s.ropeTag, cls: 'f-embed', x: 6, edge: 'top', side: 'L' } : null;
  if (left) out.push(left);
  const stop = left ? 6 + tagW(left.text) + 4 : 6;
  let topX = W - 6, botX = W - 6;
  for (const [on, text, cls] of [[s.qk, 'QK-norm', 'f-norm'], [s.tag, s.tag, 'f-linear'], [s.gated, 'output gate', 'f-softmax']]) {
    if (!on) continue;
    const w = tagW(text);
    if (topX - w >= stop) { out.push({ text, cls, x: topX - w, edge: 'top', side: 'R' }); topX -= w + 4; } else { out.push({ text, cls, x: botX - w, edge: 'bottom', side: 'R' }); botX -= w + 4; }
  }
  return out;
}
// a top-edge tag pushes the box's contents down by TAG_TOP so the pill clears the title
const TAG_TOP = 10;
export const attnTagTop = (s) => (attnTags(s).some((t) => t.edge === 'top') ? TAG_TOP : 0);
export const attnTagGrow = (s) => (attnTags(s).some((t) => t.edge === 'bottom') ? TAG_WRAP : 0) + attnTagTop(s);

function tag(g, text, cls, x, y = -TAG_H / 2, side = x == null ? 'R' : 'L') {
  const w = tagW(text);
  const gg = g.append('g').attr('class', `bx tag${side}`).attr('data-w', w).attr('transform', `translate(${x},${y})`);
  gg.append('rect').attr('width', w).attr('height', TAG_H).attr('class', cls).style('rx', TAG_H / 2);
  gg.append('text').attr('class', 'sub tag-t').attr('x', w / 2).attr('y', TAG_H / 2).text(text);
}

// Vertical layout of each row kind, shared by the height pass and the drawing pass.
const pairW = () => (W - 6) / 2;
function layout(d) {
  const PAIR_W = pairW();
  if (d.kind === 'norm') return { h: 34 };
  if (d.kind === 'pair') {
    const s = d.s;
    const two = d.pair ?? [['Attention', String(s.attn || '').toUpperCase(), 'f-attn'], ['Feed Forward', FFN_SUB[s.ffn] || s.ffn, 'f-ffn']];
    const tl = Math.max(...two.map(([lab]) => nLines(lab, FS, false, PAIR_W - 8)));
    const sl = Math.max(...two.map(([, sub]) => nLines(sub, FS_SUB, true, PAIR_W - 8)));
    const subY = 19 + LH * (tl - 1) + 21;
    return { two, subY, h: subY + LH_SUB * (sl - 1) + 15 };
  }
  if (d.kind === 'lin') {
    const tl = nLines(d.label, FS, false, IN), sl = nLines(d.sub, FS_SUB, true, IN);
    const subY = 19 + LH * (tl - 1) + 21;
    return { subY, h: subY + LH_SUB * (sl - 1) + 15 };
  }
  if (d.kind === 'attn') {
    const s = d.cross ? { attn: 'mha' } : d.s;
    const lab = attnLabel(d), note = headsNote(s);
    const tl = nLines(lab, FS, false, IN), nl = nLines(note, FS_SUB, true, IN);
    if (PHONE) return { lab, note, s, h: 19 + LH * (tl - 1) + 19 };
    const headsY = 19 + LH * (tl - 1) + 14, noteY = headsY + 16 + 15;
    return { lab, note, s, headsY, noteY, h: noteY + LH_SUB * (nl - 1) + 15 };
  }
  if (d.kind === 'ffn') {
    const s = d.s;
    if (s.ffn === 'moe') {
      const tl = nLines('Mixture of Experts', FS, false, IN);
      if (PHONE) return { exY: 0, subs: [], h: 19 + LH * (tl - 1) + 19 };
      const exY = 19 + LH * (tl - 1) + 13;
      let y = exY + 14 + 16;
      const subs = [s.moe, s.moeNote].filter(Boolean).map((t) => { const r = { t, y }; y += LH_SUB * nLines(t, FS_SUB, true, IN); return r; });
      return { exY, subs, h: (subs.length ? y - LH_SUB : exY + 14) + 15 };
    }
    const sub = FFN_SUB[s.ffn] || s.ffn || 'unknown';
    const subY = 19 + 21;
    return { sub, subY, h: subY + LH_SUB * (nLines(sub, FS_SUB, true, IN) - 1) + 15 };
  }
  return { h: d.h };
}

function heads(b, s, y) {
  // top row: query heads; bottom row: the key/value heads they read, drawn under the queries that share them
  const Q = 16, step = 8, sz = 5.5, x0 = (W - Q * step + (step - sz)) / 2;
  for (let i = 0; i < Q; i++) b.append('rect').attr('class', 'head-q').attr('x', x0 + i * step).attr('y', y).attr('width', sz).attr('height', sz).attr('rx', 1);
  let groups = Q;
  if (s.attn === 'mqa' || s.attn === 'mla') groups = 1;
  if (s.attn === 'gqa' && s.q && s.kv) groups = Math.max(1, Math.round(Q / (s.q / s.kv)));
  const gw = Q / groups;
  for (let gi = 0; gi < groups; gi++) {
    b.append('rect').attr('class', s.attn === 'mla' ? 'head-kv latent' : 'head-kv')
      .attr('x', x0 + gi * gw * step).attr('y', y + 10).attr('width', gw * step - (step - sz)).attr('height', sz).attr('rx', 1);
  }
}

let markX = W + 5; // footnote marks sit right of the box; further out when a dashed inner frame runs there

function drawRow(g, d, mark) {
  g.selectAll('*').remove();
  g.classed('changed', !!mark);
  const L = layout(d), PAIR_W = pairW();
  if (d.kind === 'pair') {
    const s = d.s;
    L.two.map(([lab, sub, cls], i) => [lab, sub, cls, i ? PAIR_W + 6 : 0]).forEach(([lab, sub, cls, x]) => {
      const b = g.append('g').attr('class', 'bx').attr('transform', `translate(${x},0)`);
      b.append('rect').attr('width', PAIR_W).attr('height', d.h).attr('class', cls);
      lines(b, lab, { x: PAIR_W / 2, y: 19, maxW: PAIR_W - 8 });
      lines(b, sub, { x: PAIR_W / 2, y: L.subY, mono: true, size: FS_SUB, cls: 'sub', maxW: PAIR_W - 8 });
    });
    if (s.ropeTag) tag(g, s.ropeTag, 'f-embed', 6);
    fnMark(g, mark, markX, 4);
    return;
  }
  const b = g.append('g').attr('class', 'bx');
  const cls = { norm: 'f-norm', attn: 'f-attn', ffn: 'f-ffn', lin: 'f-attn hatch' }[d.kind];
  b.append('rect').attr('width', W).attr('height', d.h).attr('class', cls);
  if (d.kind === 'norm') b.append('text').attr('x', W / 2).attr('y', d.h / 2).text(d.label);
  if (d.kind === 'lin') {
    lines(b, d.label, { x: W / 2, y: 19, maxW: IN });
    lines(b, d.sub, { x: W / 2, y: L.subY, mono: true, size: FS_SUB, cls: 'sub', maxW: IN });
  }
  if (d.kind === 'attn') {
    const s = d.s, dy = d.cross ? 0 : attnTagTop(s);
    const inner = b.append('g').attr('transform', dy ? `translate(0,${dy})` : null);
    lines(inner, L.lab, { x: W / 2, y: 19, maxW: IN });
    if (!PHONE) {
      heads(inner, L.s, L.headsY);
      lines(inner, L.note, { x: W / 2, y: L.noteY, mono: true, size: FS_SUB, cls: 'sub', maxW: IN });
    }
    if (!d.cross) {
      for (const t of attnTags(s)) tag(g, t.text, t.cls, t.x, t.edge === 'top' ? -TAG_H / 2 : d.h - TAG_H / 2, t.side);
    }
  }
  if (d.kind === 'ffn') {
    const s = d.s;
    if (s.ffn === 'moe') {
      lines(b, 'Mixture of Experts', { x: W / 2, y: 19, maxW: IN });
      if (PHONE) { fnMark(g, mark, markX, 4); return; }
      const n = 12, ew = 8.5, gp = 2.5, extra = s.shared ? ew + 6 : 0, x0 = (W - (n * ew + (n - 1) * gp) - extra) / 2;
      if (s.shared) b.append('rect').attr('class', 'expert shared').attr('x', x0).attr('y', L.exY).attr('width', ew).attr('height', 14).attr('rx', 2);
      for (let i = 0; i < n; i++) b.append('rect').attr('class', i === 2 || i === 7 ? 'expert on' : 'expert').attr('x', x0 + extra + i * (ew + gp)).attr('y', L.exY).attr('width', ew).attr('height', 14).attr('rx', 2);
      for (const t of L.subs) lines(b, t.t, { x: W / 2, y: t.y, mono: true, size: FS_SUB, cls: 'sub', maxW: IN });
    } else {
      lines(b, 'Feed Forward', { x: W / 2, y: 19, maxW: IN });
      lines(b, L.sub, { x: W / 2, y: L.subY, mono: true, size: FS_SUB, cls: 'sub', maxW: IN });
    }
  }
  fnMark(g, mark, markX, 4);
}

let last = null;

/** Draws Figure 1 into svgEl. Returns {setYear, render(state), state()}. */
export function mountFigure(svgEl, reference, { onYear, markerId = 'arr', fit = false, phone = null } = {}) {
  const svg = select(svgEl);
  svg.selectAll(':scope > :not(title):not(desc)').remove();
  const defs = svg.append('defs');
  defs.append('marker').attr('id', markerId).attr('viewBox', '0 0 10 10').attr('refX', 9).attr('refY', 5)
    .attr('markerWidth', 7).attr('markerHeight', 7).attr('orient', 'auto-start-reverse')
    .append('path').attr('d', 'M0,0 L10,5 L0,10 z').attr('class', 'wire-arrow');
  const gWire = svg.append('g'), gFrame = svg.append('g'), gRes = svg.append('g'), gBox = svg.append('g'), gTop = svg.append('g'), gBottom = svg.append('g');
  let current = null, currentState = null, tower = 'dec';

  // Phone geometry: viewBox width = the SVG's pixel width (1:1), the box as wide as the room left
  // once the residual wires, frame, N× label and (DeepSeek-V3) the MTP module have theirs.
  function phoneLayout(st) {
    const vw = Math.max(280, Math.round(svgEl.getBoundingClientRect().width || 360));
    const nLab = (tower === 'enc' && st.fig.encdec ? 'N×' : st.fig.nLabel) || 'N×';
    const right = 18 + (st.inner ? 8 : 0) + 22 + textW(nLab, 20, false) + 10;
    let left = 34;
    if (st.inner) left = Math.max(left, 23 + textW(st.inner.label, 20, false) + 10);
    if (st.mtp && tower !== 'enc') left = Math.max(left, 18 + 8 + 110 + 10);
    const room = vw - left - right;
    const w = Math.max(150, Math.min(280, room));
    const cx = left + Math.max(0, room - w) / 2 + w / 2;
    return { vw, W: w, cx };
  }

  function render(st) {
    const reduce = reduced();
    const DUR = reduce ? 0 : 420;
    const s = st.fig;
    PHONE = !fit && !!phone?.();
    const encView = PHONE && s.encdec && tower === 'enc'; // phones show one tower: the encoder only on request
    const t = { enc: st.rows.enc.map((r) => ({ ...r })), dec: st.rows.dec.map((r) => ({ ...r })) };
    if (PHONE) { t.dec = encView ? t.enc : t.dec; t.enc = []; }
    const pw = PHONE ? phoneLayout(st) : null;
    setW(pw ? pw.W : s.encdec ? 150 : 166);
    for (const r of t.enc.concat(t.dec)) { r.h = layout(r).h; if (r.kind === 'attn' && !r.cross) r.h += attnTagGrow(r.s); }
    // encoder and decoder frames 14 apart; a decoder-only block sits in the middle of the 460 frame
    const encCx = 131, decCx = pw ? pw.cx : s.encdec ? encCx + W + 36 + 14 : VW / 2;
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
    markX = W + 5 + (top ? 8 : 0);
    const frames = [{ key: 'dec', x: decCx - W / 2 - 18, y: decTop, w: W + 36 + wide, h: FB - decTop, nx: decCx + W / 2 + 22 + wide, label: (encView ? 'N×' : s.nLabel) || 'N×', anchor: 'start' }];
    if (s.encdec && !PHONE) frames.push({ key: 'enc', x: encCx - W / 2 - 18, y: encTop, w: W + 36, h: FB - encTop, nx: encCx - W / 2 - 22, label: 'N×', anchor: 'end' });
    if (top) frames.push({ key: 'inner', x: decCx - W / 2 - 10, y: top.y - 8, w: W + 20, h: FB - PAD + 8 - (top.y - 8), nx: decCx - W / 2 - 23, label: st.inner.label, inner: true, anchor: 'end' });
    const fr = gFrame.selectAll('g.fr').data(frames, (d) => d.key);
    fr.interrupt();
    const frIn = fr.enter().append('g').attr('class', 'fr').style('opacity', 0);
    frIn.append('rect'); frIn.append('text').attr('class', 'lbl-n');
    const frAll = frIn.merge(fr);
    frAll.select('rect').attr('class', (d) => (d.inner ? 'frame inner' : 'frame'));
    tr(frAll).style('opacity', 1).select('rect').attr('x', (d) => d.x).attr('y', (d) => d.y).attr('width', (d) => d.w).attr('height', (d) => d.h);
    tr(frAll.select('text').text((d) => d.label).style('text-anchor', (d) => d.anchor)).attr('x', (d) => d.nx).attr('y', (d) => d.y + (d.inner ? 26 : d.h / 2));
    exitNow(fr.exit());

    const bx = gBox.selectAll('g.row').data(all, (d) => d.key);
    bx.interrupt(); // cancel a queued exit removal for keys that came back
    const bIn = bx.enter().append('g').attr('class', 'row morph').attr('data-key', (d) => d.key).style('opacity', 0).style('transform', (d) => tf(d.x, d.y));
    const bAll = bIn.merge(bx);
    later(() => bAll.style('opacity', 1).style('transform', (d) => tf(d.x, d.y)));
    bAll.each(function (d) { drawRow(select(this), d, marks.get(d.key)); });
    exitLater(bx.exit());

    const wires = [{ key: 'dec', x: decCx, y1: FB + 74, y2: encView ? decTop - 34 : decTop - 99 }];
    if (s.encdec && !PHONE) wires.push({ key: 'enc', x: encCx, y1: FB + 74, y2: encTop });
    const wi = gWire.selectAll('line.wire').data(wires, (d) => d.key);
    wi.interrupt();
    tr(wi.enter().append('line').attr('class', 'wire').attr('x1', (d) => d.x).attr('x2', (d) => d.x).attr('y1', (d) => d.y1).attr('y2', (d) => d.y1).merge(wi))
      .style('opacity', 1).attr('x1', (d) => d.x).attr('x2', (d) => d.x).attr('y1', (d) => d.y1).attr('y2', (d) => d.y2);
    exitNow(wi.exit());
    const crossRow = PHONE ? null : t.dec.find((r) => r.key === 'd-cross');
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
    adIn.append('circle').attr('r', 7); adIn.append('path').attr('d', 'M-4,0 H4 M0,-4 V4');
    const adAll = adIn.merge(ad);
    later(() => adAll.style('opacity', 1).style('transform', (d) => tf(d.x, d.y)));
    exitLater(ad.exit());

    // fit (spec sheets): crop to the drawing, with the same width for every decoder-only model so two
    // sheets side by side share a scale. The home hero keeps the fixed 450-wide frame; on wide screens
    // (height-bound) its top stays at 0 for short blocks so scrubbing the year keeps one scale, on
    // phones (width-bound) it crops to the drawing so no empty band sits above a short block.
    const [vx, vw] = pw ? [0, pw.vw] : !fit || s.encdec ? [0, VW] : st.mtp ? [decCx - 222, 370] : [decCx - 140, 290];
    const tall = !PHONE && !fit && typeof matchMedia === 'function' && matchMedia('(min-width: 60.01rem)').matches;
    const vy = tall ? Math.min(0, decTop - 148) : decTop - (encView ? 70 : 148), vh = FB + 126 - vy;
    svgEl.style.setProperty('--vw', String(vw));
    tr(svg).attr('viewBox', `${vx} ${vy} ${vw} ${vh}`);
    drawTop(st, decCx, decTop, marks, later, exitLater, encView);
    drawBottom(s, encCx, decCx, marks, later, exitLater, encView);
    currentState = st;
  }

  function drawTop(st, decCx, decTop, marks, later, exitLater, encView) {
    const items = encView ? [{ key: 'to-dec', label: 'to the decoder', x: decCx - W / 2, y: decTop - 44, w: W }] : [
      { key: 'lin', cls: 'f-linear', label: 'Linear', x: decCx - W / 2, y: decTop - 66, w: W },
      { key: 'soft', cls: 'f-softmax', label: 'Softmax', x: decCx - W / 2, y: decTop - 116, w: W },
      { key: 'out', label: 'Output probabilities', x: decCx - W / 2, y: decTop - 130, w: W },
    ];
    if (st.mtp && !encView) items.push({ key: 'mtp', cls: 'f-linear', label: st.mtp.name, sub: st.mtp.sub, x: decCx - W / 2 - 18 - 8 - 110, y: decTop - 84, w: 110 });
    const g = gTop.selectAll('g.top').data(items, (d) => d.key);
    g.interrupt();
    const gi = g.enter().append('g').attr('class', 'top morph').attr('data-key', (d) => d.key).style('opacity', 0).style('transform', (d) => tf(d.x, d.y));
    const ga = gi.merge(g);
    ga.each(function (d) { // redrawn every time: a kept key (mtp) may change model
      const e = select(this);
      e.selectAll(':scope > :not(text.fn)').remove();
      if (d.cls) {
        const b = e.append('g').attr('class', 'bx');
        const rect = b.append('rect').attr('width', d.w).attr('class', d.cls);
        const tl = lines(b, d.label, { x: d.w / 2, y: 17, maxW: d.w - 12 });
        let h = 34 + LH * (tl - 1);
        if (d.sub) h = 17 + LH * (tl - 1) + 20 + LH_SUB * (lines(b, d.sub, { x: d.w / 2, y: 17 + LH * (tl - 1) + 20, mono: true, size: FS_SUB, cls: 'sub', maxW: d.w - 12 }) - 1) + 15;
        rect.attr('height', h);
      } else e.append('text').attr('class', 'lbl').attr('x', d.w / 2).attr('y', 0).text(d.label);
    });
    later(() => ga.style('opacity', 1).style('transform', (d) => tf(d.x, d.y)));
    ga.each(function (d) { fnMark(select(this), marks.get(d.key), d.w + 5, 4); });
    exitLater(g.exit());
  }

  function drawBottom(s, encCx, decCx, marks, later, exitLater, encView) {
    const items = encView ? [{ key: 'e-emb', cx: decCx, label: 'Input Embedding', inLabel: 'Inputs' }]
      : [{ key: 'd-emb', cx: decCx, label: s.encdec ? 'Output Embedding' : 'Token Embedding', inLabel: s.encdec ? 'Outputs (shifted right)' : 'Tokens' }];
    if (s.encdec && !PHONE) items.push({ key: 'e-emb', cx: encCx, label: 'Input Embedding', inLabel: 'Inputs' });
    const g = gBottom.selectAll('g.emb').data(items, (d) => d.key);
    g.interrupt();
    const gi = g.enter().append('g').attr('class', 'emb morph').attr('data-key', (d) => d.key).style('opacity', 0).style('transform', (d) => tf(d.cx - W / 2, FB + 56));
    gi.append('g').attr('class', 'bx');
    gi.append('text').attr('class', 'lbl in');
    const pe = gi.append('g').attr('class', 'pe morph');
    pe.append('circle'); pe.append('path');
    const ga = gi.merge(g);
    later(() => ga.style('opacity', 1).style('transform', (d) => tf(d.cx - W / 2, FB + 56)));
    const additive = s.pos === 'sinusoid' || s.pos === 'learned'; // added to the embedding; RoPE, ALiBi, biases and NoPE are not
    ga.each(function (d) { // redrawn every time: the box width changes between the two layouts
      const e = select(this), bx = e.select('g.bx');
      bx.selectAll('*').remove();
      bx.append('rect').attr('width', W).attr('height', 36).attr('class', 'f-embed');
      lines(bx, d.label, { x: W / 2, y: 18, maxW: W - 10, nowrap: true });
      bx.select('text').attr('class', 'main');
      e.select('text.in').attr('x', W / 2).attr('y', 62).text(d.inLabel);
      const p = e.select('g.pe');
      p.style('opacity', additive ? 1 : 0).style('transform', additive ? 'translateY(0px)' : 'translateY(10px)');
      p.select('circle').attr('cx', W / 2).attr('cy', -30).attr('r', 13);
      p.select('path').attr('d', `M${W / 2 - 8},-30 q4,-9 8,0 t8,0`);
      p.selectAll('text.pe-l').remove();
      lines(p, s.pos === 'sinusoid' ? 'Positional Encoding' : 'Learned positions', { x: W / 2 - 21, y: -38, size: 15, cls: 'pe-l', maxW: 80, lh: 17, anchor: 'end' });
    });
    ga.each(function (d) {
      const e = select(this);
      fnMark(e, d.key === 'd-emb' || encView ? marks.get('emb') : null, W + 5, 4);
      fnMark(e.select('g.pe'), marks.get('pe'), W / 2 + 17, -40);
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

  // phones: which tower of the 2017 encoder-decoder to draw
  function setTower(which) {
    tower = which === 'enc' ? 'enc' : 'dec';
    if (currentState) render(currentState);
  }
  const ctl = { setYear, render, setTower, tower: () => tower, state: () => currentState, range: [lo, hi] };
  last = ctl;
  return ctl;
}

/** Sets the year on the most recently mounted figure. */
export function setYear(year) { return last ? last.setYear(year) : null; }
