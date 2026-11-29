// Lane adoption charts: share of open releases per year, one line per variant, from adoption.json
// (shipped layer only). The lane's headline variant is the accent line; the others are muted and
// told apart by dash pattern, legend and tooltip. Multi-label fields are separate lines, never
// stacked. Every year carries its n under the axis; years with no releases are gaps.
import { zerofill, yearSpan } from './zerofill.js';

/** Fields where one release can count under several variants (shares may sum past 100%). */
export const MULTI_LABEL = new Set(['layer_mix', 'attention_mix']);

/** Chart titles per adoption field (lanes.json names the fields, not their titles). */
export const FIELD_TITLES = {
  attention: 'Attention type',
  attention_mix: 'Attention layer mix',
  positional: 'Position encoding',
  rope_scaling: 'RoPE scaling',
  norm: 'Norm type',
  norm_position: 'Norm position',
  qk_norm: 'QK-norm',
  ffn_gated: 'Gated feed-forward',
  activation: 'Activation',
  moe: 'Mixture of experts',
  layer_mix: 'Layer mix',
};

const DASHES = ['6 3', '2 3', '9 3 2 3', '1.5 2.5', '12 4', '4 2 1 2'];
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (x) => `${Math.round(x * 100)}%`;

/** Chart title: the label of a yes/no field's "true" value from lanes.json labels when it has one, else FIELD_TITLES. */
export function chartTitle(field, labels) {
  const yes = labels?.[field]?.true;
  const t = yes || FIELD_TITLES[field] || field;
  return t.charAt(0).toUpperCase() + t.slice(1);
}

export function variantLabel(labels, field, v) {
  const l = labels?.[field]?.[String(v)];
  if (l) return l;
  return String(v) === 'unknown' ? 'not stated' : String(v);
}

/**
 * The pure model behind one chart. rows: adoption.json year points for one field and family.
 * Returns {years: [{year, total}], series: [{variant, label, accent, dash, points}], accent, multiLabel}.
 * Series order: accent first, then by count in the last year with releases, then all-time count;
 * "unknown" always last. The accent is `accent` when that variant has data, else the most common
 * stated variant in the last year with releases.
 */
export function chartModel(rows, { field, labels, accent = null, exclude = [], inverse = null } = {}) {
  const periods = yearSpan(rows);
  const seen = [];
  for (const r of rows) if (!seen.includes(String(r.variant))) seen.push(String(r.variant));
  const filled = zerofill(rows, periods, seen);
  const years = periods.map((p) => {
    const f = filled.find((x) => x.period === p);
    return { year: Number(p), total: f ? f.total : 0 };
  });
  const lastYear = [...years].reverse().find((y) => y.total > 0)?.year;
  const countIn = (v, y) => rows.filter((r) => String(r.variant) === v && (y == null || Number(r.period) === y)).reduce((a, r) => a + r.count, 0);
  const stated = seen.filter((v) => v !== 'unknown' && !exclude.includes(v));
  let acc = accent != null && seen.includes(String(accent)) ? String(accent) : null;
  if (!acc && stated.length) acc = [...stated].sort((a, b) => countIn(b, lastYear) - countIn(a, lastYear) || countIn(b) - countIn(a))[0];
  const order = [...seen].sort((a, b) => (b === acc) - (a === acc) || (a === 'unknown') - (b === 'unknown')
    || countIn(b, lastYear) - countIn(a, lastYear) || countIn(b) - countIn(a) || a.localeCompare(b));
  if (inverse) acc = null; // the derived line below is the accent
  let k = 0;
  const series = order.map((v) => ({
    variant: v,
    label: variantLabel(labels, field, v),
    accent: v === acc,
    dash: v === acc ? '' : v === 'unknown' ? '1 3' : DASHES[k++ % DASHES.length],
    points: filled.filter((p) => String(p.variant) === v).map((p) => ({ year: Number(p.period), count: p.count, total: p.total, share: p.share, model_ids: p.model_ids || [] })),
  }));
  if (inverse) series.unshift(inverseSeries(rows, periods, inverse));
  return { years, series, accent: inverse ? inverseSeries.ID : acc, multiLabel: MULTI_LABEL.has(field) };
}

/**
 * The home strip's inverse headline as a line (lanes.json show_as "inverse", the block lane):
 * per year, count = total - count(variant) - count("unknown"), share = count / total, n unchanged.
 * Its model ids are the releases listed under any other stated variant.
 */
export function inverseSeries(rows, periods, { variant, label }) {
  const filled = zerofill(rows, periods, [variant, 'unknown']);
  const points = [];
  for (let i = 0; i < filled.length; i += 2) {
    const v = filled[i], unk = filled[i + 1], y = v.period;
    const ids = [...new Set(rows.filter((r) => r.period === y && ![String(variant), 'unknown'].includes(String(r.variant))).flatMap((r) => r.model_ids || []))].sort();
    const count = v.total ? v.total - v.count - unk.count : 0;
    points.push({ year: Number(y), count, total: v.total, share: v.total ? count / v.total : null, model_ids: ids });
  }
  return { variant: inverseSeries.ID, label, accent: true, dash: '', derived: true, points };
}
inverseSeries.ID = 'hybrid';

/** Labels at the right end, pushed apart so each label's lines (it.lines, default 1) keep `gap` px per
 * line, kept inside [lo, hi] (hi bounds the last line's baseline). */
export function dodge(items, gap, lo, hi) {
  const s = [...items].sort((a, b) => a.y - b.y);
  const span = (it) => gap * ((it.lines || 1) - 1);
  for (let i = 1; i < s.length; i++) { const min = s[i - 1].y + span(s[i - 1]) + gap; if (s[i].y < min) s[i].y = min; }
  if (s.length && s[s.length - 1].y + span(s[s.length - 1]) > hi) {
    s[s.length - 1].y = hi - span(s[s.length - 1]);
    for (let i = s.length - 2; i >= 0; i--) { const max = s[i + 1].y - gap - span(s[i]); if (s[i].y > max) s[i].y = max; }
  }
  for (const it of s) it.y = Math.max(lo, it.y);
  return s;
}

/** Splits a direct label into at most two lines of `room` characters, at a word boundary; the value
 * goes on the last line. A label that still does not fit is cut with an ellipsis. */
export function wrapLabel(text, value, room) {
  const one = `${text} ${value}`;
  if (one.length <= room) return [one];
  const words = text.split(' ');
  let first = '';
  while (words.length && (first ? first.length + 1 : 0) + words[0].length <= room) first = first ? `${first} ${words.shift()}` : words.shift();
  if (!first) first = words.shift();
  let rest = `${words.join(' ')} ${value}`.trim();
  if (rest.length > room) { const keep = room - value.length - 2; rest = `${words.join(' ').slice(0, Math.max(1, keep)).trimEnd()}… ${value}`; }
  return [first, rest];
}

/** SVG markup for a model at a given pixel width. Pure, so it can be tested and pre-rendered. */
export function chartSvg(model, { width = 720, toDate = null, title = '' } = {}) {
  const wide = width >= 560;
  const m = { l: 48, r: wide ? 224 : 12, t: 12, b: toDate ? 70 : 52 };
  const pad = 14; // keeps the first and last points clear of the y labels and the direct labels
  const plotH = wide ? 300 : 240;
  const H = m.t + plotH + m.b;
  const W = Math.max(240, width);
  const n = model.years.length;
  const step = n > 1 ? (W - m.l - m.r - 2 * pad) / (n - 1) : 0;
  const X = (i) => (n > 1 ? m.l + pad + i * step : m.l + (W - m.l - m.r) / 2);
  const Y = (s) => m.t + (1 - s) * plotH;
  const yaxis = `<g class="yaxis">${[0, 0.25, 0.5, 0.75, 1].map((s) => (s === 0.25 || s === 0.75 ? '' : `<text x="${m.l - 7}" y="${Y(s) + 5}">${pct(s)}</text>`)).join('')}</g>`;
  const gridLines = [0, 0.25, 0.5, 0.75, 1].map((s) => `<line class="${s ? (s === 0.5 || s === 1 ? 'grid' : 'grid minor') : 'base'}" x1="${m.l}" x2="${W - m.r}" y1="${Y(s)}" y2="${Y(s)}"/>`).join('');
  const axisY = m.t + plotH;
  const thin = !wide && n > 7; // phones: every other year label, every n
  const xaxis = model.years.map((y, i) => {
    const label = !thin || i % 2 === 0 || i === n - 1;
    return `<g class="tick">${label ? `<text class="yl" x="${X(i)}" y="${axisY + 20}">${y.year}</text>` : ''}`
      + `<text class="n" x="${X(i)}" y="${axisY + 38}">${y.total}</text>`
      + `${toDate && y.year === toDate ? `<text class="todate" x="${X(i)}" y="${axisY + 55}">to date</text>` : ''}</g>`;
  }).join('');
  const nKey = `<text class="n-key" x="${m.l - 7}" y="${axisY + 38}">n</text>`;
  // muted lines first, accent on top
  const drawOrder = [...model.series].reverse();
  const lines = drawOrder.map((s) => {
    const segs = [];
    let cur = [];
    s.points.forEach((p, i) => {
      if (p.share == null) { if (cur.length) segs.push(cur); cur = []; return; }
      cur.push(`${X(i).toFixed(1)},${Y(p.share).toFixed(1)}`);
    });
    if (cur.length) segs.push(cur);
    const path = segs.filter((sg) => sg.length > 1).map((sg) => `<polyline points="${sg.join(' ')}"${s.dash ? ` stroke-dasharray="${s.dash}"` : ''}/>`).join('');
    const dots = s.points.map((p, i) => (p.share == null ? '' : `<circle cx="${X(i).toFixed(1)}" cy="${Y(p.share).toFixed(1)}" r="${s.accent ? 5 : 3.5}"/>`)).join('');
    return `<g class="series${s.accent ? ' accent' : ''}${s.variant === 'unknown' ? ' unknown' : ''}" data-variant="${esc(s.variant)}">${path}${dots}</g>`;
  }).join('');
  let labels = '';
  if (wide) {
    const lastI = (() => { for (let i = n - 1; i >= 0; i--) if (model.years[i].total) return i; return -1; })();
    if (lastI >= 0) {
      const pick = model.series.filter((s) => s.variant !== 'unknown' && (s.accent || s.points[lastI].count > 0)).slice(0, 4);
      const room = Math.floor((m.r - 14) / 6.7); // about 6.7px per character at 14.5px STIX
      const LH = 18;
      // labels for shares near 0% are lifted above the baseline so they never sit on the axis line
      const items = dodge(pick.map((s) => {
        const lines = wrapLabel(s.label, pct(s.points[lastI].share), room);
        return { s, lines: lines.length, text: lines, y: Y(s.points[lastI].share) + 4 };
      }), LH + 2, m.t + 4, axisY - 4);
      const x = X(n - 1) + 12;
      labels = items.map(({ s, y, text }) => `<text class="dl${s.accent ? ' accent' : ''}" x="${x}" y="${y.toFixed(1)}">`
        + text.map((t, i) => (i ? `<tspan x="${x}" dy="${LH + 2}">${esc(t)}</tspan>` : esc(t))).join('')
        + `<title>${esc(s.label)}</title></text>`).join('');
    }
  }
  const hits = model.years.map((y, i) => {
    if (!y.total) return '';
    const x0 = n > 1 ? X(i) - step / 2 : m.l;
    const w = n > 1 ? step : W - m.l - m.r;
    return `<rect class="hit" data-year="${y.year}" data-i="${i}" x="${x0.toFixed(1)}" y="${m.t - 6}" width="${w.toFixed(1)}" height="${plotH + 12}" tabindex="0" role="button" aria-label="${y.year}, ${y.total} releases: list the models"/>`;
  }).join('');
  const acc = model.series.find((s) => s.accent);
  const desc = `${title}. ${acc ? `${acc.label}: ` + acc.points.filter((p) => p.total).map((p) => `${p.year} ${pct(p.share)} of ${p.total}`).join(', ') : ''}`;
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="group" aria-label="${esc(desc)}">`
    + `<g class="grid-g">${gridLines}</g>${yaxis}<g class="xaxis">${nKey}${xaxis}</g>`
    + `<line class="cross" x1="0" x2="0" y1="${m.t}" y2="${axisY}" visibility="hidden"/>`
    + `${lines}${labels}<g class="hits">${hits}</g></svg>`;
}

function tipHtml(model, i, modelHref) {
  const y = model.years[i];
  const rows = model.series.map((s) => ({ s, p: s.points[i] })).filter((r) => r.p.count > 0).sort((a, b) => b.p.count - a.p.count);
  return `<p class="tip-h"><span class="num">${y.year}</span> <span class="num">n=${y.total}</span> releases</p><ul>`
    + rows.map(({ s, p }) => `<li><span class="tip-v${s.accent ? ' accent' : ''}">${esc(s.label)}</span> <span class="num">${p.count} (${pct(p.share)})</span>`
      + `<span class="ids">${p.model_ids.map((id) => `<a href="${esc(modelHref(id))}">${esc(id)}</a>`).join(', ')}</span></li>`).join('')
    + '</ul>';
}

function legendHtml(model) {
  return model.series.map((s) => {
    const last = [...s.points].reverse().find((p) => p.total);
    return `<li data-variant="${esc(s.variant)}"${s.accent ? ' class="accent"' : ''}><svg width="28" height="10" aria-hidden="true"><line x1="1" x2="27" y1="5" y2="5"${s.dash ? ` stroke-dasharray="${s.dash}"` : ''}/></svg>`
      + `<span>${esc(s.label)}</span>${last ? ` <span class="num">${pct(last.share)}</span>` : ''}</li>`;
  }).join('');
}

function tableHtml(model) {
  const head = `<tr><th scope="col">Year</th><th scope="col">n</th>${model.series.map((s) => `<th scope="col">${esc(s.label)}</th>`).join('')}</tr>`;
  const body = model.years.map((y, i) => `<tr><th scope="row" class="num">${y.year}</th><td class="num">${y.total}</td>`
    + model.series.map((s) => `<td class="num">${y.total ? `${s.points[i].count}` : ''}</td>`).join('') + '</tr>').join('');
  return `<table><thead>${head}</thead><tbody>${body}</tbody></table>`;
}

/**
 * Draws one chart into `el` (a <figure>). series = {field, title, rows, labels, accent, exclude,
 * toDate, note}; opts.multiLabel adds the note that a model can count in several lines.
 * Returns {model, destroy}.
 */
export function adoptionChart(el, series, { multiLabel = false, modelHref = (id) => `model.html?m=${encodeURIComponent(id)}` } = {}) {
  const model = chartModel(series.rows, { field: series.field, labels: series.labels, accent: series.accent, exclude: series.exclude || [], inverse: series.inverse || null });
  el.classList.add('adopt');
  el.dataset.field = series.field;
  const notes = [series.note, multiLabel ? 'Not stacked: a model can count in several lines.' : null].filter(Boolean);
  el.innerHTML = `<figcaption><h3>${esc(series.title)}</h3>${notes.map((t) => `<p class="adopt-note">${esc(t)}</p>`).join('')}</figcaption>`
    + '<div class="plot"></div><div class="tip" role="dialog" aria-label="Models that year" hidden></div>'
    + `<ul class="legend">${legendHtml(model)}</ul>`
    + '<details class="numbers"><summary>Table</summary></details>';
  const plot = el.querySelector('.plot'), tip = el.querySelector('.tip');
  const numbers = el.querySelector('.numbers');
  numbers.addEventListener('toggle', () => { if (numbers.open && !numbers.querySelector('table')) numbers.insertAdjacentHTML('beforeend', tableHtml(model)); });
  let open = -1;
  const draw = () => {
    plot.innerHTML = chartSvg(model, { width: Math.round(plot.clientWidth || 720), toDate: series.toDate, title: series.title });
    if (open >= 0) show(open);
  };
  const hide = () => {
    open = -1; tip.hidden = true;
    plot.querySelector('.cross')?.setAttribute('visibility', 'hidden');
    plot.querySelectorAll('.hit.on').forEach((h) => h.classList.remove('on'));
  };
  function show(i) {
    open = i;
    const hit = plot.querySelector(`.hit[data-i="${i}"]`);
    if (!hit) return;
    plot.querySelectorAll('.hit.on').forEach((h) => h.classList.remove('on'));
    hit.classList.add('on');
    const svg = plot.querySelector('svg');
    const x = Number(hit.getAttribute('x')) + Number(hit.getAttribute('width')) / 2;
    const cross = plot.querySelector('.cross');
    cross.setAttribute('x1', x); cross.setAttribute('x2', x); cross.setAttribute('visibility', 'visible');
    tip.innerHTML = tipHtml(model, i, modelHref);
    tip.hidden = false;
    const pw = plot.clientWidth;
    const scale = svg.getBoundingClientRect().width / Number(svg.getAttribute('width'));
    const px = x * scale;
    tip.classList.remove('below');
    const tw = tip.offsetWidth;
    const left = px + 14 + tw <= pw ? px + 14 : px - 14 - tw >= 0 ? px - 14 - tw : null;
    if (left == null) { // no room beside the year (phones, narrow columns): under the plot, never over it
      tip.classList.add('below'); tip.style.left = ''; tip.style.top = ''; return;
    }
    tip.style.left = `${Math.round(left)}px`;
    tip.style.top = `${plot.offsetTop + 4}px`;
  }
  const idx = (e) => e.target.closest?.('.hit')?.dataset.i;
  plot.addEventListener('pointerover', (e) => { const i = idx(e); if (i != null && e.pointerType === 'mouse') show(Number(i)); });
  plot.addEventListener('click', (e) => { const i = idx(e); if (i != null) show(Number(i)); });
  plot.addEventListener('focusin', (e) => { const i = idx(e); if (i != null) show(Number(i)); });
  plot.addEventListener('keydown', (e) => {
    const i = idx(e);
    if (i == null) return;
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); show(Number(i)); tip.querySelector('a')?.focus(); }
  });
  el.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') hide(); });
  el.addEventListener('keydown', (e) => { if (e.key === 'Escape' && open >= 0) { const i = open; plot.querySelector(`.hit[data-i="${i}"]`)?.focus({ preventScroll: true }); hide(); } });
  const outside = (e) => { if (open >= 0 && !el.contains(e.target)) hide(); };
  document.addEventListener('pointerdown', outside);
  // the legend picks out one line
  const legend = el.querySelector('.legend');
  legend.addEventListener('pointerover', (e) => {
    const v = e.target.closest('li')?.dataset.variant;
    plot.querySelector('svg')?.classList.toggle('picking', v != null);
    plot.querySelectorAll('.series').forEach((g) => g.classList.toggle('picked', g.dataset.variant === v));
  });
  legend.addEventListener('pointerleave', () => { plot.querySelector('svg')?.classList.remove('picking'); });
  let lastW = 0;
  const ro = typeof ResizeObserver === 'function' ? new ResizeObserver(() => { const w = Math.round(plot.clientWidth); if (w !== lastW) { lastW = w; draw(); } }) : null;
  draw();
  lastW = Math.round(plot.clientWidth);
  ro?.observe(plot);
  return { model, destroy() { ro?.disconnect(); document.removeEventListener('pointerdown', outside); } };
}
