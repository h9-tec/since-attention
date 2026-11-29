// The adoption strip under Figure 2: one sparkline per lane whose config.json shows it, for the
// lane's headline variant (lanes.json `headline`), from adoption.json's decoder yearly points.
// Pure string builders, so the build writes the strip into index.html and it reads without JS.
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (x) => `${Math.round(x * 100)}%`;

/**
 * {label, points: [{year, count, total, share}], last} for a lane's headline. Every year from the
 * first to the last with releases is present: a year where the variant is absent counts 0 (share 0);
 * a year with no releases at all has total 0 and share null (drawn as a gap, never as 0%).
 * show_as "inverse" (block lane): count = total - count(variant) - count("unknown"), "hybrid models".
 */
export function headlineSeries(adoption, lane, family = 'decoder') {
  const h = lane.headline;
  const rows = adoption?.[lane.id]?.[h.field]?.[family]?.year || [];
  const byYear = new Map();
  for (const r of rows) {
    const y = Number(r.period);
    if (!byYear.has(y)) byYear.set(y, { total: r.total, v: 0, unknown: 0 });
    const e = byYear.get(y);
    if (String(r.variant) === String(h.variant)) e.v += r.count;
    if (String(r.variant) === 'unknown') e.unknown += r.count;
  }
  const years = [...byYear.keys()];
  const points = [];
  if (years.length) {
    for (let y = Math.min(...years); y <= Math.max(...years); y++) {
      const e = byYear.get(y);
      if (!e || !e.total) { points.push({ year: y, count: 0, total: 0, share: null }); continue; }
      const count = h.show_as === 'inverse' ? e.total - e.v - e.unknown : e.v;
      points.push({ year: y, count, total: e.total, share: count / e.total });
    }
  }
  const last = [...points].reverse().find((p) => p.total > 0) || null;
  return { label: h.show_as === 'inverse' ? 'hybrid models' : h.label, points, last };
}

/** Inline SVG: the share line (gaps where a year had no releases), a dot per year and its n below. */
export function sparklineSvg(series, { w = 176, h = 76, color = 'currentColor', asOfYear = new Date().getUTCFullYear() } = {}) {
  const pts = series.points;
  const padX = 8, top = 6, plotH = h - 36;
  const X = (i) => padX + (pts.length > 1 ? (i * (w - 2 * padX)) / (pts.length - 1) : (w - 2 * padX) / 2);
  const Y = (s) => top + (1 - s) * plotH;
  const segs = [];
  let cur = [];
  pts.forEach((p, i) => {
    if (p.share == null) { if (cur.length) segs.push(cur); cur = []; return; }
    cur.push([X(i).toFixed(1), Y(p.share).toFixed(1)]);
  });
  if (cur.length) segs.push(cur);
  const line = segs.filter((s) => s.length > 1).map((s) => {
    const xy = s.map(([a, b]) => `${a},${b}`).join(' ');
    return `<polygon class="area" points="${s[0][0]},${Y(0)} ${xy} ${s[s.length - 1][0]},${Y(0)}"/><polyline class="line" points="${xy}"/>`;
  }).join('');
  const dots = pts.map((p, i) => {
    const yl = p.year === asOfYear ? `${p.year} to date` : `${p.year}`; // the current year is still partial
    const title = p.total ? `${yl}: ${p.count} of ${p.total} releases (${pct(p.share)})` : `${yl}: no releases`;
    const mark = p.total
      ? `<circle class="dot${p === series.last ? ' last-dot' : ''}" cx="${X(i).toFixed(1)}" cy="${Y(p.share).toFixed(1)}" r="${p === series.last ? 3.2 : 2.2}"/>`
      : '';
    return `<g><title>${esc(title)}</title>${mark}<text class="n" x="${X(i).toFixed(1)}" y="${h - 15}">${p.total}</text></g>`;
  }).join('');
  const first = pts[0]?.year, lastY = pts[pts.length - 1]?.year;
  const years = pts.length ? `<text class="yl" x="${X(0) - 4}" y="${h - 2}">${first}</text><text class="yl" x="${X(pts.length - 1) + 4}" y="${h - 2}" text-anchor="end">${lastY === asOfYear ? `${lastY} to date` : lastY}</text>` : '';
  const desc = `${series.label}, ${first} to ${lastY}${lastY === asOfYear ? ' to date' : ''}: ` + pts.filter((p) => p.total).map((p) => `${p.year} ${pct(p.share)} of ${p.total}`).join(', ');
  return `<svg class="spark" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" aria-label="${esc(desc)}" style="--spark: ${color}">`
    + `<line class="base" x1="${padX}" x2="${w - padX}" y1="${Y(0)}" y2="${Y(0)}"/><line class="top" x1="${padX}" x2="${w - padX}" y1="${Y(1)}" y2="${Y(1)}"/>`
    + `${line}${dots}${years}</svg>`;
}

/** The strip's list items, one per lane with a headline, in lanes.json order. */
export function stripHtml(lanesJson, adoption, { asOfYear } = {}) {
  const items = (lanesJson?.lanes || []).filter((l) => l.headline).map((l) => {
    const s = headlineSeries(adoption, l);
    const last = s.last
      ? `<p class="last-v num"><span class="last">${pct(s.last.share)}</span> <span class="last-n">n=${s.last.total}</span></p>`
      : '<p class="last-v num">unknown</p>';
    return `<li style="--lane: var(${esc(l.color)})"><a class="strip-lane" href="lane.html?l=${esc(l.id)}">${esc(l.name)}</a>`
      + `<span class="strip-label">${esc(s.label)}</span>${sparklineSvg(s, { color: `var(${l.color})`, ...(asOfYear ? { asOfYear } : {}) })}${last}</li>`;
  });
  return items.join('\n      ');
}
