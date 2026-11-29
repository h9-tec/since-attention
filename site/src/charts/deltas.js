// The trends page: rising and fading variants as before/now bars, the thin list, the written
// analysis and the newest papers per lane, from trends.json (shape: evo/trends.py, evo/export.py).
// Pure string builders, so the build writes the page and it reads without JS.
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (x) => `${Math.round(x * 100)}%`;
const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
const month = (ym) => `<time datetime="${esc(ym)}">${MONTHS[Number(ym.slice(5, 7)) - 1]} ${ym.slice(0, 4)}</time>`;

const FIELD = {
  attention: 'attention type', attention_mix: 'layer types', layer_mix: 'layer types', positional: 'position encoding',
  rope_scaling: 'RoPE scaling', norm: 'norm type', norm_position: 'norm position', qk_norm: 'QK-norm',
  ffn_gated: 'FFN gating', activation: 'activation', moe: 'experts',
};
// Rows whose label alone would mislead (see the Hallmark brief: phrase "homogeneous" fading as hybrids rising).
const NOTE = {
  'attention_mix:homogeneous': (r) => (r.delta < 0 ? 'so hybrid models are rising' : 'so hybrid models are fading'),
  'attention_mix:full': () => 'counted in hybrid stacks too: a model counts once per layer type it mixes',
};

function label(labels, field, variant) {
  return labels?.[field]?.[String(variant)] ?? String(variant);
}

/**
 * {rising, fading, withinOne}: every ranked row across lanes, rising by delta (largest first), fading
 * by most negative. A change smaller than one release in the latest window (|delta| < 1/n) is below
 * the data's resolution: it goes to withinOne, not to either list.
 */
export function trendRows(trends, lanesJson) {
  const rising = [], fading = [], withinOne = [];
  const step = trends?.n_releases?.now ? 1 / trends.n_releases.now : 0;
  const lanes = lanesJson?.lanes || [];
  for (const l of lanes) {
    const fields = trends?.lanes?.[l.id]?.fields || {};
    for (const [field, f] of Object.entries(fields)) {
      if (f.duplicate_of) continue;
      for (const [list, out] of [[f.rising, rising], [f.fading, fading]]) {
        for (const x of list || []) {
          if (Math.abs(x.delta) < step - 5e-4) { withinOne.push({ ...x, field, label: label(lanesJson.labels, field, x.variant) }); continue; }
          const note = NOTE[`${field}:${x.variant}`];
          out.push({
            ...x, lane: l.id, laneName: l.name, color: l.color, field, fieldName: FIELD[field] || field,
            label: label(lanesJson.labels, field, x.variant), note: note ? note(x) : null,
            total_now: trends.n_releases.now, total_before: trends.n_releases.before,
          });
        }
      }
    }
  }
  rising.sort((a, b) => b.delta - a.delta || a.label.localeCompare(b.label));
  fading.sort((a, b) => a.delta - b.delta || a.label.localeCompare(b.label));
  return { rising, fading, withinOne };
}

function points(delta) {
  const p = delta * 100;
  const v = Math.abs(p) < 1 ? Math.abs(p).toFixed(1) : String(Math.round(Math.abs(p)));
  return `${p >= 0 ? '+' : '−'}${v} points`;
}

/** One row: the before share (hollow dot), the now share (filled dot), the change between, n at both ends. */
export function barHtml(r) {
  const b = r.share_before * 100, n = r.share_now * 100;
  const lo = Math.min(b, n), w = Math.abs(n - b);
  const aria = `${r.label}: ${r.n_before} of ${r.total_before} releases (${pct(r.share_before)}) in the earlier window, `
    + `${r.n_now} of ${r.total_now} (${pct(r.share_now)}) in the latest`;
  return `<li class="trend" style="--lane: var(${esc(r.color)})">`
    + `<p class="t-label"><span class="t-field"><a href="lane.html?l=${esc(r.lane)}">${esc(r.laneName)}</a> · ${esc(r.fieldName)}</span>`
    + `<span class="t-variant">${esc(r.label)}</span>${r.note ? `<span class="t-note">${esc(r.note)}</span>` : ''}</p>`
    + `<div class="db" role="img" aria-label="${esc(aria)}"><span class="db-track"></span>`
    + `<span class="db-seg${r.delta < 0 ? ' down' : ''}" style="left: ${lo.toFixed(2)}%; width: ${w.toFixed(2)}%"></span>`
    + `<span class="db-dot db-before" style="left: ${b.toFixed(2)}%"><span class="db-n num">n=${r.n_before}</span></span>`
    + `<span class="db-dot db-now" style="left: ${n.toFixed(2)}%"><span class="db-n num">n=${r.n_now}</span></span></div>`
    + `<p class="t-num num">${pct(r.share_before)} → ${pct(r.share_now)} <span class="t-delta">${points(r.delta)}</span></p></li>`;
}

const AXIS = '<li class="db-axis" aria-hidden="true"><span class="db-legend"><span class="db-key db-key-before"></span>earlier <span class="db-key db-key-now"></span>latest, n at each end</span><span class="db-ticks num"><span>0%</span><span>50%</span><span>100%</span></span><span></span></li>';

function list(rows, empty) {
  if (!rows.length) return `<p class="t-empty">${empty}</p>`;
  return `<ol class="trends">${AXIS}${rows.map(barHtml).join('')}</ol>`;
}

const unchecked = (p) => p.verified !== true || /^https?:/.test(p.source);

/** {method, rising, fading, thin, analysis, papers}: HTML for each section of trends.html. */
export function trendsSections(trends, lanesJson, { newest = 5 } = {}) {
  const lanes = lanesJson?.lanes || [];
  if (!trends?.as_of || !trends.windows) {
    const none = '<p class="t-empty">No open decoder releases to compare yet.</p>';
    return { method: none, rising: none, fading: none, thin: '', analysis: '', papers: '' };
  }
  const { now, before } = trends.windows;
  const nr = trends.n_releases;
  const method = `<dl class="t-stats">`
    + `<div><dt>Latest window</dt><dd><span class="t-big num">${nr.now}</span> releases, ${month(now.from)} to ${month(now.to)}</dd></div>`
    + `<div><dt>Earlier window</dt><dd><span class="t-big num">${nr.before}</span> releases, ${month(before.from)} to ${month(before.to)}</dd></div>`
    + `<div><dt>Needed to rank</dt><dd><span class="t-big num">${trends.min_n}</span> releases in both windows</dd></div></dl>`
    + `<p class="t-caveat">Windows hold about ${Math.round((nr.now + nr.before) / 10) * 5} releases: one model moves a share about ${Math.round(200 / (nr.now + nr.before))} points. Smaller changes are not ranked; the rest are indicative.</p>`;

  const { rising, fading } = trendRows(trends, lanesJson);

  // one row per field: each thin variant with its n in both windows, then "not stated" (never ranked)
  const thinRows = [];
  for (const l of lanes) {
    for (const [field, f] of Object.entries(trends.lanes?.[l.id]?.fields || {})) {
      const nn = (a, b) => `<span class="t-nn num" aria-label="n=${a} earlier, n=${b} latest">${a} → ${b}</span>`;
      const items = (f.thin || []).map((t) => `<li>${esc(label(lanesJson.labels, field, t.variant))} ${nn(t.n_before, t.n_now)}</li>`)
        .concat((f.unknown || []).map((u) => `<li class="unk">not stated, never ranked ${nn(u.n_before, u.n_now)}</li>`));
      if (!items.length) continue;
      thinRows.push(`<tr style="--lane: var(${esc(l.color)})"><th scope="row"><a class="t-lane" href="lane.html?l=${esc(l.id)}">${esc(l.name)}</a><span class="t-fieldname">${esc(FIELD[field] || field)}</span></th><td><details><summary>${items.length} variant${items.length === 1 ? '' : 's'}</summary><ul class="t-thin">${items.join('')}</ul></details></td></tr>`);
    }
  }
  const thin = thinRows.length
    ? `<table class="t-table t-thin-table"><thead><tr><th scope="col">Part and field</th><th scope="col">Variants, n earlier → n latest</th></tr></thead><tbody>${thinRows.join('')}</tbody></table>`
    : '<p class="t-empty">Every variant has enough releases to rank.</p>';

  // Each reading folds under its title (a native <details>, so it opens without JS): the page stays
  // one idea per screen, and the text is one click away.
  const analysis = (trends.analysis || []).map((a) => {
    const words = a.paragraphs.join(' ').replace(/<[^>]+>/g, '').split(/\s+/).filter(Boolean).length;
    const cites = (a.paragraphs.join(' ').match(/href="lane\.html/g) || []).length;
    return `<article class="t-essay"><h3 id="t-${esc(a.id)}">${esc(a.title)}</h3>`
      + `<details><summary>Read it<span class="visually-hidden">: ${esc(a.title)}</span> <span class="t-meta num">${words} words, ${cites} paper${cites === 1 ? '' : 's'} cited</span></summary>${a.paragraphs.map((p) => `<p>${p}</p>`).join('')}</details></article>`;
  }).join('')
    || '<p class="t-empty">The written analysis is not exported yet.</p>';

  const paperRows = lanes.map((l) => {
    const p = trends.lanes?.[l.id]?.papers;
    if (!p || !p.newest?.length) return '';
    const items = p.newest.slice(0, newest).map((x) => `<li><a href="lane.html?l=${esc(l.id)}#${esc(x.id)}">${esc(x.name)}</a> <span class="t-date num">${esc(x.date)}</span>${unchecked(x) ? ' <span class="unchecked">source not machine-checked</span>' : ''}</li>`).join('');
    return `<tr style="--lane: var(${esc(l.color)})"><th scope="row"><a class="t-lane" href="lane.html?l=${esc(l.id)}">${esc(l.name)}</a></th><td class="num" data-l="earlier">${p.n_before}</td><td class="num" data-l="latest">${p.n_now}</td><td><details><summary>${Math.min(newest, p.newest.length)} newest</summary><ul class="t-newest">${items}</ul></details></td></tr>`;
  }).join('');
  const papers = paperRows
    ? `<div class="t-scroll"><table class="t-table t-papers"><thead><tr><th scope="col">Part</th><th scope="col" class="num">papers earlier</th><th scope="col" class="num">papers latest</th><th scope="col">Newest papers</th></tr></thead><tbody>${paperRows}</tbody></table></div>`
    : '<p class="t-empty">No papers yet.</p>';

  return {
    method,
    rising: list(rising, 'No variant rose with enough releases to rank.'),
    fading: list(fading, 'No variant fell with enough releases to rank.'),
    thin, analysis, papers,
  };
}
