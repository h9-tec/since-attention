// model.html: the index (no ?m, written at build time), one spec sheet (?m=<id>) or a compare view
// (?m=<a>&vs=<b>). Open models are drawn with Figure 1's renderer from blockFromArch; gated and missing
// configs say so instead of drawing; closed models show reported facts only.
import '../styles/site.css';
import { initShell } from '../shell.js';
import { loadData } from '../lib/data.js';
import { mountFigure } from '../hero/figure.js';
import { claimDateText, sourceText, sourceTypeText } from '../lib/provenance.js';
import { blockFromArch } from '../model/blockFromArch.js';
import { fieldRows, diffRows, closedMeta, allModels, NOT_FETCHED, safeHref } from '../model/sheet.js';

initShell();

const $ = (id) => document.getElementById(id);
const SVG = 'http://www.w3.org/2000/svg';
function h(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') e.className = v; else if (k === 'text') e.textContent = v; else e.setAttribute(k, v);
  }
  e.append(...kids.flat().filter((k) => k != null && k !== false));
  return e;
}
// every href here comes from the data, so only http(s) is linked (site-internal links are built with h('a') directly)
const link = (href, text, cls) => (safeHref(href) ? h('a', { href: safeHref(href), class: cls }, text) : h('span', { class: cls }, text));
const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
const month = (ym) => {
  const m = /^(\d{4})-(\d{2})/.exec(ym || '');
  return m ? `${MONTHS[+m[2] - 1]} ${m[1]}` : 'date not recorded';
};
const CONF = { confirmed: 'confirmed', 'strongly-reported': 'strongly reported', speculative: 'speculative' };

// One model, resolved from the data: {kind: ok|refused|missing|closed, id, name, org, rec?, claims}.
function resolve(id, data) {
  const rec = data.shipped.records.find((r) => r.release.id === id);
  const claims = data.reported.claims?.[id] ?? [];
  if (rec) return { kind: rec.access, id, name: rec.release.family, org: rec.release.org, rec, claims };
  if (data.reported.claims?.[id]) return { kind: 'closed', ...closedMeta(id, data.reported), claims };
  return null;
}

function stateOf(m, data) {
  const r = m.rec;
  const ref = data.reference.find((x) => x.model === m.id);
  return blockFromArch(r.arch, {
    id: m.id, label: m.name, cite: `${r.release.org}, ${r.release.released}`, year: +String(r.release.released).slice(0, 4),
    access: r.access, configUrl: r.config_url, archFamily: r.release.arch_family, unknown: r.unknown_fields,
    figure: ref?.figure,
  });
}

let figN = 0;
function figureFor(m, data, { small } = {}) {
  const id = `fig-${++figN}`;
  const st = stateOf(m, data);
  // only a full attention box draws the head squares; a parallel pair (Falcon-H1) names its attention instead
  const heads = st.rows.enc.concat(st.rows.dec).some((r) => r.kind === 'attn');
  const svg = document.createElementNS(SVG, 'svg');
  svg.setAttribute('class', 'block');
  svg.setAttribute('id', id);
  svg.setAttribute('viewBox', '0 0 560 900');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', `${m.name}: one Transformer block, drawn from its config.json`);
  const fig = h('figure', { class: `fig sheet-fig${small ? ' small' : ''}` }, svg,
    h('figcaption', {}, h('span', { class: 'fig-n', text: small ? m.name : 'Figure.' }), ' ',
      small ? '' : `${st.caption}${heads ? ' Squares: query heads; bars: shared KV heads.' : ''}`));
  queueMicrotask(() => {
    const f = mountFigure(svg, [], { markerId: `arr-${id}`, fit: true });
    f.render(st);
    document.fonts?.ready.then(() => f.render(st)); // labels wrap by measured width: measure again with the web fonts
  });
  return fig;
}

function notDrawn(m) {
  if (m.kind === 'closed') {
    return h('div', { class: 'not-drawn' },
      h('p', { class: 'not-fetched', text: 'Closed model: architecture not published; reported facts only.' }));
  }
  return h('div', { class: 'not-drawn' },
    h('p', { class: 'not-fetched', text: NOT_FETCHED[m.kind] ?? `Config not fetched: ${m.kind}` }),
    h('p', { text: 'Nothing is drawn: the site does not guess an architecture it could not read.' }));
}

function fieldTable(m) {
  const rows = fieldRows(m.rec.arch, m.rec.unknown_fields);
  return h('table', { id: 'fields', class: 'facts' },
    h('caption', { class: 'visually-hidden', text: `${m.name}: fields read from config.json` }),
    h('tbody', {}, rows.map((r) => h('tr', { 'data-field': r.key },
      h('th', { scope: 'row', text: r.name }),
      h('td', { class: r.value === 'not stated' ? 'ns' : null }, link(m.rec.config_url, r.value))))));
}

function releaseTable(m) {
  const r = m.rec.release;
  const rows = [
    ['Maker', r.org],
    ['Released', month(r.released), r.release_source],
    ['Repository', r.hf_repo, r.hf_repo ? `https://huggingface.co/${r.hf_repo}` : null],
    ['Parameters', r.params_b != null ? `${r.params_b.toLocaleString('en-US')} billion` : 'not stated'],
    ['Family', r.arch_family],
  ];
  return h('table', { class: 'facts' }, h('tbody', {}, rows.map(([k, v, href]) => h('tr', {}, h('th', { scope: 'row', text: k }), h('td', {}, link(href, v ?? 'not stated'))))));
}

function reportedSection(m) {
  const sec = h('section', { class: 'reported', id: 'reported', 'aria-labelledby': 'h-rep' },
    h('h2', { id: 'h-rep', text: 'Reported facts' }));
  if (!m.claims.length) {
    sec.append(h('p', { text: m.kind === 'ok' ? 'No reported claims are recorded for this release; the fields above come from its config.' : 'No reported facts are recorded for this release either.' }));
    return sec;
  }
  sec.append(h('p', { class: 'rep-note', text: 'Reported, not measured: these claims never enter the adoption charts.' }));
  sec.append(h('table', { class: 'rep' },
    h('thead', {}, h('tr', {}, ['Field', 'Value', 'Confidence', 'Source'].map((t) => h('th', { scope: 'col', text: t })))),
    h('tbody', {}, m.claims.map((c) => h('tr', { class: `c-${c.confidence}` },
      h('th', { scope: 'row', text: c.field.replace(/_/g, ' ') }),
      h('td', { class: 'rv' }, h('span', { text: c.value })),
      h('td', {}, h('span', { class: `conf conf-${c.confidence}`, text: CONF[c.confidence] ?? c.confidence })),
      h('td', { class: 'src' }, link(c.source_url, sourceText(c.source_url)), h('span', { class: 'src-t', text: ` ${sourceTypeText(c.source_type)}, ${claimDateText(c)}` })))))));
  return sec;
}

function picker(id, label, models, selected) {
  const sel = h('select', { id, name: id });
  const years = new Map();
  for (const m of models) {
    const y = String(m.date ?? 'undated').slice(0, 4);
    if (!years.has(y)) years.set(y, h('optgroup', { label: y }));
    const o = h('option', { value: m.id, text: m.kind === 'ok' ? m.name : `${m.name} (${m.kind === 'closed' ? 'closed' : 'not fetched'})` });
    if (m.id === selected) o.selected = true;
    years.get(y).append(o);
  }
  sel.append(...years.values());
  return h('label', { class: 'pick', for: id }, h('span', { text: label }), sel);
}

function wirePickers(a, b) {
  for (const s of document.querySelectorAll('.pickers select')) {
    s.addEventListener('change', () => {
      const m = $('pick-m')?.value ?? a, vs = $('pick-vs')?.value ?? b;
      location.search = vs && vs !== '' ? `?m=${encodeURIComponent(m)}&vs=${encodeURIComponent(vs)}` : `?m=${encodeURIComponent(m)}`;
    });
  }
}

function setHead(title, ...lead) {
  $('head').replaceChildren(h('h1', { text: title }), h('p', { class: 'lead' }, ...lead));
  document.title = `${title} · Transformer evolution`;
}

function leadFor(m) {
  if (m.kind === 'closed') return [`${m.org}, released ${month(m.date)}.`];
  const r = m.rec.release;
  const bits = [link(r.release_source, `Released ${month(r.released)}`), ` by ${r.org}`, r.params_b != null ? `, ${r.params_b.toLocaleString('en-US')} billion parameters. ` : '. '];
  if (m.kind === 'ok') bits.push('Every value below was read from ', link(m.rec.config_url, `config.json at commit ${m.rec.config_sha.slice(0, 7)}`), '.');
  else bits.push('Its config.json could not be read, so this sheet holds only the release record.');
  return bits;
}

function renderSheet(m, data) {
  setHead(m.name, ...leadFor(m));
  const sheet = $('sheet');
  const body = m.kind === 'ok'
    ? h('div', { class: 'sheet-grid' }, figureFor(m, data), h('section', { class: 'fields', 'aria-label': 'Fields from config.json' }, fieldTable(m),
      m.rec.normalize_warnings?.length ? h('ul', { class: 'warn' }, m.rec.normalize_warnings.map((w) => h('li', { text: w }))) : null))
    : h('div', { class: 'sheet-grid' }, notDrawn(m), m.rec ? h('section', { class: 'fields', 'aria-label': 'Release record' }, releaseTable(m)) : null);
  const models = allModels(data.shipped, data.reported);
  sheet.replaceChildren(...[
    h('div', { class: 'pickers' }, picker('pick-vs', 'Compare with', [{ id: '', name: 'choose a model', kind: 'ok', date: '' }, ...models.filter((x) => x.id !== m.id)], '')),
    body, m.kind === 'ok' && !m.claims.length ? null : reportedSection(m)].filter(Boolean));
  wirePickers(m.id, null);
}

function compareRows(m) {
  if (m.kind === 'ok') return fieldRows(m.rec.arch, m.rec.unknown_fields);
  const v = m.kind === 'closed' ? 'not published' : 'not fetched';
  return fieldRows({}, []).map((r) => ({ ...r, value: v }));
}

function renderCompare(a, b, data) {
  setHead(`${a.name} vs ${b.name}`, 'Two blocks drawn by the same rules from their configs. Rows that differ are marked; every value links to the config it was read from.');
  const models = allModels(data.shipped, data.reported);
  const rows = diffRows(compareRows(a), compareRows(b));
  const n = rows.filter((r) => r.differs).length;
  const cell = (m, v) => h('td', { class: v === 'not stated' ? 'ns' : null }, link(m.rec?.config_url, v));
  $('sheet').replaceChildren(
    h('div', { class: 'pickers' }, picker('pick-m', 'Left', models, a.id), h('span', { class: 'vs', text: 'vs' }), picker('pick-vs', 'Right', models, b.id)),
    h('div', { class: 'cmp-figs' }, [a, b].map((m) => (m.kind === 'ok' ? figureFor(m, data, { small: true }) : h('div', { class: 'cmp-col' }, h('p', { class: 'cmp-name', text: m.name }), notDrawn(m))))),
    h('section', { class: 'diff', 'aria-labelledby': 'h-diff' },
      h('h2', { id: 'h-diff', text: 'Field by field' }),
      h('p', { class: 'diff-n' }, h('span', { class: 'num', text: String(n) }), ` of ${rows.length} fields differ.`),
      h('table', { id: 'diff', class: 'facts cmp' },
        h('thead', {}, h('tr', {}, h('th', { scope: 'col', text: 'Field' }), h('th', { scope: 'col', text: a.name }), h('th', { scope: 'col', text: b.name }))),
        h('tbody', {}, rows.map((r) => h('tr', { 'data-field': r.key, class: r.differs ? 'differs' : null },
          h('th', { scope: 'row' }, r.name, r.differs ? h('span', { class: 'ne', 'aria-label': 'differs', text: ' ≠' }) : null),
          cell(a, r.a), cell(b, r.b)))))),
    ...[a, b].filter((m) => m.claims.length).map((m) => { const s = reportedSection(m); s.id = `reported-${m.id}`; s.querySelector('h2').textContent = `Reported facts: ${m.name}`; s.querySelector('h2').id = `h-rep-${m.id}`; s.setAttribute('aria-labelledby', `h-rep-${m.id}`); return s; }));
  wirePickers(a.id, b.id);
}

function renderNotFound(ids) {
  setHead('Model not found');
  const p = h('p', { class: 'not-found' }, `No model with the id "${ids.join('" or "')}" is tracked. Go back to `, h('a', { href: './', text: 'Figure 1' }), ' or pick one from the ', h('a', { href: 'model.html', text: 'model index' }), '.');
  $('head').append(p);
  $('index').hidden = true;
}

async function main() {
  const q = new URLSearchParams(location.search);
  const id = q.get('m'), vs = q.get('vs');
  if (!id) return;
  const [shipped, reported, reference] = await Promise.all([loadData('shipped'), loadData('reported'), loadData('reference')]);
  const data = { shipped, reported, reference };
  const a = resolve(id, data), b = vs ? resolve(vs, data) : null;
  if (!a || (vs && !b)) { renderNotFound([!a ? id : null, vs && !b ? vs : null].filter(Boolean)); return; }
  $('index').hidden = true;
  $('sheet').hidden = false;
  if (b) renderCompare(a, b, data); else renderSheet(a, data);
  await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
}

main().catch((e) => {
  $('head').append(h('p', { class: 'fig-error', text: `The spec sheet could not load its data (${e.message}).` }));
  throw e;
}).finally(() => { document.body.dataset.ready = '1'; });
