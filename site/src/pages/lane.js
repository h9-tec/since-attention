// lane.html?l=<lane>: one part of the block. Title and lead (lanes.json), adoption charts for the
// lane's config fields (adoption.json, decoder family first), the problem -> fix story grouped by
// topic in date order, and a sortable papers table with BibTeX copy. #<paper id> opens that paper.
import '../styles/site.css';
import { initShell } from '../shell.js';
import { loadData } from '../lib/data.js';
import { adoptionChart, chartTitle } from '../charts/adoption.js';
import { sourceText } from '../lib/provenance.js';

initShell();

const FAMILIES = ['decoder', 'encoder', 'encoder-decoder'];
const FAMILY_TEXT = { decoder: 'decoder-only', encoder: 'encoder-only', 'encoder-decoder': 'encoder-decoder' };
const UPPER = { bpe: 'BPE', dsl: 'DSL', ffn: 'FFN', kv: 'KV', lm: 'LM', lr: 'LR', moe: 'MoE', peft: 'PEFT', qk: 'QK', rl: 'RL', rlaif: 'RLAIF', rlhf: 'RLHF', rlvr: 'RLVR', rnn: 'RNN', ssm: 'SSM', vlm: 'VLM', rope: 'RoPE', nope: 'NoPE' };
const UNCHECKED = 'source not machine-checked';
const SHORT = { positional: 'Positions', attention: 'Attention', normalization: 'Normalization', ffn: 'FFN and MoE', block: 'Block', context: 'Long context', tokenization: 'Tokens', training: 'Training', kernels: 'Kernels', posttraining: 'Post-training', multimodal: 'Multimodal', data: 'Data' };

const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') e.className = v; else if (k === 'text') e.textContent = v; else e.setAttribute(k, v === true ? '' : v);
  }
  e.append(...kids.flat().filter((k) => k != null));
  return e;
};

export function topicTitle(slug) {
  const words = String(slug || 'other').split('-').map((w) => UPPER[w] ?? w);
  const s = words.join(' ');
  return s.charAt(0).toUpperCase() + s.slice(1);
}

export function sourceLink(src) {
  if (/^\d{4}\.\d{4,5}(v\d+)?$/.test(src)) return { href: `https://arxiv.org/abs/${src}`, text: `arXiv:${src}` };
  try { new URL(src); return { href: src, text: sourceText(src) }; } catch { return { href: null, text: String(src) }; }
}

/** The lane's papers (own and also_lanes), grouped by topic; topics ordered by their first paper. */
export function storyGroups(papers, laneId) {
  const mine = papers.filter((p) => p.lane === laneId || (p.also_lanes || []).includes(laneId));
  const byDate = (a, b) => a.date.localeCompare(b.date) || a.name.localeCompare(b.name);
  const groups = new Map();
  for (const p of [...mine].sort(byDate)) {
    const t = p.topic || 'other';
    if (!groups.has(t)) groups.set(t, []);
    groups.get(t).push(p);
  }
  return [...groups.entries()].map(([topic, list]) => ({ topic, papers: list }));
}

const mark = () => el('span', { class: 'unchecked', 'aria-label': UNCHECKED, title: UNCHECKED, role: 'img' }, '†');

function laneLink(lanesById, id, paperId) {
  const l = lanesById.get(id);
  return el('a', { href: `lane.html?l=${id}${paperId ? `#${paperId}` : ''}`, title: l ? l.name : id, text: SHORT[id] || (l ? l.name : id) });
}

function paperArticle(p, laneId, lanesById) {
  const others = [p.lane, ...(p.also_lanes || [])].filter((l) => l !== laneId);
  const src = sourceLink(p.source);
  const by = [p.authors_short, p.org].filter(Boolean).join(', ');
  const also = others.length ? el('span', { class: 'also' }, 'also in ', ...others.flatMap((l, i) => [i ? ', ' : null, laneLink(lanesById, l, p.id)])) : null;
  const details = el('details', {},
    el('summary', {},
      el('span', { class: 'date num', text: p.date }),
      el('span', { class: 'pname' }, p.name, p.verified === true ? null : mark())));
  // The body is built on first open: a long lane stays a short list of titles until asked.
  const fill = () => {
    if (details.querySelector('.body')) return;
    details.append(el('div', { class: 'body' },
      el('p', { class: 'by' }, p.title ? el('cite', { text: p.title }) : null, p.title ? '. ' : null, by ? `${by}. ` : null,
        src.href ? el('a', { href: src.href, class: 'src num', text: src.text }) : el('span', { class: 'src num', text: src.text })),
      el('p', {}, el('b', { text: 'Problem. ' }), p.problem || 'unknown'),
      el('p', {}, el('b', { text: 'Fix. ' }), p.fix || 'unknown'),
      p.verified === true ? null : el('p', { class: 'warn', text: 'Source not machine-checked.' })));
  };
  details.addEventListener('toggle', () => { if (details.open) fill(); });
  details._fill = fill;
  return el('article', { id: p.id, class: 'paper' }, details, also); // links stay outside <summary>
}

async function copyText(text) {
  try { await navigator.clipboard.writeText(text); return true; } catch {
    const t = el('textarea', { class: 'visually-hidden' }); t.value = text; document.body.append(t); t.select();
    let ok = false; try { ok = document.execCommand('copy'); } catch { ok = false; }
    t.remove(); return ok;
  }
}

function paperTable(list) {
  const rows = [...list].sort((a, b) => a.date.localeCompare(b.date) || a.name.localeCompare(b.name)).map((p) => {
    const src = sourceLink(p.source);
    const btn = el('button', { type: 'button', class: 'bib', 'aria-label': `Copy BibTeX for ${p.name}`, title: 'Copy BibTeX', text: '{ }' });
    btn.addEventListener('click', async () => {
      const ok = await copyText(p.bibtex || '');
      btn.textContent = ok ? 'Copied' : 'Copy failed';
      clearTimeout(btn._t); btn._t = setTimeout(() => { btn.textContent = '{ }'; }, 2400);
    });
    return el('tr', { 'data-id': p.id, 'data-name': p.name, 'data-date': p.date },
      el('td', { class: 'num', text: p.date }),
      el('td', {}, el('a', { href: `#${p.id}`, text: p.name }), p.verified === true ? null : mark()),
      el('td', { class: 'num' }, src.href ? el('a', { href: src.href, title: src.text, text: src.text.replace(/^arXiv:/, '') }) : src.text),
      el('td', {}, p.bibtex ? btn : el('span', { class: 'muted', text: 'unknown' })));
  });
  const tbody = el('tbody', {}, rows);
  const sortBtn = (key, label) => el('button', { type: 'button', class: 'sort', 'data-key': key, 'aria-label': label, text: label });
  const thDate = el('th', { scope: 'col', 'aria-sort': 'ascending' }, sortBtn('date', 'Date'));
  const thName = el('th', { scope: 'col', 'aria-sort': 'none' }, sortBtn('name', 'Name'));
  const table = el('table', { id: 'paper-table', class: 'papers' },
    el('thead', {}, el('tr', {}, thDate, thName, el('th', { scope: 'col', text: 'arXiv or web' }), el('th', { scope: 'col', text: 'BibTeX' }))), tbody);
  let state = { key: 'date', dir: 1 };
  const sort = (key) => {
    state = { key, dir: state.key === key ? -state.dir : 1 };
    const cmp = (a, b) => (key === 'date' ? a.dataset.date.localeCompare(b.dataset.date) || a.dataset.name.localeCompare(b.dataset.name) : a.dataset.name.localeCompare(b.dataset.name));
    tbody.append(...[...tbody.rows].sort((a, b) => state.dir * cmp(a, b)));
    for (const th of [thDate, thName]) th.setAttribute('aria-sort', th.contains(table.querySelector(`button[data-key="${key}"]`)) ? (state.dir > 0 ? 'ascending' : 'descending') : 'none');
  };
  table.querySelector('thead').addEventListener('click', (e) => { const b = e.target.closest('button.sort'); if (b) sort(b.dataset.key); });
  return table;
}

function notFound(main, id, lanes) {
  document.title = 'Part not found · Transformer evolution';
  main.replaceChildren(
    el('h1', { text: 'Part not found' }),
    el('p', { class: 'lead' }, 'No part of the block is called ', el('code', { text: `“${id}”` }), '.'),
    el('p', {}, el('a', { href: './', text: 'Back to Figure 1' }), ', or open one of the parts:'),
    partsList(lanes, null));
}

function partsList(lanes, current) {
  return el('ul', { class: 'parts' }, lanes.map((l) => el('li', { style: `--lane: var(${l.color})` },
    l.id === current ? el('span', { 'aria-current': 'page', text: l.name }) : el('a', { href: `lane.html?l=${l.id}`, text: l.name }))));
}

// lane.html with no ?l: every part in the order of the map, each with a bar for how many papers it holds
function partsIndex(main, lanes, papers) {
  document.title = 'Parts of the block · Transformer evolution';
  const count = (id) => papers.filter((p) => p.lane === id || (p.also_lanes || []).includes(id)).length;
  const counts = lanes.map((l) => count(l.id));
  const max = Math.max(1, ...counts);
  main.replaceChildren(
    el('header', { class: 'lane-head index-head' },
      el('h1', { text: 'Parts of the block' }),
      el('p', { class: 'lead', text: 'One page per part: each paper’s problem and fix, and how often open releases ship each variant.' })),
    el('ol', { class: 'parts-index' }, lanes.map((l, i) => el('li', { style: `--lane: var(${l.color}); --share: ${(counts[i] / max).toFixed(3)}` },
      el('a', { href: `lane.html?l=${l.id}`, title: l.lead, text: l.name }),
      el('span', { class: 'pi-bar', 'aria-hidden': 'true' }),
      el('span', { class: 'pi-n num', text: `${counts[i]} papers` })))));
}

function adoptionSection(lane, adoption, labels, toDate) {
  const sec = el('section', { class: 'lane-sec', id: 'adoption', 'aria-labelledby': 'h-adoption' }, el('h2', { id: 'h-adoption', text: 'Adoption in open releases' }));
  const fields = (lane.fields || []).filter((f) => adoption?.[lane.id]?.[f]);
  if (!fields.length) {
    sec.append(el('p', { class: 'not-visible', text: 'This part is not visible in config.json; adoption is not charted.' }));
    return sec;
  }
  const fams = FAMILIES.filter((fam) => fields.some((f) => adoption[lane.id][f]?.[fam]?.year?.length));
  const cap = el('p', { class: 'sec-note' });
  const grid = el('div', { class: 'charts' });
  let charts = [];
  const render = (fam) => {
    charts.forEach((c) => c.destroy());
    cap.textContent = `Share of ${FAMILY_TEXT[fam]} open releases per year, from config.json; n under each year.`;
    grid.replaceChildren();
    charts = fields.filter((f) => adoption[lane.id][f]?.[fam]?.year?.length).map((f) => {
      const fig = el('figure', {});
      grid.append(fig);
      const h = lane.headline && lane.headline.field === f ? lane.headline : null;
      return adoptionChart(fig, {
        field: f, title: chartTitle(f, labels), rows: adoption[lane.id][f][fam].year, labels,
        accent: h && h.show_as !== 'inverse' ? h.variant : null,
        // block lane: lead with the home strip's headline, the hybrid share (1 - single type - unknown)
        inverse: h && h.show_as === 'inverse' ? { variant: h.variant, label: 'hybrid models' } : null,
        toDate,
      }, { multiLabel: /_mix$/.test(f) });
    });
  };
  if (fams.length > 1) {
    const bar = el('div', { class: 'family', role: 'group', 'aria-label': 'Model family' }, el('span', { class: 'family-k', text: 'Family' }));
    for (const fam of fams) {
      const b = el('button', { type: 'button', 'aria-pressed': String(fam === 'decoder'), text: fam });
      b.addEventListener('click', () => { bar.querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', String(x === b))); render(fam); });
      bar.append(b);
    }
    sec.append(cap, bar);
  } else sec.append(cap);
  sec.append(grid);
  queueMicrotask(() => render(fams.includes('decoder') ? 'decoder' : fams[0]));
  return sec;
}

function openHash() {
  const id = decodeURIComponent(location.hash.slice(1));
  if (!id) return;
  const art = document.getElementById(id);
  if (!art || !art.classList.contains('paper')) return;
  document.querySelectorAll('.paper.hit').forEach((a) => a.classList.remove('hit'));
  const d = art.querySelector('details');
  d._fill?.();
  d.open = true;
  art.classList.add('hit');
  art.scrollIntoView({ block: 'start' });
}

async function main() {
  const main = document.getElementById('lane');
  const id = new URLSearchParams(location.search).get('l');
  const [lanesJson, papers, adoption, meta] = await Promise.all([loadData('lanes'), loadData('papers'), loadData('adoption'), loadData('meta').catch(() => null)]);
  const lanes = lanesJson.lanes;
  if (!id) { partsIndex(main, lanes, papers); main.dataset.ready = ''; return; }
  const lane = lanes.find((l) => l.id === id);
  if (!lane) { notFound(main, id, lanes); main.dataset.ready = ''; return; }
  const lanesById = new Map(lanes.map((l) => [l.id, l]));
  document.title = `${lane.name} · Transformer evolution`;
  const toDate = meta?.build_date ? Number(meta.build_date.slice(0, 4)) : null;
  const groups = storyGroups(papers, lane.id);
  const all = groups.flatMap((g) => g.papers);
  const unchecked = all.filter((p) => p.verified !== true).length;

  const head = el('header', { class: 'lane-head', style: `--lane: var(${lane.color})` },
    el('h1', { text: lane.name }),
    el('p', { class: 'lead', text: lane.lead }));

  const story = el('section', { class: 'lane-sec story', id: 'story', 'aria-labelledby': 'h-story' },
    el('h2', { id: 'h-story', text: 'Problem and fix, paper by paper' }),
    el('p', { class: 'sec-note' }, `${all.length} papers, oldest first in each topic.`,
      unchecked ? el('span', { class: 'dagger-key' }, ' ', mark(), ` ${UNCHECKED}.`) : null),
    groups.map((g) => el('section', { class: 'topic', 'data-topic': g.topic },
      el('h3', { text: topicTitle(g.topic) }),
      g.papers.map((p) => paperArticle(p, lane.id, lanesById)))));

  const table = el('section', { class: 'lane-sec', id: 'papers', 'aria-labelledby': 'h-papers' },
    el('h2', { id: 'h-papers', text: 'Every paper' }),
    el('p', { class: 'sec-note' }, 'Sort by date or name. ', el('a', { href: 'data/papers.bib', text: 'All BibTeX' }), ' in one file.',
      unchecked ? el('span', { class: 'dagger-key' }, ' ', mark(), ` ${UNCHECKED}.`) : null),
    el('div', { class: 'table-wrap' }, paperTable(all)));

  const others = el('nav', { class: 'lane-sec other-parts', 'aria-label': 'Parts' }, el('h2', { text: 'Other parts' }), partsList(lanes, lane.id));

  main.replaceChildren(head, adoptionSection(lane, adoption, lanesJson.labels, toDate), story, table, others);
  await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  openHash();
  addEventListener('hashchange', openHash);
  main.dataset.ready = '';
}

main().catch((e) => {
  const main = document.getElementById('lane');
  main.append(el('p', { class: 'lane-error', text: `The lane data did not load (${e.message}).` }));
  main.dataset.ready = '';
});
