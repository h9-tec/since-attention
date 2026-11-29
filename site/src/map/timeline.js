// Figure 2 on phones: the subway map's lanes as a vertical timeline you can read at arm's length.
// One collapsible <details> per part of the block; each opens on its most important papers (the
// map's station weight), oldest first, with a button for the rest. Every paper links to its entry
// on the part's page. Desktop keeps the zoomable map (subway.js).
import { annotate } from './layout.js';

export const SHOWN = 8;

const byDate = (a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : a.name.localeCompare(b.name));
const byWeight = (a, b) => (b.weight || 0) - (a.weight || 0) || byDate(a, b);

/** The papers a lane opens on: its SHOWN heaviest, in date order. Pure, for the unit test. */
export function topPapers(papers, n = SHOWN) {
  return [...papers].sort(byWeight).slice(0, n).sort(byDate);
}

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null) continue;
    if (k === 'text') e.textContent = v; else if (k === 'style') e.style.cssText = v; else e.setAttribute(k, v);
  }
  e.append(...kids.filter((k) => k != null));
  return e;
}

function item(p) {
  const href = `lane.html?l=${encodeURIComponent(p.lane)}#${encodeURIComponent(p.id)}`;
  return el('li', { class: `tl-p${p.shipped_in.length ? ' shipped' : ''}`, 'data-id': p.id },
    el('span', { class: 'tl-y num', text: String(p.date).slice(0, 4) }),
    el('div', { class: 'tl-b' },
      el('a', { class: 'tl-a', href, text: p.name }),
      el('p', { class: 'tl-fix', text: p.fix })));
}

/** Draws the phone timeline into `root`. Returns {root}. */
export function mountTimeline(root, rawPapers, lanesJson) {
  const papers = annotate(rawPapers);
  root.replaceChildren();
  for (const lane of lanesJson.lanes) {
    const ps = papers.filter((p) => p.lane === lane.id);
    if (!ps.length) continue;
    const list = el('ol', { class: 'tl-list' }, ...topPapers(ps).map(item));
    const rest = ps.length > SHOWN
      ? el('button', { type: 'button', class: 'tl-more', text: `Show all ${ps.length}` })
      : null;
    rest?.addEventListener('click', () => {
      list.replaceChildren(...[...ps].sort(byDate).map(item));
      rest.remove();
      list.querySelector('a')?.focus();
    });
    root.append(el('details', { class: 'tl-lane', 'data-lane': lane.id, style: `--lane: var(${lane.color})` },
      el('summary', {},
        el('span', { class: 'tl-name', text: lane.name }),
        el('span', { class: 'tl-n num', text: `${ps.length} papers` })),
      list, rest,
      el('p', { class: 'tl-page' }, el('a', { href: `lane.html?l=${encodeURIComponent(lane.id)}`, text: `${lane.name} page` }))));
  }
  root.hidden = false;
  return { root };
}
