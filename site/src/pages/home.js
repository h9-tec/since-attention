import '../styles/site.css';
import { initShell } from '../shell.js';
import { loadData } from '../lib/data.js';
import { mountFigure } from '../hero/figure.js';

document.documentElement.classList.add('js'); // the hero runs: give the scroll its length
initShell();

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };

function renderText(st) {
  $('ref-model').textContent = st.label;
  $('ref-cite').textContent = `(${st.cite})`;
  const ol = $('changes');
  ol.replaceChildren(...st.changes.map((c) => {
    const li = el('li');
    if (c.href) { const a = el('a', 'ref', c.text); a.href = c.href; li.append(a); } else li.append(el('span', 'ref', c.text));
    return li;
  }));
  const sp = $('spec');
  sp.replaceChildren(...st.spec.map((f) => {
    const dv = el('div'); dv.dataset.fact = f.key;
    const dd = el('dd', 'num', f.display);
    const basis = f.basis + (f.confidence ? `, ${f.confidence.replace(/-/g, ' ')}` : '');
    const tagEl = f.href ? el('a', `basis basis-${f.basis}`, basis) : el('span', `basis basis-${f.basis}`, basis);
    if (f.href) { tagEl.href = f.href; tagEl.title = `Source: ${f.href}`; }
    const dt = el('dt', null, `${f.name} `); dt.append(tagEl);
    dv.append(dt, dd);
    return dv;
  }));
  $('fig-cap-text').textContent = st.caption;
}

async function main() {
  const reference = await loadData('reference');
  // Figure 1 measures its labels to wrap them: let the web fonts land first (bounded wait)
  await Promise.race([document.fonts?.ready, new Promise((r) => setTimeout(r, 1500))]);
  const input = $('year'), out = $('year-out'), section = $('figure');
  const wide = matchMedia('(min-width: 60.01rem)');
  const fig = mountFigure($('block'), reference, {
    onYear(st) { input.value = String(st.year); out.textContent = String(st.year); renderText(st); },
  });
  const [lo, hi] = fig.range;
  input.min = String(lo); input.max = String(hi);

  function set(y, fromScroll) {
    const before = fig.state();
    const st = fig.setYear(y);
    if (st === before || fromScroll || !wide.matches) return;
    // keep the page scroll in step with the year on wide screens, where scroll drives the figure
    const span = section.offsetHeight - innerHeight;
    const top = section.getBoundingClientRect().top + scrollY;
    scrollTo({ top: top + ((st.year - lo) / (hi - lo)) * span, behavior: 'instant' });
  }
  input.addEventListener('input', () => set(+input.value, false));
  let ticking = false;
  addEventListener('scroll', () => {
    if (ticking || !wide.matches) return;
    ticking = true;
    requestAnimationFrame(() => {
      ticking = false;
      const r = section.getBoundingClientRect();
      const span = section.offsetHeight - innerHeight;
      if (span <= 0 || r.bottom < 0) return;
      set(lo + Math.max(0, Math.min(1, -r.top / span)) * (hi - lo), true);
    });
  }, { passive: true });
  set(lo, true);
  // the hero frames itself differently on wide (height-bound) and narrow (width-bound) screens
  wide.addEventListener?.('change', () => { const st = fig.state(); if (st) fig.render(st); });
  window.__setYear = (y) => set(y, false);
}

// Figure 2 needs papers.json (about 1.2 MB): fetch it, and the map code, only as the map section nears.
function lazyMap() {
  const section = $('lanes');
  if (!section) return;
  let started = false;
  const start = () => {
    if (started) return;
    started = true;
    Promise.all([import('../map/subway.js'), loadData('papers'), loadData('lanes')])
      .then(([{ mountMap }, papers, lanes]) => {
        const map = mountMap(papers, lanes);
        window.__selectPaper = map.select;
        window.__mapZoom = map.transform;
        window.__mapZoomTo = map.zoomTo;
        window.__mapReset = map.reset;
      })
      .catch((e) => {
        const p = $('map-error');
        p.hidden = false;
        p.textContent = `Figure 2 could not load its data (${e.message}).`;
        throw e;
      });
  };
  if (!('IntersectionObserver' in window)) { start(); return; }
  const io = new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) { io.disconnect(); start(); }
  }, { rootMargin: '400px 0px' });
  io.observe(section);
}
lazyMap();

main().catch((e) => {
  const p = $('fig-error');
  if (p) { p.hidden = false; p.textContent = `Figure 1 could not load its data (${e.message}).`; }
  throw e;
});
