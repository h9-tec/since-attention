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
  const phone = matchMedia('(max-width: 40rem)');
  const towerCtl = $('tower-ctl');
  const syncTower = (st) => {
    towerCtl.hidden = !(phone.matches && st?.fig?.encdec);
    for (const b of towerCtl.querySelectorAll('button')) b.setAttribute('aria-pressed', String(b.dataset.tower === fig.tower()));
  };
  const fig = mountFigure($('block'), reference, {
    phone: () => phone.matches,
    onYear(st) { input.value = String(st.year); out.textContent = String(st.year); renderText(st); syncTower(st); },
  });
  towerCtl.addEventListener('click', (e) => {
    const b = e.target.closest('button[data-tower]');
    if (!b) return;
    fig.setTower(b.dataset.tower);
    syncTower(fig.state());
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
  const redraw = () => { const st = fig.state(); if (st) { fig.render(st); syncTower(st); } };
  wide.addEventListener?.('change', redraw);
  phone.addEventListener?.('change', redraw);
  // phones draw Figure 1 at 1:1, so a new width (rotation) needs a new layout
  let lastW = $('block').getBoundingClientRect().width;
  addEventListener('resize', () => {
    const w = $('block').getBoundingClientRect().width;
    if (phone.matches && Math.abs(w - lastW) > 1) { lastW = w; redraw(); } else lastW = w;
  }, { passive: true });
  window.__setYear = (y) => set(y, false);
}

// Figure 2 needs papers.json (about 1.2 MB): fetch it, and the map code, only as the map section nears.
// Phones get a vertical timeline instead of the zoomable map; each is built the first time it is needed.
function lazyMap() {
  const section = $('lanes');
  if (!section) return;
  const phone = matchMedia('(max-width: 40rem)');
  let near = false, mapDone = false, tlDone = false;
  const fail = (e) => {
    const p = $('map-error');
    p.hidden = false;
    p.textContent = `Figure 2 could not load its data (${e.message}).`;
    throw e;
  };
  const start = () => {
    if (!near) return;
    if (phone.matches && !tlDone) {
      tlDone = true;
      Promise.all([import('../map/timeline.js'), loadData('papers'), loadData('lanes')])
        .then(([{ mountTimeline }, papers, lanes]) => { mountTimeline($('timeline'), papers, lanes); })
        .catch(fail);
    } else if (!phone.matches && !mapDone) {
      mapDone = true;
      Promise.all([import('../map/subway.js'), loadData('papers'), loadData('lanes')])
        .then(([{ mountMap }, papers, lanes]) => {
          const map = mountMap(papers, lanes);
          window.__selectPaper = map.select;
          window.__mapZoom = map.transform;
          window.__mapZoomTo = map.zoomTo;
          window.__mapReset = map.reset;
        })
        .catch(fail);
    }
  };
  phone.addEventListener?.('change', start);
  const go = () => { near = true; start(); };
  if (!('IntersectionObserver' in window)) { go(); return; }
  const io = new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) { io.disconnect(); go(); }
  }, { rootMargin: '400px 0px' });
  io.observe(section);
}
lazyMap();

main().catch((e) => {
  const p = $('fig-error');
  if (p) { p.hidden = false; p.textContent = `Figure 1 could not load its data (${e.message}).`; }
  throw e;
});
