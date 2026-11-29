// Exports the site's figures as standalone SVG files for the README (repo-root assets/):
//   figure-2017.svg, figure-2026.svg   the home hero (Figure 1) at those years
//   map-overview.svg                   the home subway map (Figure 2) at k=1
//   adoption-<lane>.svg                each config-backed lane page's headline chart
// It builds the site, serves it with `vite preview`, and serialises each SVG with its computed
// styles written inline (light mode, reduced motion), web fonts swapped for system fallbacks
// (GitHub's image proxy cannot load fonts), interactive attributes removed and a <title> and
// <desc> added. It also copies figure-2017.svg into site/public/ for the home page's noscript.
// Run from site/: `node scripts/export-svgs.mjs` (needs site/public/data, from `npm run data`).
import { spawn, execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync, copyFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { chromium } from '@playwright/test';

const SITE = resolve(import.meta.dirname, '..');
const OUT = resolve(SITE, '..', 'assets');
const PORT = Number(process.env.TE_EXPORT_PORT) || 4440;
const BASE = `http://127.0.0.1:${PORT}/`;

const lanesJson = JSON.parse(readFileSync(resolve(SITE, 'public/data/lanes.json'), 'utf8'));
const reference = JSON.parse(readFileSync(resolve(SITE, 'public/data/reference.json'), 'utf8'));

async function waitFor(url, ms = 30_000) {
  const t0 = Date.now();
  while (Date.now() - t0 < ms) {
    try { if ((await fetch(url)).ok) return; } catch { /* not up yet */ }
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error(`preview server did not answer at ${url}`);
}

// Runs in the page: returns the SVG markup of `sel` with computed styles inlined.
function serialize({ sel, title, desc, dropSel }) {
  const svg = document.querySelector(sel);
  if (!svg) throw new Error(`no ${sel}`);
  const FONT = {
    serif: "'CMU Serif', 'Latin Modern Roman', 'STIX Two Text', Georgia, 'Times New Roman', serif",
    body: "'STIX Two Text', 'STIX Two', Georgia, 'Times New Roman', serif",
    mono: "'CMU Typewriter Text', 'Latin Modern Mono', ui-monospace, Menlo, Consolas, 'DejaVu Sans Mono', monospace",
  };
  const family = (f) => (/Typewriter|monospace/i.test(f) ? FONT.mono : /Computer Modern Serif/.test(f) ? FONT.serif : FONT.body);
  const cv = document.createElement('canvas'); cv.width = cv.height = 1;
  const ctx = cv.getContext('2d', { willReadFrequently: true });
  const cache = new Map();
  // any CSS colour (oklch included) -> #rrggbb plus an opacity, the forms every SVG renderer reads
  const rgb = (c) => {
    if (cache.has(c)) return cache.get(c);
    let out;
    if (!c || c === 'none') out = { hex: 'none', a: 1 };
    else if (c === 'transparent' || /^rgba\(0, 0, 0, 0\)$/.test(c)) out = { hex: 'none', a: 1 };
    else {
      ctx.clearRect(0, 0, 1, 1); ctx.fillStyle = '#000'; ctx.fillStyle = c; ctx.fillRect(0, 0, 1, 1);
      const [r, g, b, a] = ctx.getImageData(0, 0, 1, 1).data;
      out = a === 0 ? { hex: 'none', a: 1 } : { hex: '#' + [r, g, b].map((v) => v.toString(16).padStart(2, '0')).join(''), a: +(a / 255).toFixed(3) };
    }
    cache.set(c, out);
    return out;
  };
  const PAINT = ['fill', 'stroke'];
  const PLAIN = { 'stroke-width': '1px', 'stroke-dasharray': 'none', 'stroke-linecap': 'butt', 'stroke-linejoin': 'miter',
    'fill-opacity': '1', 'stroke-opacity': '1', opacity: '1', 'fill-rule': 'nonzero', 'paint-order': 'normal',
    'marker-end': 'none', 'marker-start': 'none', 'vector-effect': 'none', 'shape-rendering': 'auto' };
  const TEXT = { 'font-size': null, 'font-weight': '400', 'font-style': 'normal', 'text-anchor': 'start',
    'dominant-baseline': 'auto', 'letter-spacing': 'normal', 'font-variant-numeric': 'normal', 'alignment-baseline': 'auto' };
  const GEOM = ['rx', 'ry']; // set from CSS on some rects (`.frame { rx: 14 }`)

  const clone = svg.cloneNode(true);
  const src = [svg, ...svg.querySelectorAll('*')];
  const dst = [clone, ...clone.querySelectorAll('*')];
  const drop = new Set(dropSel ? [...svg.querySelectorAll(dropSel)] : []);
  const remove = [];
  src.forEach((el, i) => {
    const out = dst[i];
    const tag = el.tagName.toLowerCase();
    if (drop.has(el)) { remove.push(out); return; }
    if (['title', 'desc', 'defs', 'clippath', 'marker', 'style'].includes(tag) || el.closest('defs, clipPath, marker, title, desc') && el !== svg && !['path', 'rect', 'circle'].includes(tag)) return;
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden' || (+cs.opacity === 0 && el !== svg)) { remove.push(out); return; }
    const st = [];
    for (const p of PAINT) {
      const v = cs.getPropertyValue(p);
      if (v.startsWith('url(')) { st.push(`${p}:${v.replace(/url\("?[^#]*(#[^")]+)"?\)/, 'url($1)')}`); continue; }
      const c = rgb(v);
      if (p === 'fill' && c.hex === '#000000' && c.a === 1) continue; // SVG default
      if (p === 'stroke' && c.hex === 'none') continue;
      st.push(`${p}:${c.hex}`);
      if (c.a !== 1) st.push(`${p}-opacity:${+(c.a * (+cs.getPropertyValue(`${p}-opacity`) || 1)).toFixed(3)}`);
    }
    for (const [p, d] of Object.entries(PLAIN)) {
      let v = cs.getPropertyValue(p);
      if (v === d || v === '') continue;
      if ((p === 'fill-opacity' || p === 'stroke-opacity') && st.some((s) => s.startsWith(`${p}:`))) continue;
      if (p.startsWith('marker')) v = v.replace(/url\("?[^#]*(#[^")]+)"?\)/, 'url($1)');
      st.push(`${p}:${v}`);
    }
    if (['text', 'tspan', 'textpath'].includes(tag)) {
      if (tag === 'text' || el.parentElement?.tagName.toLowerCase() !== 'text' || cs.fontFamily !== getComputedStyle(el.parentElement).fontFamily) st.push(`font-family:${family(cs.fontFamily)}`);
      // pin each run of text to the width it has in the site's own font, so a wider fallback
      // font squeezes to fit instead of spilling out of its box
      if (tag === 'text' && [...el.children].every((c) => c.tagName.toLowerCase() === 'title') && el.textContent.trim()) {
        const w = el.getComputedTextLength();
        if (w > 0) { out.setAttribute('textLength', w.toFixed(1)); out.setAttribute('lengthAdjust', 'spacingAndGlyphs'); }
      }
      for (const [p, d] of Object.entries(TEXT)) {
        const v = cs.getPropertyValue(p);
        if (v !== d && v !== '') st.push(`${p}:${v}`);
      }
    }
    // a CSS transform (the hero moves its rows with style.transform) becomes the attribute
    if (cs.transform && cs.transform !== 'none' && el !== svg) {
      const [ox, oy] = cs.transformOrigin.split(' ').map(parseFloat);
      const m = cs.transform;
      out.setAttribute('transform', ox || oy ? `translate(${ox} ${oy}) ${m} translate(${-ox} ${-oy})` : m);
    }
    for (const p of GEOM) {
      const v = cs.getPropertyValue(p);
      if (v && v !== 'auto' && !el.hasAttribute(p)) out.setAttribute(p, parseFloat(v));
    }
    // drop everything a static image does not need
    for (const a of [...out.attributes]) {
      const n = a.name;
      if (n === 'class' || n === 'style' || n === 'tabindex' || n === 'role' || n === 'focusable' || /^on/.test(n) || /^aria-/.test(n) || /^data-/.test(n)) out.removeAttribute(n);
    }
    if (st.length) out.setAttribute('style', st.join(';'));
  });
  remove.forEach((n) => n.remove());
  // keep only ids something points at
  const markup0 = clone.outerHTML;
  const used = new Set([...markup0.matchAll(/url\(#([^)]+)\)|href="#([^"]+)"/g)].map((m) => m[1] || m[2]));
  clone.querySelectorAll('[id]').forEach((n) => { if (!used.has(n.id)) n.removeAttribute('id'); });
  clone.querySelectorAll(':scope > title, :scope > desc').forEach((n) => n.remove());
  clone.removeAttribute('id');
  clone.removeAttribute('aria-labelledby');
  clone.removeAttribute('aria-label');
  // grow the viewBox to hold anything drawn past it (the hero's N× sits at the edge), plus a margin
  const vb0 = svg.viewBox.baseVal, bb = svg.getBBox(), M = 8;
  const x0 = Math.floor(Math.min(vb0.x, bb.x - M)), y0 = Math.floor(Math.min(vb0.y, bb.y - M));
  const x1 = Math.ceil(Math.max(vb0.x + vb0.width, bb.x + bb.width + M)), y1 = Math.ceil(Math.max(vb0.y + vb0.height, bb.y + bb.height + M));
  const vb = { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  clone.setAttribute('viewBox', `${vb.x} ${vb.y} ${vb.width} ${vb.height}`);
  clone.setAttribute('width', String(vb.width));
  clone.setAttribute('height', String(vb.height));
  clone.setAttribute('role', 'img');
  clone.setAttribute('aria-labelledby', 'title desc');
  const paper = rgb(getComputedStyle(document.body).backgroundColor).hex;
  const ink = rgb(getComputedStyle(document.body).color).hex;
  clone.setAttribute('style', `background:${paper};color:${ink}`);
  const NS = 'http://www.w3.org/2000/svg';
  const bg = document.createElementNS(NS, 'rect');
  for (const [k, v] of Object.entries({ x: vb.x, y: vb.y, width: vb.width, height: vb.height, fill: paper })) bg.setAttribute(k, v);
  const t = document.createElementNS(NS, 'title'); t.id = 'title'; t.textContent = title;
  const d = document.createElementNS(NS, 'desc'); d.id = 'desc'; d.textContent = desc;
  clone.prepend(t, d, bg);
  return clone.outerHTML;
}

// one shape per line for readable diffs; never inside <text>, where a newline is a space
const tidy = (s) => `${s.replace(/>(?=<(g|\/g|path|rect|circle|line|polyline|polygon|text|defs|clipPath|marker)[\s>])/g, '>\n')}\n`;

async function main() {
  execFileSync('npx', ['vite', 'build', '--logLevel', 'warn'], { cwd: SITE, stdio: 'inherit' });
  const server = spawn('npx', ['vite', 'preview', '--host', '127.0.0.1', '--port', String(PORT), '--strictPort'], { cwd: SITE, stdio: ['ignore', 'ignore', 'inherit'], detached: true });
  const stop = () => { try { process.kill(-server.pid, 'SIGTERM'); } catch { /* already gone */ } };
  process.on('exit', stop);
  const written = [];
  let browser;
  try {
    await waitFor(BASE);
    browser = await chromium.launch();
    const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: 'light', reducedMotion: 'reduce', deviceScaleFactor: 1 });
    await ctx.addInitScript(() => { try { localStorage.removeItem('te-mode'); } catch { /* none */ } });
    const page = await ctx.newPage();
    const errors = [];
    page.on('pageerror', (e) => errors.push(e));
    const save = async (file, args) => {
      await page.evaluate(() => document.fonts.ready);
      const svg = await page.evaluate(serialize, args);
      writeFileSync(resolve(OUT, file), tidy(svg));
      written.push(file);
    };
    mkdirSync(OUT, { recursive: true });

    await page.goto(BASE);
    await page.waitForFunction(() => typeof window.__setYear === 'function');
    for (const year of [2017, 2026]) {
      await page.evaluate((y) => window.__setYear(y), year);
      await page.waitForFunction((y) => document.getElementById('year-out').textContent === String(y), year);
      await page.waitForTimeout(100);
      const r = reference.find((x) => x.year === year);
      const changes = await page.$$eval('#changes li', (lis) => lis.map((l) => l.textContent.trim()));
      await save(`figure-${year}.svg`, {
        sel: '#block',
        title: `Figure 1 as of ${year}: ${r.label}`,
        desc: `The Transformer block redrawn for ${r.label} (${r.cite}).${changes.length ? ` Changes marked: ${changes.join('; ')}.` : ''}`,
      });
    }

    await page.locator('#lanes').scrollIntoViewIfNeeded();
    await page.waitForFunction(() => typeof window.__mapZoomTo === 'function' && document.querySelectorAll('#map g').length > 5);
    await page.waitForTimeout(200);
    const meta = JSON.parse(readFileSync(resolve(SITE, 'public/data/meta.json'), 'utf8'));
    await save('map-overview.svg', {
      sel: '#map',
      title: `Figure 2: ${meta.counts.papers} papers by part of the block and year`,
      desc: 'Subway map: one line per part of the Transformer block, one station per paper at its arXiv v1 month. Filled stations shipped in a flagship model; lines between parts mark a paper building on another part.',
    });

    if (errors.length) throw errors[0];
    for (const lane of lanesJson.lanes.filter((l) => l.fields.length && l.headline)) {
      await page.goto(`${BASE}lane.html?l=${lane.id}`);
      await page.waitForSelector('#lane[data-ready]');
      const fig = `figure.adopt[data-field="${lane.headline.field}"]`;
      await page.waitForSelector(`${fig} .plot svg`);
      await page.waitForTimeout(100);
      const title = await page.$eval(`${fig} figcaption h3`, (h) => h.textContent.trim());
      const label = lane.headline.show_as === 'inverse' ? 'hybrid share' : lane.headline.label;
      await save(`adoption-${lane.id}.svg`, {
        sel: `${fig} .plot svg`,
        dropSel: '.hits, .cross',
        title: `${lane.name}: ${title}, open decoder releases by year`,
        desc: `Share of open decoder releases per year by variant, read from pinned config.json files; n under each year. Accent line: ${label}. ${lane.headline.note}.`,
      });
    }
    if (errors.length) throw errors[0];
  } finally {
    await browser?.close();
    stop();
  }
  copyFileSync(resolve(OUT, 'figure-2017.svg'), resolve(SITE, 'public/figure-2017.svg'));
  for (const f of written) console.log(`wrote assets/${f}`);
}

main().catch((e) => { console.error(e); process.exitCode = 1; });
