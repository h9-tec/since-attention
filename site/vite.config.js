import { defineConfig } from 'vite';
import { readFileSync, existsSync } from 'node:fs';
import { resolve, basename } from 'node:path';
import { provenanceLine } from './src/lib/provenance.js';
import { stateFor } from './src/hero/state.js';
import { stripHtml } from './src/charts/sparkline.js';
import { GEOM } from './src/map/layout.js';
import { trendsSections } from './src/charts/deltas.js';
import { renderClosedModels } from './src/pages/closed.js';
import { indexHtml } from './src/model/sheet.js';
import { sections, inline } from './src/lib/method-md.js';

const root = import.meta.dirname;
const PAGES = ['index', 'lane', 'model', 'closed', 'trends', 'data'];
const NAV = [['lane', 'lane.html?l=attention', 'Parts'], ['model', 'model.html', 'Models'], ['closed', 'closed.html', 'Closed models'], ['trends', 'trends.html', 'Trends'], ['data', 'data.html', 'Data']];

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const readData = (name) => {
  const p = resolve(root, 'public/data', `${name}.json`);
  return existsSync(p) ? JSON.parse(readFileSync(p, 'utf8')) : null;
};

const HEAD = `<script>(function(){var d=document.documentElement;try{var m=localStorage.getItem('te-mode');if(m)d.dataset.mode=m;}catch(e){}})();</script>
<link rel="preload" href="fonts/cmunrm.woff" as="font" type="font/woff" crossorigin>
<link rel="preload" href="fonts/stix-two-text-latin-400-normal.woff2" as="font" type="font/woff2" crossorigin>`;

function nav(page) {
  const links = NAV.map(([id, href, label]) => `<a href="${href}"${id === page ? ' aria-current="page"' : ''}>${label}</a>`).join('\n    ');
  return `<header class="nav container">
  <a class="wordmark" href="./" aria-label="Transformer evolution, home">transformer<span class="wordmark-sep">/</span>evolution</a>
  <nav aria-label="Site">
    ${links}
    <button type="button" class="mode" id="mode" aria-pressed="false" hidden>Blackboard</button>
  </nav>
</header>`;
}

// The 2017 state, written into the page so it reads without JS (the SVG itself arrives in Task 12).
function hero2017(reference) {
  const st = reference && stateFor(reference, 2017);
  if (!st) return { model: '', cite: '', changes: '', spec: '', caption: '' };
  return {
    model: esc(st.label), cite: esc(`(${st.cite})`), caption: esc(st.caption),
    changes: st.changes.map((c) => `<li>${c.href ? `<a class="ref" href="${esc(c.href)}">${esc(c.text)}</a>` : `<span class="ref">${esc(c.text)}</span>`}</li>`).join(''),
    spec: st.spec.map((f) => `<div data-fact="${f.key}"><dt>${esc(f.name)} ${f.href ? `<a class="basis basis-${f.basis}" href="${esc(f.href)}">${esc(f.basis)}</a>` : `<span class="basis basis-${f.basis}">${esc(f.basis)}</span>`}</dt><dd class="num">${esc(f.display)}</dd></div>`).join(''),
  };
}

function partsToc(lanes) {
  if (!lanes) return '<li>Lane data not exported yet.</li>';
  return lanes.lanes.map((l) => `<li><a href="lane.html?l=${esc(l.id)}" style="--lane: var(${esc(l.color)})" title="${esc(l.lead)}">${esc(l.name)}</a></li>`).join('\n      ');
}

// The Hallmark stamp and waivers (the comment block at the top of site.css) must stay the first
// lines of the shipped stylesheet; minification strips comments, so put them back on emit.
function stampPlugin() {
  return {
    name: 'te-css-stamp',
    generateBundle(_, bundle) {
      const src = readFileSync(resolve(root, 'src/styles/site.css'), 'utf8');
      const head = src.slice(0, src.indexOf('@import')).trim();
      for (const f of Object.values(bundle)) {
        if (f.type === 'asset' && f.fileName.endsWith('.css')) f.source = `${head}\n${f.source}`;
      }
    },
  };
}

// Same-origin assets need no crossorigin attribute; without it the built pages also open from
// file:// with their stylesheet (fonts and modules still need http).
function sameOriginPlugin() {
  return {
    name: 'te-same-origin',
    transformIndexHtml: { order: 'post', handler: (html) => html.replace(/<(script type="module"|link rel="stylesheet"|link rel="modulepreload") crossorigin/g, '<$1') },
  };
}

// Method folds and the limitations list both come from data/METHOD.md (single source).
function methodHtml(part) {
  const secs = sections(readFileSync(resolve(root, '../data/METHOD.md'), 'utf8'));
  if (part === 'limits') return secs.find((s) => s.title === 'Known limitations').html;
  return secs.filter((s) => !['Known limitations', 'Licences'].includes(s.title))
    .map((s) => `<details><summary>${inline(s.title)}</summary>\n${s.html}\n</details>`).join('\n');
}

function pagesPlugin() {
  return {
    name: 'te-pages',
    transformIndexHtml(html, ctx) {
      const page = basename(ctx.filename, '.html');
      const meta = readData('meta'), lanes = readData('lanes'), h = hero2017(readData('reference'));
      const adoption = page === 'index' ? readData('adoption') : null;
      const papers = page === 'index' ? readData('papers') : null;
      const trends = page === 'trends' && lanes ? readData('trends') : null;
      const t = trends ? trendsSections(trends, lanes) : {};
      const models = page === 'model' ? indexHtml(readData('shipped'), readData('reported')) : '';
      const mapLanes = lanes && papers ? lanes.lanes.filter((l) => papers.some((p) => p.lane === l.id)).length : 12;
      return html
        .replace('<!--head-->', HEAD)
        .replace('<!--nav-->', nav(page))
        .replace('<!--footer-->', `<footer class="foot container"><p>${esc(provenanceLine(meta))} <a href="fonts/OFL.txt">Font licences</a>.</p></footer>`)
        .replace(/<!--trends:(\w+)-->/g, (_, k) => t[k] ?? '')
        .replace('<!--parts-->', partsToc(lanes))
        .replace('<!--models-->', models)
        .replace('<!--strip-->', lanes && adoption ? stripHtml(lanes, adoption) : '<li>Adoption data not exported yet.</li>')
        .replaceAll('{{mapH}}', String(GEOM.TOP + GEOM.LANE_H * mapLanes + 10))
        .replace('<!--closed-models-->', () => renderClosedModels(readData('reported'), esc))
        .replace('<!--hero:model-->', h.model).replace('<!--hero:cite-->', h.cite)
        .replace('<!--hero:changes-->', h.changes).replace('<!--hero:spec-->', h.spec).replace('<!--hero:caption-->', h.caption)
        .replaceAll('{{papers}}', meta ? String(meta.counts.papers) : 'all')
        .replaceAll('{{lanes}}', papers ? String(mapLanes) : lanes ? String(lanes.lanes.length) : '')
        .replace('<!--method-->', () => methodHtml('method'))
        .replace('<!--limitations-->', () => methodHtml('limits'))
        .replace('<!--citation-->', () => esc(readFileSync(resolve(root, '../CITATION.cff'), 'utf8')));
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [pagesPlugin(), stampPlugin(), sameOriginPlugin()],
  build: {
    rollupOptions: { input: Object.fromEntries(PAGES.map((p) => [p, resolve(root, `${p}.html`)])) },
  },
});
