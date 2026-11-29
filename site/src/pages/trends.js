// Entry for trends.html. The build writes every section from trends.json (src/charts/deltas.js),
// so the page reads without JS; this only wires the shared chrome, and fills the sections in the
// rare case the build ran before the data was exported.
import '../styles/site.css';
import { initShell } from '../shell.js';
import { loadData } from '../lib/data.js';
import { trendsSections } from '../charts/deltas.js';

initShell();

const rising = document.getElementById('rising');
if (rising && !rising.querySelector('.trends, .t-empty')) {
  Promise.all([loadData('trends'), loadData('lanes')]).then(([trends, lanes]) => {
    const s = trendsSections(trends, lanes);
    for (const id of ['method', 'rising', 'fading', 'analysis', 'thin', 'papers']) {
      document.getElementById(id).insertAdjacentHTML('beforeend', s[id]);
    }
  }).catch((e) => {
    const p = document.createElement('p');
    p.className = 't-empty';
    p.textContent = `The trend data could not load (${e.message}).`;
    rising.append(p);
  });
}
