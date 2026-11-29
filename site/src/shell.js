// Shared page chrome. The nav and footer are static HTML (injected at build time by vite.config.js,
// so they work without JS); this wires the paper/blackboard toggle and marks the current page.
export function initShell() {
  const root = document.documentElement;
  const b = document.getElementById('mode');
  if (b) {
    const dark = () => root.dataset.mode === 'dark' || (!root.dataset.mode && matchMedia('(prefers-color-scheme: dark)').matches);
    const sync = () => { const d = dark(); b.setAttribute('aria-pressed', String(d)); b.textContent = d ? 'Paper' : 'Blackboard'; };
    b.hidden = false;
    b.addEventListener('click', () => {
      const d = b.getAttribute('aria-pressed') !== 'true';
      root.dataset.mode = d ? 'dark' : 'light';
      try { localStorage.setItem('te-mode', root.dataset.mode); } catch (e) { /* private mode */ }
      sync();
    });
    matchMedia('(prefers-color-scheme: dark)').addEventListener?.('change', sync);
    sync();
  }
}
