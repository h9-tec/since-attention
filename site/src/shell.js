// Shared page chrome. The nav and footer are static HTML (injected at build time by vite.config.js,
// so they work without JS); this wires the paper/blackboard toggle and marks the current page.
// Paper (light) is always the default: the system dark preference is ignored, and blackboard only
// comes on when the reader presses the toggle (remembered in localStorage).
export function initShell() {
  const root = document.documentElement;
  const b = document.getElementById('mode');
  if (b) {
    const dark = () => root.dataset.mode === 'dark';
    const sync = () => { const d = dark(); b.setAttribute('aria-pressed', String(d)); b.textContent = d ? 'Paper' : 'Blackboard'; };
    b.hidden = false;
    b.addEventListener('click', () => {
      root.dataset.mode = dark() ? 'light' : 'dark';
      try { localStorage.setItem('te-mode', root.dataset.mode); } catch (e) { /* private mode */ }
      sync();
    });
    sync();
  }
}
