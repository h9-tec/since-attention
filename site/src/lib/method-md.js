// Renders data/METHOD.md at build time (vite pagesPlugin), so the page cannot drift from the file.
// Handles only what METHOD.md uses: ## sections, paragraphs, - lists, `code`, **bold**, *italic*, links.
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const safeHref = (h) => /^https?:\/\/\S+$/.test(h) || (!/^[a-z][a-z0-9+.-]*:/i.test(h) && !h.startsWith('//'));

export function inline(text) {
  const codes = [];
  let s = esc(text).replace(/`([^`]+)`/g, (_, c) => `\u0000${codes.push(`<code>${c}</code>`) - 1}\u0000`);
  s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (m, t, h) => {
    const href = h.replace(/&amp;/g, '&');
    return safeHref(href) ? `<a href="${esc(href)}">${t}</a>` : t;
  });
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>').replace(/\*([^*]+)\*/g, '<em>$1</em>');
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => codes[Number(i)]);
}

function blocks(lines) {
  const out = [];
  let para = [], list = [];
  const flush = () => {
    if (para.length) out.push(`<p>${inline(para.join(' '))}</p>`);
    if (list.length) out.push(`<ul>${list.map((l) => `<li>${inline(l)}</li>`).join('')}</ul>`);
    para = []; list = [];
  };
  for (const line of lines) {
    if (!line.trim()) flush();
    else if (line.startsWith('- ')) { if (para.length) flush(); list.push(line.slice(2)); }
    else { if (list.length) flush(); para.push(line.trim()); }
  }
  flush();
  return out.join('\n');
}

export function sections(md) {
  const out = [];
  let cur = null;
  for (const line of md.split('\n')) {
    if (line.startsWith('## ')) { cur = { title: line.slice(3).trim(), lines: [] }; out.push(cur); }
    else if (cur) cur.lines.push(line);
  }
  return out.map((s) => ({ title: s.title, html: blocks(s.lines) }));
}
