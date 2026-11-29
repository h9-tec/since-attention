// The footer's provenance line, built from meta.json (used by the Vite build, so it needs no JS).
export function provenanceLine(meta) {
  if (!meta || !meta.counts) return 'Data not exported yet: run `uv run evo export-site`.';
  const c = meta.counts, a = c.access || {};
  const date = String(meta.build_date).slice(0, 10);
  const sha = meta.git_sha ? ` Data commit ${meta.git_sha.slice(0, 7)}${meta.git_dirty ? ' (with uncommitted changes)' : ''}.` : '';
  return `Built ${date} from ${c.papers} papers and ${a.ok} model configs read at pinned commits `
    + `(${c.releases} open releases tracked; ${a.refused} gated, ${a.missing} missing).${sha}`;
}

/** Link text for a source URL: arXiv ids as arXiv:<id>, else host plus a short path
 * (host/…/last-segment when the full path runs long), so two pages on one site read apart. */
export function sourceText(url, max = 40) {
  let u;
  try { u = new URL(url); } catch { return String(url ?? 'unknown'); }
  const host = u.hostname.replace(/^www\./, '');
  const arxiv = host === 'arxiv.org' && /^\/(abs|pdf)\/([^/]+?)(\.pdf)?$/.exec(u.pathname);
  if (arxiv) return `arXiv:${arxiv[2]}`;
  const segs = u.pathname.split('/').filter(Boolean);
  if (!segs.length) return host;
  const full = `${host}/${segs.join('/')}`;
  return full.length <= max || segs.length === 1 ? full : `${host}/…/${segs[segs.length - 1]}`;
}
