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

/** The one rule for the "source not machine-checked" mark: no verified flag, or a web source
 * (a verified flag on a web page only means the record was reviewed, not checked against arXiv).
 * evo/readme.py counts with the same rule. */
export const isUnchecked = (p) => p.verified !== true || /^https?:/.test(p.source);

/** The URL when it is http(s), else null: data-supplied links never get another scheme. */
export function safeHref(u) {
  return typeof u === 'string' && /^https?:\/\//i.test(u.trim()) ? u.trim() : null;
}

/** {href, text} for a paper source: arXiv ids link to the abstract, http(s) URLs to themselves,
 * anything else is plain text (href null). */
export function sourceLink(src) {
  if (/^\d{4}\.\d{4,5}(v\d+)?$/.test(src)) return { href: `https://arxiv.org/abs/${src}`, text: `arXiv:${src}` };
  const href = safeHref(src);
  return href ? { href, text: sourceText(href) } : { href: null, text: String(src ?? 'unknown') };
}

/** A claim's source_type as read on the page ("vendor-repo" -> "vendor repository"). */
const SOURCE_TYPE = { 'vendor-repo': 'vendor repository' };
export const sourceTypeText = (t) => SOURCE_TYPE[t] ?? String(t ?? 'unknown').replaceAll('-', ' ');

/** A claim's date, marked when the source gave none and the model's release month stands in. */
export const claimDateText = (c) => `${c.date}${c.date_basis === 'model-release' ? ' (model release)' : ''}`;

/** The year the data reaches, from meta.json data_as_of (YYYY-MM): charts mark it "to date".
 * null when meta has no data_as_of, so no year is called partial from the build clock. */
export const dataYear = (meta) => (meta?.data_as_of ? Number(String(meta.data_as_of).slice(0, 4)) : null);
