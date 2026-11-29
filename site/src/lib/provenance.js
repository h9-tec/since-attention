// The footer's provenance line, built from meta.json (used by the Vite build, so it needs no JS).
export function provenanceLine(meta) {
  if (!meta || !meta.counts) return 'Data not exported yet: run `uv run evo export-site`.';
  const c = meta.counts, a = c.access || {};
  const date = String(meta.build_date).slice(0, 10);
  const sha = meta.git_sha ? ` Data commit ${meta.git_sha.slice(0, 7)}${meta.git_dirty ? ' (with uncommitted changes)' : ''}.` : '';
  return `Built ${date} from ${c.papers} papers and ${a.ok} model configs read at pinned commits `
    + `(${c.releases} open releases tracked; ${a.refused} gated, ${a.missing} missing).${sha}`;
}
