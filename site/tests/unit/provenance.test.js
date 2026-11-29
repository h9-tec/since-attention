import { describe, it, expect } from 'vitest';
import { provenanceLine } from '../../src/lib/provenance.js';

describe('provenanceLine', () => {
  it('states build date, paper count and config count', () => {
    const meta = { build_date: '2026-11-29T10:19:53+00:00', git_sha: '815cb8ff3e42', git_dirty: false, counts: { papers: 931, releases: 89, access: { ok: 78, refused: 5, missing: 6 } } };
    expect(provenanceLine(meta)).toBe('Built 2026-11-29 from 931 papers and 78 model configs read at pinned commits (89 open releases tracked; 5 gated, 6 missing). Data commit 815cb8f.');
  });
  it('says so when meta is absent', () => {
    expect(provenanceLine(null)).toMatch(/not exported/);
  });
});
