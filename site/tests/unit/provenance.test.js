import { describe, it, expect } from 'vitest';
import { provenanceLine, isUnchecked, safeHref, sourceLink, sourceTypeText, claimDateText } from '../../src/lib/provenance.js';

describe('provenanceLine', () => {
  it('states build date, paper count and config count', () => {
    const meta = { build_date: '2026-11-29T10:19:53+00:00', git_sha: '815cb8ff3e42', git_dirty: false, counts: { papers: 931, releases: 89, access: { ok: 78, refused: 5, missing: 6 } } };
    expect(provenanceLine(meta)).toBe('Built 2026-11-29 from 931 papers and 78 model configs read at pinned commits (89 open releases tracked; 5 gated, 6 missing). Data commit 815cb8f.');
  });
  it('says so when meta is absent', () => {
    expect(provenanceLine(null)).toMatch(/not exported/);
  });
});

describe('isUnchecked', () => {
  it('flags unverified papers and every web source, verified or not', () => {
    expect(isUnchecked({ verified: true, source: '1706.03762' })).toBe(false);
    expect(isUnchecked({ verified: null, source: '1706.03762' })).toBe(true);
    expect(isUnchecked({ verified: true, source: 'https://cdn.openai.com/x.pdf' })).toBe(true);
    expect(isUnchecked({ verified: false, source: 'http://example.com' })).toBe(true);
  });
});

describe('safeHref', () => {
  it('passes http(s) URLs and nothing else', () => {
    expect(safeHref('https://a.b/c')).toBe('https://a.b/c');
    expect(safeHref(' http://a.b ')).toBe('http://a.b');
    expect(safeHref('javascript:alert(1)')).toBeNull();
    expect(safeHref('data:text/html,x')).toBeNull();
    expect(safeHref(null)).toBeNull();
  });
});

describe('sourceLink', () => {
  it('links arXiv ids and http(s) URLs only', () => {
    expect(sourceLink('1706.03762')).toEqual({ href: 'https://arxiv.org/abs/1706.03762', text: 'arXiv:1706.03762' });
    expect(sourceLink('https://openai.com/blog/x').href).toBe('https://openai.com/blog/x');
    expect(sourceLink('javascript:alert(1)')).toEqual({ href: null, text: 'javascript:alert(1)' });
    expect(sourceLink('mailto:a@b.c').href).toBeNull();
  });
});

describe('claim labels', () => {
  it('reads source types and says when a date is the model release', () => {
    expect(sourceTypeText('vendor-repo')).toBe('vendor repository');
    expect(sourceTypeText('third-party')).toBe('third party');
    expect(claimDateText({ date: '2023-03', date_basis: 'model-release' })).toBe('2023-03 (model release)');
    expect(claimDateText({ date: '2023-05', date_basis: 'source' })).toBe('2023-05');
  });
});
