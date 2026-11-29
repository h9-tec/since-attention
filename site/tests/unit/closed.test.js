import { describe, it, expect } from 'vitest';
import { renderClosedModels } from '../../src/pages/closed.js';

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const claim = (over) => ({ field: 'context', value: '8192', source_url: 'https://openai.com/x', source_type: 'vendor-blog', date: '2023-03', date_basis: 'source', confidence: 'confirmed', ...over });

describe('renderClosedModels', () => {
  it('has a Date column that says when the date is the model release', () => {
    const html = renderClosedModels({ models: { m: { family: 'M' } }, claims: { m: [claim(), claim({ field: 'vocab', date_basis: 'model-release' })] } }, esc);
    expect(html).toContain('<th scope="col">Date</th>');
    const rows = html.split('<tr data-confidence').slice(1);
    expect(rows[0]).not.toContain('(model release)');
    expect(rows[1]).toMatch(/2023-03<\/span>\s*<span class="claim-date-basis">\(model release\)<\/span>/);
  });
  it('labels the vendor repository source type', () => {
    const html = renderClosedModels({ claims: { m: [claim({ source_type: 'vendor-repo', source_url: 'https://github.com/openai/tiktoken' })] } }, esc);
    expect(html).toContain('vendor repository');
    expect(html).not.toContain('vendor repo,');
  });
  it('never links a non-http source', () => {
    const html = renderClosedModels({ claims: { m: [claim({ source_url: 'javascript:alert(1)' })] } }, esc);
    expect(html).not.toContain('<a ');
  });
});
