import { describe, it, expect } from 'vitest';
import { fill } from '../../src/lib/fill.js';
import { stripHtml } from '../../src/charts/sparkline.js';

describe('fill', () => {
  it('inserts data strings literally, $& and $1 included', () => {
    const html = '<p><!--a--></p><i>{{b}}</i><i>{{b}}</i>';
    expect(fill(html, [['<!--a-->', 'cost $& and $1 and $$'], ['{{b}}', "$'"]])).toBe("<p>cost $& and $1 and $$</p><i>$'</i><i>$'</i>");
  });
  it('passes regex captures to a function value', () => {
    expect(fill('<!--t:x--><!--t:y-->', [[/<!--t:(\w+)-->/g, (_, k) => `[${k}$&]`]])).toBe('[x$&][y$&]');
  });
  it('keeps a $& in a data-built strip literal', () => {
    const lanes = { lanes: [{ id: 'attention', name: 'Attention $& co', color: '--c', fields: ['attention'], headline: { field: 'attention', variant: 'GQA', label: 'GQA $1' } }] };
    const strip = stripHtml(lanes, {});
    expect(fill('<ul><!--strip--></ul>', [['<!--strip-->', strip]])).toBe(`<ul>${strip}</ul>`);
  });
});
