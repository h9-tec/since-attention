/** Fill a page's slots in order: [needle, value] pairs, needle a string (every occurrence) or a
 * regex, value a string or a function. Values are always inserted through a replacement function,
 * so `$&`, `$1`, `$$` or `$'` in data-built strings land literally instead of being expanded. */
export function fill(html, pairs) {
  return pairs.reduce((s, [needle, value]) => {
    const f = typeof value === 'function' ? value : () => String(value);
    return typeof needle === 'string' ? s.replaceAll(needle, f) : s.replace(needle, f);
  }, html);
}
