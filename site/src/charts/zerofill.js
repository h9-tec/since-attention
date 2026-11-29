// Zero-fill for adoption.json points ({period, variant, count, total, share, model_ids}).
// Pure: used by the lane charts and the home strip.

/**
 * Every (period, variant) pair, in the order given (periods outer, variants inner). A pair with no
 * point gets count 0 and that period's total (from any point in the period); a period with no
 * points at all gets total 0 and share null, which charts draw as a gap, never as 0%.
 * Periods and variants are compared as strings (adoption.json has "true"/"false" variants).
 * Existing points pass through as they are; multi-label counts are not normalised.
 */
export function zerofill(points, periods, variants) {
  const totals = new Map();
  const byKey = new Map();
  for (const p of points) {
    totals.set(String(p.period), p.total);
    byKey.set(`${p.period}\u0000${p.variant}`, p);
  }
  const out = [];
  for (const per of periods) {
    const total = totals.get(String(per)) ?? 0;
    for (const v of variants) {
      const hit = byKey.get(`${per}\u0000${v}`);
      out.push(hit ?? { period: String(per), variant: String(v), count: 0, total, share: total ? 0 : null, model_ids: [] });
    }
  }
  return out;
}

/** Inclusive list of years (as strings) from the first to the last period in the points. */
export function yearSpan(points) {
  const ys = points.map((p) => Number(p.period)).filter(Number.isFinite);
  if (!ys.length) return [];
  const out = [];
  for (let y = Math.min(...ys); y <= Math.max(...ys); y++) out.push(String(y));
  return out;
}
