// Pure: one year of reference.json -> the state object the Figure 1 renderer draws.
// Task 8 builds the same shape for any model (blockFromArch), so keep it data-only.
//
// state = {
//   year, model, label, cite, access, basis, configUrl,
//   fig:     the figure fields (encdec, norm (post|pre|sandwich|post-sublayer), normName, attn,
//            attnName?, q, kv, ffn, moe, moeNote, nLabel, shared, pos, ropeTag, parallel, hybrid,
//            encoderOnly?, parMix? + parPair? ([[label, sub, class] x2], kinds side by side in every
//            layer), noAttnFfn? (hybrid whose attention layers have no FFN), mtp, qk, gated, tag),
//   rows:    {enc: [row], dec: [row]}, row = {key, kind: norm|attn|ffn|pair|lin, h, s, masked?, cross?,
//            label? (norm and lin rows), sub? (lin rows), post? (norm on a sublayer output),
//            pair? (pair rows: [[label, sub, class] x2])}
//            listed bottom to top,
//   spec:    [{key, name, display, basis, href, confidence}] for context, vocab, layers, experts,
//   changes: [{n, text, paperId, lane, href, boxes}],
//   marks:   {boxKey: n} (first change that touches each box),
//   inner:   {label, top} for hybrids (the inner frame's repeat label and the row key it closes over) | null,
//   mtp:     {name, sub} when the model has a multi-token-prediction head | null,
//   caption: string,
// }

// Fallbacks: the Qwen3.5 / DeepSeek-V3 strings, used only when reference figure fields are absent.
const LIN = { name: 'Gated DeltaNet', sub: 'linear attention, fixed state' };
const INNER = { label: '3×', top: 'l-ffn' };
const MTP = { name: 'MTP module', sub: 'predicts token t+2' };

export const FACTS = [['context', 'Context'], ['vocab', 'Vocabulary'], ['layers', 'Layers'], ['experts', 'Experts']];

export function rowsFor(s) {
  const n = (k) => ({ key: k, kind: 'norm', h: 30, label: s.normName, s });
  const p = (k) => ({ ...n(k), post: true }); // a norm on the sublayer output, inside the residual branch
  const a = (k, masked) => ({ key: k, kind: 'attn', h: 60, s, masked });
  const f = (k) => ({ key: k, kind: 'ffn', h: s.ffn === 'moe' ? (s.moeNote ? 80 : 66) : 44, s });
  // pre-norm family: the norm below the sublayer (pre), around it (sandwich) or only above it (post-sublayer)
  const sub = (row, k) => (s.norm === 'sandwich' ? [n(k), row, p(`${k}p`)] : s.norm === 'post-sublayer' ? [row, p(k)] : [n(k), row]);
  const masked = !s.encoderOnly;
  let dec, enc = [];
  if (s.encdec && s.norm === 'post') {
    enc = [a('e-attn', false), n('e-n1'), f('e-ffn'), n('e-n2')];
    dec = [a('d-attn', true), n('d-n1'), { key: 'd-cross', kind: 'attn', h: 60, s: { attn: 'mha' }, cross: true }, n('d-n2'), f('d-ffn'), n('d-n3')];
  } else if (s.encdec) {
    enc = [...sub(a('e-attn', false), 'e-n1'), ...sub(f('e-ffn'), 'e-n2')];
    dec = [...sub(a('d-attn', true), 'd-n1'), ...sub({ key: 'd-cross', kind: 'attn', h: 60, s: { attn: 'mha' }, cross: true }, 'd-n2'), ...sub(f('d-ffn'), 'd-n3')];
  } else if (s.norm === 'post') dec = [a('d-attn', masked), n('d-n1'), f('d-ffn'), n('d-n2')];
  else if (s.parallel) dec = [n('d-n1'), { key: 'd-pair', kind: 'pair', h: 60, s }];
  else if (s.parMix) dec = [...sub({ key: 'd-pair', kind: 'pair', h: 60, s, pair: s.parPair }, 'd-n1'), ...sub(f('d-ffn'), 'd-n2')]; // every layer runs both kinds side by side
  else if (s.hybrid) dec = [...sub({ key: 'l-lin', kind: 'lin', h: 50, s, label: s.linName ?? LIN.name, sub: s.linSub ?? LIN.sub }, 'l-n1'), ...sub(f('l-ffn'), 'l-n2'), ...sub(a('d-attn', masked), 'd-n1'), ...(s.noAttnFfn ? [] : sub(f('d-ffn'), 'd-n2'))];
  else dec = [...sub(a('d-attn', masked), 'd-n1'), ...sub(f('d-ffn'), 'd-n2')];
  return { enc, dec };
}

export function sourceHref(source) {
  if (!source) return null;
  if (/^https?:\/\//.test(source)) return source;
  if (/^\d{4}\.\d{4,5}(v\d+)?$/.test(source)) return `https://arxiv.org/abs/${source}`;
  return null;
}

export function laneHref(lane, paperId) {
  return lane ? `lane.html?l=${encodeURIComponent(lane)}#${encodeURIComponent(paperId)}` : null;
}

export function stateFor(reference, year) {
  const r = reference.find((x) => x.year === year);
  if (!r) return null;
  const fig = r.figure || {};
  const changes = (r.changes || []).map((c, i) => ({
    n: i + 1, text: c.text, paperId: c.paper_id, lane: c.lane ?? null,
    href: laneHref(c.lane, c.paper_id), boxes: c.boxes || [],
  }));
  const marks = {};
  changes.forEach((c) => c.boxes.forEach((k) => { if (!(k in marks)) marks[k] = c.n; }));
  const spec = FACTS.map(([key, name]) => {
    const f = (r.facts || {})[key] || {};
    return {
      key, name, display: f.display ?? 'unknown', basis: f.basis ?? 'unknown',
      href: sourceHref(f.source), confidence: f.confidence ?? null,
    };
  });
  return {
    year, model: r.model, label: r.label, cite: r.cite, access: r.access, basis: r.basis,
    configUrl: r.config_url ?? null, fig, rows: rowsFor(fig), spec, changes, marks,
    inner: fig.hybrid ? { label: fig.innerLabel ?? INNER.label, top: fig.innerTop ?? INNER.top } : null,
    mtp: fig.mtp ? { name: fig.mtpName ?? MTP.name, sub: fig.mtpSub ?? MTP.sub } : null,
    caption: r.caption ?? `${r.label}. Numbers mark what changed in ${year}.`,
  };
}
