// Pure helpers for the spec sheet: field rows, one-line summaries, diffs, and the model index (the index
// HTML is also written into model.html at build time, so it reads without JS).
import { MIX_BOX, moeText } from './blockFromArch.js';

const fmt = (n) => (typeof n === 'number' ? n.toLocaleString('en-US') : String(n));
const NS = 'not stated';
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

// Human labels for the normalizer's values (the same words as lanes.json `labels`).
const L = {
  attention: { MHA: 'multi-head attention', MQA: 'multi-query attention', GQA: 'grouped-query attention', MLA: 'multi-head latent attention' },
  positional: { sinusoidal: 'sinusoidal', learned: 'learned absolute', 'relative-bias': 'relative position bias', alibi: 'ALiBi', rope: 'RoPE', nope: 'no positional encoding', 'nope-mixed': 'RoPE in some layers, none in others' },
  rope_scaling: { none: 'no scaling', linear: 'linear interpolation', yarn: 'YaRN', llama3: 'Llama 3 scaling', proportional: 'proportional (partial rotary)' },
  norm: { layernorm: 'LayerNorm', rmsnorm: 'RMSNorm' },
  norm_position: { post: 'post-norm (after the residual add)', 'post-sublayer': 'post-sublayer norm (inside the residual branch)', pre: 'pre-norm', sandwich: 'sandwich norm (before and after)' },
  activation: { gelu: 'GELU', gelu_tanh: 'GELU (tanh approximation)', relu: 'ReLU', relu2: 'squared ReLU', silu: 'SiLU', swigluoai: 'clamped SwiGLU (gpt-oss)', situ: 'SITU (Kimi-K3 activation)' },
  mix: { full: 'full attention', sliding: 'sliding-window attention', gated_deltanet: 'Gated DeltaNet', kda: 'Kimi Delta Attention', lightning: 'lightning attention', linear: 'linear attention', mamba: 'Mamba', mamba2: 'Mamba-2', block_sparse: 'block-sparse attention', compressed_sparse: 'compressed sparse attention', heavily_compressed: 'heavily compressed attention', ffn_only: 'feed-forward only' },
};
const lab = (group, v) => L[group][v] ?? v;

// [key, name, arch fields it reads, value(arch) when every one of them is known]
const FIELDS = [
  ['attention', 'Attention', ['attention'], (a) => {
    const base = lab('attention', a.attention);
    if (a.attention === 'GQA') return `${base}${a.heads ? `, ${a.heads} query heads` : ''}${a.kv_heads ? `, ${a.kv_heads} KV heads` : ''}`;
    if (a.attention === 'MQA') return `${base}${a.heads ? `, ${a.heads} query heads` : ''}, 1 KV head`;
    return `${base}${a.heads ? `, ${a.heads} heads` : ''}`;
  }],
  ['layer_mix', 'Layer types', ['layer_mix'], (a) => (a.layer_mix && Object.keys(a.layer_mix).length > 1
    ? Object.entries(a.layer_mix).sort((x, y) => y[1] - x[1]).map(([k, c]) => `${c} ${lab('mix', k)}`).join(', ')
    : 'single layer type'), { nullOk: true }],
  ['layers', 'Layers', ['layers'], (a) => fmt(a.layers)],
  ['hidden', 'Hidden size', ['hidden'], (a) => fmt(a.hidden)],
  ['head_dim', 'Head size', ['head_dim'], (a) => fmt(a.head_dim)],
  ['positional', 'Positions', ['positional'], (a) => {
    let s = lab('positional', a.positional);
    if (a.positional === 'rope' || a.positional === 'nope-mixed') {
      if (a.rope_theta != null) s += `, base ${fmt(a.rope_theta)}`;
      if (a.rope_scaling != null && a.rope_scaling !== 'unknown' && a.rope_scaling !== 'none') s += `, ${lab('rope_scaling', a.rope_scaling)}`;
    }
    return s;
  }],
  ['norm', 'Normalization', ['norm', 'norm_position'], (a) => `${lab('norm', a.norm)}, ${lab('norm_position', a.norm_position)}`],
  ['qk_norm', 'QK-norm', ['qk_norm'], (a) => (a.qk_norm ? 'yes' : 'no')],
  ['ffn', 'Feed-forward', ['activation', 'ffn_gated'], (a) => `${lab('activation', a.activation)}, ${a.ffn_gated ? 'gated' : 'not gated'}`],
  ['moe', 'Mixture of experts', ['moe_experts'], (a) => (a.moe_experts == null ? 'dense' : moeText(a)), { nullOk: true }],
  ['sliding_window', 'Sliding window', ['sliding_window'], (a) => (a.sliding_window == null ? 'none' : `${fmt(a.sliding_window)} tokens`), { nullOk: true }],
  ['context', 'Context', ['max_context'], (a) => `${fmt(a.max_context)} tokens`],
  ['vocab', 'Vocabulary', ['vocab'], (a) => fmt(a.vocab)],
  ['tied_embeddings', 'Tied embeddings', ['tied_embeddings'], (a) => (a.tied_embeddings ? 'yes' : 'no')],
  ['kv', 'KV cache', ['kv_bytes_per_token'], (a) => `${fmt(a.kv_bytes_per_token)} bytes/token${a.kv_bytes_growing != null && a.kv_bytes_growing !== a.kv_bytes_per_token ? `, ${fmt(a.kv_bytes_growing)} growing` : ''}`],
  ['adapter', 'Config type', ['adapter'], (a) => a.adapter],
];

/** [{key, name, value}] for one Arch; any field the config did not give reads "not stated". */
export function fieldRows(arch, unknownFields = []) {
  const a = arch || {}, unk = new Set(unknownFields || []);
  return FIELDS.map(([key, name, reads, value, o = {}]) => {
    const missing = reads.some((f) => unk.has(f) || a[f] === 'unknown' || (a[f] == null && !o.nullOk));
    return { key, name, value: missing ? NS : value(a) };
  });
}

export function diffRows(a, b) {
  return a.map((r, i) => ({ key: r.key, name: r.name, a: r.value, b: b[i].value, differs: r.value !== b[i].value }));
}

const POS = { rope: 'RoPE', nope: 'NoPE', 'nope-mixed': 'RoPE + NoPE', learned: 'learned positions', sinusoidal: 'sinusoidal', 'relative-bias': 'relative bias', alibi: 'ALiBi' };

/** [attention, positions, MoE, ("hybrid")]: the index's one-line architecture summary, as parts. */
export function summaryParts(arch, unknownFields = []) {
  const a = arch || {}, unk = new Set(unknownFields || []);
  const att = a.attention && a.attention !== 'unknown' ? a.attention : 'attention not stated';
  const pos = POS[a.positional] ?? 'positions not stated';
  const moe = unk.has('moe_experts') ? 'MoE not stated' : a.moe_experts != null ? `MoE ×${fmt(a.moe_experts)}` : 'dense';
  const parts = [att, pos, moe];
  if (a.layer_mix && Object.keys(a.layer_mix).length > 1) parts.push('hybrid');
  return parts;
}

/** "GQA · RoPE · dense" (attention, positions, MoE, and "hybrid" when layers are not all one kind). */
export const summaryLine = (arch, unknownFields) => summaryParts(arch, unknownFields).join(' · ');

export const NOT_FETCHED = {
  refused: 'Config not fetched: gated (licence not accepted)',
  missing: 'Config not fetched: missing (repo has no config.json)',
};

// reported.json holds claims only; these are the closed models' display names and makers.
const CLOSED = {
  chinchilla: ['Chinchilla', 'DeepMind'], gopher: ['Gopher', 'DeepMind'],
  'claude-2': ['Claude 2', 'Anthropic'], 'claude-3': ['Claude 3', 'Anthropic'], 'claude-4': ['Claude 4', 'Anthropic'],
  'gemini-1': ['Gemini 1.0', 'Google'], 'gemini-1-5': ['Gemini 1.5', 'Google'], 'gemini-2-5': ['Gemini 2.5', 'Google'], 'gemini-3': ['Gemini 3', 'Google'],
  palm: ['PaLM', 'Google'], 'palm-2': ['PaLM 2', 'Google'],
  'gpt-3': ['GPT-3', 'OpenAI'], 'gpt-4': ['GPT-4', 'OpenAI'], 'gpt-4o': ['GPT-4o', 'OpenAI'], 'gpt-5': ['GPT-5', 'OpenAI'], o1: ['o1', 'OpenAI'],
  'megatron-lm': ['Megatron-LM', 'NVIDIA'], 'mt-nlg': ['MT-NLG', 'Microsoft and NVIDIA'],
};

/** {id, name, org, date (earliest claim, YYYY-MM)} for a closed model in reported.json. */
export function closedMeta(id, claims = []) {
  const [name, org] = CLOSED[id] ?? [id, 'maker not recorded'];
  const dates = claims.map((c) => c.date).filter(Boolean).sort();
  return { id, name, org, date: dates[0] ?? null };
}

/** Every model the site knows, open and closed: [{id, name, org, date, kind: ok|refused|missing|closed, summary}]. */
export function allModels(shipped, reported) {
  const open = (shipped?.records ?? []).map((r) => ({
    id: r.release.id, name: r.release.family, org: r.release.org, date: r.release.released, kind: r.access,
    summary: r.arch ? summaryParts(r.arch, r.unknown_fields) : null,
  }));
  const closed = Object.entries(reported ?? {}).map(([id, claims]) => ({ ...closedMeta(id, claims), kind: 'closed', summary: null }));
  return open.concat(closed).sort((x, y) => String(x.date).localeCompare(String(y.date)) || x.name.localeCompare(y.name));
}

const MARK = { refused: 'not fetched: gated', missing: 'not fetched: missing', closed: 'closed: reported only' };

/** The index: one ruled block per year, each row a link, its maker and a one-line architecture summary. */
export function indexHtml(shipped, reported) {
  const models = allModels(shipped, reported);
  if (!models.length) return '<p>Model data not exported yet.</p>';
  const years = new Map();
  for (const m of models) {
    const y = String(m.date ?? 'undated').slice(0, 4);
    if (!years.has(y)) years.set(y, []);
    years.get(y).push(m);
  }
  return [...years].map(([y, ms]) => `<section class="yr-group" aria-labelledby="y-${esc(y)}">
  <h2 id="y-${esc(y)}" class="num">${esc(y)}</h2>
  <ul>${ms.map((m) => `
    <li data-kind="${esc(m.kind)}"><a href="model.html?m=${encodeURIComponent(m.id)}">${esc(m.name)}</a><span class="org">${esc(m.org)}</span><span class="sum">${m.summary ? m.summary.map((x) => `<span>${esc(x)}</span>`).join('') : `<span class="mark mark-${esc(m.kind)}">${esc(MARK[m.kind] ?? m.kind)}</span>`}</span></li>`).join('')}
  </ul>
</section>`).join('\n');
}

export { MIX_BOX };
