// Pure: a normalized Arch (shipped.json `arch`) -> the Figure 1 state shape (see hero/state.js), so
// figure.js draws any fetched model. Nothing here is guessed: a value the config did not give is drawn
// as "unknown" (or left off the figure) and the field table says "not stated".
import { rowsFor, FACTS } from '../hero/state.js';

const fmt = (n) => (typeof n === 'number' ? n.toLocaleString('en-US') : null);
const known = (v) => v != null && v !== 'unknown';

// layer_mix kinds as box text: [name, one-line sub]
export const MIX_BOX = {
  gated_deltanet: ['Gated DeltaNet', 'linear attention, fixed state'],
  kda: ['Kimi Delta Attention', 'linear attention, fixed state'],
  lightning: ['Lightning attention', 'linear attention, fixed state'],
  linear: ['Linear attention', 'fixed-size state'],
  mamba: ['Mamba', 'state-space layer, fixed state'],
  mamba2: ['Mamba-2', 'state-space layer, fixed state'],
  sliding: ['Sliding-window attention', 'local window'],
  chunked: ['Chunked local attention', 'attends within its chunk'],
  block_sparse: ['Block-sparse attention', 'attends to selected blocks'],
  compressed_sparse: ['Compressed sparse attention', 'attends to compressed keys'],
  heavily_compressed: ['Heavily compressed attention', 'attends to compressed keys'],
  ffn_only: ['Feed-forward only', 'no token mixing'],
  full: ['Full attention', 'every token'],
};

const NORM = { rmsnorm: 'RMSNorm', layernorm: 'LayerNorm' };
const ROPE_SCALE = { yarn: 'YaRN', linear: 'linear', llama3: 'Llama 3 scaling' };

function ffnKind(a) {
  if (!known(a.activation) || a.ffn_gated == null) return 'unknown';
  const act = a.activation;
  if (act === 'swigluoai') return 'SwiGLU, clamped';
  if (act === 'situ') return a.ffn_gated ? 'gated SITU' : 'SITU';
  if (a.ffn_gated) return { silu: 'swiglu', gelu: 'GeGLU', gelu_tanh: 'GeGLU', relu: 'ReGLU' }[act] ?? `gated ${act}`;
  return { relu: 'relu', gelu: 'gelu', gelu_tanh: 'gelu', relu2: 'squared ReLU', silu: 'SiLU' }[act] ?? act;
}

export function moeText(a) {
  const E = a.moe_experts, A = a.moe_active, S = a.moe_shared;
  if (E == null) return null;
  if (A == null) return `${fmt(E)} experts`;
  if (S > 0) return `${fmt(E)} routed + ${fmt(S)} shared, ${fmt(A)} active`;
  if (S === 0) return `${fmt(E)} experts, ${fmt(A)} active, no shared`;
  return `${fmt(E)} experts, ${fmt(A)} active`;
}

function positions(a) {
  switch (a.positional) {
    case 'rope': {
      const sc = a.rope_scaling === 'proportional' ? 'partial RoPE' : ROPE_SCALE[a.rope_scaling] ? `RoPE, ${ROPE_SCALE[a.rope_scaling]}` : 'RoPE';
      return { pos: 'rope', ropeTag: sc };
    }
    case 'nope-mixed': return { pos: 'rope', ropeTag: 'RoPE + NoPE layers' };
    case 'nope': return { pos: 'none', ropeTag: 'NoPE' };
    case 'learned': return { pos: 'learned' };
    case 'sinusoidal': return { pos: 'sinusoid' };
    case 'relative-bias': return { pos: 'relative', ropeTag: 'relative bias' };
    case 'alibi': return { pos: 'alibi', ropeTag: 'ALiBi' };
    default: return { pos: 'unknown', ropeTag: 'positions unknown' };
  }
}

function norms(a) {
  const base = NORM[a.norm] ?? 'Norm';
  const pos = a.norm_position;
  if (pos === 'post') return { norm: 'post', normName: `Add & ${base}` };
  if (pos === 'pre' || pos === 'sandwich' || pos === 'post-sublayer') return { norm: pos, normName: known(a.norm) ? base : 'Norm (type unknown)' };
  return { norm: 'pre', normName: `${base}, position unknown` }; // drawn in pre order, labelled as unknown
}

/** Kinds that run side by side in every layer (layer_mix sums past the layer count), else null. */
export function parallelMix(a) {
  const mix = a.layer_mix;
  if (!mix || !a.layers) return null;
  const total = Object.values(mix).reduce((x, y) => x + y, 0);
  if (total <= a.layers) return null;
  const kinds = Object.keys(mix).sort((x, y) => (x === 'full' ? -1 : y === 'full' ? 1 : 0));
  const words = kinds.map((k) => (k === 'full' ? 'attention' : MIX_BOX[k]?.[0] ?? k));
  return { kinds, text: `${a.layers} layers, each ${words.join(' + ')} in parallel` };
}

// The hybrid inner frame: the most common non-attention kind repeats `ratio` times per attention layer.
function hybrid(a) {
  const mix = a.layer_mix;
  if (!mix || Object.keys(mix).length < 2) return null;
  const kinds = Object.entries(mix).filter(([k]) => k !== 'ffn_only').sort((x, y) => y[1] - x[1]);
  const att = kinds.find(([k]) => k === 'full') ?? kinds[kinds.length - 1];
  const lin = kinds.find(([k]) => k !== att[0]);
  if (!lin) return null;
  const r = lin[1] / att[1];
  const label = Number.isInteger(r) ? `${r}×` : `≈${Math.max(1, Math.round(r))}×`;
  let [linName, linSub] = MIX_BOX[lin[0]] ?? [lin[0], ''];
  if (lin[0] === 'sliding' && a.sliding_window) linSub = `window ${fmt(a.sliding_window)} tokens`;
  const out = { hybrid: true, linName, linSub, innerLabel: label, nLabel: `${att[1]}×`, attnCount: att[1] };
  if (mix.ffn_only) out.noAttnFfn = true; // the FFNs are their own layers: the attention block gets none
  if (att[0] !== 'full') out.attnName = MIX_BOX[att[0]]?.[0] ?? att[0];
  return out;
}

function figFor(a, archFamily) {
  const att = known(a.attention) ? a.attention.toLowerCase() : 'unknown';
  const fig = {
    ...norms(a), attn: att, ...positions(a),
    ffn: a.moe_experts != null ? 'moe' : ffnKind(a),
    nLabel: a.layers ? `${a.layers}×` : 'N×',
  };
  if (archFamily === 'encoder-decoder') fig.encdec = true;
  if (archFamily === 'encoder') fig.encoderOnly = true;
  if (att === 'gqa' || att === 'mqa') { fig.q = a.heads ?? undefined; fig.kv = att === 'mqa' ? 1 : a.kv_heads ?? undefined; }
  if (fig.ffn === 'moe') { fig.moe = moeText(a); if (a.moe_shared > 0) fig.shared = true; }
  if (a.qk_norm === true) fig.qk = true;
  if (a.sliding_window && !a.layer_mix) fig.tag = `window ${fmt(a.sliding_window)}`;
  const par = !fig.encdec && parallelMix(a);
  if (par) {
    fig.parMix = true;
    fig.parPair = par.kinds.slice(0, 2).map((k) => (k === 'full'
      ? ['Attention', att.toUpperCase(), 'f-attn']
      : [MIX_BOX[k]?.[0] ?? k, 'fixed state', 'f-attn hatch']));
  }
  const h = !fig.encdec && !par && hybrid(a);
  if (h) {
    const { attnCount, ...rest } = h;
    Object.assign(fig, rest);
  }
  for (const k of Object.keys(fig)) if (fig[k] === undefined) delete fig[k];
  return fig;
}

// Reference-list features the config cannot show (reports, not the config), named in the caption.
function fromReports(ref, derived) {
  if (!ref) return '';
  const out = [];
  if (ref.nLabel && ref.nLabel !== derived.nLabel) out.push(ref.nLabel);
  if (ref.moeNote) out.push(ref.moeNote);
  if (ref.mtp) out.push('the MTP head');
  if (ref.gated) out.push('the output gate');
  if (ref.ropeTag && ref.ropeTag !== derived.ropeTag) out.push(ref.ropeTag);
  return out.length ? `; from reports, not the config: ${out.join(', ')}` : '';
}

/**
 * blockFromArch(arch, opts) -> state (the shape stateFor returns).
 * opts: {id, label, cite, year, access, configUrl, archFamily, unknown (shipped unknown_fields), figure} where `figure` is a hand-checked
 * reference.json figure for the same model; its fields win over the derived ones (e.g. DeepSeek-V3's
 * "first 3 dense", Qwen3.5's output gate), because the normalized Arch does not carry them.
 */
export function blockFromArch(arch, opts = {}) {
  const a = arch || {};
  let fig = figFor(a, opts.archFamily);
  if (opts.figure) {
    fig = { ...fig, ...opts.figure };
    if (!opts.figure.hybrid && fig.hybrid) { // keep the derived inner-frame label when the reference has none
      fig.innerLabel ??= figFor(a, opts.archFamily).innerLabel;
    }
  }
  if (fig.hybrid && !fig.innerTop) {
    fig.innerTop = fig.norm === 'sandwich' ? 'l-n2p' : fig.norm === 'post-sublayer' ? 'l-n2' : 'l-ffn';
  }
  const href = opts.configUrl ?? null;
  const val = { context: a.max_context, vocab: a.vocab, layers: a.layers, experts: a.moe_experts };
  const spec = FACTS.map(([key, name]) => {
    const v = val[key];
    const unk = opts.unknown || [];
    let display = fmt(v) ?? (key === 'experts' && !unk.includes('moe_experts') ? 'dense' : 'unknown');
    if (key === 'layers' && parallelMix(a)) display = parallelMix(a).text;
    else if (key === 'layers' && v != null && a.layer_mix && Object.keys(a.layer_mix).length > 1) {
      display = `${fmt(v)}: ${Object.entries(a.layer_mix).sort((x, y) => y[1] - x[1]).map(([k, c]) => `${c} ${(MIX_BOX[k]?.[0] ?? k).replace(/ attention$/, '')}`).join(', ')}`;
    }
    return { key, name, display, basis: v != null || display === 'dense' ? 'config' : 'unknown', href: v != null ? href : null, confidence: null };
  });
  const label = opts.label ?? opts.id ?? 'Model';
  return {
    year: opts.year ?? null, model: opts.id ?? null, label, cite: opts.cite ?? '', access: opts.access ?? 'ok',
    basis: 'config', configUrl: href, fig, rows: rowsFor(fig), spec, changes: [], marks: {},
    inner: fig.hybrid ? { label: fig.innerLabel, top: fig.innerTop } : null,
    mtp: fig.mtp ? { name: fig.mtpName ?? 'MTP module', sub: fig.mtpSub ?? 'predicts token t+2' } : null,
    caption: `${label}, drawn from its config.json${fromReports(opts.figure, figFor(a, opts.archFamily))}.`,
  };
}
