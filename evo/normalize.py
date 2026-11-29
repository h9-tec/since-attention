"""Normalise a Hugging Face ``config.json`` into an :class:`evo.schema.Arch`.

``normalize(cfg)`` unwraps ``text_config`` when present, dispatches on ``model_type``
through :data:`ADAPTERS`, then derives the attention kind, ``head_dim`` and the KV-cache
size. Facts a config cannot state (norm placement, which norm class, defaults the
config class fills in) are per-adapter constants; each one names its source. Anything
that cannot be determined is ``"unknown"`` / ``None``, never guessed.

"modeling_X.py" / "configuration_X.py" below refer to ``transformers/models/X/`` in
transformers 5.23.0, the version these adapters were checked against.

Conventions
-----------
* ``attention`` / ``kv_heads`` / ``head_dim`` / ``positional`` describe the full
  (global) attention layers; ``layer_mix`` counts layers per token-mixer kind. For a
  parallel hybrid (several mixers inside one layer, e.g. Falcon-H1) every kind present
  in a layer counts it, so the counts may sum to more than ``layers``.
* KV cache (bf16), two fields. ``kv_bytes_per_token`` sums the K/V one token costs over
  every layer that caches K/V: full, sliding-window and sparse-selection layers (each kind
  with its own KV heads / head dims where the config gives them, e.g. Gemma 4 and
  MiMo-V2 sliding layers). ``kv_bytes_growing`` keeps only the layer kinds whose cache grows
  without bound (:data:`_GROWING_KINDS`): full attention, and sparse-selection layers that
  still cache every token's K/V (MiniMax-M3 ``block_sparse``); sliding-window and chunked
  local layers (Llama 4; cache capped at the window / chunk, cache_utils.py
  DynamicSlidingWindowLayer) count 0 there. A
  homogeneous model whose every layer is sliding (no ``layer_mix``, ``sliding_window`` set:
  Mistral-7B-v0.1, Phi-3-mini-4k) therefore has growing 0. Recurrent / linear states
  (:data:`_NO_CACHE_KINDS`), layers that reuse another layer's cache, and index / auxiliary
  caches (sparse-attention indexer keys) add 0 to both. Per layer:
  MLA ``(kv_lora_rank + qk_rope_head_dim) * 2``; otherwise ``kv_heads * (head_dim +
  v_head_dim) * 2`` (``v_head_dim`` defaults to ``head_dim``). Encoders and the encoder
  stacks of encoder-decoders (``_no_kv_cache``) have no autoregressive KV cache: both None.
* MoE: ``moe_shared`` is 0 for an MoE without shared experts; all three are ``None``
  for a dense model.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Callable

from evo.schema import Arch

Adapter = Callable[[dict], dict]

# Canonical activation names. Only true aliases are merged (same function).
_ACT = {
    "silu": "silu", "swish": "silu", "swiglu": "silu",
    "gelu": "gelu",
    # gelu_new, gelu_pytorch_tanh and gelu_fast are all the tanh approximation
    # (transformers/activations.py).
    "gelu_new": "gelu_tanh", "gelu_pytorch_tanh": "gelu_tanh", "gelu_fast": "gelu_tanh",
    "relu": "relu", "relu2": "relu2",
    # OpenAI's clamped SwiGLU variant: (up + 1) * gate * sigmoid(1.702 * gate), gate/up
    # clamped at swiglu_limit (modeling_gpt_oss.py GptOssExperts; MiniMax-M3 declares it as
    # hidden_act "swigluoai", configuration_minimax_m3_vl.py).
    "swigluoai": "swigluoai",
}

_ARCH_FIELDS = tuple(Arch.model_fields)
# Fields that every config should let us fill; None there counts as unknown.
_ALWAYS = ("kv_heads", "layers", "hidden", "heads", "head_dim", "vocab", "max_context",
           "kv_bytes_per_token", "kv_bytes_growing")
_KV_FIELDS = ("kv_bytes_per_token", "kv_bytes_growing")
_NO_KV_WARNING = ("kv_bytes_per_token / kv_bytes_growing None: the described stack has no "
                  "autoregressive KV cache (encoder)")


# --------------------------------------------------------------------------- helpers

def _first(c: dict, *keys: str, default: Any = None) -> Any:
    for k in keys:
        v = c.get(k)
        if v is not None:
            return v
    return default


def _int(v: Any) -> int | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return None


def _float(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


def _act(name: Any) -> str:
    if not isinstance(name, str) or not name:
        return "unknown"
    name = name.removeprefix("gated-")
    return _ACT.get(name, name)


def _rope_params(c: dict) -> dict:
    """The rope_parameters dict for full-attention layers (may be nested per layer type)."""
    rp = c.get("rope_parameters")
    if not isinstance(rp, dict):
        return {}
    if isinstance(rp.get("full_attention"), dict):
        return rp["full_attention"]
    return rp


def _rope_theta(c: dict) -> float | None:
    v = c.get("rope_theta")
    if v is None:
        v = _rope_params(c).get("rope_theta")
    if v is None:
        v = c.get("rotary_emb_base")
    return _float(v)


def _rope_scaling(c: dict) -> str:
    """`rope_scaling.rope_type` or the older `rope_scaling.type`; null -> "none"."""
    rs = c.get("rope_scaling")
    if isinstance(rs, dict):
        t = rs.get("rope_type") or rs.get("type")
        if not isinstance(t, str):
            return "unknown"
        return "none" if t == "default" else t
    rp = _rope_params(c)
    t = rp.get("rope_type")
    if isinstance(t, str) and t != "default":
        return t
    return "none"


def _sliding(c: dict, *keys: str) -> int | None:
    if c.get("use_sliding_window") is False:
        return None
    v = _int(_first(c, *(keys or ("sliding_window",))))
    return v if v and v > 0 else None


def _mix(kinds: list[str]) -> dict[str, int] | None:
    counts = Counter(kinds)
    return dict(counts) if len(counts) > 1 else None


_KIND = {"full_attention": "full", "attention": "full", "sliding_attention": "sliding"}


def _mix_from_layer_types(c: dict, linear: str = "linear", n: int | None = None) -> dict | None:
    lt = c.get("layer_types")
    if not isinstance(lt, list) or not lt:
        return None
    n = n or _int(c.get("num_hidden_layers"))
    if n:
        lt = lt[:n]  # some configs append entries for MTP layers
    kinds = {**_KIND, "linear_attention": linear}
    return _mix([kinds.get(t, str(t)) for t in lt])


def _moe(c: dict, experts: tuple = (), active: tuple = (), shared: tuple = ()) -> dict:
    e = _int(_first(c, *(experts or ("num_local_experts", "n_routed_experts", "num_experts",
                                     "moe_num_experts"))))
    k = _int(_first(c, *(active or ("num_experts_per_tok", "experts_per_token",
                                    "num_experts_per_token", "moe_k", "moe_top_k", "moe_topk"))))
    if not e:
        # A routing top-k without an expert count: dense or MoE cannot be told apart, so
        # moe_active keeps the top-k and the adoption "moe" series reads "unknown".
        return {"moe_experts": None, "moe_active": k if k else None, "moe_shared": None}
    s = _int(_first(c, *(shared or ("n_shared_experts", "num_shared_experts",
                                    "moe_num_shared_experts"))))
    return {"moe_experts": e, "moe_active": k, "moe_shared": s if s is not None else 0}


def _decoder(c: dict, **over: Any) -> dict:
    """Common HF decoder keys. ``over`` sets adapter constants / overrides."""
    heads = _int(_first(c, "num_attention_heads", "n_head", "num_heads", "n_heads"))
    hidden = _int(_first(c, "hidden_size", "n_embd", "d_model", "n_embed"))
    kv = _int(c.get("num_key_value_heads"))
    if kv is None:
        # configuration_llama.py (and every HF port that copies it): a missing
        # num_key_value_heads means num_key_value_heads = num_attention_heads.
        kv = heads
    out: dict[str, Any] = {
        "layers": _int(_first(c, "num_hidden_layers", "n_layer", "num_layers", "n_layers")),
        "hidden": hidden,
        "heads": heads,
        "kv_heads": kv,
        "head_dim": _int(c.get("head_dim")),
        "vocab": _int(_first(c, "vocab_size", "padded_vocab_size")),
        "max_context": _int(_first(c, "max_position_embeddings", "n_positions",
                                   "max_sequence_length", "seq_length", "model_max_length")),
        "tied_embeddings": c["tie_word_embeddings"] if isinstance(c.get("tie_word_embeddings"), bool)
        else over.pop("tied_default", "unknown"),
        "rope_theta": _rope_theta(c),
        "rope_scaling": _rope_scaling(c),
        "activation": _act(_first(c, "hidden_act", "hidden_activation", "activation_function")),
        "sliding_window": _sliding(c),
        "layer_mix": None,
        "qk_norm": "unknown",
        "ffn_gated": "unknown",
        **_moe(c),
    }
    if c.get("kv_lora_rank") is not None:
        # MLA caches one shared latent per token; num_key_value_heads only sizes the
        # decompressed heads, so it is not a KV-cache head count.
        out["kv_heads"] = None
        out["_kv_lora_rank"] = _int(c["kv_lora_rank"])
        out["_qk_rope_head_dim"] = _int(c.get("qk_rope_head_dim"))
        nope, rope = _int(c.get("qk_nope_head_dim")), _int(c.get("qk_rope_head_dim"))
        if nope is not None and rope is not None:
            out["head_dim"] = nope + rope  # q/k head dim of MLA
    over.pop("tied_default", None)
    out.update(over)
    return out


def _llama_like(norm: str = "rmsnorm", norm_position: str = "pre", positional: str = "rope",
                qk_norm: bool | str = False, tied_default: bool | str = "unknown",
                theta_default: float | None = None, ffn_gated: bool | str = True,
                **extra: Any) -> Adapter:
    def adapter(c: dict) -> dict:
        out = _decoder(c, tied_default=tied_default)
        if out["rope_theta"] is None:
            out["rope_theta"] = theta_default
        # ffn_gated default True: the Llama-style MLP is down(act(gate(x)) * up(x))
        # (modeling_llama.py LlamaMLP gate_proj/up_proj); each port using it was checked for
        # gate_proj / gate_up_proj / input_linear (2x) in its modeling file.
        out.update(norm=norm, norm_position=norm_position, positional=positional, qk_norm=qk_norm,
                   ffn_gated=ffn_gated)
        if isinstance(c.get("use_qk_norm"), bool):
            out["qk_norm"] = c["use_qk_norm"]
        out.update(extra)
        return out
    return adapter


# ------------------------------------------------------------------ adapters: classic

def _bert(c: dict) -> dict:
    # BERT: post-LN residual blocks, learned absolute positions (arXiv 1810.04805;
    # modeling_bert.py BertSelfOutput applies LayerNorm(x + sublayer(x))).
    out = _decoder(c, tied_default=True)  # configuration_bert.py default
    pos = c.get("position_embedding_type", "absolute")
    out.update(norm="layernorm", norm_position="post", qk_norm=False, rope_theta=None,
               positional="learned" if pos == "absolute" else "unknown",
               ffn_gated=False,  # modeling_bert.py BertIntermediate: plain dense + act
               _no_kv_cache=True)  # bidirectional encoder: no autoregressive KV cache
    if out["activation"] == "unknown":
        out["activation"] = "gelu"  # configuration_bert.py default hidden_act
    return out


def _roberta(c: dict) -> dict:
    # RoBERTa (arXiv 1907.11692) keeps the BERT block: post-LN (modeling_roberta.py
    # RobertaSelfOutput: LayerNorm(hidden_states + input_tensor)), learned absolute positions,
    # plain dense FFN (RobertaIntermediate); configuration_roberta.py defaults gelu, tied.
    out = _bert(c)
    # modeling_roberta.py create_position_ids_from_input_ids: positions start at
    # padding_idx + 1 (pad_token_id 1), so max_position_embeddings 514 holds 512 positions.
    n, pad = _int(c.get("max_position_embeddings")), _int(c.get("pad_token_id"))
    if n is not None and pad is not None:
        out["max_context"] = n - (pad + 1)
    return out


def _bart(c: dict) -> dict:
    # BART (arXiv 1910.13461): post-LN encoder/decoder layers unless normalize_before
    # (modeling_bart.py BartEncoderLayer: self_attn_layer_norm(residual + attn) ...),
    # learned absolute positions (BartLearnedPositionalEmbedding, offset 2 rows, so
    # max_position_embeddings is the usable length), plain fc1 -> act -> fc2 FFN.
    # configuration_bart.py attribute_map: num_attention_heads -> encoder_attention_heads,
    # num_hidden_layers -> encoder_layers, hidden_size -> d_model. As for T5, the layer and
    # head counts describe the encoder stack. tie_word_embeddings defaults True.
    c = dict(c)
    for k, src in (("num_attention_heads", "encoder_attention_heads"),
                   ("num_hidden_layers", "encoder_layers")):
        if c.get(src) is not None:
            c[k] = c[src]
    out = _decoder(c, tied_default=True)
    before = c.get("normalize_before") is True
    out.update(norm="layernorm", norm_position="pre" if before else "post", positional="learned",
               qk_norm=False, rope_theta=None, ffn_gated=False,
               _no_kv_cache=True)  # counts describe the encoder stack, which caches nothing
    if out["activation"] == "unknown":
        out["activation"] = "gelu"  # configuration_bart.py default activation_function
    return out


def _deberta_v2(c: dict) -> dict:
    # DeBERTa-v2/v3 (arXiv 2006.03654, 2111.09543): post-LN (modeling_deberta_v2.py
    # DebertaV2SelfOutput / DebertaV2Output: LayerNorm(hidden_states + input_tensor)), plain
    # dense FFN (DebertaV2Intermediate). Positions: with relative_attention and
    # position_biased_input false (deberta-v3 configs), no absolute embedding is added to the
    # input (DebertaV2Embeddings) and position enters only through DisentangledSelfAttention,
    # which adds content-to-position / position-to-content terms (pos_att_type "p2c|c2p")
    # from log-bucketed relative-position embeddings to the attention logits.
    # Mapped to "relative-bias", the vocabulary's only relative scheme: a relative-distance
    # term added to the logits. Unlike T5 the term is content-dependent, not a scalar bias.
    # configuration_deberta_v2.py defaults: relative_attention False, position_biased_input
    # True, hidden_act gelu, tie_word_embeddings True.
    out = _decoder(c, tied_default=True)
    rel = c.get("relative_attention", False) is True
    absolute = c.get("position_biased_input", True) is True
    pos = {(True, False): "relative-bias", (False, True): "learned", (False, False): "nope"}
    out.update(norm="layernorm", norm_position="post", qk_norm=False, rope_theta=None,
               positional=pos.get((rel, absolute), "unknown"), ffn_gated=False,
               _no_kv_cache=True)  # bidirectional encoder: no autoregressive KV cache
    if out["activation"] == "unknown":
        out["activation"] = "gelu"
    return out


def _modernbert(c: dict) -> dict:
    # ModernBERT (arXiv 2412.13663): pre-norm LayerNorm without bias (modeling_modernbert.py
    # ModernBertEncoderLayer: x + attn(attn_norm(x)); layer 0's attn_norm is Identity after
    # the embedding norm), GeGLU FFN (ModernBertMLP: Wi(x).chunk(2) -> act(input) * gate),
    # RoPE on every layer. configuration_modernbert.py: layer i is sliding_attention when
    # i % global_attn_every_n_layers (default 3) != 0, else full; full layers use
    # global_rope_theta (default 160000), sliding ones local_rope_theta (10000);
    # local_attention (default 128) is the total bidirectional window (64 each side), so
    # sliding_window here is NOT the one-sided look-back a decoder's sliding_window means
    # (configuration_modernbert.py: the sliding_window property is local_attention // 2, the
    # half-window each side; ModernBertAttention attends that far on both sides, is_causal
    # False). The stored value is local_attention, the total window.
    out = _decoder(c, tied_default=True)
    n = out["layers"] or 0
    k = _int(c.get("global_attn_every_n_layers")) or 3
    out["layer_mix"] = _mix_from_layer_types(c) or _mix(
        ["sliding" if i % k else "full" for i in range(n)])
    theta = _float(c.get("global_rope_theta"))
    out.update(norm="layernorm", norm_position="pre", positional="rope", qk_norm=False,
               ffn_gated=True, sliding_window=_int(c.get("local_attention")) or 128,
               rope_theta=out["rope_theta"] or theta or 160_000.0,
               _no_kv_cache=True)  # bidirectional encoder: no autoregressive KV cache
    if out["activation"] == "unknown":
        out["activation"] = "gelu"  # configuration_modernbert.py default hidden_activation
    return out


def _gpt2(c: dict) -> dict:
    # GPT-2 moved LayerNorm to the input of each sub-block (Radford et al. 2019, §2.3;
    # modeling_gpt2.py GPT2Block ln_1 -> attn). Learned positions (wpe).
    out = _decoder(c, tied_default=True)  # configuration_gpt2.py default
    if out["activation"] == "unknown":
        out["activation"] = "gelu_tanh"  # configuration_gpt2.py default gelu_new
    out.update(norm="layernorm", norm_position="pre", positional="learned", qk_norm=False,
               rope_theta=None, ffn_gated=False)  # modeling_gpt2.py GPT2MLP c_fc -> act -> c_proj
    return out


def _openai_afn(afn: Any) -> str:
    # modeling_openai.py ACT_FNS = {"relu", "silu", "gelu": gelu_new, "swish": silu}: the
    # "gelu" key dispatches to gelu_new, the tanh approximation (activations.py NewGELU).
    return "gelu_tanh" if afn == "gelu" else _act(afn)


def _openai_gpt(c: dict) -> dict:
    # GPT-1 keeps the original post-LN block (modeling_openai.py Block: ln_1(x + attn(x))).
    out = _decoder(c, tied_default=True)  # configuration_openai.py default
    out.update(norm="layernorm", norm_position="post", positional="learned", qk_norm=False,
               rope_theta=None, activation=_openai_afn(c.get("afn", "gelu")),
               ffn_gated=False)  # modeling_openai.py MLP c_fc -> act -> c_proj
    return out


def _opt(c: dict) -> dict:
    # OPT: learned positions; pre-LN unless do_layer_norm_before is false (modeling_opt.py).
    out = _decoder(c, tied_default=True)  # configuration_opt.py default
    before = c.get("do_layer_norm_before", True)
    out.update(norm="layernorm", norm_position="pre" if before else "post",
               positional="learned", qk_norm=False, rope_theta=None,
               ffn_gated=False)  # modeling_opt.py fc1 -> act -> fc2
    return out


def _bloom(c: dict) -> dict:
    # BLOOM: ALiBi, pre-LN (+ embedding LayerNorm), tanh-approx GELU
    # (modeling_bloom.py bloom_gelu_forward). Training sequence length 2048
    # (BLOOM paper, arXiv 2211.05100, §3.5 / Table 3); the config states none.
    out = _decoder(c, tied_default=True)  # configuration_bloom.py default
    out.update(norm="layernorm", norm_position="pre", positional="alibi", qk_norm=False,
               rope_theta=None, activation="gelu_tanh", max_context=2048,
               ffn_gated=False)  # modeling_bloom.py BloomMLP dense_h_to_4h -> gelu -> dense_4h_to_h
    return out


def _t5(c: dict) -> dict:
    # T5: relative position bias, T5LayerNorm is RMS-style (no mean, no bias), pre-norm
    # (modeling_t5.py T5LayerFF: x + ff(layer_norm(x))). Activation from feed_forward_proj,
    # default "relu" (configuration_t5.py); gated-gelu means gelu_new.
    out = _decoder(c, tied_default=True)  # PreTrainedConfig default; T5 v1.0 ties
    # "gated-*" selects T5DenseGatedActDense (wi_0, wi_1), else T5DenseActDense (modeling_t5.py).
    ff = c.get("feed_forward_proj", "relu")
    act = "gelu_tanh" if ff == "gated-gelu" else _act(ff)
    out.update(norm="rmsnorm", norm_position="pre", positional="relative-bias", qk_norm=False,
               rope_theta=None, activation=act, head_dim=_int(c.get("d_kv")),
               ffn_gated=isinstance(ff, str) and ff.startswith("gated-"),
               _no_kv_cache=True)  # counts describe the encoder stack, which caches nothing
    return out


def _switch(c: dict) -> dict:
    # Switch Transformer: T5 v1.1 base + top-1 routed experts (arXiv 2101.03961 §2.1).
    out = _t5(c)
    out["activation"] = _act(c.get("dense_act_fn", "relu"))
    # is_gated_act selects the gated dense/expert MLP (modeling_switch_transformers.py).
    out["ffn_gated"] = bool(c.get("is_gated_act", False))
    out.update(_moe(c, experts=("num_experts",)))
    out["moe_active"] = 1
    return out


def _gptj(c: dict) -> dict:
    # GPT-J: rotary on rotary_dim of each head, parallel attn+MLP from one pre-LN
    # (modeling_gptj.py GPTJBlock); rotary base 10000 hard-coded in modeling_gptj.py.
    out = _decoder(c, tied_default=False)
    out.update(norm="layernorm", norm_position="pre", positional="rope" if c.get("rotary", True)
               else "unknown", qk_norm=False, rope_theta=10000.0,
               ffn_gated=False)  # modeling_gptj.py GPTJMLP fc_in -> act -> fc_out
    return out


def _gpt_neox(c: dict) -> dict:
    # GPT-NeoX / Pythia: partial rotary, LayerNorm pre-norm (modeling_gpt_neox.py).
    # modeling_gpt_neox.py GPTNeoXMLP dense_h_to_4h -> act -> dense_4h_to_h: not gated.
    return _llama_like(norm="layernorm", tied_default=False, ffn_gated=False)(c)


def _phi(c: dict) -> dict:
    # Phi-1/2: one pre-LayerNorm feeding parallel attn + MLP, partial rotary (modeling_phi.py).
    # modeling_phi.py PhiMLP fc1 -> act -> fc2: not gated.
    return _llama_like(norm="layernorm", qk_norm=bool(c.get("qk_layernorm", False)),
                       tied_default=False, ffn_gated=False)(c)


def _falcon(c: dict) -> dict:
    # Falcon: with new_decoder_architecture the KV heads come from num_kv_heads;
    # otherwise multi_query (default True) means one KV head (configuration_falcon.py).
    # LayerNorm pre-norm, parallel attn/MLP (modeling_falcon.py). Defaults from
    # configuration_falcon.py: activation gelu, max_position_embeddings 2048, tied.
    out = _decoder(c, tied_default=True)
    heads = out["heads"]
    if c.get("new_decoder_architecture"):
        out["kv_heads"] = _int(c.get("num_kv_heads")) or heads
    elif c.get("multi_query", True):
        out["kv_heads"] = 1
    else:
        out["kv_heads"] = heads
    alibi = bool(c.get("alibi", False))
    out.update(norm="layernorm", norm_position="pre", qk_norm=False,
               positional="alibi" if alibi else "rope",
               rope_theta=None if alibi else (out["rope_theta"] or 10000.0),
               activation=_act(c.get("activation", "gelu")),
               max_context=out["max_context"] or 2048,
               ffn_gated=False)  # modeling_falcon.py FalconMLP dense_h_to_4h -> act -> dense_4h_to_h
    return out


def _hf_olmo(c: dict) -> dict:
    # OLMo-7B (v1, remote code hf_olmo): non-parametric LayerNorm, pre-norm, SwiGLU, RoPE
    # (OLMo paper arXiv 2402.00838 §2.1). The config does not state the RoPE base.
    out = _decoder(c, tied_default=False)
    out.update(
        hidden=_int(c.get("d_model")), heads=_int(c.get("n_heads")), layers=_int(c.get("n_layers")),
        kv_heads=1 if c.get("multi_query_attention") else _int(c.get("n_heads")),
        max_context=_int(c.get("max_sequence_length")),
        tied_embeddings=bool(c["weight_tying"]) if isinstance(c.get("weight_tying"), bool) else "unknown",
        norm="layernorm", norm_position="pre", qk_norm=bool(c.get("attention_layer_norm", False)),
        positional="alibi" if c.get("alibi") else ("rope" if c.get("rope") else "unknown"),
        activation=_act(c.get("activation_type")),
        ffn_gated=c.get("activation_type") == "swiglu",  # OLMo v1: SwiGLU (arXiv 2402.00838)
    )
    return out


def _qwen1(c: dict) -> dict:
    # Qwen (v1, remote code): RoPE, pre-norm RMSNorm, SwiGLU, MHA
    # (Qwen technical report arXiv 2309.16609 §2.2). kv_channels is the head dim.
    out = _decoder(c, tied_default=False)
    out.update(norm="rmsnorm", norm_position="pre", positional="rope", qk_norm=False,
               activation="silu", ffn_gated=True, head_dim=_int(c.get("kv_channels")),
               max_context=_int(_first(c, "max_position_embeddings", "seq_length")))
    return out


def _chatglm(c: dict) -> dict:
    # ChatGLM / GLM-4 (remote code): multi_query_attention + multi_query_group_num is
    # grouped-query attention with that many KV groups. RMSNorm when rmsnorm=true,
    # pre-norm (apply_residual_connection_post_layernorm=false). SwiGLU MLP and RoPE base
    # 10000 per the native HF port of the same checkpoint (configuration_glm.py defaults).
    out = _decoder(c, tied_default=False)
    heads = out["heads"]
    kv = _int(c.get("multi_query_group_num")) if c.get("multi_query_attention") else heads
    out.update(kv_heads=kv, head_dim=_int(c.get("kv_channels")),
               norm="rmsnorm" if c.get("rmsnorm") else "layernorm",
               norm_position="post" if c.get("apply_residual_connection_post_layernorm") else "pre",
               positional="rope", rope_theta=10000.0, qk_norm=False, activation="silu",
               ffn_gated=True,  # configuration_glm.py / modeling_glm.py GlmMLP gate_up_proj
               max_context=_int(c.get("seq_length")))
    return out


# ------------------------------------------------------------------ adapters: modern

def _mix_from_pattern(n: int, pattern: int) -> dict[str, int] | None:
    # Every pattern-th layer is global, the rest slide (Gemma 3 / Cohere2 configs
    # build layer_types this way from sliding_window_pattern).
    return _mix(["sliding" if (i + 1) % pattern else "full" for i in range(n)])


def _gemma(c: dict) -> dict:
    # Gemma 1: pre-norm RMSNorm (modeling_gemma.py). A legacy hidden_act "gelu" is
    # rewritten to gelu_pytorch_tanh by configuration_gemma.py.
    out = _llama_like(tied_default=True)(c)  # configuration_gemma.py default
    if c.get("hidden_act") == "gelu" or out["activation"] == "unknown":
        out["activation"] = "gelu_tanh"
    return out


def _gemma2(c: dict) -> dict:
    # Gemma 2: RMSNorm before and after each sub-block (modeling_gemma2.py), sliding and
    # global layers alternate starting with sliding (configuration_gemma2.py layer_types).
    out = _llama_like(norm_position="sandwich", tied_default=True)(c)
    n = out["layers"] or 0
    out["layer_mix"] = _mix_from_layer_types(c) or _mix_from_pattern(n, 2)
    out["sliding_window"] = _sliding(c, "sliding_window", "sliding_window_size")
    return out


def _gemma3(c: dict) -> dict:
    # Gemma 3 text: sandwich RMSNorm + QK-norm (modeling_gemma3.py). Missing keys take
    # Gemma3TextConfig defaults (configuration_gemma3.py): vocab 262208, gelu_pytorch_tanh,
    # max_position_embeddings 131072, global rope_theta 1e6, sliding_window_pattern 6, tied.
    out = _llama_like(norm_position="sandwich", qk_norm=True, tied_default=True)(c)
    out["vocab"] = out["vocab"] or 262_208
    if out["activation"] == "unknown":
        out["activation"] = "gelu_tanh"
    out["max_context"] = out["max_context"] or 131_072
    out["rope_theta"] = out["rope_theta"] or 1_000_000.0
    n = out["layers"] or 0
    pattern = _int(_first(c, "sliding_window_pattern", "_sliding_window_pattern")) or 6
    out["layer_mix"] = _mix_from_layer_types(c) or _mix_from_pattern(n, pattern)
    out["sliding_window"] = _int(c.get("sliding_window")) or 4096
    return out


def _gemma3n(c: dict) -> dict:
    # Gemma 3n text: Gemma 3 block (sandwich norm, QK-norm; modeling_gemma3n.py).
    # The last num_kv_shared_layers layers reuse earlier KV caches.
    out = _llama_like(norm_position="sandwich", qk_norm=True, tied_default=True)(c)
    out["layer_mix"] = _mix_from_layer_types(c)
    lt, n = c.get("layer_types") or [], out["layers"] or 0
    shared = _int(c.get("num_kv_shared_layers")) or 0
    if lt and shared:
        # Shared layers read an earlier layer's cache and store none (modeling_gemma3n.py).
        out["_kv_layer_counts"] = dict(Counter(_KIND.get(t, str(t)) for t in lt[: n - shared]))
    return out


def _gemma4(c: dict) -> dict:
    # Gemma 4 text: global layers have their own KV heads and head dim
    # (num_global_key_value_heads, global_head_dim; modeling_gemma4.py). Sandwich norm + QK-norm.
    out = _llama_like(norm_position="sandwich", qk_norm=True, tied_default=True)(c)
    swa_kv, swa_hd = out["kv_heads"], out["head_dim"]
    out["kv_heads"] = _int(c.get("num_global_key_value_heads")) or out["kv_heads"]
    out["head_dim"] = _int(c.get("global_head_dim")) or out["head_dim"]
    # Sliding layers keep num_key_value_heads x head_dim (Gemma4TextAttention); with
    # attention_k_eq_v the global V reuses the K projection but is normalised separately
    # and cached, so both K and V count.
    if swa_kv and swa_hd:
        out["_kv_dims"] = {"sliding": (swa_kv, swa_hd, swa_hd)}
    out["layer_mix"] = _mix_from_layer_types(c)
    out.update(_moe(c, experts=("num_experts",), active=("top_k_experts",)))
    return out


def _cohere(c: dict) -> dict:
    # Command R (cohere): parallel attn+MLP from one input LayerNorm without bias
    # (modeling_cohere.py CohereDecoderLayer), SwiGLU MLP (CohereMLP), RoPE on every layer,
    # optional per-head QK LayerNorm via use_qk_norm (CohereAttention); logit_scale ignored.
    return _llama_like(norm="layernorm", tied_default=True)(c)


def _cohere2(c: dict) -> dict:
    # Command A (cohere2 / cohere2_moe): parallel attn+MLP from one input norm; LayerNorm
    # when rms_norm_eps is null; RoPE only on sliding layers, global layers have none
    # unless they are dense prefix layers (modeling_cohere2_moe.py Cohere2MoeAttention).
    out = _llama_like(norm="rmsnorm" if c.get("rms_norm_eps") is not None else "layernorm",
                      tied_default=True)(c)
    # Command A (03-2025) has no layer_types, only sliding_window_pattern
    # (configuration_cohere2.py derives layer_types from it).
    pattern = _int(c.get("sliding_window_pattern"))
    out["layer_mix"] = _mix_from_layer_types(c) or (
        _mix_from_pattern(out["layers"] or 0, pattern) if pattern else None)
    out["positional"] = "nope-mixed" if out["layer_mix"] else "rope"
    if isinstance(c.get("use_gated_activation"), bool):
        out["ffn_gated"] = c["use_gated_activation"]
    return out


def _qwen2(c: dict) -> dict:
    return _llama_like(tied_default=False)(c)  # modeling_qwen2.py: Llama block, no QK-norm


def _qwen3(c: dict) -> dict:
    # Qwen3 / Qwen3-MoE: Llama block plus per-head q_norm/k_norm (modeling_qwen3_moe.py).
    return _llama_like(qk_norm=True, tied_default=False)(c)


def _qwen3_next(c: dict) -> dict:
    # Qwen3-Next / Qwen3.5: Gated DeltaNet linear layers + gated full attention with
    # QK-norm (modeling_qwen3_next.py / modeling_qwen3_5_moe.py). One full layer every
    # full_attention_interval layers when layer_types is absent. A shared expert exists
    # when shared_expert_intermediate_size > 0.
    out = _llama_like(qk_norm=True, tied_default=False)(c)
    mix = _mix_from_layer_types(c, linear="gated_deltanet")
    if mix is None and (k := _int(c.get("full_attention_interval"))):
        n = out["layers"] or 0
        mix = _mix(["full" if (i + 1) % k == 0 else "gated_deltanet" for i in range(n)])
    out["layer_mix"] = mix
    if out["moe_experts"]:
        out["moe_shared"] = 1 if (_int(c.get("shared_expert_intermediate_size")) or 0) > 0 else 0
    return out


def _deepseek_mla(c: dict) -> dict:
    # DeepSeek-V2/V3/V3.2 and Kimi K2: MLA, pre-norm RMSNorm, no QK-norm on the attention
    # heads (the q_a/kv_a norms act on the compressed latents; modeling_deepseek_v3.py).
    return _llama_like(tied_default=False)(c)


def _deepseek_v1(c: dict) -> dict:
    # DeepSeekMoE (remote code model_type "deepseek"): Llama block with fine-grained +
    # shared experts (arXiv 2401.06066; modeling_deepseek.py).
    return _llama_like(tied_default=False)(c)


def _deepseek_v4(c: dict) -> dict:
    # DeepSeek-V4: shared-KV MQA (one KV head, head_dim 512) whose cache is compressed per
    # layer: compress ratio 4 = compressed sparse attention, 128 = heavily compressed
    # (configuration_deepseek_v4.py _COMPRESS_RATIO_TO_LAYER_TYPE). Pre-norm RMSNorm.
    # modeling_deepseek_v4.py DeepseekV4Attention RMS-normalizes the projected Q (q_b_norm)
    # and the shared KV (kv_norm) before rotary in every layer: QK-norm. CSA/HCA layers (the
    # global ones) rotate with the "compress" base = compress_rope_theta (+ YaRN);
    # sliding layers use rope_theta unscaled (configuration_deepseek_v4.py rope_parameters).
    out = _llama_like(qk_norm=True, tied_default=False)(c)
    if (ct := _float(c.get("compress_rope_theta"))) is not None:
        out["rope_theta"] = ct
    n = out["layers"] or 0
    ratios = c.get("compress_ratios")
    names = {0: "sliding", 4: "compressed_sparse", 128: "heavily_compressed"}
    if isinstance(ratios, list):
        out["layer_mix"] = _mix([names.get(r, f"compressed_x{r}") for r in ratios[:n]])
    out["_kv_bytes"] = None  # compressed cache: the per-token formula does not apply
    out["_warnings"] = ["kv_bytes_per_token / kv_bytes_growing left None: compressed KV cache"]
    return out


def _kimi_linear(c: dict) -> dict:
    # Kimi Linear / Kimi K3: Kimi Delta Attention (KDA) layers + MLA full layers.
    # mla_use_nope: the MLA layers carry no positional encoding (modeling_kimi_linear.py
    # applies no rotary). Pre-norm RMSNorm. Layer lists are 1-indexed.
    out = _llama_like(tied_default=False)(c)
    lac = c.get("linear_attn_config") or {}
    full, kda = lac.get("full_attn_layers") or [], lac.get("kda_layers") or []
    if full or kda:
        out["layer_mix"] = _mix(["full"] * len(full) + ["kda"] * len(kda))
        out["_kv_layers"] = len(full)
    if c.get("mla_use_nope", False):
        out.update(positional="nope", rope_theta=None, rope_scaling="none")
    return out


def _minimax_linear(c: dict) -> dict:
    # MiniMax-Text-01 / M1: attn_type_list 0 = lightning (linear) attention, 1 = softmax.
    # postnorm=true: the residual stream carries the normalised hidden state
    # (modeling_minimax.py MiniMaxDecoderLayer: residual = input_layernorm(x)).
    out = _llama_like(tied_default=False)(c)
    atl = c.get("attn_type_list")
    if isinstance(atl, list):
        out["layer_mix"] = _mix(["full" if t == 1 else "lightning" for t in atl[: out["layers"]]])
    out["norm_position"] = "post" if c.get("postnorm") else "pre"
    return out


def _minimax_m2(c: dict) -> dict:
    # MiniMax-M2: all softmax attention, pre-norm, QK-norm (modeling_minimax_m2.py).
    out = _llama_like(qk_norm=True, tied_default=False)(c)
    atl = c.get("attn_type_list")
    if isinstance(atl, list):
        out["layer_mix"] = _mix(["full" if t == 1 else "lightning" for t in atl[: out["layers"]]])
    return out


def _minimax_m3(c: dict) -> dict:
    # MiniMax-M3 (minimax_m3_vl, text_config has no model_type): pre-norm (Gemma-style
    # 1+w RMSNorm, use_gemma_norm), QK-norm, block-sparse attention on the layers flagged
    # in sparse_attention_freq (modeling_minimax_m3_vl.py).
    out = _llama_like(qk_norm=bool(c.get("use_qk_norm", True)), tied_default=False)(c)
    sac = c.get("sparse_attention_config") or {}
    freq = sac.get("sparse_attention_freq")
    if sac.get("use_sparse_attention") and isinstance(freq, list):
        out["layer_mix"] = _mix(["block_sparse" if f else "full" for f in freq[: out["layers"]]])
    return out


def _mimo_v2(c: dict) -> dict:
    # MiMo-V2-Flash: hybrid_layer_pattern 0 = full, 1 = sliding window (matches the
    # layer_types default in configuration_mimo_v2_flash.py). Full layers: GQA with
    # head_dim 192 (K) / v_head_dim 128. Pre-norm RMSNorm (modeling_mimo_v2_flash.py).
    out = _llama_like(tied_default=False)(c)
    pat = c.get("hybrid_layer_pattern")
    if isinstance(pat, list):
        out["layer_mix"] = _mix(["sliding" if p else "full" for p in pat[: out["layers"]]])
    out["_v_head_dim"] = _int(c.get("v_head_dim"))
    # SWA layers: twice the KV heads (modeling_mimo_v2_flash.py: num_key_value_heads * 2 if
    # is_swa; the config also states swa_num_key_value_heads), swa_head_dim / swa_v_head_dim.
    swa_kv = _int(c.get("swa_num_key_value_heads")) or (
        2 * out["kv_heads"] if out["kv_heads"] else None)
    swa_hd = _int(c.get("swa_head_dim")) or out["head_dim"]
    swa_vd = _int(c.get("swa_v_head_dim")) or out["_v_head_dim"] or swa_hd
    if swa_kv and swa_hd:
        out["_kv_dims"] = {"sliding": (swa_kv, swa_hd, swa_vd)}
    out["norm"] = "rmsnorm"
    return out


def _gpt_oss(c: dict) -> dict:
    # gpt-oss: alternating sliding/full GQA with attention sinks, pre-norm RMSNorm,
    # no QK-norm (modeling_gpt_oss.py). Its config says hidden_act "silu", but
    # GptOssExperts computes the clamped "swigluoai" variant (alpha = swiglu_alpha 1.702).
    out = _llama_like(tied_default=False)(c)
    out["activation"] = "swigluoai"
    out["layer_mix"] = _mix_from_layer_types(c)
    return out


def _olmo2(c: dict) -> dict:
    # OLMo 2 / OLMo 3: RMSNorm on each sub-block's *output*, inside the residual
    # (modeling_olmo2.py: x + norm(attn(x))), plus QK-norm: "post-sublayer".
    out = _llama_like(norm_position="post-sublayer", qk_norm=True, tied_default=False)(c)
    out["layer_mix"] = _mix_from_layer_types(c)
    return out


def _olmo_hybrid(c: dict) -> dict:
    # Olmo Hybrid: Gated DeltaNet + full attention (OLMo-2-style output norm, QK-norm).
    # rope_theta null -> no RoPE at all (modeling_olmo_hybrid.py OlmoHybridModel).
    out = _olmo2(c)
    out["layer_mix"] = _mix_from_layer_types(c, linear="gated_deltanet")
    if out["rope_theta"] is None:
        out.update(positional="nope", rope_scaling="none")
    mix = out["layer_mix"] or {}
    if mix.get("full") and mix.get("gated_deltanet"):
        # Top-level norm fields describe the full-attention layers (schema Arch docstring).
        out.setdefault("_warnings", []).append(
            f"norm_position describes the {mix['full']} full-attention layers; "
            f"the {mix['gated_deltanet']} Gated DeltaNet layers are pre-norm")
    return out


def _smollm3(c: dict) -> dict:
    # SmolLM3: every no_rope_layer_interval-th layer skips RoPE (configuration_smollm3.py).
    out = _llama_like(tied_default=True)(c)
    if _int(c.get("no_rope_layer_interval")) or isinstance(c.get("no_rope_layers"), list):
        out["positional"] = "nope-mixed"
    return out


def _llama4(c: dict) -> dict:
    # Llama 4 text (llama4_text; Llama4TextConfig in configuration_llama4.py fills what the
    # config leaves out). Pre-norm RMSNorm (Llama4TextDecoderLayer input_layernorm /
    # post_attention_layernorm), gated MLP and experts (Llama4TextMLP gate/up/down,
    # Llama4TextExperts gate_up_proj), untied by default (tie_word_embeddings False).
    out = _llama_like(tied_default=False)(c)
    n = out["layers"] or 0
    # iRoPE: no_rope_layers[i] == 1 means layer i uses RoPE. Empty / missing -> every
    # no_rope_layer_interval-th layer (default 4) has none. layer_types then marks RoPE
    # layers "chunked_attention" and NoPE layers "full_attention" (configuration_llama4.py
    # __post_init__); cache_utils.py caches chunked layers like sliding ones (bounded).
    nrl = c.get("no_rope_layers")
    if not (isinstance(nrl, list) and nrl):
        interval = _int(c.get("no_rope_layer_interval")) or 4
        nrl = [int((i + 1) % interval != 0) for i in range(n)]
    # attention_chunk_size missing -> class default 8192; explicit null -> no chunking.
    chunk = _int(c.get("attention_chunk_size", 8192))
    lt = c.get("layer_types")
    if isinstance(lt, list) and lt:
        kinds = [{"chunked_attention": "chunked"}.get(t, _KIND.get(t, str(t))) for t in lt[:n]]
    else:
        kinds = ["chunked" if (r and chunk) else "full" for r in nrl[:n]]
    out["layer_mix"] = _mix(kinds)
    if any(nrl[:n]) and not all(nrl[:n]):
        out["positional"] = "nope-mixed"
    elif not any(nrl[:n]):
        out.update(positional="nope", rope_scaling="none")
    warnings = out.setdefault("_warnings", [])
    # use_qk_norm (class default True) adds an L2 qk_norm on RoPE layers only
    # (Llama4TextAttention: `if config.use_qk_norm and self.use_rope`).
    qk = c.get("use_qk_norm", True)
    out["qk_norm"] = qk if isinstance(qk, bool) else "unknown"
    if out["qk_norm"] is True:
        warnings.append("qk_norm: L2 norm on q/k in the RoPE layers only, not the NoPE layers")
    if out["layer_mix"] and chunk:
        warnings.append(f"positional describes the {out['layer_mix'].get('full', 0)} global NoPE "
                        f"layers; the {out['layer_mix'].get('chunked', 0)} RoPE layers attend "
                        f"within {chunk}-token chunks")
    # Llama4TextMoe always builds one shared_expert next to the routed experts.
    out.update(_moe(c, experts=("num_local_experts",), active=("num_experts_per_tok",)))
    if out["moe_experts"]:
        out["moe_shared"] = 1
        moe_layers = c.get("moe_layers")
        step = _int(c.get("interleave_moe_layer_step")) or 1
        if not isinstance(moe_layers, list):
            moe_layers = list(range(step - 1, n, step))
        if len(moe_layers) != n:
            every = f"every {step}{'nd' if step == 2 else 'th'} layer" if step > 1 else "listed layers"
            warnings.append(f"moe_experts/moe_active/moe_shared describe the MoE layers only: "
                            f"MoE in {every} ({len(moe_layers)} of {n}), dense MLP "
                            f"(intermediate_size_mlp) in the rest")
    return out


def _granite(c: dict) -> dict:
    return _llama_like(tied_default=False)(c)  # modeling_granite.py: Llama block


def _granite_hybrid(c: dict) -> dict:
    # Granite-4.0-H: Mamba2 + attention layers (modeling_granitemoehybrid.py), pre-norm,
    # position_embedding_type "nope" disables RoPE. A shared expert exists when
    # shared_intermediate_size > 0.
    norm = {"rmsnorm": "rmsnorm", "layernorm": "layernorm"}.get(
        c.get("normalization_function", "rmsnorm"), "unknown")
    out = _llama_like(norm=norm, tied_default=False)(c)
    lt = c.get("layer_types")
    if isinstance(lt, list):
        out["layer_mix"] = _mix([{"mamba": "mamba2", "attention": "full"}.get(t, t) for t in lt])
    if c.get("position_embedding_type") == "nope":
        out.update(positional="nope", rope_theta=None, rope_scaling="none")
    if out["moe_experts"]:
        out["moe_shared"] = 1 if (_int(c.get("shared_intermediate_size")) or 0) > 0 else 0
    return out


def _jamba(c: dict) -> dict:
    # Jamba: Mamba (v1) layers with one attention layer every attn_layer_period starting at
    # attn_layer_offset; attention has no positional encoding (modeling_jamba.py never
    # applies rotary). Pre-norm RMSNorm.
    out = _llama_like(tied_default=False)(c)
    n = out["layers"] or 0
    period, offset = _int(c.get("attn_layer_period")), _int(c.get("attn_layer_offset"))
    if period:
        out["layer_mix"] = _mix(["full" if i % period == (offset or 0) else "mamba" for i in range(n)])
    out.update(positional="nope", rope_theta=None, rope_scaling="none")
    return out


def _nemotron_h(c: dict) -> dict:
    # Nemotron-H: hybrid_override_pattern M = Mamba2, * = attention, E = MoE FFN, - = MLP
    # (configuration_nemotron_h.py). Attention applies no rotary (modeling_nemotron_h.py).
    out = _llama_like(tied_default=False)(c)
    pat = c.get("hybrid_override_pattern")
    if isinstance(pat, str) and pat:
        kind = {"M": "mamba2", "*": "full", "E": "ffn_only", "-": "ffn_only"}
        out["layer_mix"] = _mix([kind.get(ch, ch) for ch in pat])
    out["activation"] = _act(_first(c, "mlp_hidden_act", "hidden_act"))
    # NemotronHMLP / NemotronHExperts are up_proj -> relu2 -> down_proj, "No gating
    # mechanism unlike Mixtral" (modeling_nemotron_h.py).
    out["ffn_gated"] = False
    out.update(positional="nope", rope_theta=None, rope_scaling="none")
    return out


def _falcon_h1(c: dict) -> dict:
    # Falcon-H1: every layer runs attention and Mamba2 heads in parallel (modeling_falcon_h1.py),
    # so both kinds are present in every layer and each counts all layers. Pre-norm RMSNorm.
    out = _llama_like(tied_default=False)(c)
    n = out["layers"] or 0
    out["layer_mix"] = {"full": n, "mamba2": n} if n else None
    return out


def _bailing_hybrid(c: dict) -> dict:
    # Ling 2.5/2.6 (bailing_hybrid): the last layer of every layer_group_size group is MLA,
    # the rest are linear attention (configuration_bailing_hybrid.py). The HF port uses
    # KDA for those layers but the checkpoint's own remote code differs, so they are
    # recorded as generic "linear". Pre-norm RMSNorm.
    out = _llama_like(qk_norm=bool(c.get("use_qk_norm", False)), tied_default=False)(c)
    n, g = out["layers"] or 0, _int(c.get("layer_group_size"))
    out["layer_mix"] = _mix_from_layer_types(c) or (
        _mix(["full" if (i + 1) % g == 0 else "linear" for i in range(n)]) if g else None)
    return out


def _longcat(c: dict) -> dict:
    # LongCat-Flash: each of num_layers layers holds two MLA blocks (HF num_hidden_layers =
    # 2 * num_layers, configuration_longcat_flash.py), routed experts plus zero (identity)
    # experts; top-k counts zero experts too. Defaults: silu, untied. Pre-norm RMSNorm.
    out = _llama_like(tied_default=False)(c)
    if out["activation"] == "unknown":
        out["activation"] = "silu"
    if out["layers"]:
        out["_kv_layers"] = 2 * out["layers"]
    # moe_topk picks from routed + zero (identity) experts, so both counts use that pool.
    zero = _int(c.get("zero_expert_num")) or 0
    if out["moe_experts"] and zero:
        out["moe_experts"] += zero
        out.setdefault("_warnings", []).append(f"top-k includes {zero} zero-compute experts")
    return out


def _step3p5(c: dict) -> dict:
    # Step-3.5-Flash: HF reads it with the model_type "step3p5" text config inside
    # transformers/models/step3p7/ (configuration_step3p7.py: num_attention_groups is
    # num_key_value_heads, hidden_act default silu; modeling_step3p7.py: Gemma-style RMSNorm,
    # pre-norm, q_norm/k_norm). layer_types/rope_theta lists include MTP layers, so they
    # are cut to num_hidden_layers.
    out = _llama_like(qk_norm=bool(c.get("use_qk_norm", False)), tied_default=False)(c)
    out["kv_heads"] = _int(c.get("num_attention_groups")) or out["kv_heads"]
    out["layer_mix"] = _mix_from_layer_types(c)
    lt, thetas = c.get("layer_types") or [], c.get("rope_theta")
    if isinstance(thetas, list) and "full_attention" in lt:
        out["rope_theta"] = _float(thetas[lt.index("full_attention")])
    if out["activation"] == "unknown":
        out["activation"] = "silu"  # configuration_step3p7.py Step3p5 default hidden_act
    out.update(_moe(c, experts=("moe_num_experts",), active=("moe_top_k",)))
    if out["moe_experts"]:
        out["moe_shared"] = 1 if (_int(c.get("share_expert_dim")) or 0) > 0 else 0
    return out


def _grok(c: dict) -> dict:
    # Grok-2 (Grok1ForCausalLM, remote code; config says model_type "git" by mistake).
    # RMSNorm per rms_norm_eps; placement, activation and tying are not stated. rope_type
    # "original" is not a standard HF scaling name. residual_moe: a dense MLP runs beside
    # the routed experts; it is counted as one shared expert.
    out = _llama_like(norm_position="unknown", qk_norm="unknown")(c)
    out["activation"] = "unknown"
    out["ffn_gated"] = "unknown"
    out["rope_scaling"] = "unknown" if c.get("rope_type") not in (None, "default") else "none"
    sw = _int(c.get("sliding_window_size"))
    out["sliding_window"] = sw if sw and sw > 0 else None
    if out["moe_experts"]:
        out["moe_shared"] = 1 if c.get("residual_moe") else 0
    return out


def _glm4_moe(c: dict) -> dict:
    # GLM-4.5: Llama block, QK-norm when use_qk_norm (modeling_glm4_moe.py).
    return _llama_like(tied_default=False)(c)


def _ernie45(c: dict) -> dict:
    # ERNIE-4.5 MoE: Llama block, no QK-norm (modeling_ernie4_5_moe.py).
    return _llama_like(tied_default=False)(c)


def _hy_v3(c: dict) -> dict:
    # Hunyuan v3: Llama block with QK-norm (modeling_hy_v3.py, config qk_norm).
    qk = c.get("qk_norm")
    return _llama_like(qk_norm=qk if isinstance(qk, bool) else "unknown", tied_default=False)(c)


def _mistral_large4(c: dict) -> dict:
    # Mistral Large 4 text: MLA + DSA indexer on every layer; no_rope_layers 1 = RoPE,
    # 0 = NoPE; kv_source_layers lets a layer reuse an earlier layer's latent cache
    # (configuration_mistral_large4.py). Pre-norm RMSNorm.
    out = _llama_like(tied_default=False)(c)
    nr = c.get("no_rope_layers")
    if isinstance(nr, list) and 0 in nr[: out["layers"]] and 1 in nr[: out["layers"]]:
        out["positional"] = "nope-mixed"
    src = c.get("kv_source_layers")
    if isinstance(src, list):
        out["_kv_layers"] = sum(1 for i, s in enumerate(src[: out["layers"]]) if s == i)
    out["layer_mix"] = _mix_from_layer_types(c)
    return out


ADAPTERS: dict[str, Adapter] = {
    # classic
    "bert": _bert, "gpt2": _gpt2, "openai-gpt": _openai_gpt, "opt": _opt, "bloom": _bloom,
    "t5": _t5, "switch_transformers": _switch, "gptj": _gptj, "gpt_neox": _gpt_neox,
    "phi": _phi, "falcon": _falcon, "hf_olmo": _hf_olmo, "qwen": _qwen1, "chatglm": _chatglm,
    # encoders / encoder-decoders
    "roberta": _roberta, "bart": _bart, "deberta-v2": _deberta_v2, "modernbert": _modernbert,
    # mT5 (arXiv 2010.11934) is the T5 v1.1 recipe: modeling_mt5.py MT5LayerNorm (RMS),
    # relative attention bias, gated-gelu default (configuration_mt5.py). Note
    # configuration_mt5.py forces tie_word_embeddings True in transformers 5.x, but the
    # checkpoint config states False and T5 v1.1 has no embedding/classifier sharing;
    # the config value is reported.
    "mt5": _t5,
    # Llama-block decoders (modeling_llama.py: pre-norm RMSNorm, RoPE, no QK-norm)
    # llama: a missing rope_theta is RotaryEmbeddingConfigMixin.default_theta = 10000
    # (modeling_rope_utils.py), the LLaMA-1/2 base.
    "llama": _llama_like(tied_default=False, theta_default=10_000.0), "mistral": _llama_like(tied_default=False),
    "mixtral": _llama_like(tied_default=False), "phi3": _llama_like(tied_default=False),
    "qwen2": _qwen2, "qwen3": _qwen3, "qwen3_moe": _qwen3, "granite": _granite,
    # Qwen3-VL text towers: the Qwen3 block (modeling_qwen3_vl_moe.py Qwen3VLMoeTextAttention
    # q_norm/k_norm, gate_proj/up_proj experts, no shared expert). MRoPE (interleaved
    # mrope_section) is still RoPE; rope_type "default" means no context scaling.
    "qwen3_vl_text": _qwen3, "qwen3_vl": _qwen3, "qwen3_vl_moe_text": _qwen3,
    "qwen3_vl_moe": _qwen3,
    "ernie4_5_moe": _ernie45, "hy_v3": _hy_v3, "glm4_moe": _glm4_moe, "smollm3": _smollm3,
    # Gemma
    "gemma": _gemma, "gemma2": _gemma2, "gemma3_text": _gemma3, "gemma3": _gemma3,
    "gemma3n_text": _gemma3n, "gemma3n": _gemma3n, "gemma4_text": _gemma4, "gemma4": _gemma4,
    # Cohere
    "cohere": _cohere, "cohere2_moe": _cohere2, "cohere2": _cohere2, "cohere2_vision": _cohere2,
    # DeepSeek / MLA family
    "deepseek": _deepseek_v1, "deepseek_v2": _deepseek_mla, "deepseek_v3": _deepseek_mla,
    "deepseek_v32": _deepseek_mla, "deepseek_v4": _deepseek_v4, "kimi_k2": _deepseek_mla,
    "kimi_k25": _deepseek_mla, "glm_moe_dsa": _deepseek_mla, "longcat_flash": _longcat,
    "mistral_large4_text": _mistral_large4, "mistral_large4": _mistral_large4,
    "bailing_hybrid": _bailing_hybrid,
    # hybrids / linear attention
    "kimi_linear": _kimi_linear, "kimi_k3": _kimi_linear,
    "qwen3_next": _qwen3_next, "qwen3_5_moe_text": _qwen3_next, "qwen3_5_moe": _qwen3_next,
    "minimax_text_01": _minimax_linear, "minimax_m1": _minimax_linear, "minimax": _minimax_linear,
    "minimax_m2": _minimax_m2, "minimax_m3_vl": _minimax_m3,
    "olmo2": _olmo2, "olmo3": _olmo2, "olmo_hybrid": _olmo_hybrid,
    "granitemoehybrid": _granite_hybrid, "jamba": _jamba, "nemotron_h": _nemotron_h,
    "falcon_h1": _falcon_h1, "mimo_v2_flash": _mimo_v2, "gpt_oss": _gpt_oss,
    "step3p5": _step3p5, "grok": _grok, "llama4_text": _llama4, "llama4": _llama4,
}

# Configs whose model_type is missing or wrong; the architectures list decides.
_ARCH_TO_TYPE = {"Grok1ForCausalLM": "grok", "LongcatFlashForCausalLM": "longcat_flash"}


# ----------------------------------------------------------------------- normalize

def _unknown_arch() -> dict:
    return dict(attention="unknown", kv_heads=None, positional="unknown", rope_theta=None,
                rope_scaling="unknown", norm="unknown", norm_position="unknown", qk_norm="unknown",
                activation="unknown", moe_experts=None, moe_active=None, moe_shared=None,
                sliding_window=None, layers=None, hidden=None, heads=None, head_dim=None,
                vocab=None, max_context=None, tied_embeddings="unknown", kv_bytes_per_token=None,
                kv_bytes_growing=None, layer_mix=None, ffn_gated="unknown", adapter=None)


def _attention(f: dict) -> str:
    if f.get("_kv_lora_rank") is not None:
        return "MLA"
    heads, kv = f.get("heads"), f.get("kv_heads")
    if heads is None or kv is None:
        return "unknown"
    if kv == 1:
        return "MQA"
    if 1 < kv < heads:
        return "GQA"
    if kv == heads:
        return "MHA"
    return "unknown"


# layer_mix kinds that cache K/V per token, those whose cache grows without bound, and
# those that cache nothing per token (recurrent / linear states, FFN-only layers).
_CACHING_KINDS = frozenset({"full", "sliding", "chunked", "block_sparse"})
_GROWING_KINDS = frozenset({"full", "block_sparse"})
_NO_CACHE_KINDS = frozenset({"mamba", "mamba2", "gated_deltanet", "kda", "lightning", "linear",
                             "ffn_only"})


def _kv_layer_bytes(f: dict, kind: str) -> int | None:
    """BF16 K/V bytes per token for one layer of `kind`."""
    if f["attention"] == "MLA":
        r, rope = f.get("_kv_lora_rank"), f.get("_qk_rope_head_dim")
        return (r + rope) * 2 if r is not None and rope is not None else None
    dims = (f.get("_kv_dims") or {}).get(kind)
    if dims is not None:
        kv, hd, vd = dims
    else:
        kv, hd = f.get("kv_heads"), f.get("head_dim")
        vd = f.get("_v_head_dim") or hd
    if kv is None or hd is None or vd is None:
        return None
    return kv * (hd + vd) * 2


def _kv_bytes(f: dict, warnings: list[str]) -> tuple[int | None, int | None]:
    """(kv_bytes_per_token, kv_bytes_growing); see the module docstring."""
    if f.get("_no_kv_cache"):
        warnings.append(_NO_KV_WARNING)
        return None, None
    if "_kv_bytes" in f:
        return f["_kv_bytes"], f["_kv_bytes"]
    if f.get("_kv_layer_counts") is not None:
        counts = dict(f["_kv_layer_counts"])
    elif f.get("_kv_layers") is not None:
        counts = {"full": f["_kv_layers"]}
    elif f.get("layer_mix"):
        counts = dict(f["layer_mix"])
    elif f.get("layers"):
        counts = {"sliding" if f.get("sliding_window") is not None else "full": f["layers"]}
    else:
        return None, None
    unknown = sorted(k for k in counts if k not in _CACHING_KINDS | _NO_CACHE_KINDS)
    if unknown:
        warnings.append(f"kv_bytes left None: unknown layer kind(s) {', '.join(unknown)}")
        return None, None
    per_token = growing = 0
    for kind, n in counts.items():
        if kind not in _CACHING_KINDS or not n:
            continue
        b = _kv_layer_bytes(f, kind)
        if b is None:
            return None, None
        per_token += n * b
        if kind in _GROWING_KINDS:
            growing += n * b
    return per_token, growing


def normalize(cfg: dict) -> tuple[Arch, list[str]]:
    """Map a config dict to an Arch. Never raises on a well-formed dict."""
    warnings: list[str] = []
    outer = cfg if isinstance(cfg, dict) else {}
    inner = outer.get("text_config")
    c = dict(inner) if isinstance(inner, dict) else dict(outer)
    if isinstance(inner, dict):
        for k in ("tie_word_embeddings",):  # wrapper keys that apply to the text model
            if k not in c and k in outer:
                c[k] = outer[k]
    mt = c.get("model_type") or outer.get("model_type")
    archs = outer.get("architectures") or []
    for a in archs if isinstance(archs, list) else []:
        if a in _ARCH_TO_TYPE and _ARCH_TO_TYPE[a] != mt:
            warnings.append(f"model_type={mt} overridden by architectures={a}")
            mt = _ARCH_TO_TYPE[a]
            break
    adapter = ADAPTERS.get(mt) if isinstance(mt, str) else None
    if adapter is None:
        warnings.append(f"no adapter for model_type={mt}")
        return Arch(**_unknown_arch()), warnings
    try:
        f = _unknown_arch() | adapter(c)
        f["adapter"] = mt
        if f.get("head_dim") is None and f.get("hidden") and f.get("heads"):
            f["head_dim"] = f["hidden"] // f["heads"]
        f["attention"] = _attention(f)
        warnings.extend(f.get("_warnings", []))
        f["kv_bytes_per_token"], f["kv_bytes_growing"] = _kv_bytes(f, warnings)
        if f["positional"] == "unknown":
            # No positional scheme known: whether a RoPE scaling applies is unknown too.
            f["rope_theta"], f["rope_scaling"] = None, "unknown"
        elif f["positional"] != "rope" and f["positional"] != "nope-mixed":
            f["rope_theta"], f["rope_scaling"] = None, "none"
        return Arch(**{k: f[k] for k in _ARCH_FIELDS}), warnings
    except Exception as err:  # noqa: BLE001 - contract: never raise on a well-formed dict
        warnings.append(f"adapter failed for model_type={mt}: {type(err).__name__}: {err}")
        return Arch(**_unknown_arch()), warnings


def unknown_fields(arch: Arch, arch_family: str = "decoder") -> list[str]:
    """Fields that are "unknown", or None where every config should give a value. The KV
    cache fields are None by design for encoders and encoder-decoders (encoder stack)."""
    out = [k for k in _ARCH_FIELDS if getattr(arch, k) == "unknown"]
    out += [k for k in _ALWAYS if getattr(arch, k) is None
            and not (k == "kv_heads" and arch.attention == "MLA")
            and not (k in _KV_FIELDS and arch_family != "decoder")]
    if arch.positional in ("rope", "nope-mixed") and arch.rope_theta is None:
        out.append("rope_theta")
    return out
