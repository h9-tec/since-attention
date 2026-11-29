"""Tests for evo.normalize: config.json -> Arch.

Fixtures in tests/fixtures/configs/ are byte-for-byte copies of SHA-pinned configs
fetched into data/raw/ (file names keep the `{org}__{name}@{sha}` provenance).
"""
import copy
import json
from pathlib import Path

import pytest

from evo.normalize import ADAPTERS, normalize, unknown_fields

FIX = Path(__file__).parent / "fixtures" / "configs"
RAW = Path(__file__).parent.parent / "data" / "raw"


def load(prefix: str) -> dict:
    (path,) = FIX.glob(f"{prefix}@*.json")
    return json.loads(path.read_text())


def arch(prefix: str):
    a, _ = normalize(load(prefix))
    return a


def test_llama2_70b_is_gqa():
    a = arch("meta-llama__Llama-2-70b-hf")
    assert a.attention == "GQA"
    assert a.kv_heads == 8
    assert a.norm == "rmsnorm"
    assert a.norm_position == "pre"
    assert a.positional == "rope"
    assert a.activation == "silu"
    assert (a.layers, a.hidden, a.heads, a.head_dim) == (80, 8192, 64, 128)
    assert a.rope_scaling == "none"
    assert a.layer_mix is None


def test_llama1_missing_kv_heads_is_mha():
    """LLaMA-1 was not fetched, so this is a synthetic copy of the Llama-2-70B config
    with `num_key_value_heads` deleted. HF Llama treats a missing value as equal to
    `num_attention_heads`, so the result must be MHA, not unknown."""
    cfg = copy.deepcopy(load("meta-llama__Llama-2-70b-hf"))
    del cfg["num_key_value_heads"]
    a, _ = normalize(cfg)
    assert a.attention == "MHA"
    assert a.kv_heads == 64


def test_falcon40b_new_decoder_architecture_is_gqa():
    """Falcon-40B states `new_decoder_architecture: true` with `num_kv_heads: 8`
    (128 query heads), which is grouped-query attention, not MQA."""
    a = arch("tiiuae__falcon-40b")
    assert a.attention == "GQA"
    assert a.kv_heads == 8
    assert a.heads == 128
    assert a.positional == "rope"
    assert a.norm == "layernorm"


def test_bloom_is_alibi():
    a = arch("bigscience__bloom")
    assert a.positional == "alibi"
    assert a.rope_theta is None
    assert a.attention == "MHA"
    assert a.norm == "layernorm"
    assert a.norm_position == "pre"


def test_bert_post_layernorm_learned():
    a = arch("google-bert__bert-large-uncased")
    assert a.norm == "layernorm"
    assert a.norm_position == "post"
    assert a.positional == "learned"
    assert a.activation == "gelu"
    assert a.attention == "MHA"


def test_gpt2_pre_layernorm_learned():
    a = arch("openai-community__gpt2-xl")
    assert (a.norm, a.norm_position, a.positional) == ("layernorm", "pre", "learned")
    assert a.activation == "gelu_tanh"
    assert a.tied_embeddings is True


def test_t5_v1_relative_bias_relu():
    """google-t5/t5-11b is T5 v1.0: ReLU FFN (no feed_forward_proj -> T5Config default
    'relu'), relative position bias, RMS-style T5LayerNorm."""
    a = arch("google-t5__t5-11b")
    assert a.positional == "relative-bias"
    assert a.activation == "relu"
    assert a.norm == "rmsnorm"
    assert a.norm_position == "pre"
    assert a.head_dim == 128  # d_kv, not d_model // num_heads
    assert a.rope_scaling == "none"


def test_deepseek_v3_mla_moe():
    a = arch("deepseek-ai__DeepSeek-V3-Base")
    assert a.attention == "MLA"
    assert (a.moe_experts, a.moe_active, a.moe_shared) == (256, 8, 1)
    assert a.rope_scaling == "yarn"


def test_kv_bytes_mla_deepseek_v3():
    a = arch("deepseek-ai__DeepSeek-V3-Base")
    assert a.kv_bytes_per_token == a.kv_bytes_growing == 61 * (512 + 64) * 2


def test_mixtral_moe():
    a = arch("mistralai__Mixtral-8x7B-v0.1")
    assert (a.moe_experts, a.moe_active) == (8, 2)
    assert a.moe_shared == 0
    assert a.attention == "GQA"
    assert a.sliding_window is None


def test_dense_model_has_no_moe_fields():
    a = arch("meta-llama__Llama-2-70b-hf")
    assert (a.moe_experts, a.moe_active, a.moe_shared) == (None, None, None)


def test_gemma2_sliding_window():
    a = arch("google__gemma-2-27b")
    assert a.sliding_window == 4096
    assert a.layer_mix == {"sliding": 23, "full": 23}
    assert a.norm_position == "sandwich"
    assert a.activation == "gelu_tanh"


@pytest.mark.parametrize("prefix,layers,attention", [
    ("google__gemma-3-27b-pt", 62, "GQA"),
    ("moonshotai__Kimi-K2.5", 61, "MLA"),
    ("Qwen__Qwen3.5-397B-A17B", 60, "GQA"),
])
def test_nested_text_config(prefix, layers, attention):
    a = arch(prefix)
    assert a.layers == layers
    assert a.attention == attention
    assert a.norm != "unknown" and a.positional != "unknown"


def test_gemma3_defaults_from_config_class():
    """gemma-3-27b-pt's text_config omits keys that Gemma3TextConfig fills in."""
    a = arch("google__gemma-3-27b-pt")
    assert a.layer_mix == {"sliding": 52, "full": 10}
    assert a.rope_scaling == "linear"
    assert a.vocab == 262208
    assert a.qk_norm is True


@pytest.mark.parametrize("prefix,mix", [
    ("Qwen__Qwen3.5-397B-A17B", {"gated_deltanet": 45, "full": 15}),
    ("ibm-granite__granite-4.0-h-small", {"mamba2": 36, "full": 4}),
    ("allenai__Olmo-3-1125-32B", {"sliding": 48, "full": 16}),
    ("ai21labs__Jamba-v0.1", {"mamba": 28, "full": 4}),
])
def test_layer_mix(prefix, mix):
    assert arch(prefix).layer_mix == mix


def test_nope_hybrids():
    assert arch("ai21labs__Jamba-v0.1").positional == "nope"
    assert arch("ibm-granite__granite-4.0-h-small").positional == "nope"


def test_kv_bytes_count_only_full_layers_in_hybrids():
    a = arch("ibm-granite__granite-4.0-h-small")
    assert a.kv_bytes_per_token == a.kv_bytes_growing == 2 * 4 * 8 * 128 * 2


def test_grok2_mislabelled_model_type():
    """grok-2's config says model_type 'git' (an unrelated HF vision model); the
    architectures list says Grok1ForCausalLM, which must win."""
    a, warnings = normalize(load("xai-org__grok-2"))
    assert a.attention == "GQA"
    assert (a.moe_experts, a.moe_active) == (8, 2)
    assert any("Grok1ForCausalLM" in w for w in warnings)


def test_rope_scaling_both_spellings():
    base = load("meta-llama__Llama-2-70b-hf")
    for rs, want in [({"type": "linear", "factor": 2.0}, "linear"),
                     ({"rope_type": "linear", "factor": 2.0}, "linear"),
                     (None, "none")]:
        cfg = dict(base, rope_scaling=rs)
        assert normalize(cfg)[0].rope_scaling == want


def test_unknown_model_type_does_not_raise():
    a, warnings = normalize({"model_type": "zzz"})
    assert a.attention == "unknown"
    assert a.layers is None
    assert warnings == ["no adapter for model_type=zzz"]


def test_kv_bytes_llama2_70b():
    a = arch("meta-llama__Llama-2-70b-hf")
    assert a.kv_bytes_per_token == a.kv_bytes_growing == 2 * 80 * 8 * 128 * 2 == 327680


def test_all_raw_configs_normalize():
    files = sorted(RAW.glob("*.json"))
    assert len(files) >= 73
    bad: list[str] = []
    for f in files:
        cfg = json.loads(f.read_text())
        a, warnings = normalize(cfg)  # must not raise
        assert not any(w.startswith("adapter failed") for w in warnings), (f.name, warnings)
        assert not any(w.startswith("no adapter") for w in warnings), (f.name, warnings)
        core = [k for k in ("attention", "norm", "positional") if getattr(a, k) == "unknown"]
        if core:
            bad.append(f"{f.name.split('@')[0]}: {core}")
    assert len(bad) <= 0.1 * len(files), "core fields unknown:\n" + "\n".join(bad)


def test_every_raw_model_type_has_an_adapter():
    for f in sorted(RAW.glob("*.json")):
        cfg = json.loads(f.read_text())
        inner = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
        mt = inner.get("model_type") or cfg.get("model_type")
        if mt is not None and mt != "git":
            assert mt in ADAPTERS, (f.name, mt)


def test_unknown_fields_helper():
    a, _ = normalize({"model_type": "zzz"})
    assert "attention" in unknown_fields(a)
    assert unknown_fields(arch("meta-llama__Llama-2-70b-hf")) == []


def test_qwen3_moe_qk_norm_no_shared_expert():
    a = arch("Qwen__Qwen3-235B-A22B")
    assert a.qk_norm is True
    assert (a.attention, a.kv_heads) == ("GQA", 4)
    assert (a.moe_experts, a.moe_active, a.moe_shared) == (128, 8, 0)


def test_olmo2_post_sublayer():
    """OLMo 2 normalises each sub-block's output before the residual add
    (x + norm(attn(x))): not BERT's post-LN (norm(x + attn(x)))."""
    assert arch("allenai__OLMo-2-1124-13B").norm_position == "post-sublayer"
    assert arch("allenai__Olmo-3-1125-32B").norm_position == "post-sublayer"
    assert arch("google-bert__bert-large-uncased").norm_position == "post"


def test_gemma2_sandwich():
    assert arch("google__gemma-2-27b").norm_position == "sandwich"
    assert arch("google__gemma-3-27b-pt").norm_position == "sandwich"


def test_llama2_ffn_gated():
    assert arch("meta-llama__Llama-2-70b-hf").ffn_gated is True
    assert arch("google__gemma-2-27b").ffn_gated is True  # GeGLU


def test_gpt2_ffn_not_gated():
    assert arch("openai-community__gpt2-xl").ffn_gated is False
    assert arch("google-bert__bert-large-uncased").ffn_gated is False
    assert arch("google-t5__t5-11b").ffn_gated is False  # T5 v1.0 ReLU
    assert arch("tiiuae__falcon-40b").ffn_gated is False


def test_t5_gated_gelu_spelling_is_gated():
    cfg = dict(load("google-t5__t5-11b"), feed_forward_proj="gated-gelu")
    a, _ = normalize(cfg)
    assert a.ffn_gated is True and a.activation == "gelu_tanh"


def test_gpt_oss_and_minimax_m3_same_activation():
    """gpt-oss computes (up + 1) * gate * sigmoid(1.702 * gate) with clamps
    (modeling_gpt_oss.py); MiniMax-M3 declares the same thing as "swigluoai"."""
    assert arch("openai__gpt-oss-120b").activation == "swigluoai"
    assert arch("MiniMaxAI__MiniMax-M3").activation == "swigluoai"
    assert arch("openai__gpt-oss-120b").ffn_gated is True


def test_longcat_counts_same_pool():
    a, warnings = normalize(load("meituan-longcat__LongCat-Flash-Chat"))
    assert (a.moe_experts, a.moe_active) == (512 + 256, 12)
    assert "top-k includes 256 zero-compute experts" in warnings


def test_mla_kv_heads_none():
    a = arch("deepseek-ai__DeepSeek-V3-Base")
    assert a.attention == "MLA"
    assert a.kv_heads is None
    assert "kv_heads" not in unknown_fields(a)


def test_hy_v3_qk_norm_absent_is_unknown():
    cfg = load("tencent__Hy3")
    assert normalize(cfg)[0].qk_norm is True
    del cfg["qk_norm"]
    assert normalize(cfg)[0].qk_norm == "unknown"


def test_falcon_h1_parallel_hybrid_counts_both():
    # Every Falcon-H1 layer runs attention and Mamba2 heads in parallel: both kinds in
    # every layer, so the counts sum to twice the layer count.
    a = arch("tiiuae__Falcon-H1-34B-Base")
    assert a.layer_mix == {"full": a.layers, "mamba2": a.layers}
    assert a.kv_bytes_per_token == a.kv_bytes_growing == a.layers * a.kv_heads * a.head_dim * 2 * 2


def test_deepseek_v4_qk_norm_and_theta():
    """All 61 main layers of DeepSeek-V4-Pro are CSA/HCA (compress_ratios 4/128). In
    modeling_deepseek_v4.py (transformers 5.23.0) DeepseekV4Attention RMS-normalizes the
    projected Q (q_b_norm) and the shared KV (kv_norm) before rotary, and CSA/HCA layers
    rotate with the "compress" rope base = config compress_rope_theta."""
    cfg = load("deepseek-ai__DeepSeek-V4-Pro-Base")
    a = arch("deepseek-ai__DeepSeek-V4-Pro-Base")
    assert sum(a.layer_mix.values()) == a.layers == 61
    assert "sliding" not in a.layer_mix
    assert a.qk_norm is True
    assert a.rope_theta == float(cfg["compress_rope_theta"]) == 160000.0
    assert a.rope_scaling == "yarn"
    assert a.attention == "MQA" and a.kv_bytes_per_token is None and a.kv_bytes_growing is None


def test_kv_bytes_minimax_m3_counts_sparse_layers():
    """MiniMax-M3 caches K/V in every layer before block selection
    (modeling_minimax_m3_vl.py MiniMaxM3VLAttention: past_key_values.update precedes
    the indexer), so all 60 layers grow; the index cache is excluded."""
    t = load("MiniMaxAI__MiniMax-M3")["text_config"]
    a = arch("MiniMaxAI__MiniMax-M3")
    n, kv, hd = t["num_hidden_layers"], t["num_key_value_heads"], t["head_dim"]
    assert (n, kv, hd) == (60, 4, 128)
    assert a.kv_bytes_growing == a.kv_bytes_per_token == n * kv * hd * 2 * 2 == 122880


def test_kv_bytes_all_sliding_is_zero():
    """Every Mistral-7B-v0.1 / Phi-3-mini-4k layer is sliding-window: the cache stops
    growing once the window fills, so nothing grows without bound (kv_bytes_growing 0),
    but each cached token still costs K/V in every layer (kv_bytes_per_token)."""
    a = arch("mistralai__Mistral-7B-v0.1")
    assert a.sliding_window == 4096 and a.layer_mix is None
    assert a.kv_bytes_growing == 0
    assert a.kv_bytes_per_token == 32 * 8 * (128 + 128) * 2 == 131072
    p = arch("microsoft__Phi-3-mini-4k-instruct")
    assert p.sliding_window == 2047 and p.kv_bytes_growing == 0
    assert p.kv_bytes_per_token == p.layers * p.kv_heads * p.head_dim * 2 * 2
    # Sliding layers of a mixed model grow 0 but cost per token; only full layers grow.
    g = arch("google__gemma-2-27b")
    assert g.kv_bytes_growing == g.layer_mix["full"] * g.kv_heads * g.head_dim * 2 * 2
    assert g.kv_bytes_per_token == g.layers * g.kv_heads * g.head_dim * 2 * 2
    assert "kv_bytes_per_token" not in unknown_fields(a)
    assert "kv_bytes_growing" not in unknown_fields(a)


def test_kv_per_kind_dims_gemma4():
    """Gemma 4 sliding layers: num_key_value_heads x head_dim; global layers:
    num_global_key_value_heads x global_head_dim (modeling_gemma4.py Gemma4TextAttention;
    attention_k_eq_v reuses the K projection for V, but K and V are normalised differently
    and both are cached)."""
    a = arch("google__gemma-4-31B")
    assert a.layer_mix == {"sliding": 50, "full": 10}
    assert a.kv_bytes_growing == 10 * 4 * (512 + 512) * 2 == 81920
    assert a.kv_bytes_per_token == 50 * 16 * (256 + 256) * 2 + 81920 == 901120


def test_kv_per_kind_dims_mimo_v2():
    """MiMo-V2-Flash SWA layers have twice the KV heads (swa_num_key_value_heads 8,
    modeling_mimo_v2_flash.py: num_key_value_heads * 2 if is_swa) with K 192 / V 128."""
    a = arch("XiaomiMiMo__MiMo-V2-Flash")
    assert a.layer_mix == {"full": 9, "sliding": 39}
    assert a.kv_bytes_growing == 9 * 4 * (192 + 128) * 2 == 23040
    assert a.kv_bytes_per_token == 39 * 8 * (192 + 128) * 2 + 23040 == 222720


def test_kv_gemma3n_shared_layers_cache_nothing():
    """The last num_kv_shared_layers (15 of 35) reuse earlier caches (modeling_gemma3n.py)."""
    a = arch("google__gemma-3n-E4B")
    per_layer = 2 * (256 + 256) * 2
    assert a.kv_bytes_growing == 4 * per_layer == 8192
    assert a.kv_bytes_per_token == 20 * per_layer == 40960


@pytest.mark.parametrize("prefix", [
    "google-bert__bert-large-uncased", "FacebookAI__roberta-large", "microsoft__deberta-v3-large",
    "answerdotai__ModernBERT-large", "facebook__bart-large", "google-t5__t5-11b", "google__mt5-xxl",
])
def test_encoders_have_no_kv_cache(prefix):
    a, warnings = normalize(load(prefix))
    assert a.kv_bytes_per_token is None and a.kv_bytes_growing is None
    assert any("no autoregressive KV cache" in w for w in warnings)
    assert "kv_bytes_per_token" not in unknown_fields(a, "encoder")


def test_switch_encoder_stack_has_no_kv_cache():
    cfg = {"model_type": "switch_transformers", "d_model": 768, "num_heads": 12, "num_layers": 12,
           "d_kv": 64, "num_experts": 128, "vocab_size": 32128}
    a, _ = normalize(cfg)
    assert a.kv_bytes_per_token is None and a.kv_bytes_growing is None


def test_unknown_mixer_kind_leaves_kv_none():
    cfg = load("google__gemma-2-27b")
    cfg["layer_types"] = ["mystery_attention"] * cfg["num_hidden_layers"]
    cfg["layer_types"][0] = "full_attention"
    a, warnings = normalize(cfg)
    assert a.kv_bytes_per_token is None and a.kv_bytes_growing is None
    assert any("mystery_attention" in w for w in warnings)


def test_olmo_hybrid_norm_scope_warning():
    a, warnings = normalize(load("allenai__Olmo-Hybrid-7B"))
    assert a.norm_position == "post-sublayer"
    assert ("norm_position describes the 8 full-attention layers; "
            "the 24 Gated DeltaNet layers are pre-norm") in warnings


def test_rope_scaling_unknown_when_positional_unknown():
    cfg = load("google-bert__bert-large-uncased") | {"position_embedding_type": "relative_key"}
    a, _ = normalize(cfg)
    assert a.positional == "unknown" and a.rope_scaling == "unknown"
    assert arch("google-bert__bert-large-uncased").rope_scaling == "none"  # learned: no RoPE


def test_olmo_hybrid_top_level_fields_describe_full_layers():
    """Top-level norm fields describe the full-attention layers (post-sublayer, OLMo-2
    style); layer_mix carries the 24 Gated DeltaNet (pre-norm) + 8 full layers."""
    a = arch("allenai__Olmo-Hybrid-7B")
    assert a.norm_position == "post-sublayer"
    assert a.layer_mix == {"gated_deltanet": 24, "full": 8}


def test_gpt1_gelu_tanh():
    """openai-gpt afn=gelu maps to gelu_new, the tanh approximation
    (modeling_openai.py ACT_FNS["gelu"] = gelu_new)."""
    cfg = load("openai-community__openai-gpt")
    assert cfg["afn"] == "gelu"
    a = arch("openai-community__openai-gpt")
    assert a.activation == "gelu_tanh" and a.ffn_gated is False
    assert normalize(dict(cfg, afn="relu"))[0].activation == "relu"


def test_longcat_appends_warnings(monkeypatch):
    """_longcat must keep warnings the base adapter already recorded."""
    import evo.normalize as nz
    base = nz._llama_like

    def fake(**kw):
        inner = base(**kw)
        return lambda c: {**inner(c), "_warnings": ["base warning"]}
    monkeypatch.setattr(nz, "_llama_like", fake)
    _, warnings = normalize(load("meituan-longcat__LongCat-Flash-Chat"))
    assert "base warning" in warnings
    assert "top-k includes 256 zero-compute experts" in warnings


# ------------------------------------------------------------- encoder / multimodal (7c)

def test_roberta_post_layernorm_learned():
    """RoBERTa = BERT block; positions start at pad_token_id + 1, so 514 rows give 512."""
    a = arch("FacebookAI__roberta-large")
    assert (a.attention, a.positional, a.norm, a.norm_position) == ("MHA", "learned", "layernorm", "post")
    assert a.ffn_gated is False
    assert a.activation == "gelu"
    assert (a.layers, a.hidden, a.heads, a.head_dim, a.vocab) == (24, 1024, 16, 64, 50265)
    assert a.max_context == 512
    assert a.tied_embeddings is True
    assert unknown_fields(a, "encoder") == []


def test_bart_encoder_side_post_layernorm_learned():
    a = arch("facebook__bart-large")
    assert (a.attention, a.positional, a.norm, a.norm_position) == ("MHA", "learned", "layernorm", "post")
    assert a.ffn_gated is False
    assert a.activation == "gelu"
    assert (a.layers, a.hidden, a.heads, a.head_dim, a.vocab, a.max_context) == (12, 1024, 16, 64, 50265, 1024)
    assert a.tied_embeddings is True
    assert unknown_fields(a, "encoder-decoder") == []


def test_mt5_relative_bias_gated_gelu():
    a = arch("google__mt5-xxl")
    assert (a.attention, a.positional, a.norm, a.norm_position) == ("MHA", "relative-bias", "rmsnorm", "pre")
    assert a.ffn_gated is True
    assert a.activation == "gelu_tanh"
    assert (a.layers, a.hidden, a.heads, a.head_dim, a.vocab) == (24, 4096, 64, 64, 250112)
    assert a.tied_embeddings is False  # T5 v1.1 recipe: untied LM head; config states False


def test_deberta_v3_disentangled_relative_post_layernorm():
    a = arch("microsoft__deberta-v3-large")
    assert (a.attention, a.positional, a.norm, a.norm_position) == ("MHA", "relative-bias", "layernorm", "post")
    assert a.ffn_gated is False
    assert a.activation == "gelu"
    assert (a.layers, a.hidden, a.heads, a.head_dim, a.vocab, a.max_context) == (24, 1024, 16, 64, 128100, 512)
    assert a.rope_theta is None


def test_deberta_absolute_input_positions_are_not_relative():
    cfg = load("microsoft__deberta-v3-large") | {"relative_attention": False, "position_biased_input": True}
    a, _ = normalize(cfg)
    assert a.positional == "learned"
    cfg["position_biased_input"] = False
    a, _ = normalize(cfg)
    assert a.positional == "nope"  # neither absolute input nor relative attention
    cfg |= {"relative_attention": True, "position_biased_input": True}
    a, _ = normalize(cfg)
    assert a.positional == "unknown"  # both at once: no single honest label


def test_modernbert_rope_local_global_geglu_prenorm():
    a = arch("answerdotai__ModernBERT-large")
    assert (a.attention, a.positional, a.norm, a.norm_position) == ("MHA", "rope", "layernorm", "pre")
    assert a.ffn_gated is True
    assert a.activation == "gelu"
    assert a.layer_mix == {"full": 10, "sliding": 18}
    assert a.sliding_window == 128
    assert a.rope_theta == 160_000.0
    assert (a.layers, a.hidden, a.heads, a.head_dim, a.vocab, a.max_context) == (28, 1024, 16, 64, 50368, 8192)
    assert a.tied_embeddings is True
    assert a.kv_bytes_per_token is None and a.kv_bytes_growing is None  # encoder: no KV cache
    assert unknown_fields(a, "encoder") == []


def test_qwen3_vl_moe_reads_text_config():
    a = arch("Qwen__Qwen3-VL-235B-A22B-Instruct")
    assert (a.attention, a.kv_heads, a.positional, a.norm, a.norm_position) == ("GQA", 4, "rope", "rmsnorm", "pre")
    assert a.qk_norm is True and a.ffn_gated is True
    assert (a.moe_experts, a.moe_active, a.moe_shared) == (128, 8, 0)
    assert (a.layers, a.hidden, a.heads, a.head_dim) == (94, 4096, 64, 128)
    assert a.rope_theta == 5_000_000.0
    assert a.tied_embeddings is False
    assert unknown_fields(a) == []


@pytest.mark.parametrize("rid,prefix", [
    ("roberta", "FacebookAI__roberta-large"), ("bart", "facebook__bart-large"),
    ("mt5", "google__mt5-xxl"), ("deberta-v3", "microsoft__deberta-v3-large"),
    ("modernbert", "answerdotai__ModernBERT-large"),
    ("qwen3-vl", "Qwen__Qwen3-VL-235B-A22B-Instruct"),
])
def test_arch_family_matches_config(rid, prefix):
    """models.yaml arch_family agrees with what the config says the model is."""
    import yaml
    rows = {r["id"]: r for r in yaml.safe_load((RAW.parent / "models.yaml").read_text())}
    cfg = load(prefix)
    if cfg.get("is_encoder_decoder"):
        expected = "encoder-decoder"
    elif any("MaskedLM" in a for a in cfg.get("architectures") or []) or cfg["model_type"] == "deberta-v2":
        expected = "encoder"
    else:
        expected = "decoder"
    assert rows[rid]["arch_family"] == expected
    assert rows[rid]["hf_repo"].replace("/", "__") == prefix


def test_command_r_cohere():
    # Command R (model_type "cohere"): MHA (64 heads == 64 kv heads), rope_theta 8e6,
    # bias-free LayerNorm, parallel attn+MLP from one input norm
    # (transformers modeling_cohere.py CohereDecoderLayer: residual + attn(norm(x)) + mlp(norm(x));
    # like GPT-J, the normalizer has no parallel field so this is documented, not stored),
    # SwiGLU MLP (CohereMLP gate/up/down), tied embeddings; logit_scale is ignored.
    a = arch("CohereForAI__c4ai-command-r-v01")
    assert a.attention == "MHA"
    assert a.kv_heads == 64
    assert a.positional == "rope"
    assert a.rope_theta == 8000000.0
    assert a.norm == "layernorm"
    assert a.norm_position == "pre"
    assert a.qk_norm is False  # config has no use_qk_norm; CohereConfig default False
    assert a.ffn_gated is True
    assert a.activation == "silu"
    assert a.tied_embeddings is True
    assert (a.layers, a.hidden, a.heads) == (40, 8192, 64)
    assert a.layer_mix is None


def test_command_a_sliding_pattern():
    # Command A (cohere2) has no layer_types, only sliding_window_pattern 4 over 64 layers:
    # every 4th layer is global with no positions, the rest use RoPE with a 4096 window
    # (configuration_cohere2.py builds layer_types from the pattern), as in Command A+.
    a = arch("CohereLabs__c4ai-command-a-03-2025")
    assert a.layers == 64
    assert a.layer_mix == {"sliding": 48, "full": 16}
    assert a.positional == "nope-mixed"
    assert a.sliding_window == 4096
    plus = arch("CohereLabs__command-a-plus-05-2026-bf16")
    assert plus.positional == "nope-mixed"


def test_llama4_maverick():
    # Llama 4 Maverick (model_type llama4, text_config llama4_text). Facts the config leaves
    # to the config class / modeling code (transformers models/llama4):
    # * no_rope_layers [] -> configuration_llama4.py fills it from no_rope_layer_interval 4:
    #   every 4th layer (idx 3, 7, ...) has no RoPE; layer_types then marks RoPE layers
    #   "chunked_attention" (attention_chunk_size 8192) and NoPE layers "full_attention".
    # * cache_utils.py: chunked layers use DynamicSlidingWindowLayer -> bounded cache.
    # * modeling_llama4.py Llama4TextMoe always builds one shared_expert; MoE sits on layers
    #   interleave_moe_layer_step-1, +step, ... (24 of 48), dense MLP on the others.
    # * use_qk_norm false (the 128E model has no qk_norm; Llama4TextAttention).
    a, warnings = normalize(load("meta-llama__Llama-4-Maverick-17B-128E"))
    assert a.adapter == "llama4_text"  # inner text_config model_type, as for gemma3_text
    assert a.attention == "GQA"
    assert (a.heads, a.kv_heads, a.head_dim) == (40, 8, 128)
    assert (a.layers, a.hidden, a.vocab, a.max_context) == (48, 5120, 202048, 262144)
    assert a.positional == "nope-mixed"
    assert a.layer_mix == {"chunked": 36, "full": 12}
    assert a.sliding_window is None
    assert (a.moe_experts, a.moe_active, a.moe_shared) == (128, 1, 1)
    assert any("every 2nd layer" in w and "24 of 48" in w for w in warnings), warnings
    assert any("8192" in w and "chunk" in w for w in warnings), warnings
    assert (a.norm, a.norm_position) == ("rmsnorm", "pre")
    assert a.qk_norm is False
    assert a.ffn_gated is True
    assert a.activation == "silu"
    assert a.rope_theta == 500000.0
    assert a.rope_scaling == "none"  # rope_scaling: null in this config
    assert a.tied_embeddings is False
    # 8 kv heads x (128 + 128) x 2 bytes = 4096 per layer; chunked layers bounded.
    assert a.kv_bytes_per_token == 48 * 4096
    assert a.kv_bytes_growing == 12 * 4096
    assert unknown_fields(a) == []
