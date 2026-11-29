"""Data schemas for the transformer-evolution pipeline."""
from __future__ import annotations

import calendar
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_core import core_schema

Lane = Literal[
    "attention", "positional", "normalization", "ffn", "block", "tokenization",
    "training", "context", "kernels", "posttraining", "multimodal", "data",
]

# ASCII digits only; used with fullmatch so a trailing newline is rejected.
_DATE_RE = re.compile(r"([0-9]{4})-(0[1-9]|1[0-2])(?:-(0[1-9]|[12][0-9]|3[01]))?")
_MIN_YEAR = 1900


class PartialDate(str):
    """`YYYY-MM` or `YYYY-MM-DD` (year >= 1900, a real calendar day); validates on
    construction and inside models."""

    def __new__(cls, value: str) -> "PartialDate":
        m = _DATE_RE.fullmatch(value) if isinstance(value, str) else None
        if m is None:
            raise ValueError(f"invalid date {value!r}: expected YYYY-MM or YYYY-MM-DD")
        year, month = int(m[1]), int(m[2])
        if year < _MIN_YEAR:
            raise ValueError(f"invalid date {value!r}: year before {_MIN_YEAR}")
        if m[3] is not None and int(m[3]) > calendar.monthrange(year, month)[1]:
            raise ValueError(f"invalid date {value!r}: no such day")
        return super().__new__(cls, value)

    @property
    def year(self) -> int:
        return int(self[:4])

    @property
    def quarter(self) -> str:
        return f"{self.year}Q{(int(self[5:7]) - 1) // 3 + 1}"

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: Any) -> core_schema.CoreSchema:
        return core_schema.no_info_after_validator_function(
            cls, core_schema.str_schema(),
            serialization=core_schema.plain_serializer_function_ser_schema(str),
        )


_Strict = ConfigDict(extra="forbid")


class Paper(BaseModel):
    model_config = _Strict

    id: str = Field(pattern=r"^[a-z0-9-]+$")
    name: str
    lane: Lane
    source: str = Field(pattern=r"^(\d{4}\.\d{4,5}|https://\S+)$")
    date: PartialDate
    authors_short: str
    org: str
    problem: str
    fix: str
    builds_on: list[str] = []
    replaces: list[str] = []
    variant: str | None = None
    title: str | None = None
    topic: str | None = None
    kind: Literal["method", "analysis", "benchmark", "kernel", "dataset"] = "method"
    shipped_in: list[str] = []
    also_lanes: list[Lane] = []
    # None = the inventory states no verification status (never assumed true).
    verified: bool | None = None
    verify_notes: str | None = None


ArchFamily = Literal["decoder", "encoder", "encoder-decoder"]


class ModelRelease(BaseModel):
    model_config = _Strict

    id: str
    family: str
    hf_repo: str
    org: str
    released: PartialDate
    release_source: str
    arch_family: ArchFamily
    # Size of the checkpoint at hf_repo (the config the facts come from), not necessarily the
    # announced flagship size; checkpoint_note says why when the two differ (e.g. OPT: the
    # 175B weights are request-only, so the facts come from the public 66B checkpoint).
    params_b: float | None
    checkpoint_note: str | None = None


class Claim(BaseModel):
    model_config = _Strict

    field: str
    value: str
    source_url: str = Field(pattern=r"^https?://\S+$")
    source_type: Literal["vendor-report", "vendor-blog", "vendor-repo", "model-card",
                         "credible-leak", "third-party"]
    date: PartialDate
    # "source": the date the source gives; "model-release": the source gives none, so the
    # model's release month stands in (shown as such on the closed-models page).
    date_basis: Literal["source", "model-release"] = "source"
    confidence: Literal["confirmed", "strongly-reported", "speculative"]


class Arch(BaseModel):
    """Architecture facts read from one pinned config.

    Scope for hybrids: ``attention``, ``kv_heads``, ``positional``, ``rope_theta``,
    ``rope_scaling``, ``norm``, ``norm_position`` and ``qk_norm`` describe the full / global
    attention layers. Other token-mixer kinds are counted in ``layer_mix`` and may differ
    (Olmo Hybrid: the 8 full-attention layers are post-sublayer, the 24 Gated DeltaNet
    layers are pre-norm; the top-level ``norm_position`` says "post-sublayer").
    """

    model_config = _Strict

    attention: Literal["MHA", "MQA", "GQA", "MLA", "unknown"]
    # KV heads of the full-attention layers. None under MLA: the cache holds one shared
    # latent per token and num_key_value_heads only sizes the decompressed heads.
    kv_heads: int | None
    # "nope": no positional encoding in the attention layers at all (e.g. Jamba, Granite-4.0-H);
    # "nope-mixed": RoPE in some attention layers, none in others (e.g. SmolLM3, Command A).
    positional: Literal["sinusoidal", "learned", "relative-bias", "alibi", "rope", "nope", "nope-mixed", "unknown"]
    rope_theta: float | None
    rope_scaling: str
    norm: Literal["layernorm", "rmsnorm", "unknown"]
    # "post": norm(x + f(x)) (original Transformer, BERT); "post-sublayer": x + norm(f(x))
    # (OLMo 2/3); "sandwich": x + norm(f(norm(x))) (Gemma 2/3/4); "pre": x + f(norm(x)).
    norm_position: Literal["post", "post-sublayer", "pre", "sandwich", "unknown"]
    qk_norm: bool | Literal["unknown"]
    activation: str
    # True for GLU-family FFNs (SwiGLU, GeGLU: act(gate(x)) * up(x)); False for a plain MLP.
    ffn_gated: bool | Literal["unknown"]
    moe_experts: int | None
    moe_active: int | None
    moe_shared: int | None
    # Window length of the sliding-window layers. Decoders: the one-sided look-back.
    # ModernBERT: the total bidirectional window (local_attention 128 = 64 each side).
    sliding_window: int | None
    layers: int | None
    hidden: int | None
    heads: int | None
    head_dim: int | None
    vocab: int | None
    max_context: int | None
    tied_embeddings: bool | Literal["unknown"]
    # BF16 bytes of K/V cache one token costs, summed over every layer that caches K/V:
    # full, sliding-window and sparse-selection layers (each with its own KV heads / head
    # dims, e.g. Gemma 4 global vs sliding layers); MLA layers cache
    # (kv_lora_rank + qk_rope_head_dim) * 2. Recurrent / linear-attention states and layers
    # that reuse another layer's cache (Gemma 3n shared layers) add 0; index / auxiliary
    # caches (sparse-attention indexer keys, compressor state) are excluded.
    # None = undeterminable (DeepSeek-V4 compressed caches, an unknown mixer kind) or no
    # autoregressive KV cache: encoders (BERT, RoBERTa, DeBERTa, ModernBERT) attend
    # bidirectionally over a fixed input, and for BART / T5 / mT5 / Switch the layer and
    # head counts describe the encoder stack, which caches nothing.
    kv_bytes_per_token: int | None
    # The part of kv_bytes_per_token that grows without bound with context: full-attention
    # layers and sparse-selection layers that still cache every token (MiniMax-M3
    # block-sparse: all 60 layers). Sliding-window layers contribute 0 (cache bounded by the
    # window), so an all-sliding model (Mistral-7B-v0.1, Phi-3-mini-4k) is 0. None as above.
    kv_bytes_growing: int | None
    # Layers per token-mixer kind, e.g. {"gated_deltanet": 45, "full": 15}; None when homogeneous.
    # Parallel hybrids (attention and Mamba2 heads inside every layer, e.g. Falcon-H1) count each
    # layer once per kind, so the counts may sum to more than `layers`.
    layer_mix: dict[str, int] | None = None
    # The ADAPTERS key (normalised model_type) that produced these facts; None when no adapter
    # exists for the config or the adapter failed. With None every field is "unknown" / None
    # by construction, so derived series (moe, layer_mix, attention_mix) must read "unknown",
    # never "dense" or "homogeneous".
    adapter: str | None


class ShippedRecord(BaseModel):
    model_config = _Strict

    release: ModelRelease
    arch: Arch | None
    config_sha: str | None
    access: Literal["ok", "refused", "missing"]
