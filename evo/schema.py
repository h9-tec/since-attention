"""Data schemas for the transformer-evolution pipeline."""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_core import core_schema

Lane = Literal[
    "attention", "positional", "normalization", "ffn", "block", "tokenization",
    "training", "context", "kernels", "posttraining", "multimodal", "data",
]

_DATE_RE = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])(?:-(0[1-9]|[12]\d|3[01]))?$")


class PartialDate(str):
    """`YYYY-MM` or `YYYY-MM-DD`; validates on construction and inside models."""

    def __new__(cls, value: str) -> "PartialDate":
        if not isinstance(value, str) or not _DATE_RE.match(value):
            raise ValueError(f"invalid date {value!r}: expected YYYY-MM or YYYY-MM-DD")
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
    verified: bool = True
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
    params_b: float | None


class Claim(BaseModel):
    model_config = _Strict

    field: str
    value: str
    source_url: str
    source_type: Literal["vendor-report", "vendor-blog", "model-card", "credible-leak", "third-party"]
    date: PartialDate
    confidence: Literal["confirmed", "strongly-reported", "speculative"]


class Arch(BaseModel):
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
    sliding_window: int | None
    layers: int | None
    hidden: int | None
    heads: int | None
    head_dim: int | None
    vocab: int | None
    max_context: int | None
    tied_embeddings: bool | Literal["unknown"]
    kv_bytes_per_token: int | None
    # Layers per token-mixer kind, e.g. {"gated_deltanet": 45, "full": 15}; None when homogeneous.
    # Parallel hybrids (attention and Mamba2 heads inside every layer, e.g. Falcon-H1) count each
    # layer once per kind, so the counts may sum to more than `layers`.
    layer_mix: dict[str, int] | None = None


class ShippedRecord(BaseModel):
    model_config = _Strict

    release: ModelRelease
    arch: Arch | None
    config_sha: str | None
    access: Literal["ok", "refused", "missing"]
