# SPDX-License-Identifier: Apache-2.0

"""Evaluation configuration and hardware/model shape contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Literal


def nonnegative(name: str, value: float, *, positive: bool = False) -> None:
    if (
        isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        raise ValueError(
            f"{name} must be finite and {'positive' if positive else 'nonnegative'}"
        )


def positive(name: str, value: float) -> None:
    nonnegative(name, value, positive=True)


def integer(name: str, value: int, *, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class ParallelLayout:
    dp: int = 1
    tp: int = 1
    pp: int = 1
    cp: int = 1

    def __post_init__(self) -> None:
        for item in fields(self):
            integer(item.name, getattr(self, item.name), minimum=1)

    @property
    def world_size(self) -> int:
        return self.dp * self.tp * self.pp * self.cp


@dataclass(frozen=True)
class Hardware:
    """Per-GPU rates. Bandwidths are GB/s, one direction."""

    name: str
    bf16_tflops: float
    hbm_gbps: float
    intra_node_gbps: float
    inter_node_gbps: float
    gpus_per_node: int
    memory_gb: float
    intra_latency_us: float = 3.0
    inter_latency_us: float = 12.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Hardware name cannot be empty")
        for item in fields(self):
            if item.name != "name":
                positive(item.name, getattr(self, item.name))
        integer("gpus_per_node", self.gpus_per_node, minimum=1)


@dataclass(frozen=True)
class ActorConfig:
    backend: str
    parallel: ParallelLayout
    max_tokens_per_mb: int = 32768
    n_mbs: int = 1
    pad_to_maximum: bool = False
    dtype: str = "bfloat16"
    gradient_checkpointing: bool = False
    ppo_n_minibatches: int = 1
    recompute_logprob: bool = False
    distributed_optimizer: bool = True
    grad_bytes: int = 4
    enable_chunked_logits: bool = False
    lm_head_loss_chunk_size: int = 0
    entropy_requires_grad: bool = True
    logprobs_chunk_size: int = 1024

    def __post_init__(self) -> None:
        if self.backend != "megatron":
            raise ValueError("Actor cost model supports Megatron")
        if self.dtype not in {"bfloat16", "bf16", "float16", "fp16"}:
            raise ValueError("Actor cost model supports BF16/FP16 training")
        for name in (
            "max_tokens_per_mb",
            "n_mbs",
            "ppo_n_minibatches",
            "grad_bytes",
            "logprobs_chunk_size",
        ):
            integer(name, getattr(self, name), minimum=1)
        integer("lm_head_loss_chunk_size", self.lm_head_loss_chunk_size)

    @property
    def minimum_microbatches(self) -> int:
        return max(self.n_mbs, 2 * self.parallel.pp if self.parallel.pp > 1 else 1)


@dataclass(frozen=True)
class ServiceSlice:
    request_id: str
    context_tokens: int
    query_tokens: int
    kind: Literal["prefill", "decode"]
    emit_token: bool

    @property
    def attention_pairs(self) -> float:
        q = self.query_tokens
        return q * self.context_tokens + q * (q + 1) / 2


@dataclass(frozen=True)
class RolloutConfig:
    replicas: int
    tp: int
    max_batch_sequences: int
    max_batch_tokens: int
    kv_capacity_tokens: int
    backend: str = "sglang"
    weight_bytes: int = 2
    kv_bytes: int = 2
    pp: int = 1
    mem_fraction_static: float = 1.0
    prefill_chunk_tokens: int | None = None

    def __post_init__(self) -> None:
        for name in (
            "replicas",
            "tp",
            "max_batch_sequences",
            "max_batch_tokens",
            "kv_capacity_tokens",
            "weight_bytes",
            "kv_bytes",
            "pp",
        ):
            integer(name, getattr(self, name), minimum=1)
        if self.backend != "sglang":
            raise ValueError("Rollout model covers SGLang")
        if self.prefill_chunk_tokens is not None:
            integer("prefill_chunk_tokens", self.prefill_chunk_tokens, minimum=1)
        if not math.isfinite(self.mem_fraction_static) or not (
            0 < self.mem_fraction_static <= 1
        ):
            raise ValueError("Static memory fraction must be in (0, 1]")

    @property
    def world_size(self) -> int:
        return self.replicas * self.tp * self.pp


@dataclass(frozen=True)
class InferenceRates:
    dense: float
    attention: float
    hbm: float
    network: float
    launch_seconds: float
    collectives_per_layer: int = 2

    def __post_init__(self) -> None:
        for name in ("dense", "attention", "hbm", "network"):
            value = getattr(self, name)
            positive(name, value)
            if value > 1:
                raise ValueError("Effective rate cannot exceed specified peak")
        nonnegative("launch_seconds", self.launch_seconds)
        integer("collectives_per_layer", self.collectives_per_layer)


@dataclass(frozen=True)
class ModelShape:
    hidden_size: int
    intermediate_size: int
    layers: int
    attention_heads: int
    kv_heads: int
    head_dim: int
    experts: int = 1
    top_k: int = 1
    vocab_size: int = 151936
    tied_embeddings: bool = False
    mlp_type: str = "dense"

    def __post_init__(self) -> None:
        for item in fields(self):
            if item.name not in {"tied_embeddings", "mlp_type"}:
                integer(item.name, getattr(self, item.name), minimum=1)
        if self.attention_heads % self.kv_heads:
            raise ValueError("Invalid grouped-query attention dimensions")
        if self.mlp_type != "dense" or (self.experts, self.top_k) != (1, 1):
            raise ValueError("Model evaluator targets dense GQA Transformers")

    @property
    def attention_parameters_per_layer(self) -> int:
        return (
            2
            * self.hidden_size
            * self.head_dim
            * (self.attention_heads + self.kv_heads)
        )

    def attention_parameters_per_rank(self, tp: int) -> float:
        return (
            2
            * self.hidden_size
            * self.head_dim
            * (self.attention_heads / tp + max(1.0, self.kv_heads / tp))
        )

    def attention_flops_per_pair(self, layers: int) -> int:
        return 4 * layers * self.attention_heads * self.head_dim

    @property
    def mlp_parameters_per_layer(self) -> int:
        return 3 * self.hidden_size * self.intermediate_size

    @property
    def head_parameters(self) -> int:
        return self.hidden_size * self.vocab_size

    @property
    def total_parameters(self) -> int:
        norms = 2 * self.hidden_size + 2 * self.head_dim
        return (
            self.layers
            * (
                self.attention_parameters_per_layer
                + self.mlp_parameters_per_layer
                + norms
            )
            + (1 if self.tied_embeddings else 2) * self.head_parameters
            + self.hidden_size
        )
