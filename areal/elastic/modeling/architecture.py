# SPDX-License-Identifier: Apache-2.0

"""Transformer dimensions and parameter counts used by the cost models."""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import cached_property

from areal.elastic._validation import integer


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
    def attention_parameters_per_layer(self) -> float:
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

    def attention_flops_per_pair(self, layers: int) -> float:
        return 4 * layers * self.attention_heads * self.head_dim

    @property
    def mlp_parameters_per_layer(self) -> int:
        return 3 * self.hidden_size * self.intermediate_size

    @property
    def head_parameters(self) -> int:
        return self.hidden_size * self.vocab_size

    @property
    def layer_norm_parameters(self) -> int:
        return 2 * self.hidden_size + 2 * self.head_dim

    @property
    def full_attention_fraction(self) -> float:
        return 1.0

    @property
    def recurrent_flops_per_token(self) -> int:
        return 0

    def state_bytes_per_sequence(self, tp: int, pp: int) -> float:
        return 0.0

    @property
    def total_parameters(self) -> float:
        return (
            self.layers
            * (
                self.attention_parameters_per_layer
                + self.mlp_parameters_per_layer
                + self.layer_norm_parameters
            )
            + (1 if self.tied_embeddings else 2) * self.head_parameters
            + self.hidden_size
        )


@dataclass(frozen=True, kw_only=True)
class HybridTextShape(ModelShape):
    """Mixed full-attention and recurrent layers, averaged across PP stages."""

    full_layers: int
    full_attention_params: int
    linear_attention_params: int
    linear_key_heads: int
    linear_value_heads: int
    linear_key_dim: int
    linear_value_dim: int
    conv_width: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.full_layers > self.layers:
            raise ValueError("full_layers exceeds the total number of layers")

    @cached_property
    def full_attention_fraction(self) -> float:
        return self.full_layers / self.layers

    @cached_property
    def attention_parameters_per_layer(self) -> float:
        return (
            self.full_layers * self.full_attention_params
            + (self.layers - self.full_layers) * self.linear_attention_params
        ) / self.layers

    @property
    def layer_norm_parameters(self) -> int:
        return 2 * self.hidden_size

    def attention_parameters_per_rank(self, tp: int) -> float:
        # Full-attention K and V can be replicated when TP exceeds the KV head count.
        extra_kv = max(0, 1 - self.kv_heads / tp)
        return (
            self.attention_parameters_per_layer / tp
            + self.full_attention_fraction
            * 2
            * self.hidden_size
            * self.head_dim
            * extra_kv
        )

    def attention_flops_per_pair(self, layers: int) -> float:
        return super().attention_flops_per_pair(layers) * self.full_attention_fraction

    @cached_property
    def recurrent_flops_per_token(self) -> int:
        # Approximate update, readout and gating of a delta-rule state.
        return (
            8
            * (self.layers - self.full_layers)
            * self.linear_value_heads
            * self.linear_key_dim
            * self.linear_value_dim
        )

    def state_bytes_per_sequence(self, tp: int, pp: int) -> float:
        linear_layers = (self.layers - self.full_layers) / pp
        ssm = 4 * self.linear_value_heads * self.linear_key_dim * self.linear_value_dim
        conv = (
            2
            * (self.conv_width - 1)
            * (
                2 * self.linear_key_heads * self.linear_key_dim
                + self.linear_value_heads * self.linear_value_dim
            )
        )
        return linear_layers * (ssm + conv) / tp


def model_shape(profile: dict) -> ModelShape:
    if "hybrid" in profile:
        return HybridTextShape(**profile["shape"], **profile["hybrid"])
    return ModelShape(**profile["shape"])
