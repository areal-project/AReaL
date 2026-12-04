# SPDX-License-Identifier: Apache-2.0

"""Transformer dimensions and parameter counts used by the cost models."""

from __future__ import annotations

from dataclasses import dataclass, fields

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
