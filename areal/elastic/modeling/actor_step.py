# SPDX-License-Identifier: Apache-2.0

"""Calibrated time for a native packed Megatron Actor microbatch."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

from .contracts import ActorConfig, ModelShape, nonnegative
from .packing import Microbatch

if TYPE_CHECKING:
    from .actor import Context


def _dot(coefficients: tuple[float, ...], features: tuple[float, ...]) -> float:
    return sum(c * x for c, x in zip(coefficients, features, strict=True))


@dataclass(frozen=True)
class ActorStepCosts:
    """Time coefficients for dense BF16 steps with native logits and full recompute.

    Dense and attention coefficients are seconds per TFLOP. CP coefficients scale
    collective time. Transformer vectors weight token-layers, layer calls, frequency
    slices and stitches. Loss vectors weight vocabulary GB, chunks, calls and
    reassembled tokens. Repacking coefficients are seconds per GB.
    """

    dense_forward: float
    dense_backward: float
    attention_forward: float
    attention_backward: float
    cp_forward: float
    cp_backward: float
    transformer_forward: tuple[float, float, float, float]
    transformer_backward: tuple[float, float, float, float]
    loss_forward: tuple[float, float, float, float]
    loss_backward: tuple[float, float, float, float]
    rope: tuple[float, float]
    optimizer_constant: float
    optimizer_scale: float
    repack_forward: float
    repack_backward: float
    slice_seconds_per_row: float

    def __post_init__(self) -> None:
        widths = {
            "rope": 2,
            "transformer_forward": 4,
            "transformer_backward": 4,
            "loss_forward": 4,
            "loss_backward": 4,
        }
        for entry in fields(self):
            value = getattr(self, entry.name)
            if entry.name in widths:
                if (
                    not isinstance(value, tuple | list)
                    or len(value) != widths[entry.name]
                ):
                    raise ValueError(
                        f"{entry.name} requires {widths[entry.name]} coefficients"
                    )
                object.__setattr__(self, entry.name, tuple(value))
                for coefficient in value:
                    nonnegative(entry.name, coefficient)
            else:
                nonnegative(entry.name, value)

    @staticmethod
    def supports(model: ModelShape, config: ActorConfig) -> bool:
        return (
            model.mlp_type == "dense"
            and config.dtype in {"bfloat16", "bf16"}
            and config.parallel.tp == config.parallel.pp == 1
            and config.gradient_checkpointing
            and config.checkpoint_recompute_fraction == 1.0
            and not config.enable_chunked_logits
            and not config.enable_tree_training
            and not config.compile
            and config.distributed_optimizer
            and not config.precision_aware_optimizer
            and not config.overlap_grad_reduce
        )

    def microbatch_seconds(
        self, ctx: Context, mb: Microbatch, cp_seconds: float
    ) -> tuple[float, float]:
        """Return forward and backward seconds, including full layer recomputation."""
        model, config, layers = ctx.model, ctx.config, ctx.layers
        cp = config.parallel.cp
        dense, _ = ctx.dense_work(mb, last_stage=True)
        recomputed_dense, _ = ctx.dense_work(mb, last_stage=False)
        attention = (
            (model.attention_flops_per_pair(layers) // 2)
            * mb.attention_length_squared
            / cp
        )
        local_rows = mb.compute_tokens / cp

        # Native rotary rotates Q/K per packed sequence, including the alignment tail.
        extra_sequences = max(0, mb.sequence_count - 1)
        rope_calls = layers * extra_sequences / 1000
        qk_bytes_per_row = 2 * (model.attention_heads + model.kv_heads) * model.head_dim
        rope_copy_gb = layers * local_rows * qk_bytes_per_row * extra_sequences / 1e9
        # Frequency views are prepared once on the forward and again on recompute.
        # CP selects two slices per sequence and stitches their frequencies together.
        slices = mb.sequence_count * layers * (2 if cp > 1 else 1) / 1000
        stitches = mb.sequence_count * layers * int(cp > 1) / 1000
        token_layers = local_rows * layers / 1e6
        layer_calls = layers / 1000

        # The native loss unpads full vocabulary logits at CP1 and scalar outputs at CP>1.
        rows = mb.real_tokens if cp == 1 else mb.compute_tokens // cp
        chunks = math.ceil(rows / config.logprobs_chunk_size)
        loss = (
            4 * rows * model.vocab_size / 1e9,
            chunks,
            1.0,
            mb.real_tokens / 1e6 if cp > 1 else 0.0,
        )
        forward_width = model.vocab_size if cp == 1 else 6
        backward_width = (
            model.vocab_size if cp == 1 else 1 + int(config.entropy_requires_grad)
        )
        real_sequences = mb.sequence_count - int(mb.padding_tokens > 0)
        repack_forward_gb = 4 * mb.real_tokens * forward_width / 1e9
        repack_backward_gb = (
            4 * mb.real_tokens * backward_width * max(0, real_sequences - 1) / 1e9
        )

        forward = (
            self.dense_forward * (dense / 1e12)
            + self.attention_forward * (attention / 1e12)
            + self.cp_forward * cp_seconds
            + self.repack_forward * repack_forward_gb
            + self.rope[0] * rope_calls
            + (
                _dot(
                    self.transformer_forward,
                    (token_layers, layer_calls, slices, stitches),
                )
                + _dot(self.loss_forward, loss)
            )
        )
        # Backward includes two matmuls per forward matmul, a recomputed body
        # (logits excluded), and the backward plus recomputed CP transfers.
        backward = (
            self.dense_backward * ((2 * dense + recomputed_dense) / 1e12)
            + self.attention_backward * (3 * attention / 1e12)
            + self.cp_backward * (2 * cp_seconds)
            + self.repack_backward * repack_backward_gb
            + _dot(self.rope, (2 * rope_calls, rope_copy_gb))
            + (
                _dot(
                    self.transformer_backward,
                    (3 * token_layers, 3 * layer_calls, slices, stitches),
                )
                + _dot(self.loss_backward, loss)
            )
            + self.slice_seconds_per_row * rows * (chunks - 1)
        )
        return forward, backward
