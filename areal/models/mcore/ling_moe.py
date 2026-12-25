# SPDX-License-Identifier: Apache-2.0
"""Exclude sequence and pack alignment from Ling's MoE objectives."""

from contextvars import ContextVar
from functools import partial

import torch
import torch.distributed as dist
from megatron.core import parallel_state as mpu
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker
from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import TransformerLayer

from areal.engine.megatron_utils.packed_context_parallel import (
    split_packed_seqs_for_context_parallel,
)
from areal.utils.data import MicroBatchItem


def prepare_ling_padding(item: MicroBatchItem, *, sequence_parallel: bool) -> None:
    """Build one local router mask on CPU before transferring each packed batch."""
    batch = item.padded_mb
    cu = batch["cu_seqlens"]
    original = item.orig_mb["cu_seqlens"]
    total = item.orig_mb["input_ids"].numel()
    if batch["input_ids"].numel() == total:
        return
    # Each row has its own alignment tail. Images and unsupervised prompt
    # tokens count towards z-loss, including legitimate tokens with ID zero.
    mask = torch.ones_like(batch["input_ids"], dtype=torch.bool)
    # pad_to_maximum may append an extra segment. Leave it entirely masked.
    for start, length in zip(cu[: original.numel() - 1], original.diff(), strict=True):
        mask[start : start + length] = False
    mask = split_packed_seqs_for_context_parallel(mask, cu)
    if sequence_parallel:
        tp = mpu.get_tensor_model_parallel_world_size()
        mask = mask.view(tp, -1)[mpu.get_tensor_model_parallel_rank()]
    batch["router_padding_mask"] = mask.unsqueeze(0)
    batch["pack_nonpad_token_count"] = total


# The denominator belongs to a specific microbatch, including during replay.
# Storing it on a shared TransformerConfig would mix outstanding PP forwards.
_PACK_NONPAD_TOKENS: ContextVar[int | None] = ContextVar(
    "ling_pack_tokens", default=None
)


class LingMoETransformerLayer(TransformerLayer):
    """Expose the pack length only while executing this microbatch's MLP."""

    def _forward_mlp(
        self,
        hidden_states,
        inference_context=None,
        padding_mask=None,
        packed_seq_params=None,
    ):
        count = getattr(packed_seq_params, "pack_nonpad_token_count", None)
        token = _PACK_NONPAD_TOKENS.set(count)
        try:
            return super()._forward_mlp(
                hidden_states, inference_context, padding_mask, packed_seq_params
            )
        finally:
            _PACK_NONPAD_TOKENS.reset(token)


class LingTopKRouter(TopKRouter):
    """Use one denominator for all SP and CP shards of a packed sample."""

    def apply_z_loss(
        self, logits: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        coeff = self.config.moe_z_loss_coeff
        if not coeff or not self.training or not torch.is_grad_enabled():
            return logits
        if padding_mask is None:
            return super().apply_z_loss(logits, padding_mask)

        count = _PACK_NONPAD_TOKENS.get()
        if count is None:
            # Selective MoE-only checkpoint replay can run outside the layer.
            # Full-layer replay restores PackedSeqParams and avoids this sync.
            count = (~padding_mask).sum()
            if self.tp_cp_group.size() > 1:
                dist.all_reduce(count, group=self.tp_cp_group)
            count = count.clamp_min(1)

        # MCore sums TP gradients. Its schedule and DDP handle CP scaling.
        # A rank with no real tokens still participates with a zero numerator.
        values = logits.logsumexp(dim=-1).square()
        numerator = values.masked_fill(padding_mask, 0).sum(dtype=torch.float32)
        contribution = numerator / count
        metric_value = contribution * self.tp_cp_group.size()
        if (
            self.is_mtp_layer
            and self.config.mtp_use_repeated_layer
            and self.config.mtp_num_layers is not None
        ):
            metric_value = metric_value / self.config.mtp_num_layers
        num_layers = self.config.num_layers
        if self.config.mtp_num_layers is not None:
            num_layers += self.config.mtp_num_layers
        layer_number = (
            self.layer_number + self.config.num_layers
            if self.is_mtp_layer
            else self.layer_number
        )
        get_moe_metrics_tracker().record(
            "z_loss",
            metric_value.detach(),
            layer_number,
            num_layers,
            avg_group=self.tp_dp_cp_group,
        )
        # In per-token mode finalize_model_grads divides the accumulated
        # numerators by the global loss-token count together with the main loss.
        loss = numerator if self.calculate_per_token_loss else contribution
        return MoEAuxLossAutoScaler.apply(logits, loss * coeff)

    def _apply_expert_bias(
        self, routing_map: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> None:
        # MCore 0.19 flattens the mask before calling this method. Broadcast
        # over experts, preserving the original routing map for dispatch.
        if padding_mask is not None:
            padding_mask = padding_mask.reshape(-1, 1)
        super()._apply_expert_bias(routing_map, padding_mask)


class PlacedLingMoELayer(MoELayer):
    """Keep group selection, auxiliary objectives and metrics in logical order."""

    def route(
        self, hidden_states: torch.Tensor, padding_mask: torch.Tensor | None = None
    ):
        probs, routing_map = super().route(hidden_states, padding_mask)
        order = self.physical_to_logical
        if probs is not None:
            probs = probs.index_select(1, order)
        return probs, routing_map.index_select(1, order)


def configure_ling_moe(spec: ModuleSpec, *, placed: bool = False) -> None:
    """Keep the native MCore MLP and replace only Ling's MoE layer and router."""
    mlp = spec.submodules.mlp
    if isinstance(mlp, partial) and mlp.func is MoELayer:
        spec.module = LingMoETransformerLayer
        mlp.keywords["submodules"].router = LingTopKRouter
        if placed:
            spec.submodules.mlp = partial(PlacedLingMoELayer, *mlp.args, **mlp.keywords)
