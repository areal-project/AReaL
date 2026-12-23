# SPDX-License-Identifier: Apache-2.0
"""Fused CUDA vocabulary loss for sharded or local logits."""

import math

import torch
from torch import distributed as dist

from areal.utils.functional.vocab_parallel_kernels import (
    fused_exp_sum,
    fused_logits_backward,
    fused_normalize_inplace,
    fused_softmax_backward_inplace,
    vocab_tile_count,
)


def _all_reduce_if_needed(
    tensor: torch.Tensor,
    op: dist.ReduceOp.RedOpType,
    tp_group: dist.ProcessGroup | None,
) -> None:
    if tp_group is not None and dist.get_world_size(tp_group) > 1:
        dist.all_reduce(tensor, op=op, group=tp_group)


class FusedLogProbsEntropy(torch.autograd.Function):
    """Chunk inside one autograd node to avoid full-size SliceBackward buffers.

    Ordinary training keeps the logits intact for other consumers. Backward
    recomputes probabilities from the input and three FP32 statistics per row.
    Megatron can instead donate dedicated FP32 storage, replacing logits with
    softmax and then dlogits, when entropy gradients aren't needed.
    """

    @staticmethod
    def forward(
        ctx,
        vocab_parallel_logits: torch.Tensor,
        labels: torch.Tensor,
        tp_group: dist.ProcessGroup | None,
        temperature: float,
        chunk_size: int,
        reuse_logits: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")

        partition_vocab_size = vocab_parallel_logits.size(-1)
        logits_2d = vocab_parallel_logits.view(-1, partition_vocab_size)
        labels_1d = labels.reshape(-1)
        if logits_2d.size(0) != labels_1d.numel():
            raise ValueError(
                "logits leading dimensions must match labels: "
                f"got {tuple(vocab_parallel_logits.shape)} and {tuple(labels.shape)}"
            )

        # Preserve gather's bounds checks on the unsharded, non-destructive path.
        mask_targets = reuse_logits or tp_group is not None
        local_targets = labels_1d.contiguous()
        if mask_targets:
            tp_rank = dist.get_rank(tp_group) if tp_group is not None else 0
            local_targets = labels_1d - tp_rank * partition_vocab_size
            target_mask = (local_targets < 0) | (local_targets >= partition_vocab_size)
            local_targets.masked_fill_(target_mask, -1)

        num_tokens = logits_2d.size(0)
        logprobs = torch.empty(num_tokens, dtype=torch.float32, device=logits_2d.device)
        entropy = torch.empty_like(logprobs)
        row_stats = None if reuse_logits else logprobs.new_empty((3, num_tokens))
        workspace_rows = min(chunk_size, num_tokens)
        partial_reduction = torch.empty(
            (2, workspace_rows, vocab_tile_count(partition_vocab_size)),
            dtype=torch.float32,
            device=logits_2d.device,
        )
        reduced_values = torch.empty(
            (3, workspace_rows), dtype=torch.float32, device=logits_2d.device
        )
        inv_temperature = 1.0 / temperature

        for start in range(0, num_tokens, chunk_size):
            end = min(start + chunk_size, num_tokens)
            rows = end - start
            # A strided input needs a copy of at most one chunk, not the full vocabulary matrix.
            chunk_logits = logits_2d[start:end].contiguous()
            chunk_targets = local_targets[start:end]

            logits_max = chunk_logits.amax(dim=-1).float()
            _all_reduce_if_needed(logits_max, dist.ReduceOp.MAX, tp_group)

            indices = chunk_targets.clamp_min(0) if mask_targets else chunk_targets
            predicted_logits = (
                chunk_logits.gather(1, indices.long()[:, None]).squeeze(1).float()
            )
            predicted_logits.sub_(logits_max).mul_(inv_temperature)
            if mask_targets:
                predicted_logits.masked_fill_(chunk_targets < 0, 0.0)

            partial_sums = partial_reduction[0, :rows]
            partial_weighted_sums = partial_reduction[1, :rows]
            fused_exp_sum(
                chunk_logits,
                logits_max,
                partial_sums,
                partial_weighted_sums,
                inv_temperature,
                inplace=reuse_logits,
            )
            reduced = reduced_values[:, :rows]
            reduced[0].copy_(predicted_logits)
            reduced[1].copy_(partial_sums.sum(dim=-1))
            reduced[2].copy_(partial_weighted_sums.sum(dim=-1))
            if rows < workspace_rows:
                reduced_values[:, rows:].zero_()
            _all_reduce_if_needed(reduced_values, dist.ReduceOp.SUM, tp_group)

            sum_exp = reduced[1]
            log_sum_exp = sum_exp.log()
            logprobs[start:end] = reduced[0] - log_sum_exp
            mean_shifted = reduced[2] / sum_exp
            entropy[start:end] = log_sum_exp - mean_shifted
            if row_stats is None:
                fused_normalize_inplace(chunk_logits, sum_exp)
            else:
                row_stats[0, start:end] = logits_max
                row_stats[1, start:end] = sum_exp
                row_stats[2, start:end] = mean_shifted

        logprobs_output = logprobs.view_as(labels)
        entropy_output = entropy.view_as(labels)
        ctx.set_materialize_grads(False)
        if reuse_logits:
            ctx.mark_non_differentiable(entropy_output)
            torch.autograd.graph.increment_version(vocab_parallel_logits)
        ctx.save_for_backward(vocab_parallel_logits, local_targets, row_stats)
        ctx.temperature = temperature
        ctx.chunk_size = chunk_size
        return logprobs_output, entropy_output

    @staticmethod
    def backward(
        ctx,
        grad_logprobs: torch.Tensor | None,
        grad_entropy: torch.Tensor | None,
    ) -> tuple:
        saved, local_targets, row_stats = ctx.saved_tensors
        saved_2d = saved.view(-1, saved.size(-1))
        grad_input = (
            saved_2d if row_stats is None else saved_2d.new_empty(saved_2d.shape)
        )
        grad_logprobs_1d = (
            grad_logprobs.reshape(-1).contiguous()
            if grad_logprobs is not None
            else None
        )
        if grad_entropy is not None:
            grad_entropy = grad_entropy.reshape(-1).contiguous()
        num_tokens = saved_2d.size(0)
        for start in range(0, num_tokens, ctx.chunk_size):
            rows = slice(start, start + ctx.chunk_size)
            grad_lp = grad_logprobs_1d[rows] if grad_logprobs_1d is not None else None
            if row_stats is None:
                fused_softmax_backward_inplace(
                    saved_2d[rows], local_targets[rows], grad_lp, 1.0 / ctx.temperature
                )
            else:
                fused_logits_backward(
                    saved_2d[rows].contiguous(),
                    row_stats[0, rows],
                    row_stats[1, rows],
                    local_targets[rows],
                    grad_lp,
                    1.0 / ctx.temperature,
                    out=grad_input[rows],
                    mean_shifted=row_stats[2, rows],
                    grad_entropy=grad_entropy[rows]
                    if grad_entropy is not None
                    else None,
                )

        if row_stats is None:
            torch.autograd.graph.increment_version(saved)
        return grad_input.view_as(saved), None, None, None, None, None
