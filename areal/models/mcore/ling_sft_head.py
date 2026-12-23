# SPDX-License-Identifier: Apache-2.0
"""Plan dense and supervision-only output projections in packed Ling SFT."""

from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.distributed as dist
from megatron.core import parallel_state as mpu
from torch.distributed._functional_collectives import all_gather_tensor_autograd

from areal.engine.megatron_utils.packed_context_parallel import (
    _build_cp_reassemble_indices,
)
from areal.models.mcore.vocab_parallel_head import ChunkedLMHeadOutput
from areal.utils.data import MicroBatchItem


@torch.no_grad()
def reduce_vocab_stats(
    minimum: torch.Tensor, maximum: torch.Tensor, mean: torch.Tensor, norm: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine equal-width TP vocabulary shards without gathering logits."""
    tp = mpu.get_tensor_model_parallel_world_size()
    if tp > 1:
        tp_group = mpu.get_tensor_model_parallel_group()
        bounds = torch.stack((-minimum, maximum))
        moments = torch.stack((mean, norm.square()))
        dist.all_reduce(bounds, op=dist.ReduceOp.MAX, group=tp_group)
        dist.all_reduce(moments, op=dist.ReduceOp.SUM, group=tp_group)
        minimum, maximum = -bounds[0], bounds[1]
        mean, norm = moments[0] / tp, moments[1].sqrt()
    return minimum, maximum, mean, norm


def dense_vocab_output(output: ChunkedLMHeadOutput) -> ChunkedLMHeadOutput:
    return ChunkedLMHeadOutput(
        output.logprobs, output.entropy, *reduce_vocab_stats(*output[2:])
    )


def _unpack_rows(logp: torch.Tensor, stats: torch.Tensor) -> tuple[torch.Tensor, ...]:
    # Stacking entropy with diagnostics must not mark metrics as differentiable.
    return (logp, stats[:, 0], *stats.detach()[:, 1:].unbind(1))


class DenseRows(NamedTuple):
    labels: torch.Tensor
    indices: torch.Tensor | None

    def restore(self, output: ChunkedLMHeadOutput) -> ChunkedLMHeadOutput:
        output = dense_vocab_output(output)
        return ChunkedLMHeadOutput(*restore_dense_rows(self, *output))

    @property
    def supervised_only(self) -> bool:
        return False


def plan_dense_rows(item: MicroBatchItem, *, cp: int, rank: int) -> DenseRows:
    """Plan one gather from CP-major padded scalars to original token order."""
    cu = item.padded_mb["cu_seqlens"]
    original = item.orig_mb["cu_seqlens"]
    ids = item.orig_mb["input_ids"]
    total = item.padded_mb["input_ids"].numel()
    if (
        cu.device.type != "cpu"
        or total % cp
        or (cp > 1 and (cu.diff() % (2 * cp)).any())
    ):
        raise ValueError("Expected aligned CPU packed Ling inputs")
    labels = ids.roll(-1)
    if cp == 1 and total == ids.numel():
        return DenseRows(labels, None)
    # The source contains the unpadded rows. Reuse the same map for labels
    # and scalar outputs, including the masked last position of every row.
    lengths = original.diff()
    indices = torch.arange(ids.numel(), device=cu.device) + torch.repeat_interleave(
        cu[:-1] - original[:-1], lengths, output_size=ids.numel()
    )
    if cp > 1:
        indices = _build_cp_reassemble_indices(cu, cp)[indices]
    padded = ids.new_zeros(total).index_copy_(0, indices, labels)
    return DenseRows(padded.chunk(cp)[rank], indices)


def _gather_rows(
    logp: torch.Tensor, entropy: torch.Tensor, *stats: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # Keep entropy connected if the selected loss backend supports gradients.
    # Logp-only SFT never traverses the second gather in backward.
    values = torch.stack((entropy, *stats), dim=1)
    if mpu.get_context_parallel_world_size() > 1:
        group = mpu.get_context_parallel_group()
        logp = all_gather_tensor_autograd(logp, 0, group)
        values = all_gather_tensor_autograd(values, 0, group)
    return logp, values


def restore_dense_rows(
    plan: DenseRows, logp: torch.Tensor, *diagnostics: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Restore differentiable logp and entropy using the same token map."""
    if plan.indices is None:
        return (logp, *diagnostics)
    logp, stats = _gather_rows(logp, *diagnostics)
    return _unpack_rows(
        logp.index_select(0, plan.indices), stats.index_select(0, plan.indices)
    )


class SupervisedRows(NamedTuple):
    """One CPU-planned exchange from zigzag CP/SP order to a balanced head."""

    local_indices: torch.Tensor
    send: list[int]
    receive: list[int]
    rows_per_rank: int
    labels: torch.Tensor
    original_indices: torch.Tensor
    original_size: int

    def restore(self, output: ChunkedLMHeadOutput) -> ChunkedLMHeadOutput:
        return ChunkedLMHeadOutput(*restore_supervised_rows(self, *output))

    @property
    def supervised_only(self) -> bool:
        return True

    @property
    def output_processor(self) -> Callable:
        return project_supervised_rows


def plan_supervised_rows(
    item: MicroBatchItem, *, tp: int, cp: int, rank: int
) -> SupervisedRows:
    """Plan all split sizes on CPU. TP is the fastest axis inside TP x CP."""
    padded = item.padded_mb
    cu = padded["cu_seqlens"]
    total = padded["input_ids"].numel()
    size = tp * cp
    if (
        cu.device.type != "cpu"
        or total % size
        or (cp > 1 and (cu.diff() % (2 * cp)).any())
    ):
        raise ValueError("Expected CPU packed rows aligned for Ling CP and SP")
    # loss_mask already names the predictor, so select the *next* id before
    # partitioning. The final position of each trajectory is never supervised.
    positions = padded["loss_mask"].nonzero().flatten()
    original = item.orig_mb["loss_mask"].nonzero().flatten()
    n = positions.numel()
    if not n or n != original.numel():
        raise ValueError("Packed Ling SFT requires matching, nonempty supervision")
    if cp > 1:
        where = _build_cp_reassemble_indices(cu, cp)[positions]
        where, order = where.sort()
        positions, original = positions[order], original[order]
    else:
        where = positions
    shard = total // size
    rows = (n + size - 1) // size
    # A source owns a contiguous interval of the selected rows. Intersect it
    # with every destination interval so each rank gets at most ceil(n/size).
    edge = torch.arange(size + 1, device=cu.device)
    src = torch.searchsorted(where, edge * shard)
    dst = (edge * rows).clamp_max(n)
    start, stop = src[rank : rank + 2].tolist()
    send = dst.clamp(start, stop).diff().tolist()
    receive = src.clamp(rank * rows, (rank + 1) * rows).diff().tolist()
    cp_start = (rank // tp) * tp * rows
    active = positions[cp_start : cp_start + tp * rows]
    labels = padded["input_ids"][active + 1]
    return SupervisedRows(
        where[start:stop] - rank * shard,
        send,
        receive,
        rows,
        torch.nn.functional.pad(labels, (0, tp * rows - active.numel())),
        original,
        item.orig_mb["input_ids"].numel(),
    )


def project_supervised_rows(
    *,
    hidden_states: torch.Tensor,
    output_layer: torch.nn.Module,
    output_weight: torch.Tensor | None,
    runtime_gather_output: bool | None,
    scale_logits: Callable,
    context: SupervisedRows,
    **kwargs,
) -> torch.Tensor:
    """MCore output_processor. Leave TP gathering and gradient fusion to the head."""
    from torch.distributed._functional_collectives import all_to_all_single_autograd

    selected = hidden_states.index_select(0, context.local_indices)
    if len(context.send) > 1:
        selected = all_to_all_single_autograd(
            selected,
            output_split_sizes=context.receive,
            input_split_sizes=context.send,
            group=mpu.get_tensor_and_context_parallel_group(),
        )
    # Keep even empty senders/receivers connected to both backward collectives.
    if selected.size(0) < context.rows_per_rank:
        selected = torch.nn.functional.pad(
            selected, (0, 0, 0, 0, 0, context.rows_per_rank - selected.size(0))
        )
    logits, _ = output_layer(
        selected, weight=output_weight, runtime_gather_output=runtime_gather_output
    )
    if logits.shape[:2] != (context.labels.numel(), 1):
        raise ValueError(
            "Ling supervised head requires an SP-aware column-parallel projection"
        )
    return scale_logits(logits).transpose(0, 1).contiguous()


def restore_supervised_rows(
    plan: SupervisedRows,
    logp: torch.Tensor,
    entropy: torch.Tensor,
    minimum: torch.Tensor,
    maximum: torch.Tensor,
    mean: torch.Tensor,
    norm: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Restore token scalars in the original pack. No vocabulary-sized gather."""
    minimum, maximum, mean, norm = reduce_vocab_stats(minimum, maximum, mean, norm)
    logp, stats = _gather_rows(logp, entropy, minimum, maximum, mean, norm)
    idx = plan.original_indices
    full_logp = logp.new_zeros(plan.original_size).index_copy(
        0, idx, logp[: idx.numel()]
    )
    full_stats = stats.new_zeros((plan.original_size, 5)).index_copy_(
        0, idx, stats[: idx.numel()]
    )
    return _unpack_rows(full_logp, full_stats)
