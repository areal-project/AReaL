# SPDX-License-Identifier: Apache-2.0

import torch
import torch.distributed as dist

from areal.utils.data import TRANSPORT_DUMMY_KEY, MicroBatchList


def nonempty_microbatch_target(
    requested: int, real_groups: int, pipeline_size: int, minimum: int
) -> int:
    """Cap a pipeline schedule at the number of real, divisible microbatches.

    A MoE/MTP training schedule cannot consume transport-only microbatches.
    Preserve the minimum pipeline schedule when there are too few real groups;
    its existing transport validation will report that unsupported case.
    """
    if real_groups < minimum:
        return requested
    return min(requested, (real_groups // pipeline_size) * pipeline_size)


def validate_transport_padding(
    mb_list: MicroBatchList,
    *,
    has_internal_objectives: bool,
    cpu_group: dist.ProcessGroup,
) -> None:
    """Reject unsupported padding on every training rank before model execution.

    Zero external loss does not neutralize MCore's MoE/MTP auxiliary gradients,
    router state, or num_microbatches normalization. The group must include all
    DP/TP/CP/PP/EP participants, including stages without local auxiliary heads.
    """
    # Reuse the scheduling collective. Dynamic RL batches retain their own
    # transport padding semantics. A mixed packed/unpacked schedule also fails.
    count = len(mb_list.mbs) if mb_list.prepacked else -1
    flags = torch.tensor(
        [
            any(mb.get(TRANSPORT_DUMMY_KEY) is True for mb in mb_list.mbs),
            has_internal_objectives,
            count,
            -count,
        ],
        dtype=torch.int32,
        device="cpu",
    )
    dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=cpu_group)
    if flags[2] != -flags[3]:
        raise ValueError("Unequal prepacked microbatch counts across training ranks")
    if flags[0] and flags[1]:
        raise ValueError(
            "Megatron transport padding is not supported with MoE or MTP training: "
            "dummy microbatches can affect auxiliary gradients, router state, and "
            "num_microbatches normalization. Use batches and microbatch settings "
            "that require no transport padding, or disable MoE/MTP. "
            "All training ranks stopped before model execution."
        )


def validate_interleaved_schedule(count: int, pp: int, group_size: int) -> None:
    """MCore needs at least one microbatch per pipeline stage in every VP group."""
    if not pp <= group_size <= count or 0 < count % group_size < pp:
        raise ValueError(
            f"Invalid prepacked VPP schedule: {count} packs per DP rank, PP={pp}, "
            f"microbatch_group_size_per_vp_stage={group_size}. "
            "Use a group size between PP and the local pack count, and a "
            "train_dataset.batch_size that leaves zero or at least PP packs in the final group."
        )
