# SPDX-License-Identifier: Apache-2.0
"""Whole-image encoding and token routing for packed Ling vision."""

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple

import torch

if TYPE_CHECKING:
    from areal.api.cli_args import MegatronEngineConfig


class VisionDDPPolicy(NamedTuple):
    build_config: "MegatronEngineConfig"
    disable_grad_overlap_after_wrap: bool = False


def vision_ddp_policy(config: "MegatronEngineConfig") -> VisionDDPPolicy:
    """Preserve optimizer buckets while allowing image-free microbatches.

    MCore 0.19 collapses buckets if grad overlap is off at construction.
    mbridge already disables bucketing if the optimizer step gathers parameters.
    """
    ddp = config.ddp
    if (
        not config.wrap_with_ddp
        or config.use_torch_fsdp2
        or config.use_custom_fsdp
        or (config.freeze_vision_model and config.freeze_vision_projection)
        or not (
            ddp.overlap_grad_reduce
            or ddp.overlap_param_gather
            or config.overlap_param_gather_with_optimizer_step
        )
    ):
        return VisionDDPPolicy(config)
    preserve_buckets = (
        ddp.overlap_grad_reduce and not config.overlap_param_gather_with_optimizer_step
    )
    build = replace(
        config,
        ddp=replace(
            ddp,
            overlap_grad_reduce=preserve_buckets,
            overlap_param_gather=False,
            align_param_gather=False,
        ),
        overlap_param_gather_with_optimizer_step=False,
    )
    return VisionDDPPolicy(build, disable_grad_overlap_after_wrap=preserve_buckets)


def packed_vision_ddp_config(config: "MegatronEngineConfig") -> "MegatronEngineConfig":
    """Compatibility helper for callers that only need the build configuration."""
    return vision_ddp_policy(config).build_config


def local_image_features(encode, pixels, grid, merge_size, image_mask, local):
    """Encode whole images touching this rank, then select the owned vectors.

    A CP boundary may cut through an image. Its full attention context must be
    preserved, but only the local vectors contribute gradients on this rank.
    """
    locations = torch.where(image_mask[local])[0]
    if not locations.numel():
        return locations, None
    offsets = image_mask.long().cumsum(0)[local[locations]] - 1
    sizes = grid.prod(1)
    ends = (sizes // (merge_size**2)).cumsum(0)
    if ends[-1] != image_mask.sum():
        raise ValueError("Ling grid and image token counts differ")
    owners = torch.searchsorted(ends, offsets, right=True)
    image_ids, inverse = owners.unique(sorted=True, return_inverse=True)
    if image_ids.numel() == grid.size(0):
        # CP=1 or all images touch this rank. Reuse the original pixel buffer.
        return locations, encode(pixels, grid).index_select(0, offsets)
    starts = ends - sizes // (merge_size**2)
    selected_sizes = sizes[image_ids] // (merge_size**2)
    selected_starts = selected_sizes.cumsum(0) - selected_sizes
    patches = pixels.split(sizes.tolist())
    selected = [patches[i] for i in image_ids.tolist()]
    features = encode(torch.cat(selected), grid[image_ids])
    return locations, features[offsets - starts[owners] + selected_starts[inverse]]


def insert_local_image_features(
    hidden: torch.Tensor,
    locations: torch.Tensor,
    features: torch.Tensor,
    *,
    tp_group: torch.distributed.ProcessGroup | None,
) -> torch.Tensor:
    """Insert CP-local vision vectors into the embedding's [S_local, 1, H] slice.

    Every TP peer encodes the same whole images. Under SP each peer owns
    only one contiguous slice of this CP sequence. Sum the disjoint feature
    gradients before backward through the replicated projector and ViT.
    """
    if tp_group is not None and tp_group.size() > 1:
        from megatron.core import tensor_parallel

        features = tensor_parallel.copy_to_tensor_model_parallel_region(
            features, group=tp_group
        )
        start = tp_group.rank() * hidden.size(0)
        owned = torch.where(
            (locations >= start) & (locations < start + hidden.size(0))
        )[0]
        # An empty slice must stay in autograd for the backward TP all-reduce.
        locations = locations.index_select(0, owned) - start
        features = features.index_select(0, owned)
    return hidden.index_copy(0, locations, features.to(hidden.dtype).unsqueeze(1))


class PackedImagePlan(NamedTuple):
    """CPU plan for one rank. Only index tensors move with the microbatch."""

    images: slice
    patches: slice
    send_order: torch.Tensor
    locations: torch.Tensor
    send_counts: list[int]
    recv_counts: list[int]


def plan_packed_images(
    grid: torch.Tensor,
    *,
    input_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    image_token_id: int,
    merge_size: int,
    rank: int,
    tp_size: int,
    cp_size: int,
) -> PackedImagePlan:
    """Assign contiguous whole images by patch load, then route merged tokens.

    The engine initializes ranks in tp-cp-ep-dp-pp order. A flat index into
    concatenated CP slices therefore also addresses the contiguous SP slices
    within each CP rank. Work on CPU before reading any Arrow pixel buffers.
    """
    from areal.engine.megatron_utils.packed_context_parallel import (
        build_cp_reassemble_indices,
    )

    size = tp_size * cp_size
    if input_ids.numel() % size or (
        cp_size > 1 and (cu_seqlens.diff() % (2 * cp_size)).any()
    ):
        raise ValueError("Packed Ling rows must be aligned for CP and SP")
    if (grid <= 0).any() or (grid[:, 1:] % merge_size).any():
        raise ValueError("Invalid Ling image grid for spatial merging")
    lengths = grid.prod(1)
    ends = lengths.cumsum(0)
    # The midpoint determines the owner. Contiguous ranges keep Arrow reads
    # sequential and restore global image order on receive, even for idle peers.
    owners = (2 * ends - lengths) * size // (2 * ends[-1])
    boundaries = torch.searchsorted(owners, torch.arange(size + 1))
    first, last = boundaries[rank : rank + 2].tolist()
    patch_offsets = torch.cat((ends.new_zeros(1), ends))[boundaries]
    start, stop = patch_offsets[rank : rank + 2].tolist()
    offsets = patch_offsets // merge_size**2
    positions = torch.where(input_ids == image_token_id)[0]
    if positions.numel() != offsets[-1]:
        raise ValueError("Ling grid and image token counts differ")
    if cp_size > 1:
        positions = build_cp_reassemble_indices(cu_seqlens, cp_size)[positions]
    local_len = input_ids.numel() // size
    destinations = positions // local_len
    send = destinations[offsets[rank] : offsets[rank + 1]]
    receive = destinations == rank
    # Each sender preserves order within each destination. All-to-all returns
    # chunks in sender order, so the filtered positions are already aligned.
    prefix = torch.cat((torch.zeros(1, dtype=torch.long), receive.cumsum(0)))
    return PackedImagePlan(
        images=slice(first, last),
        patches=slice(start, stop),
        send_order=send.argsort(stable=True),
        locations=positions[receive] % local_len,
        send_counts=torch.bincount(send, minlength=size).tolist(),
        recv_counts=prefix[offsets].diff().tolist(),
    )


def insert_sharded_image_features(
    hidden: torch.Tensor,
    encode: Callable,
    pixels: torch.Tensor,
    grid: torch.Tensor,
    plan: PackedImagePlan,
    group: torch.distributed.ProcessGroup,
    *,
    trainable: bool = True,
) -> torch.Tensor:
    """Encode once on the owner and send each vector directly to its SP rank."""
    from torch.distributed._functional_collectives import all_to_all_single_autograd

    if pixels.size(0):
        features = encode(pixels, grid[plan.images]).to(hidden.dtype)
    else:
        features = hidden.new_empty((0, hidden.size(-1)))
    if features.size(0) != plan.send_order.numel():
        raise ValueError("Unexpected number of Ling vision features")
    # Even ranks with no assigned images or no local placeholders must join
    # the reverse exchange. An empty index_copy keeps the autograd edge.
    if trainable and torch.is_grad_enabled() and not features.requires_grad:
        features = features.detach().requires_grad_()
    received = all_to_all_single_autograd(
        features.index_select(0, plan.send_order),
        output_split_sizes=plan.recv_counts,
        input_split_sizes=plan.send_counts,
        group=group,
    )
    return hidden.index_copy(0, plan.locations, received.unsqueeze(1))
