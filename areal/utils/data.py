# SPDX-License-Identifier: Apache-2.0

# Pad/unpad operations are modified from flash-attention under BSD-3 license.
# Copyright (c) 2023, Tri Dao.

import copy
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from einops import rearrange
from torch.utils.data import DistributedSampler
from torchdata.stateful_dataloader import StatefulDataLoader

from areal.api.cli_args import MicroBatchSpec, NormConfig
from areal.infra.platforms import current_platform
from areal.utils import logging, seqpack
from areal.utils.math import align
from areal.utils.seqpack import get_allocate_fn

logger = logging.getLogger("DataUtils")

TRANSPORT_DUMMY_KEY = "_transport_dummy"


def get_batch_size(data: dict[str, Any]) -> int:
    if not data:
        return 0

    am = data.get("attention_mask")
    if torch.is_tensor(am) and am.ndim >= 1:
        return int(am.shape[0])

    cu = data.get("cu_seqlens")
    if torch.is_tensor(cu) and cu.ndim >= 1 and cu.numel() >= 1:
        return max(int(cu.shape[0]) - 1, 0)

    mmi = data.get("multi_modal_input")
    if isinstance(mmi, list):
        return len(mmi)

    for v in data.values():
        if torch.is_tensor(v) and v.ndim >= 1:
            return int(v.shape[0])

    return 0


def reorder_list(xs: Sequence, indices: list[int]) -> list:
    assert len(set(indices)) == len(xs)
    return [xs[i] for i in indices]


def dict_map(x: dict, fn: Callable) -> dict:
    return {k: fn(v) for k, v in x.items()}


def dict_of_list2list_of_dict(
    dict_of_lists: dict[str, list[Any]],
) -> list[dict[str, Any]]:
    if not dict_of_lists:
        return []
    keys = list(dict_of_lists.keys())
    length = len(dict_of_lists[keys[0]])
    for key, value_list in dict_of_lists.items():
        if len(value_list) != length:
            raise ValueError(
                f"All lists must have the same length. Key '{key}' has length {len(value_list)}, expected {length}"
            )
    return [{key: dict_of_lists[key][i] for key in keys} for i in range(length)]


def list_of_dict2dict_of_list(
    list_of_dicts: list[dict[str, Any]],
) -> dict[str, list[Any]]:
    if not list_of_dicts:
        return {}
    keys = list(list_of_dicts[0].keys())
    for i, dict_item in enumerate(list_of_dicts):
        if set(dict_item.keys()) != set(keys):
            raise ValueError(
                f"All dictionaries must have the same keys. Dictionary at index {i} has keys {set(dict_item.keys())}, expected {set(keys)}"
            )
    return {key: [dict_item[key] for dict_item in list_of_dicts] for key in keys}


def is_multi_modal_key(key: str) -> bool:
    # Any key matching: multi_modal_input*
    return key.startswith("multi_modal_input")


def has_multi_modal_tensors(data: Any) -> bool:
    """Whether a nested payload contains nonempty multi_modal_input* tensors."""
    pending = [(data, False)]
    while pending:
        value, in_multi_modal = pending.pop()
        if torch.is_tensor(value):
            if in_multi_modal and value.numel() > 0:
                return True
        elif isinstance(value, dict):
            pending.extend(
                (
                    child,
                    in_multi_modal
                    or (isinstance(key, str) and is_multi_modal_key(key)),
                )
                for key, child in value.items()
            )
        elif isinstance(value, (list, tuple)):
            pending.extend((child, in_multi_modal) for child in value)
    return False


def _get_first_non_multimodal_seq(item: dict[str, Any]) -> Any:
    """Get the first non-multimodal sequence from a dict item."""
    for key, seq in item.items():
        if not is_multi_modal_key(key):
            return seq
    raise ValueError("No non-multimodal key found in item")


def _make_attention_mask(seq_len: int, max_len: int) -> list[int]:
    return [1] * seq_len + [0] * (max_len - seq_len)


def pad_sequences_to_tensors(
    sequence_list: list[dict[str, Any]], pad_value: float = 0.0
) -> dict[str, Any]:
    if not sequence_list:
        return {}
    max_length = max(
        len(seq)
        for item in sequence_list
        for key, seq in item.items()
        if not is_multi_modal_key(key)
    )
    result = {}
    for key in sequence_list[0].keys():
        padded = []
        if is_multi_modal_key(key):
            for i in range(len(sequence_list)):
                if sequence_list[i][key]:
                    item = sequence_list[i][key][0]
                    for k, v in item.items():
                        if not torch.is_tensor(v):
                            item[k] = torch.tensor(v)
            # list concat
            result[key] = sum(
                [sequence_list[i][key] for i in range(len(sequence_list))], []
            )
            continue
        for item in sequence_list:
            x = item[key]
            if not torch.is_tensor(x):
                x = torch.tensor(x)
            padded_x = torch.nn.functional.pad(
                x, (0, max_length - len(item[key])), value=pad_value
            )
            padded.append(padded_x)
        result[key] = torch.stack(padded)
    attention_mask = [
        _make_attention_mask(len(_get_first_non_multimodal_seq(item)), max_length)
        for item in sequence_list
    ]
    result["attention_mask"] = torch.tensor(attention_mask, dtype=torch.bool)
    return result


def validate_image_patch_count(
    grid: torch.Tensor, count: int | None, row: int, *, video: bool = False
) -> None:
    """Validate the grid and, for flattened patches, its expected row count."""
    if (
        grid.ndim != 2
        or grid.size(1) != 3
        or grid.is_floating_point()
        or grid.is_complex()
        or grid.dtype == torch.bool
        or (grid <= 0).any()
        or (count is not None and grid.prod(dim=1).sum() != count)
    ):
        if video:
            raise ValueError(
                f"video_grid_thw and pixel_values_videos disagree in row {row}"
            )
        raise ValueError(f"image_grid_thw and pixel_values disagree in row {row}")


def _collate_media(
    records: list[dict[str, Any]], row: int, grid_modes: dict[str, bool]
) -> dict[str, Any]:
    """Keep one media slot per sample, including text-only rows."""
    if not records:
        return {}
    for record in records:
        if not isinstance(record, dict):
            raise TypeError(
                f"Expected multi_modal_input records to be dicts in row {row}"
            )
        for grid_key, pixel_key in (
            ("image_grid_thw", "pixel_values"),
            ("video_grid_thw", "pixel_values_videos"),
        ):
            grid, pixels = record.get(grid_key), record.get(pixel_key)
            if grid is None and pixels is None:
                continue
            # Grid-free processors are valid, but each modality must be
            # consistent across all records and rows in the batch.
            has_grid = grid is not None
            if pixels is None or grid_modes.setdefault(grid_key, has_grid) != has_grid:
                raise ValueError(
                    f"Inconsistent {grid_key} and {pixel_key} in row {row}"
                )
            if grid is not None:
                validate_image_patch_count(
                    grid,
                    len(pixels) if pixels.ndim == 2 else None,
                    row,
                    video=grid_key == "video_grid_thw",
                )
    if len(records) == 1:
        return records[0]

    # Only image/video inputs share an axis. Keep other metadata in record order.
    result: dict[str, Any] = {}
    for name in dict.fromkeys(key for record in records for key in record):
        if name in (
            "pixel_values",
            "image_grid_thw",
            "pixel_values_videos",
            "video_grid_thw",
        ):
            result[name] = torch.cat(
                [record[name] for record in records if name in record]
            )
        else:
            result[name] = [record.get(name) for record in records]
    return result


def collate_samples_to_list(
    sequence_list: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert raw dataset samples into per-sample tensor dicts.

    Each sample is converted to a dict of 2-D tensors ``[1, seqlen]``
    with an ``attention_mask`` added.  Returns ``list[dict[str, Tensor]]``,
    the canonical per-trajectory format expected by :func:`batched_call` /
    :func:`concat_batch`.
    """
    result: list[dict[str, Any]] = []
    grid_modes: dict[str, bool] = {}
    for row, item in enumerate(sequence_list):
        sample: dict[str, Any] = {}
        seqlen: int | None = None
        for key, value in item.items():
            if is_multi_modal_key(key):
                if not isinstance(value, list):
                    value = [value]
                records = [
                    {k: torch.as_tensor(v) for k, v in record.items() if v is not None}
                    if isinstance(record, dict)
                    else record
                    for record in value
                    if record is not None
                ]
                if key == "multi_modal_input":
                    sample[key] = [_collate_media(records, row, grid_modes)]
                else:
                    sample[key] = records or [{}]
                continue
            if not torch.is_tensor(value):
                value = torch.tensor(value)
            if seqlen is None:
                seqlen = value.shape[0]
            sample[key] = value.unsqueeze(0)  # [seqlen] -> [1, seqlen]
        if "attention_mask" not in sample and seqlen is not None:
            sample["attention_mask"] = torch.ones(1, seqlen, dtype=torch.bool)
        result.append(sample)
    return result


def unpad_input(
    hidden_states, attention_mask
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = seqlens_in_batch.max().item()
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))
    return (
        rearrange(hidden_states, "b s ... -> (b s) ...")[indices],
        indices,
        cu_seqlens,
        max_seqlen_in_batch,
    )


def pad_input(hidden_states, indices, batch, seqlen):
    output = hidden_states.new_zeros(batch * seqlen)
    output[indices] = hidden_states
    return rearrange(output, "(b s) ... -> b s ...", b=batch)


def _pad_cat_dim0(tensors: list[torch.Tensor], pad_value: float = 0.0) -> torch.Tensor:
    """Pad tensors to the same non-batch dims and concatenate along dim 0.

    For 0D/1D tensors no padding is needed — they are simply concatenated.
    For ≥2D tensors, dimensions 1…N-1 are right-padded to the per-dimension
    maximum across *tensors* before concatenation along dim 0.
    """
    if not tensors:
        raise ValueError("_pad_cat_dim0 requires a non-empty list of tensors.")
    ndim = tensors[0].ndim
    if ndim <= 1:
        return torch.cat(tensors, dim=0)

    # Compute the maximum shape for dims 1 … N-1
    max_shape = [0] * (ndim - 1)
    for t in tensors:
        if t.ndim != ndim:
            raise ValueError(
                f"Dimension mismatch: expected {ndim}D tensors, got {t.ndim}D"
            )
        for i in range(1, ndim):
            max_shape[i - 1] = max(max_shape[i - 1], t.shape[i])

    # Small rollout groups are faster with padding and cat than per-input copies.
    if len(tensors) >= 16:
        padded_shape = torch.Size(max_shape)
        if all(t.shape[1:] == padded_shape for t in tensors):
            return torch.cat(tensors, dim=0)

        first = tensors[0]
        if (
            type(first) is torch.Tensor
            and not first.is_quantized
            and all(
                type(t) is torch.Tensor
                and t.dtype == first.dtype
                and t.device == first.device
                and t.layout == torch.strided
                and t.is_contiguous()
                and not t.requires_grad
                and all(size > 0 for size in t.shape[1:])
                for t in tensors
            )
        ):
            result = first.new_full(
                (sum(t.shape[0] for t in tensors), *max_shape), pad_value
            )
            offset = 0
            for t in tensors:
                slices = (
                    slice(offset, offset + t.shape[0]),
                    *(slice(0, size) for size in t.shape[1:]),
                )
                result[slices].copy_(t)
                offset += t.shape[0]
            return result

    padded_tensors = []
    for t in tensors:
        pad_sizes = [max_shape[i - 1] - t.shape[i] for i in range(1, ndim)]
        if any(pad_sizes):
            # F.pad expects sizes in reversed dimension order (innermost first)
            pad = []
            for ps in reversed(pad_sizes):
                pad.extend([0, ps])
            t = F.pad(t, tuple(pad), "constant", pad_value)
        padded_tensors.append(t)

    return torch.cat(padded_tensors, dim=0)


def concat_padded_tensors(
    tensor_dicts: list[dict[str, Any]], pad_value: float = 0.0
) -> dict[str, Any]:
    """Concatenate and pad tensors from multiple dictionaries.

    For each key present in the input dicts:

    * **Tensor values** — all non-batch dimensions (dims 1…N-1) are right-padded
      to the per-dimension maximum across dicts, then concatenated along dim 0.
      ``attention_mask`` is always zero-padded regardless of *pad_value*.
    * **List values** — flat-concatenated.
    * **Multimodal keys** (``multi_modal_input*``) — list-extended with per-dict
      batch-size awareness.
    * **Other values** — the first dict's value is kept (assumed identical).

    All input dicts must share the same set of keys.
    """
    if not tensor_dicts:
        return {}
    if len(tensor_dicts) == 1:
        return dict(tensor_dicts[0])

    # Validate key consistency
    first_keys = set(tensor_dicts[0].keys())
    for i, d in enumerate(tensor_dicts[1:], 1):
        if set(d.keys()) != first_keys:
            raise ValueError(
                f"concat_padded_tensors: dict[{i}] has different keys than dict[0]. "
                f"Expected {sorted(first_keys)}, got {sorted(d.keys())}"
            )

    result: dict[str, Any] = {}

    multimodal_keys = {
        key for td in tensor_dicts for key in td if is_multi_modal_key(key)
    }
    # Merge multimodal keys
    for mm_key in multimodal_keys:
        merged_multi_modal = []
        for td in tensor_dicts:
            bs = get_batch_size(td)
            merged_multi_modal.extend(td.get(mm_key, [{} for _ in range(bs)]))
        result[mm_key] = merged_multi_modal

    # Process remaining keys
    for key in tensor_dicts[0]:
        if key in multimodal_keys:
            continue
        values = [td[key] for td in tensor_dicts]
        if isinstance(values[0], torch.Tensor):
            pv = 0.0 if key == "attention_mask" else pad_value
            if key == "sampler_head_logprobs":
                pv = -float("inf")
            result[key] = _pad_cat_dim0(values, pad_value=pv)
        elif isinstance(values[0], list):
            result[key] = [item for v in values for item in v]
        else:
            result[key] = values[0]

    return result


def _unpad_splits(
    splits: list[torch.Tensor], traj_seqlens: list[int] | None, *, seq_dim: int = -1
) -> list[torch.Tensor]:
    """Trim each split tensor's sequence dimension to its original length."""
    if traj_seqlens is None:
        return splits
    for i, s in enumerate(splits):
        if s.ndim >= 2 and s.shape[seq_dim] > traj_seqlens[i]:
            splits[i] = s.narrow(seq_dim, 0, traj_seqlens[i])
    return splits


def split_and_unpad_tensor(
    result: Any,
    n_trajs: int,
    traj_group_sizes: list[int] | int = 1,
    traj_seqlens: list[int] | None = None,
) -> Any:
    """Inverse of concat_padded_tensors: split batched result into per-trajectory
    list and trim trailing padding. Handles Tensor, dict, and None inputs.

    When traj_seqlens is None and result is a dict with attention_mask,
    seqlens are auto-derived via attention_mask.sum(-1).max() per group.
    Multimodal lists (``multi_modal_input*``) contain one entry per batch row
    and are split by trajectory group. Other non-tensor metadata is copied
    unchanged into each trajectory.
    """
    if result is None:
        return None
    # Normalize to list for uniform handling
    if isinstance(traj_group_sizes, int):
        traj_group_sizes = [traj_group_sizes] * n_trajs
    total = sum(traj_group_sizes)

    # Auto-derive traj_seqlens from attention_mask when not provided
    if traj_seqlens is None and isinstance(result, dict):
        attn_mask = result.get("attention_mask")
        if isinstance(attn_mask, torch.Tensor) and attn_mask.ndim >= 2:
            am_splits = list(attn_mask.split(traj_group_sizes, dim=0))
            derived = [int(am.sum(-1).max().item()) for am in am_splits]
            # Only apply if there's actual padding to trim
            if any(sl < attn_mask.shape[-1] for sl in derived):
                traj_seqlens = derived
    if isinstance(result, torch.Tensor):
        splits = list(result.split(traj_group_sizes, dim=0))
        return _unpad_splits(splits, traj_seqlens)
    if isinstance(result, dict):
        split_result = [{} for _ in range(n_trajs)]
        for key, value in result.items():
            if isinstance(value, torch.Tensor) and value.shape[0] == total:
                splits = _unpad_splits(
                    list(value.split(traj_group_sizes, dim=0)),
                    traj_seqlens,
                    seq_dim=1
                    if key
                    in ("routed_experts", "sampler_head_ids", "sampler_head_logprobs")
                    else -1,
                )
                for i, s in enumerate(splits):
                    split_result[i][key] = s
            elif is_multi_modal_key(key) and isinstance(value, list):
                if len(value) != total:
                    raise ValueError(
                        f"{key} must contain {total} batch rows, got {len(value)}"
                    )
                offset = 0
                for i, group_size in enumerate(traj_group_sizes):
                    split_result[i][key] = copy.deepcopy(
                        value[offset : offset + group_size]
                    )
                    offset += group_size
            else:
                for i in range(n_trajs):
                    split_result[i][key] = copy.deepcopy(value)
        return split_result
    return result


@dataclass(frozen=True)
class RolloutGroup:
    """Logical rollouts within one prompt, each occupying contiguous tensor rows.

    Workflows own optional raw reward references. A reference is required when
    reward normalization consumes a rollout whose row rewards differ.
    ``arena_stream_name`` identifies the source Arena dataset for training counts
    without adding non-tensor fields to packed model inputs.
    """

    row_counts: tuple[int, ...]
    rewards: tuple[float | None, ...] = ()
    arena_stream_name: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "row_counts", tuple(self.row_counts))
        object.__setattr__(self, "rewards", tuple(self.rewards))
        if not self.row_counts or any(
            type(count) is not int or count < 1 for count in self.row_counts
        ):
            raise ValueError("rollout row_counts must be positive integers")
        if not self.rewards:
            object.__setattr__(self, "rewards", (None,) * len(self.row_counts))
        if len(self.rewards) != len(self.row_counts):
            raise ValueError("rollout rewards must match row_counts")
        if any(
            r is not None and (type(r) not in (int, float) or not math.isfinite(r))
            for r in self.rewards
        ):
            raise ValueError("rollout_reward must be finite")

    def validate_rows(self, rows: int) -> "RolloutGroup":
        # RPC restores dataclass fields without running the constructor and
        # encodes tuples as lists. Revalidate at the consuming boundary.
        group = RolloutGroup(self.row_counts, self.rewards, self.arena_stream_name)
        if sum(group.row_counts) != rows:
            raise ValueError(
                f"rollout row_counts sum to {sum(group.row_counts)}, expected {rows}"
            )
        return group


@dataclass
class TrajBatchMeta:
    """Metadata for reversing concat_batch: traj counts, group sizes, seqlens."""

    n_trajs: int
    traj_group_sizes: list[int]
    traj_seqlens: list[int]
    rollout_groups: list[RolloutGroup | None] | None = None

    @property
    def logical_group_sizes(self) -> list[int]:
        if self.rollout_groups is None:
            return self.traj_group_sizes
        return [
            len(group.row_counts) if group is not None else rows
            for group, rows in zip(self.rollout_groups, self.traj_group_sizes)
        ]


def concat_batch(
    data: list[dict[str, Any]],
) -> tuple[dict[str, Any], "TrajBatchMeta"]:
    """Concat list[dict] trajectories into a single batched dict with metadata."""
    assert isinstance(data, list) and all(isinstance(d, dict) for d in data), (
        f"Expected list[dict], got {type(data)}"
    )
    traj_group_sizes = [get_batch_size(d) for d in data]
    rollout_groups = [d.get("rollout_group") for d in data]
    for i, (group, rows) in enumerate(zip(rollout_groups, traj_group_sizes)):
        if group is not None:
            if not isinstance(group, RolloutGroup):
                raise ValueError("rollout_group must be a RolloutGroup")
            rollout_groups[i] = group.validate_rows(rows)
    traj_seqlens = [d["attention_mask"].shape[-1] for d in data]
    meta = TrajBatchMeta(
        n_trajs=len(data),
        traj_group_sizes=traj_group_sizes,
        traj_seqlens=traj_seqlens,
        rollout_groups=rollout_groups,
    )
    tensors = [{k: v for k, v in d.items() if k != "rollout_group"} for d in data]
    return concat_padded_tensors(tensors), meta


def split_batch(
    result: Any,
    meta: TrajBatchMeta,
) -> list[Any] | None:
    """Inverse of concat_batch: split batched result back into per-trajectory list."""
    split = split_and_unpad_tensor(
        result, meta.n_trajs, meta.traj_group_sizes, meta.traj_seqlens
    )
    if isinstance(result, dict) and meta.rollout_groups is not None:
        for item, group in zip(split, meta.rollout_groups):
            if group is not None:
                item["rollout_group"] = group
    return split


def batched_call(
    fn: Callable[..., Any],
    data: list[dict[str, Any]],
    *,
    unpack: bool = True,
    pass_meta: bool = False,
) -> Any:
    """Concatenate per-trajectory dicts into one batch, call *fn*, optionally unpack.

    This is the canonical way to bridge the per-trajectory data representation
    (``list[dict[str, Any]]``) used by trainers/workflows with the single-batch
    representation (``dict[str, Any]``) expected by engine forward/backward methods.

    Parameters
    ----------
    fn : Callable[[dict[str, Any]], Any]
        Implementation function that receives the batched dict.
    data : list[dict[str, Any]]
        Per-trajectory dicts to be concatenated.
    unpack : bool
        If True (default), split the result back into a per-trajectory list
        via :func:`split_batch`.
    pass_meta : bool
        If True, call ``fn(batched, meta)`` so functions that need trajectory
        metadata can consume it without injecting sentinel keys into the batch.
    """
    batched, meta = concat_batch(data)
    result = fn(batched, meta) if pass_meta else fn(batched)
    if unpack:
        return split_batch(result, meta)
    return result


def unpack_sequence(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    lens: list[int] | None = None,
    dim: int = 0,
):
    """Unpack a sequence tensor into a list of tensors based on cumulative sequence lengths."""
    if lens is not None:
        return torch.split(x, lens, dim=dim)
    if cu_seqlens is not None:
        return torch.split(
            x, (cu_seqlens[1:] - cu_seqlens[:-1]).cpu().numpy().tolist(), dim=dim
        )
    raise ValueError("Either cu_seqlens or input_lens must be provided.")


def allocate_balanced_mbs(
    mb_spec: MicroBatchSpec, lens: list[int], padded: bool = False
) -> list[list[int]]:
    """Allocate sequences into balanced micro-batches using the configured algorithm.

    The packing algorithm is determined by ``mb_spec.packing_algorithm``:
      - ``"ffd"`` (default): First Fit Decreasing — fast greedy heuristic.
      - ``"kk"``: Karmarkar-Karp — produces more balanced partitions at a
        slight computational cost.

    Args:
        mb_spec: MicroBatchSpec containing packing configuration.
        lens: List of sequence lengths to allocate.

    Returns:
        List of lists of indices, one per micro-batch.
    """
    assert mb_spec.max_tokens_per_mb is not None
    allocate_fn = (
        seqpack.padded_allocate
        if padded
        else get_allocate_fn(getattr(mb_spec, "packing_algorithm", "ffd"))
    )
    group_indices = allocate_fn(
        lens,
        mb_spec.max_tokens_per_mb,
        min_groups=mb_spec.n_mbs,
        n_groups_divisor=mb_spec.n_mbs_divisor,
    )
    group_indices = sorted([sorted(g) for g in group_indices])
    return group_indices


def gather_microbatch_counts(
    count: int | None, group: dist.ProcessGroup | None
) -> list[int]:
    """Prepacked ranks send None in the ordinary DP count exchange."""
    gathered: list[int | None] = [None] * dist.get_world_size(group)
    dist.all_gather_object(gathered, count, group=group)
    counts = [n for n in gathered if n is not None]
    if counts and len(counts) != len(gathered):
        raise ValueError("Cannot mix prepacked and ordinary inputs across DP ranks")
    return counts


def allocate_balanced_mbs_synced(
    mb_spec: MicroBatchSpec,
    lens: list[int],
    group: dist.ProcessGroup | None = None,
    padded: bool = False,
) -> list[list[int]]:
    group_indices = allocate_balanced_mbs(mb_spec, lens, padded=padded)
    if not dist.is_initialized():
        return group_indices
    all_n_mbs = gather_microbatch_counts(len(group_indices), group)
    if all(mbs == len(group_indices) for mbs in all_n_mbs):
        return group_indices
    return allocate_balanced_mbs_synced(
        MicroBatchSpec.new(mb_spec, n_mbs=max(all_n_mbs)),
        lens,
        group=group,
        padded=padded,
    )


def pack_tensor_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Pack a dict of tensors of shape [B, S, ...] into [total_length, ...], leaving other keys unchanged.

    Args:
        data (Dict[str, Any]): Dictionary containing tensors to be packed. Should contain key "attention_mask" with shape [B, S].

    Returns:
        Dict[str, Any]: Dictionary with packed tensors. The "attention_mask" key will be replaced by "cu_seqlens" with shape [B+1].
    """

    assert "attention_mask" in data, "Input data must contain 'attention_mask' key."
    attention_mask = data["attention_mask"]
    assert attention_mask.ndim == 2, "Attention mask must be a 2D tensor."
    bs = attention_mask.shape[0]
    seq_len = attention_mask.shape[1]

    # Calculate cumulative sequence lengths
    lens = attention_mask.sum(dim=1, dtype=torch.int32)
    max_seqlen = lens.max().item()
    cu_seqlens = torch.cumsum(lens, dim=0, dtype=torch.int32)
    cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)
    # Read all lengths at once: on accelerators every .item() is a host sync.
    lens_list = lens.tolist()

    # Pack tensors
    packed_data = {}
    for key, value in data.items():
        if key == "attention_mask":
            packed_data["cu_seqlens"] = cu_seqlens
            packed_data["max_seqlen"] = max_seqlen
            continue
        # tensor and of shape [B, S, ...]
        if (
            torch.is_tensor(value)
            and value.ndim >= 2
            and value.shape[0] == bs
            and value.shape[1] == seq_len
        ):
            packed_data[key] = torch.cat(
                [row[:n] for row, n in zip(value.unbind(0), lens_list)]
            )
        else:
            packed_data[key] = value

    return packed_data


def pad_and_stack_tensors_along_first_dim(tensor_list: list[torch.Tensor]):
    max_length = max(tensor.shape[0] for tensor in tensor_list)
    n_dim = tensor_list[0].ndim
    if not all(tensor.ndim == n_dim for tensor in tensor_list):
        raise ValueError("All tensors must have the same number of dimensions.")

    padded_tensors = []
    for tensor in tensor_list:
        pad_mode = (0,) * (2 * (n_dim - 1)) + (0, max_length - tensor.shape[0])
        padded_tensor = F.pad(tensor, pad_mode, value=0.0)
        padded_tensors.append(padded_tensor)
    return torch.stack(padded_tensors, dim=0)


def tensor_container_to(
    d: dict[str, Any] | torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
    *args,
    **kwargs,
):
    """Apply `t.to(*args, **kwargs)` to all tensors in the dictionary.
    Support nested dictionaries.
    """
    if torch.is_tensor(d):
        return d.to(*args, **kwargs)

    if isinstance(d, list):
        return [tensor_container_to(v, *args, **kwargs) for v in d]

    if isinstance(d, tuple):
        values = [tensor_container_to(v, *args, **kwargs) for v in d]
        if hasattr(d, "_fields"):
            return type(d)(*values)
        return tuple(values)

    if isinstance(d, dict):
        new_dict = {}
        for key, value in d.items():
            if isinstance(value, (dict, list, tuple)):
                new_dict[key] = tensor_container_to(value, *args, **kwargs)
            elif torch.is_tensor(value):
                new_dict[key] = value.to(*args, **kwargs)
            else:
                new_dict[key] = value
        return new_dict

    return d


class MicroBatchItem(NamedTuple):
    """A single micro-batch item from MicroBatchList iteration.

    Attributes:
        orig_mb: Original micro-batch dict (for loss_weight_fn, context)
        padded_mb: Padded micro-batch dict (for model forward)
        padding_length: Batch-level padding added to this micro-batch
        old_cu_seqlens: Original cu_seqlens before sequence alignment (or None)
        padded_to_length: The padded sequence length for this micro-batch (or None)
    """

    orig_mb: dict[str, Any]
    padded_mb: dict[str, Any]
    padding_length: int
    old_cu_seqlens: torch.Tensor | None
    padded_to_length: int | None = None

    def to(
        self,
        *args,
        **kwargs,
    ) -> "MicroBatchItem":
        """Return a device-local copy without mutating the CPU source item.

        Tree batches intentionally alias ``orig_mb`` and ``padded_mb``;
        preserve that alias so the input is not duplicated on the accelerator.
        """
        padded_mb = tensor_container_to(self.padded_mb, *args, **kwargs)
        orig_mb = (
            padded_mb
            if self.orig_mb is self.padded_mb
            else tensor_container_to(self.orig_mb, *args, **kwargs)
        )
        old_cu_seqlens = (
            self.old_cu_seqlens.to(*args, **kwargs)
            if self.old_cu_seqlens is not None
            else None
        )
        return MicroBatchItem(
            orig_mb=orig_mb,
            padded_mb=padded_mb,
            padding_length=self.padding_length,
            old_cu_seqlens=old_cu_seqlens,
            padded_to_length=self.padded_to_length,
        )


@dataclass
class MicroBatchList:
    data: dict[str, Any]
    mb_spec: MicroBatchSpec
    mbs: list[dict[str, Any]]
    group_lens: list[int]
    forward_indices: list[int] | None = None
    backward_indices: list[int] | None = None
    padded_mbs: list[dict[str, Any]] | None = None
    _max_seqlen: int | None = None
    # Batch-level padding information
    padding_lengths: list[int] | None = None
    padded_to_lengths: list[int] | None = None
    # sequence-level padding information
    align_to_lengths: list[int] | None = None
    old_cu_seqlens_list: list[torch.Tensor] | None = None
    transport_dummy_count: int = 0
    prepacked: bool = False

    @property
    def max_seqlen(self) -> int:
        """Return the maximum sequence length across all padded micro-batches."""
        if self.padded_mbs is None:
            raise ValueError("padded_mbs is None. Call pad_mb_list first.")
        if self._max_seqlen is None:
            assert all("cu_seqlens" in m for m in self.padded_mbs), (
                "cu_seqlens not found in some padded micro-batches."
            )
            self._max_seqlen = max(m["cu_seqlens"][-1].item() for m in self.padded_mbs)
        return self._max_seqlen

    def __len__(self) -> int:
        return len(self.mbs)

    def __iter__(self) -> Iterator[MicroBatchItem]:
        """Iterate over micro-batches, yielding MicroBatchItem named tuples.

        Yields:
            MicroBatchItem containing:
                - orig_mb: Original micro-batch dict (for loss_weight_fn, context)
                - padded_mb: Padded micro-batch dict (for model forward)
                - padding_length: Batch-level padding added to this micro-batch
                - old_cu_seqlens: Original cu_seqlens before sequence alignment (or None)
                - padded_to_length: The padded sequence length for this micro-batch (or None)
        """
        if self.padded_mbs is None:
            raise ValueError("padded_mbs is None. Call pad_mb_list first.")
        for i in range(len(self.mbs)):
            old_cu_seqlens = (
                self.old_cu_seqlens_list[i] if self.old_cu_seqlens_list else None
            )
            padded_to_length = (
                self.padded_to_lengths[i] if self.padded_to_lengths else None
            )
            yield MicroBatchItem(
                orig_mb=self.mbs[i],
                padded_mb=self.padded_mbs[i],
                padding_length=self.padding_lengths[i],
                old_cu_seqlens=old_cu_seqlens,
                padded_to_length=padded_to_length,
            )

    def to(self, *args, **kwargs):
        mbs = [tensor_container_to(mb, *args, **kwargs) for mb in self.mbs]
        data = tensor_container_to(self.data, *args, **kwargs)
        padded_mbs = None
        if self.padded_mbs is not None:
            padded_mbs = [
                tensor_container_to(mb, *args, **kwargs) for mb in self.padded_mbs
            ]
        old_cu_seqlens_list = None
        if self.old_cu_seqlens_list is not None:
            old_cu_seqlens_list = [
                t.to(*args, **kwargs) for t in self.old_cu_seqlens_list
            ]
        return MicroBatchList(
            data=data,
            mb_spec=self.mb_spec,
            mbs=mbs,
            forward_indices=self.forward_indices,
            backward_indices=self.backward_indices,
            group_lens=self.group_lens,
            padded_mbs=padded_mbs,
            _max_seqlen=self._max_seqlen,
            padding_lengths=self.padding_lengths,
            padded_to_lengths=self.padded_to_lengths,
            old_cu_seqlens_list=old_cu_seqlens_list,
            align_to_lengths=self.align_to_lengths,
            transport_dummy_count=self.transport_dummy_count,
            prepacked=self.prepacked,
        )


DEFAULT_MAX_TOKENS_PER_MB = int(1e12)


def make_transport_dummy(template: dict[str, Any]) -> dict[str, Any]:
    """Create one model-valid row for collective participation."""
    batch_size = get_batch_size(template)
    if batch_size < 1:
        raise ValueError("Cannot create transport padding from an empty batch")

    dummy: dict[str, Any] = {}
    for key, value in template.items():
        if is_multi_modal_key(key) and isinstance(value, list):
            dummy[key] = [{}]
        elif (
            isinstance(value, torch.Tensor)
            and value.ndim > 0
            and value.shape[0] == batch_size
        ):
            dummy[key] = torch.zeros_like(value[:1])
        elif isinstance(value, list) and len(value) == batch_size:
            dummy[key] = [copy.deepcopy(value[0])]
        else:
            dummy[key] = copy.deepcopy(value)

    attention_mask = dummy.get("attention_mask")
    if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
        raise ValueError("Transport padding requires a 2D attention_mask")
    if attention_mask.shape[1] < 1:
        raise ValueError("Transport padding requires sequence length >= 1")
    attention_mask[:, 0] = 1
    if isinstance(dummy.get("loss_mask"), torch.Tensor):
        dummy["loss_mask"].zero_()
    return dummy


def make_transport_microbatch(template: dict[str, Any]) -> dict[str, Any]:
    """Create one transport-only batch that arbitrary objectives must bypass."""
    dummy = make_transport_dummy(template)
    dummy[TRANSPORT_DUMMY_KEY] = True
    return dummy


def _pad_batch_to_min_groups(
    data: dict[str, Any],
    *,
    min_groups: int,
    granularity: int,
) -> tuple[dict[str, Any], int]:
    batch_size = get_batch_size(data)
    if batch_size % granularity != 0:
        raise RuntimeError(
            f"Batch size {batch_size} cannot divide granularity {granularity}."
        )
    current_groups = batch_size // granularity
    pad_count = max(min_groups - current_groups, 0) * granularity
    if pad_count == 0:
        return data, 0
    dummies = [make_transport_dummy(data) for _ in range(pad_count)]
    return concat_padded_tensors([data, *dummies]), pad_count


def prepacked_microbatches(
    data: dict[str, Any],
    mb_spec: MicroBatchSpec,
    seq_alignment: int,
    pack_alignment: int,
) -> MicroBatchList:
    """Keep one microbatch per row and reconstruct its independent THD segments.

    The collator right-pads both tokens and segment lengths with zeros. Token
    fields have shape [packs, tokens, ...], image payloads have one entry per pack.
    """
    mask = data["attention_mask"]
    segments = data["segment_lengths"]
    if (
        segments.ndim != 2
        or segments.shape[0] != mask.shape[0]
        or segments.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Expected an integer segment_lengths matrix, one row per pack")
    mbs = []
    sizes = []
    for i, row in enumerate(segments.tolist()):
        lengths = row[: row.index(0)] if 0 in row else row
        size = sum(lengths)
        if (
            not lengths
            or min(lengths) <= 0
            or any(row[len(lengths) :])
            or size > mask.shape[1]
            or not mask[i, :size].all()
            or mask[i, size:].any()
        ):
            raise ValueError(
                "Invalid segment lengths or right padding in prepacked input"
            )
        aligned = align(sum(align(n, seq_alignment) for n in lengths), pack_alignment)
        if (
            mb_spec.max_tokens_per_mb is not None
            and aligned > mb_spec.max_tokens_per_mb
        ):
            raise ValueError(
                f"Aligned pack of {aligned} tokens exceeds max_tokens_per_mb"
            )
        cu = segments.new_tensor([0, *lengths]).cumsum(0, dtype=torch.int32)
        # LMEngine keeps the original mask before shifting next-token labels.
        if "input_token_loss_mask" in data:
            supervised = data["input_token_loss_mask"][i, cu[:-1]]
        elif "loss_mask" in data:
            supervised = data["loss_mask"][i, cu[1:] - 1]
        else:
            supervised = None
        if supervised is not None and supervised.any():
            raise ValueError("The first token of each packed segment must be masked")
        mb = {"cu_seqlens": cu, "max_seqlen": max(lengths)}
        for key, value in data.items():
            if key in ("attention_mask", "segment_lengths"):
                continue
            if is_multi_modal_key(key):
                mb[key] = value[i : i + 1]
            elif torch.is_tensor(value) and value.shape[:2] == mask.shape:
                mb[key] = value[i, :size]
            else:
                raise ValueError(f"Unsupported field in prepacked input: {key}")
        mbs.append(mb)
        sizes.append(size)
    return MicroBatchList(
        data={},
        mb_spec=mb_spec,
        mbs=mbs,
        group_lens=sizes,
        prepacked=True,
        forward_indices=list(range(len(mbs))),
        backward_indices=list(range(len(mbs))),
    )


def split_padded_tensor_dict_into_mb_list(
    data: dict[str, Any],
    mb_spec: MicroBatchSpec,
    group: dist.ProcessGroup | None = None,
    allow_transport_padding: bool = False,
    *,
    sync_mbs: bool = True,
    seq_align_to: int | None = None,
    padded: bool = False,
) -> MicroBatchList:
    """Split a padded dict of tensors into micro-batches based on the attention mask.

    Args:
        data (Dict): Dictionary containing padded tensors.
        mb_spec (MicroBatchSpec): Specification for micro-batch splitting.
        group (Optional[dist.ProcessGroup]): Process group for distributed synchronization.
        seq_align_to: Optional per-sequence alignment applied after packing. When set,
            aligned lengths are used for micro-batch allocation so padding cannot make
            a micro-batch exceed ``max_tokens_per_mb``.
        padded: Budget the rectangular forward input (batch size times aligned
            maximum sequence length), grouping similar lengths together.
        allow_transport_padding: Add model-valid rows when execution requires
            more micro-batches than local semantic data can provide.
        sync_mbs: Synchronize micro-batch counts across ranks. Engines that pad
            execution with zero-contribution forwards can disable this.

    Returns:
        MicroBatchList: A structure containing the split micro-batches and metadata.
    """
    # TODO: should align sequences first and then split, needs refactor
    if "attention_mask" not in data:
        raise ValueError("Input data must be padded and contain 'attention_mask' key.")
    if mb_spec.max_tokens_per_mb is None:
        mb_spec = MicroBatchSpec.new(
            mb_spec, max_tokens_per_mb=DEFAULT_MAX_TOKENS_PER_MB
        )
    granularity = mb_spec.granularity
    semantic_batch_size = data["attention_mask"].shape[0]
    allocation_spec = mb_spec
    transport_dummy_count = 0
    target_n_mbs = max(mb_spec.n_mbs or 1, mb_spec.n_mbs_divisor)

    while True:
        if allow_transport_padding:
            data, added = _pad_batch_to_min_groups(
                data,
                min_groups=target_n_mbs,
                granularity=granularity,
            )
            transport_dummy_count += added
            allocation_spec = MicroBatchSpec.new(mb_spec, n_mbs=target_n_mbs)

        bs = data["attention_mask"].shape[0]
        if bs % granularity != 0:
            raise RuntimeError(
                f"Batch size {bs} cannot divide granularity {granularity}."
            )
        max_seqlen = data["attention_mask"].shape[1]
        seq_lens_array = data["attention_mask"].sum(1).long().cpu().numpy()
        seq_lens = seq_lens_array.tolist()
        packing_seq_lens = seq_lens_array
        if seq_align_to is not None:
            if seq_align_to <= 0:
                raise ValueError(f"seq_align_to must be positive, got {seq_align_to}.")
            packing_seq_lens = (
                (packing_seq_lens + seq_align_to - 1) // seq_align_to * seq_align_to
            )
        grouped_lens = packing_seq_lens.reshape(bs // granularity, granularity)
        input_lens = (
            grouped_lens.max(axis=1) * granularity
            if padded
            else grouped_lens.sum(axis=1)
        )
        if transport_dummy_count and not padded:
            input_lens[-transport_dummy_count // granularity :] = 0

        if not allow_transport_padding:
            group_indices = (
                allocate_balanced_mbs_synced(
                    allocation_spec, input_lens, group=group, padded=padded
                )
                if sync_mbs
                else allocate_balanced_mbs(allocation_spec, input_lens, padded=padded)
            )
            break

        group_indices = allocate_balanced_mbs(
            allocation_spec, input_lens, padded=padded
        )
        if not sync_mbs or not dist.is_initialized():
            break
        all_n_mbs = gather_microbatch_counts(len(group_indices), group)
        synchronized_n_mbs = max(all_n_mbs)
        if all(n == synchronized_n_mbs for n in all_n_mbs):
            break
        target_n_mbs = synchronized_n_mbs

    # check for multimodal input data
    multimodal_keys = {key for key in data if is_multi_modal_key(key)}

    # check tensor shape, split only 1d tensors with length "total_lens"
    to_split = {}
    not_to_split = {}
    for key, value in data.items():
        if key in multimodal_keys:
            continue
        if key in ("position_ids", "sampler_head_ids", "sampler_head_logprobs") or (
            torch.is_tensor(value) and value.numel() == bs * max_seqlen
        ):
            # NOTE: qwen2.5-vl position_ids.numel() == bs * max_seqlen * 3
            to_split[key] = value
        else:
            not_to_split[key] = value

    # split
    group_indices = [
        seqpack.flat2d(
            [list(range(i * granularity, (i + 1) * granularity)) for i in group_index]
        )
        for group_index in group_indices
    ]
    splitted_lens = [
        [seq_lens[i] for i in group_index] for group_index in group_indices
    ]
    group_n_seqs = [len(x) for x in splitted_lens]
    group_lens = [sum(x) for x in splitted_lens]

    forward_indices = seqpack.flat2d(group_indices)
    backward_indices = np.zeros(bs, dtype=np.int64)
    backward_indices[forward_indices] = np.arange(bs)

    def _split(tensor):
        """Split and pad a tensor based on forward indices and lens."""
        # Unpack the sequence
        unpacked = [tensor[i] for i in range(bs)]
        # Reorder according to forward indices
        reordered = reorder_list(unpacked, forward_indices)
        reordered = torch.stack(reordered)
        # Unpack again according to split lens
        splitted = []
        offset = 0
        for _n_seqs in group_n_seqs:
            splitted.append(reordered[offset : offset + _n_seqs])
            offset += _n_seqs
        return splitted

    to_split = dict_map(to_split, lambda x: _split(x))

    for key in multimodal_keys:
        multi_modal_input = data[key]

        # Prepare the pixel_values and image_grid_thw for each group
        multi_modal_input_split = []

        for group_index in group_indices:
            group_pixel_multi_modal_input = [multi_modal_input[i] for i in group_index]
            # Stack pixel_values for each group (assuming pixel_values is a list of tensors)
            multi_modal_input_split.append(group_pixel_multi_modal_input)
        # Pack the split pixel_values and image_grid_thw back into the data
        to_split[key] = multi_modal_input_split
    mbs = dict_of_list2list_of_dict(to_split)

    results = []
    # organize splitted micro batches
    assert len(mbs) == len(splitted_lens), (len(mbs), len(splitted_lens))
    for mb, indices in zip(mbs, group_indices, strict=True):
        has_transport_dummy = any(index >= semantic_batch_size for index in indices)
        is_transport_dummy = has_transport_dummy and all(
            index >= semantic_batch_size for index in indices
        )
        if has_transport_dummy and not is_transport_dummy:
            raise RuntimeError(
                "Transport padding must not share a micro-batch with semantic rows"
            )
        result = {**mb, **not_to_split}
        if is_transport_dummy:
            result[TRANSPORT_DUMMY_KEY] = True
        results.append(result)

    return MicroBatchList(
        data=data,
        mb_spec=allocation_spec,
        mbs=results,
        forward_indices=forward_indices,
        backward_indices=backward_indices.tolist(),
        group_lens=group_lens,
        transport_dummy_count=transport_dummy_count,
    )


def split_training_batch_into_microbatches(
    data: dict[str, Any],
    n_mbs: int,
    group: dist.ProcessGroup | None = None,
) -> list[dict[str, Any]]:
    """Build a synchronized PPO schedule without all-dummy global steps."""
    if n_mbs < 1:
        raise ValueError(f"n_mbs must be positive, got {n_mbs}")
    batch_size = get_batch_size(data)
    if batch_size < 1:
        raise ValueError("Cannot split an empty training batch")

    local_n_mbs = min(batch_size, n_mbs)
    local_mbs = split_padded_tensor_dict_into_mb_list(
        data,
        MicroBatchSpec(n_mbs=local_n_mbs),
        sync_mbs=False,
    ).mbs
    if not dist.is_initialized():
        if local_n_mbs < n_mbs:
            logger.warning(
                "Reducing PPO minibatches from %d to %d for a batch of %d rows",
                n_mbs,
                local_n_mbs,
                batch_size,
            )
        return local_mbs

    counts: list[int | None] = [None] * dist.get_world_size(group)
    dist.all_gather_object(counts, len(local_mbs), group=group)
    concrete_counts = [count for count in counts if count is not None]
    effective_n_mbs = max(
        min(n_mbs, sum(concrete_counts)),
        max(concrete_counts),
    )
    if effective_n_mbs < n_mbs:
        logger.warning(
            "Reducing synchronized PPO minibatches from %d to %d for %d global "
            "training microbatches",
            n_mbs,
            effective_n_mbs,
            sum(concrete_counts),
        )
    elif effective_n_mbs > n_mbs:
        logger.warning(
            "Increasing synchronized PPO minibatches from %d to %d because one "
            "data-parallel rank produced that many local microbatches",
            n_mbs,
            effective_n_mbs,
        )

    group_rank = dist.get_rank(group=group)
    offset = sum(concrete_counts[:group_rank])
    scheduled: list[dict[str, Any] | None] = [None] * effective_n_mbs
    for index, microbatch in enumerate(local_mbs):
        slot = (offset + index) % effective_n_mbs
        if scheduled[slot] is not None:
            raise RuntimeError(
                "Microbatch scheduling collision at slot "
                f"{slot} with {effective_n_mbs} synchronized slots"
            )
        scheduled[slot] = microbatch

    dummy = make_transport_microbatch(data)
    return [
        microbatch if microbatch is not None else copy.deepcopy(dummy)
        for microbatch in scheduled
    ]


N_TOKENS_PER_PAGE = 256


def pad_packed_tensor_dict(
    data: dict[str, Any],
    pad_to_length: int | None,
    pad_value: float = 0.0,
    seq_align_to: int | None = None,
    pack_align_to: int | None = None,
) -> tuple[dict[str, Any], int, torch.Tensor, int | None]:
    """Pad a packed dict of tensors to a specified length.
    This function assumes that the input data contains "cu_seqlens" and "max_seqlen" key,
    and all other tensors of shape [total_length, ] will be padded to `pad_to_length`.
    This function will pad a new sequence filled with `pad_value` to the end of each tensor,
    and update the "cu_seqlens" and "max_seqlen" keys accordingly.

    Args:
        data (Dict): Dictionary containing tensors to be packed.
        pad_to_length (int | None): The total packed length to pad tensors to.
            If None, only align individual sequences without appending a
            batch-level padding sequence.

    Returns:
        Dict: Dictionary with padded tensors and modified "cu_seqlens" and
            "max_seqlen".
        int: The pad length.
    """
    assert "cu_seqlens" in data, "Input data must contain 'cu_seqlens' key."
    assert "max_seqlen" in data, "Input data must contain 'max_seqlen' key."
    cu_seqlens = data["cu_seqlens"]
    max_seqlen = data["max_seqlen"]
    old_cu_seqlens = cu_seqlens.clone()
    total_length = data["cu_seqlens"][-1].item()
    if pack_align_to is not None:
        if (
            seq_align_to is None
            or seq_align_to <= 0
            or pack_align_to <= 0
            or pack_align_to % seq_align_to
        ):
            raise ValueError(
                "pack_align_to must be a positive multiple of seq_align_to"
            )
    # First pad sequences
    sequence_padded_data = {}
    align_to_length = None
    if seq_align_to is not None:
        input_lens = cu_seqlens[1:] - cu_seqlens[:-1]
        batch_size = input_lens.shape[0]
        # Align sequences to an integer multiple of seq_align_to
        pad_size = (-input_lens) % seq_align_to
        input_lens_padded = input_lens + pad_size
        if pack_align_to is not None and pad_to_length is None:
            # Water-fill the shortest MODEL_THD rows in aligned units. The
            # highest affordable floor is bounded by every sorted prefix.
            units = input_lens_padded // seq_align_to
            extra = (-units.sum()) % (pack_align_to // seq_align_to)
            prefix = units.sort().values.cumsum(0)
            counts = torch.arange(1, batch_size + 1, device=units.device)
            level = ((prefix + extra) // counts).min()
            filled = units.clamp_min(level)
            left = extra - (filled - units).sum()
            shortest = filled == level
            filled += shortest & (shortest.cumsum(0) <= left)
            input_lens_padded = (filled * seq_align_to).to(input_lens.dtype)
        cu_seqlens_padded = torch.zeros(
            batch_size + 1, dtype=torch.int32, device=cu_seqlens.device
        )
        cu_seqlens_padded[1:] = torch.cumsum(input_lens_padded, dim=0)
        max_seqlens_padded = input_lens_padded.max().item()
        padded_shape = (input_lens_padded.sum().item(),)
        for key, value in data.items():
            if key == "cu_seqlens":
                sequence_padded_data["cu_seqlens"] = cu_seqlens_padded
            elif key == "max_seqlen":
                sequence_padded_data["max_seqlen"] = max_seqlens_padded
            elif key == "position_ids":
                if len(value.shape) == 2 and value.shape[1] == 3:
                    # [total_seq_len, channel] for qwen2.5 vl, channel==3 for t,h,w
                    new_value = torch.zeros(
                        (padded_shape[0], 3), dtype=value.dtype, device=value.device
                    )
                    for i in range(batch_size):
                        new_start = cu_seqlens_padded[i]
                        new_end = cu_seqlens_padded[i + 1]
                        old_start = cu_seqlens[i]
                        old_end = cu_seqlens[i + 1]
                        length = old_end - old_start
                        pad_length = new_end - new_start - length
                        new_value[new_start : new_start + length] = value[
                            old_start:old_end
                        ]
                        new_value[new_start + length : new_end] = (
                            torch.arange(
                                pad_length, dtype=torch.long, device=value.device
                            )
                            .unsqueeze(1)
                            .expand(-1, 3)
                        )
                else:
                    new_value = torch.zeros(
                        padded_shape, dtype=value.dtype, device=value.device
                    )
                    for i in range(batch_size):
                        new_start = cu_seqlens_padded[i]
                        new_end = cu_seqlens_padded[i + 1]
                        new_value[new_start:new_end] = torch.arange(
                            new_end - new_start, dtype=value.dtype, device=value.device
                        )
                sequence_padded_data[key] = new_value
            elif key in ("sampler_head_ids", "sampler_head_logprobs"):
                fill = float("-inf") if key == "sampler_head_logprobs" else 0
                new_value = value.new_full((padded_shape[0], *value.shape[1:]), fill)
                for i in range(batch_size):
                    start, end = cu_seqlens[i], cu_seqlens[i + 1]
                    new_start = cu_seqlens_padded[i]
                    new_value[new_start : new_start + end - start] = value[start:end]
                sequence_padded_data[key] = new_value
            elif torch.is_tensor(value) and value.numel() == total_length:
                new_value = torch.full(
                    padded_shape,
                    fill_value=pad_value,
                    dtype=value.dtype,
                    device=value.device,
                )
                for i in range(batch_size):
                    new_start = cu_seqlens_padded[i]
                    start = cu_seqlens[i]
                    end = cu_seqlens[i + 1]
                    length = end - start
                    new_value[new_start : new_start + length] = value[start:end]
                sequence_padded_data[key] = new_value
            else:
                sequence_padded_data[key] = value

        data = sequence_padded_data
        align_to_length = cu_seqlens_padded[-1].item()
        cu_seqlens = data["cu_seqlens"]
        max_seqlen = data["max_seqlen"]
        total_length = data["cu_seqlens"][-1].item()
        if pad_to_length is not None:
            # The batch target already includes page padding. An explicit
            # pack alignment takes precedence when the budget caps that target.
            multiple = pack_align_to or math.lcm(seq_align_to, N_TOKENS_PER_PAGE)
            pad_to_length = align(max(pad_to_length, total_length), multiple)

    if pad_to_length is None:
        return data, 0, old_cu_seqlens, align_to_length

    # Pad batch
    pad_length = pad_to_length - total_length
    if pad_length < 0:
        raise ValueError(
            f"pad_to_length {pad_to_length} is smaller than total length {total_length}."
        )
    elif pad_length == 0:
        return (
            data,
            pad_length,
            old_cu_seqlens,
            align_to_length,
        )
    new_cu_seqlens = F.pad(cu_seqlens, (0, 1), value=pad_to_length)
    new_max_seqlen = max(max_seqlen, pad_length)
    padded_data = {}
    for key, value in data.items():
        if key == "cu_seqlens":
            padded_data[key] = new_cu_seqlens
        elif key == "max_seqlen":
            padded_data[key] = new_max_seqlen
        elif key == "position_ids":
            # [total_seqlen, channel] for qwen2.5 vl, channel==3 for t,h,w
            if len(value.shape) == 2 and value.shape[1] == 3:
                pad = (
                    torch.arange(pad_length, dtype=torch.long, device=value.device)
                    .unsqueeze(1)
                    .expand(-1, 3)
                )
                padded_tensor = torch.cat([value, pad])
            else:
                pad = torch.arange(pad_length, dtype=torch.long, device=value.device)
                padded_tensor = torch.cat([value, pad])
            padded_data[key] = padded_tensor
        elif key in ("sampler_head_ids", "sampler_head_logprobs"):
            fill = float("-inf") if key == "sampler_head_logprobs" else 0
            pad = value.new_full((pad_length, *value.shape[1:]), fill)
            padded_data[key] = torch.cat([value, pad], dim=0)
        elif torch.is_tensor(value) and value.numel() == total_length:
            # Pad the tensor to the new total length
            padded_tensor = torch.nn.functional.pad(
                value, (0, pad_length), value=pad_value
            )
            padded_data[key] = padded_tensor
        else:
            padded_data[key] = value
    return (
        padded_data,
        pad_length,
        old_cu_seqlens,
        align_to_length,
    )


def align_mb_list_sequences(
    mb_list: MicroBatchList,
    pad_value: float = 0.0,
    seq_align_to: int = 1,
    pack_align_to: int | None = None,
) -> MicroBatchList:
    """Align real sequences without adding a synthetic padding sequence.

    This projection is for model inputs that are reconstructed as BSHD. A
    trailing batch-level padding segment in ``cu_seqlens`` would become an
    extra batch row rather than inert packed-token padding.
    """
    padded_mbs = []
    old_cu_seqlens_list = []
    align_to_lengths = []
    for mb in mb_list.mbs:
        padded_mb, _, old_cu_seqlens, align_to_length = pad_packed_tensor_dict(
            mb,
            pad_to_length=None,
            pad_value=pad_value,
            seq_align_to=seq_align_to,
            pack_align_to=pack_align_to,
        )
        assert align_to_length is not None
        padded_mb = {
            key: value for key, value in padded_mb.items() if key != TRANSPORT_DUMMY_KEY
        }
        padded_mbs.append(padded_mb)
        old_cu_seqlens_list.append(old_cu_seqlens)
        align_to_lengths.append(align_to_length)

    mb_list.padded_mbs = padded_mbs
    mb_list.padding_lengths = [0] * len(padded_mbs)
    mb_list.padded_to_lengths = align_to_lengths.copy()
    mb_list.old_cu_seqlens_list = old_cu_seqlens_list
    mb_list.align_to_lengths = align_to_lengths
    return mb_list


def pad_mb_list(
    mb_list: MicroBatchList,
    pad_value: float = 0.0,
    pad_to_maximum: bool = False,
    batch_align_to: int | None = None,
    seq_align_to: int | None = None,
    *,
    pack_align_to: int | None = None,
) -> MicroBatchList:
    """Pad the micro-batch list to the maximum length or to a specific size to:
        1. Reduce memory fragmentation.
        2. Align sequences to an integer multiple of `seq_align_to`
        to be equally sliced into context and sequence parallel ranks.
        3. Align batch total length to an integer multiple of `batch_align_to`.

    Args:
        mb_list (MicroBatchList): The micro-batch list to pad.
        pad_value (float, optional): The value to pad the tensors with. Defaults to 0.0.
        pad_to_maximum (bool, optional): Whether to pad to the maximum length specified in `mb_spec`. Defaults to False.
        batch_align_to (int, optional): The size to align batch total length to. Defaults to None.
        seq_align_to (int, optional): The size to align each sequence length to. Defaults to None.
        pack_align_to: Required whole-pack multiple. The planner must align
            the token budget to this multiple.

    Returns:
        MicroBatchList: The padded micro-batch list.
    """
    padded_mb_inputs, pad_lengths = [], []
    pad_to_lengths = []
    old_cu_seqlens_list = []
    align_to_lengths = []
    limit = mb_list.mb_spec.max_tokens_per_mb
    if pad_to_maximum and (limit is None or limit == DEFAULT_MAX_TOKENS_PER_MB):
        logger.warning(
            "Unable to pad to maximum because max_tokens_per_mb is not properly set."
        )
        pad_to_maximum = False
    if batch_align_to is not None and batch_align_to <= 0:
        raise ValueError("batch_align_to must be positive")
    for mb, length in zip(mb_list.mbs, mb_list.group_lens):
        if pad_to_maximum and limit is not None:
            pad_to_length = limit
        else:
            # A backend may supply a model-specific page size. Round in
            # stages so it need not share a multiple with the default page.
            pad_to_length = align(length, N_TOKENS_PER_PAGE)
            if batch_align_to is not None:
                pad_to_length = align(pad_to_length, batch_align_to)
            if pack_align_to is not None and limit is not None:
                pad_to_length = min(pad_to_length, limit)
        padded_mb, pad_len, old_cu_seqlens, align_to_length = pad_packed_tensor_dict(
            mb,
            pad_to_length,
            pad_value=pad_value,
            seq_align_to=seq_align_to,
            pack_align_to=pack_align_to,
        )
        padded_mb = {
            key: value for key, value in padded_mb.items() if key != TRANSPORT_DUMMY_KEY
        }
        padded_mb_inputs.append(padded_mb)
        pad_lengths.append(pad_len)
        pad_to_lengths.append(
            (align_to_length if align_to_length is not None else length) + pad_len
        )
        old_cu_seqlens_list.append(old_cu_seqlens)
        align_to_lengths.append(align_to_length)
    mb_list.padded_mbs = padded_mb_inputs
    mb_list.padding_lengths = pad_lengths
    mb_list.padded_to_lengths = pad_to_lengths
    if seq_align_to is not None:
        mb_list.old_cu_seqlens_list = old_cu_seqlens_list
        mb_list.align_to_lengths = align_to_lengths
    return mb_list


def unpad_logits(
    logits: torch.Tensor,
    padding_length: int,
    cu_seqlens: torch.Tensor | None = None,
    old_cu_seqlens: torch.Tensor | None = None,
):
    # TODO: when using megatron, logits are in fp32,
    # create new logits in bucket to reduce peak memory usage
    # First unpad batch
    if padding_length > 0:
        logits = logits[:-padding_length]

    # Then unpad according to old_cu_seqlens
    if old_cu_seqlens is not None:
        new_logits = torch.empty(
            (old_cu_seqlens[-1].item(), *logits.shape[1:]),
            dtype=logits.dtype,
            device=logits.device,
        )
        batch_size = old_cu_seqlens.shape[0] - 1
        for i in range(batch_size):
            old_start = old_cu_seqlens[i].item()
            old_end = old_cu_seqlens[i + 1].item()
            start = cu_seqlens[i].item()
            length = old_end - old_start
            new_logits[old_start:old_end] = logits[start : start + length]
        return new_logits

    return logits


def unsqueeze_packed_tensor_dict(data: dict[str, Any]) -> dict[str, Any]:
    assert "cu_seqlens" in data, "Input data must contain 'cu_seqlens' key."
    assert "max_seqlen" in data, "Input data must contain 'max_seqlen' key."

    total_length = data["cu_seqlens"][-1].item()
    new_data = {}
    for key, value in data.items():
        if key == "position_ids" or (
            key
            not in [
                "cu_seqlens",
                "max_seqlen",
            ]
            and torch.is_tensor(value)
            and value.numel() == total_length
        ):
            new_data[key] = value.unsqueeze(dim=0)
        else:
            new_data[key] = value
    return new_data


def unsqueeze_mb_list(
    mb_list: MicroBatchList,
) -> MicroBatchList:
    """Unsqueeze the packed dict of tensors in the micro-batch list."""
    new_padded_mbs = []
    for i, mb in enumerate(mb_list.mbs):
        if mb_list.padded_mbs is not None:
            new_padded_mbs.append(unsqueeze_packed_tensor_dict(mb_list.padded_mbs[i]))
    mb_list.padded_mbs = new_padded_mbs if mb_list.padded_mbs is not None else None
    return mb_list


def amend_position_ids(data: dict) -> dict:
    assert "attention_mask" in data, "Input data must contain 'attention_mask' key."

    attn_mask = data["attention_mask"]
    bs, seqlen = attn_mask.shape[:2]
    position_ids = (
        torch.arange(0, seqlen, dtype=torch.long, device=attn_mask.device)
        .unsqueeze(0)
        .expand(bs, -1)
    )
    position_ids.masked_fill(~attn_mask.bool(), 0)
    data["position_ids"] = position_ids
    return data


def broadcast_tensor(tensor: torch.Tensor | None, src_rank=0, group=None):
    """
    Broadcast a tensor from source rank to all other ranks in the process group.

    Args:
        tensor: Tensor on source rank, None on non-source ranks
        src_rank: The rank that holds the tensor to broadcast (default: 0)
        group: The process group to use for broadcasting (default: None, uses the default group)
        device: The device of the output tensor.

    Returns:
        Tensor: The broadcasted tensor on all ranks
    """
    if not dist.is_initialized():
        raise RuntimeError("torch.distributed is not initialized")

    current_rank = dist.get_rank()

    # On source rank, prepare the tensor for broadcasting
    if current_rank == src_rank:
        if tensor is None:
            raise ValueError(f"Tensor cannot be None on source rank {src_rank}")

        tensor = tensor.contiguous()
        device = tensor.device
        # Prepare metadata as Python objects
        metadata = {
            "shape": list(tensor.shape),
            "dtype": tensor.dtype,
            "device_type": device.type,
        }

        # Broadcast metadata using broadcast_object_list
        metadata_list = [metadata]
        dist.broadcast_object_list(metadata_list, src=src_rank, group=group)

        # Broadcast the actual tensor
        tensor = tensor.contiguous()
        dist.broadcast(tensor, src=src_rank, group=group)

        return tensor
    else:
        # On non-source ranks, receive metadata
        metadata_list = [None]
        dist.broadcast_object_list(metadata_list, src=src_rank, group=group)

        metadata = metadata_list[0]
        tensor_shape = metadata["shape"]
        dtype = metadata["dtype"]
        device_type = metadata["device_type"]
        device = (
            torch.device("cpu")
            if device_type == "cpu"
            else current_platform.current_device()
        )
        # Create tensor with the received shape and dtype
        tensor = torch.empty(tensor_shape, dtype=dtype, device=device)

        # Receive the actual tensor data
        dist.broadcast(tensor, src=src_rank, group=group)

        return tensor


def _unpad_unflatten(x, shape):
    assert len(x.shape) == 1
    pad_size = x.numel() - np.prod(shape)
    assert pad_size >= 0, pad_size
    return x[: x.numel() - pad_size].view(*shape)


def _flatten_pad_to_max_numel(x, shapes):
    pad_size = max(np.prod(shape) for shape in shapes) - x.numel()
    assert pad_size >= 0, pad_size
    return torch.nn.functional.pad(x.view(-1), (0, pad_size), value=0)


def all_gather_tensor_container(data, group=None) -> list:
    world_size = dist.get_world_size(group)
    if torch.is_tensor(data):
        local_shape = list(data.shape)
        shapes = [None for _ in range(dist.get_world_size(group))]
        dist.all_gather_object(shapes, local_shape, group=group)

        y = _flatten_pad_to_max_numel(data, shapes)

        ys = [torch.empty_like(y) for _ in range(dist.get_world_size(group=group))]
        dist.all_gather(ys, y, group=group)

        return [_unpad_unflatten(y, shape) for y, shape in zip(ys, shapes)]

    if isinstance(data, list):
        lengths = [None for _ in range(world_size)]
        dist.all_gather_object(lengths, len(data), group=group)
        if not len(set(lengths)) == 1:
            raise RuntimeError(
                f"Trying to all-gather lists with mismatched lengths: {lengths}"
            )

        data = [all_gather_tensor_container(d, group=group) for d in data]
        return list(zip(*data))

    if isinstance(data, dict):
        all_keys = [None for _ in range(world_size)]
        local_keys = set(data.keys())
        dist.all_gather_object(all_keys, local_keys, group=group)
        if any(keys != local_keys for keys in all_keys):
            raise RuntimeError(
                f"Trying to all-gather dicts with mismatched keys: {all_keys}"
            )

        results = {
            k: all_gather_tensor_container(v, group=group) for k, v in data.items()
        }
        results = [
            {k: v[i] for k, v in results.items()}
            for i in range(dist.get_world_size(group))
        ]
        return results

    results = [None for _ in range(dist.get_world_size(group))]
    dist.all_gather_object(results, data, group=group)
    return results


@dataclass(frozen=True)
class _TensorLeaf:
    """Picklable stand-in for a tensor leaf inside a gathered container skeleton."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    device_type: str

    @property
    def numel(self) -> int:
        return int(np.prod(self.shape))


@dataclass(frozen=True)
class _TupleSkeleton:
    """Picklable stand-in for a tuple (or named tuple) inside a container skeleton."""

    container_type: type | None
    items: list


def _deconstruct_tensor_container(
    value, out_tensors: list[torch.Tensor], *, split_tuples: bool = False
):
    """Split a container into a picklable skeleton and its tensor leaves (DFS order).

    Tuples are kept as opaque values unless ``split_tuples`` is set.
    """
    if torch.is_tensor(value):
        out_tensors.append(value)
        return _TensorLeaf(tuple(value.shape), value.dtype, value.device.type)
    if isinstance(value, list):
        return [
            _deconstruct_tensor_container(item, out_tensors, split_tuples=split_tuples)
            for item in value
        ]
    if split_tuples and isinstance(value, tuple):
        return _TupleSkeleton(
            type(value) if hasattr(value, "_fields") else None,
            [
                _deconstruct_tensor_container(
                    item, out_tensors, split_tuples=split_tuples
                )
                for item in value
            ],
        )
    if isinstance(value, dict):
        return {
            key: _deconstruct_tensor_container(
                item, out_tensors, split_tuples=split_tuples
            )
            for key, item in value.items()
        }
    return value


def _reconstruct_tensor_container(skeleton, tensors: Iterator[torch.Tensor]):
    """Rebuild a container from its skeleton, consuming tensor leaves in DFS order."""
    if isinstance(skeleton, _TensorLeaf):
        return next(tensors)
    if isinstance(skeleton, list):
        return [_reconstruct_tensor_container(item, tensors) for item in skeleton]
    if isinstance(skeleton, _TupleSkeleton):
        values = [
            _reconstruct_tensor_container(item, tensors) for item in skeleton.items
        ]
        if skeleton.container_type is not None:
            return skeleton.container_type(*values)
        return tuple(values)
    if isinstance(skeleton, dict):
        return {
            key: _reconstruct_tensor_container(item, tensors)
            for key, item in skeleton.items()
        }
    return skeleton


def _skeleton_tensor_leaves(skeletons) -> list[_TensorLeaf]:
    leaves: list[_TensorLeaf] = []

    def _walk(value):
        if isinstance(value, _TensorLeaf):
            leaves.append(value)
        elif isinstance(value, list):
            for item in value:
                _walk(item)
        elif isinstance(value, _TupleSkeleton):
            for item in value.items:
                _walk(item)
        elif isinstance(value, dict):
            for item in value.values():
                _walk(item)

    _walk(skeletons)
    return leaves


def all_gather_ragged_tensor_container(items: list, group=None) -> list[list]:
    """All-gather per-rank container lists whose lengths differ across ranks.

    Complements :func:`all_gather_tensor_container`, which requires every rank
    to contribute the same number of items. One object all-gather exchanges
    per-item skeletons (structure, non-tensor leaves, and tensor metadata);
    tensor payloads then travel in one padded all-gather per (dtype, device
    type) bucket. Buckets are derived from the gathered metadata, so every
    rank — including ranks with no items — joins the same collectives.
    """
    world_size = dist.get_world_size(group)

    local_tensors: list[torch.Tensor] = []
    local_skeletons = [
        _deconstruct_tensor_container(item, local_tensors) for item in items
    ]

    all_skeletons: list[list | None] = [None] * world_size
    dist.all_gather_object(all_skeletons, local_skeletons, group=group)

    leaves_by_rank = [_skeleton_tensor_leaves(skeletons) for skeletons in all_skeletons]
    buckets = sorted(
        {
            (leaf.dtype, leaf.device_type)
            for rank_leaves in leaves_by_rank
            for leaf in rank_leaves
        },
        key=str,
    )

    local_rank = dist.get_rank(group=group)
    payloads: dict[tuple[torch.dtype, str], list[list[torch.Tensor]]] = {}
    for bucket in buckets:
        dtype, device_type = bucket
        device = (
            torch.device("cpu")
            if device_type == "cpu"
            else current_platform.current_device()
        )
        max_numel = max(
            sum(
                leaf.numel
                for leaf in rank_leaves
                if (leaf.dtype, leaf.device_type) == bucket
            )
            for rank_leaves in leaves_by_rank
        )
        local_bucket_tensors = [
            tensor
            for tensor, leaf in zip(
                local_tensors, leaves_by_rank[local_rank], strict=True
            )
            if (leaf.dtype, leaf.device_type) == bucket
        ]
        flat = (
            torch.cat([tensor.reshape(-1) for tensor in local_bucket_tensors])
            if local_bucket_tensors
            else torch.empty(0, dtype=dtype, device=device)
        )
        padded = F.pad(flat, (0, max_numel - flat.numel()))
        if max_numel > 0:
            gathered = [torch.empty_like(padded) for _ in range(world_size)]
            dist.all_gather(gathered, padded, group=group)
        else:
            # Every rank's payload is empty; slicing below yields 0-numel views.
            gathered = [padded] * world_size

        bucket_payload: list[list[torch.Tensor]] = []
        for rank_leaves, buffer in zip(leaves_by_rank, gathered, strict=True):
            offset = 0
            rank_tensors = []
            for leaf in rank_leaves:
                if (leaf.dtype, leaf.device_type) != bucket:
                    continue
                # Clone so results do not alias the padded gather buffers,
                # which would otherwise pin world_size * max_rank_payload
                # memory for the lifetime of the batch.
                rank_tensors.append(
                    buffer.narrow(0, offset, leaf.numel).view(leaf.shape).clone()
                )
                offset += leaf.numel
            bucket_payload.append(rank_tensors)
        payloads[bucket] = bucket_payload

    results: list[list] = []
    for rank_index, (skeletons, rank_leaves) in enumerate(
        zip(all_skeletons, leaves_by_rank, strict=True)
    ):
        cursors = {
            bucket: iter(bucket_payload[rank_index])
            for bucket, bucket_payload in payloads.items()
        }
        ordered = [
            next(cursors[(leaf.dtype, leaf.device_type)]) for leaf in rank_leaves
        ]
        results.append(_reconstruct_tensor_container(skeletons, iter(ordered)))
    return results


# Upper bound on the extra buffer that one packed broadcast allocates.
_BROADCAST_CHUNK_BYTES = 64 * 1024 * 1024


def _broadcast_chunks(leaves: list[_TensorLeaf]) -> list[list[int]]:
    """Group leaf indices into same-dtype/device chunks of bounded size."""
    buckets: dict[tuple[torch.dtype, str], list[int]] = {}
    for index, leaf in enumerate(leaves):
        buckets.setdefault((leaf.dtype, leaf.device_type), []).append(index)
    chunks: list[list[int]] = []
    for bucket in sorted(buckets, key=str):
        chunk: list[int] = []
        chunk_bytes = 0
        for index in buckets[bucket]:
            nbytes = leaves[index].numel * leaves[index].dtype.itemsize
            if chunk and chunk_bytes + nbytes > _BROADCAST_CHUNK_BYTES:
                chunks.append(chunk)
                chunk, chunk_bytes = [], 0
            chunk.append(index)
            chunk_bytes += nbytes
        if chunk:
            chunks.append(chunk)
    return chunks


def _broadcast_chunk(
    leaves: list[_TensorLeaf],
    chunk: list[int],
    tensors: list[torch.Tensor] | None,
    received: list[torch.Tensor | None],
    src_rank: int,
    group,
) -> None:
    first = leaves[chunk[0]]
    device = (
        torch.device("cpu")
        if first.device_type == "cpu"
        else current_platform.current_device()
    )
    if len(chunk) == 1:
        buffer = (
            tensors[chunk[0]]
            if tensors is not None
            else torch.empty(first.shape, dtype=first.dtype, device=device)
        )
    elif tensors is not None:
        buffer = torch.cat([tensors[index].reshape(-1) for index in chunk])
    else:
        numel = sum(leaves[index].numel for index in chunk)
        buffer = torch.empty(numel, dtype=first.dtype, device=device)
    if buffer.numel() > 0:
        dist.broadcast(buffer, src=src_rank, group=group)
    if tensors is not None:
        return
    if len(chunk) == 1:
        received[chunk[0]] = buffer
        return
    parts = buffer.split([leaves[index].numel for index in chunk])
    for index, part in zip(chunk, parts):
        received[index] = part.view(leaves[index].shape).clone()


def _broadcast_leaf_tensors(
    leaves: list[_TensorLeaf],
    tensors: list[torch.Tensor] | None,
    src_rank: int,
    group,
) -> list[torch.Tensor]:
    """Broadcast the tensor leaves of a skeleton with one collective per chunk.

    The source passes its contiguous leaves; receivers pass None and get one
    tensor per leaf, each with its own storage. Only one packed chunk buffer
    is alive at a time.
    """
    received: list[torch.Tensor | None] = [None] * len(leaves)
    for chunk in _broadcast_chunks(leaves):
        _broadcast_chunk(leaves, chunk, tensors, received, src_rank, group)
    return tensors if tensors is not None else received


def broadcast_tensor_container(
    data, src_rank=0, group=None, *, preserve_tensor_aliases: bool = False
):
    """Broadcast nested tensors; alias preservation is an internal VLM opt-in.

    Only a source payload with nonempty multi_modal_input* tensors activates
    the opt-in. Receivers follow source metadata, even when their input is None.
    Other payloads travel as one pickled skeleton (containers, non-tensor values
    and tensor metadata) plus one tensor broadcast per same-dtype chunk; every
    tensor reference still gets its own receiver buffer.
    """
    if (
        preserve_tensor_aliases
        and dist.get_rank() == src_rank
        and has_multi_modal_tensors(data)
    ):
        dist.broadcast_object_list(
            [("tensor_aliases", None)], src=src_rank, group=group
        )
        return _broadcast_tensor_container_with_aliases(data, src_rank, group)
    if dist.get_rank() != src_rank:
        metadata = [None]
        dist.broadcast_object_list(metadata, src=src_rank, group=group)
        data_type, skeleton = metadata[0]
        if data_type == "tensor_aliases":
            return _broadcast_tensor_container_with_aliases(None, src_rank, group)
        if data_type != "skeleton":
            raise ValueError(f"Unknown data type: {data_type}")
        received = _broadcast_leaf_tensors(
            _skeleton_tensor_leaves(skeleton), None, src_rank, group
        )
        return _reconstruct_tensor_container(skeleton, iter(received))
    tensors: list[torch.Tensor] = []
    skeleton = _deconstruct_tensor_container(data, tensors, split_tuples=True)
    tensors = [tensor.contiguous() for tensor in tensors]
    if dist.get_world_size(group) > 1:
        dist.broadcast_object_list([("skeleton", skeleton)], src=src_rank, group=group)
        _broadcast_leaf_tensors(
            _skeleton_tensor_leaves(skeleton), tensors, src_rank, group
        )
    return _reconstruct_tensor_container(skeleton, iter(tensors))


def _broadcast_tensor_container_with_aliases(data, src_rank=0, group=None):
    """Preserve repeated tensor objects within a source-selected VLM payload.

    Distinct views are not merged, even when they share a backing storage.
    """
    source_indices: dict[int, int] = {}
    tensor_memo: list[tuple[torch.Tensor | None, torch.Tensor]] = []

    def _broadcast(data):
        if dist.get_rank() != src_rank:
            metadata = [None]
            dist.broadcast_object_list(metadata, src=src_rank, group=group)
            data_type, info = metadata[0]
            if data_type == "none":
                return None
            if data_type == "tensor_ref":
                return tensor_memo[info][1]
            if data_type == "tensor":
                result = broadcast_tensor(data, src_rank=src_rank, group=group)
                tensor_memo.append((None, result))
                return result
            elif data_type == "list":
                length = info
                return [_broadcast(None) for _ in range(length)]
            elif data_type == "tuple":
                length, container_type = info
                values = [_broadcast(None) for _ in range(length)]
                if container_type is not None:
                    return container_type(*values)
                return tuple(values)
            elif data_type == "dict":
                keys = info
                return {k: _broadcast(None) for k in keys}
            elif data_type == "object":
                to_broadcast = [None]
                dist.broadcast_object_list(to_broadcast, src=src_rank, group=group)
                return to_broadcast[0]
            else:
                raise ValueError(f"Unknown data type: {data_type}")
        else:
            if data is None:
                metadata = [("none", None)]
                dist.broadcast_object_list(metadata, src=src_rank, group=group)
                return None
            elif torch.is_tensor(data):
                if id(data) in source_indices:
                    index = source_indices[id(data)]
                    dist.broadcast_object_list(
                        [("tensor_ref", index)], src=src_rank, group=group
                    )
                    return tensor_memo[index][1]
                metadata = [("tensor", None)]
                dist.broadcast_object_list(metadata, src=src_rank, group=group)
                result = broadcast_tensor(data, src_rank=src_rank, group=group)
                source_indices[id(data)] = len(tensor_memo)
                # Retain the source too: contiguous() can create a temporary,
                # and id reuse must never alias two different input tensors.
                tensor_memo.append((data, result))
                return result
            elif isinstance(data, list):
                metadata = [("list", len(data))]
                dist.broadcast_object_list(metadata, src=src_rank, group=group)
                return [_broadcast(d) for d in data]
            elif isinstance(data, tuple):
                container_type = type(data) if hasattr(data, "_fields") else None
                metadata = [("tuple", (len(data), container_type))]
                dist.broadcast_object_list(metadata, src=src_rank, group=group)
                values = [_broadcast(d) for d in data]
                if container_type is not None:
                    return container_type(*values)
                return tuple(values)
            elif isinstance(data, dict):
                metadata = [("dict", list(data.keys()))]
                dist.broadcast_object_list(metadata, src=src_rank, group=group)
                return {k: _broadcast(v) for k, v in data.items()}
            else:
                metadata = [("object", None)]
                dist.broadcast_object_list(metadata, src=src_rank, group=group)
                to_broadcast = [data]
                dist.broadcast_object_list(to_broadcast, src=src_rank, group=group)
                return to_broadcast[0]

    try:
        return _broadcast(data)
    finally:
        # The recursive closure can form a reference cycle. Drop tensor
        # ownership immediately instead of waiting for cyclic GC.
        source_indices.clear()
        tensor_memo.clear()


def bcast_mb_list(
    mb_list: MicroBatchList | None, src_rank=0, group=None
) -> MicroBatchList:
    if dist.get_rank() == src_rank:
        assert mb_list is not None
    # bcast tensor container attributes
    data = broadcast_tensor_container(
        mb_list.data if mb_list else None, src_rank=src_rank, group=group
    )
    mbs = broadcast_tensor_container(
        mb_list.mbs if mb_list else None, src_rank=src_rank, group=group
    )
    padded_mbs = broadcast_tensor_container(
        mb_list.padded_mbs if mb_list else None, src_rank=src_rank, group=group
    )
    old_cu_seqlens_list = broadcast_tensor_container(
        mb_list.old_cu_seqlens_list if mb_list else None, src_rank=src_rank, group=group
    )
    # bcast other attributes
    to_broadcast = (
        [
            mb_list.mb_spec,
            mb_list.forward_indices,
            mb_list.backward_indices,
            mb_list.group_lens,
            mb_list.padding_lengths,
            mb_list.padded_to_lengths,
            mb_list.align_to_lengths,
            mb_list.transport_dummy_count,
        ]
        if mb_list
        else [None for _ in range(8)]
    )
    dist.broadcast_object_list(to_broadcast, src=src_rank, group=group)
    (
        mb_spec,
        forward_indices,
        backward_indices,
        group_lens,
        padding_lengths,
        padded_to_lengths,
        align_to_lengths,
        transport_dummy_count,
    ) = to_broadcast
    return MicroBatchList(
        data=data,
        mb_spec=mb_spec,
        mbs=mbs,
        forward_indices=forward_indices,
        backward_indices=backward_indices,
        group_lens=group_lens,
        padded_mbs=padded_mbs,
        padding_lengths=padding_lengths,
        padded_to_lengths=padded_to_lengths,
        old_cu_seqlens_list=old_cu_seqlens_list,
        align_to_lengths=align_to_lengths,
        transport_dummy_count=transport_dummy_count,
    )


def cycle_dataloader(dataloader: StatefulDataLoader, num_cycles: int = -1):
    """Cycle through a dataloader indefinitely."""
    epoch = 0
    if hasattr(dataloader, "sampler") and isinstance(
        dataloader.sampler, DistributedSampler
    ):
        # Respect an epoch restored by the trainer. Starting from zero here
        # overwrites the sampler epoch after StatefulDataLoader.load_state_dict
        # and changes the sample order after recovery.
        epoch = dataloader.sampler.epoch
    completed_cycles = 0
    while True:
        if hasattr(dataloader, "sampler") and hasattr(dataloader.sampler, "set_epoch"):
            dataloader.sampler.set_epoch(epoch)
        yield from dataloader
        epoch += 1
        completed_cycles += 1
        if num_cycles > 0 and completed_cycles >= num_cycles:
            break


@dataclass(frozen=True)
class LogicalRolloutRewards:
    """Raw references and row indices for a batch of logical rollouts."""

    references: torch.Tensor
    explicit: torch.Tensor
    row_to_rollout: torch.Tensor
    first_rows: torch.Tensor


def resolve_logical_rollout_rewards(
    row_rewards: torch.Tensor, meta: TrajBatchMeta
) -> LogicalRolloutRewards:
    """Use the explicit reference or first row of each logical rollout.

    Callers decide whether they can consume differing row scores without an
    explicit reference. Pass floating-point row rewards to preserve fractional
    references.
    """
    counts: list[int] = []
    references: list[float | None] = []
    groups = meta.rollout_groups or [None] * meta.n_trajs
    for group, rows in zip(groups, meta.traj_group_sizes, strict=True):
        counts.extend(group.row_counts if group is not None else [1] * rows)
        references.extend(group.rewards if group is not None else [None] * rows)
    repeats = torch.tensor(counts, device=row_rewards.device, dtype=torch.long)
    first_rows = repeats.cumsum(0) - repeats
    row_to_rollout = torch.repeat_interleave(
        torch.arange(len(counts), device=row_rewards.device),
        repeats,
        output_size=row_rewards.shape[0],
    )
    explicit = torch.tensor(
        [reward is not None for reward in references],
        device=row_rewards.device,
        dtype=torch.bool,
    )
    rewards = torch.where(
        explicit,
        row_rewards.new_tensor(
            [reward if reward is not None else 0.0 for reward in references]
        ),
        row_rewards[first_rows],
    )
    return LogicalRolloutRewards(rewards, explicit, row_to_rollout, first_rows)


def normalize_rollout_rewards(
    row_rewards: torch.Tensor,
    norm: "Normalization",
    meta: TrajBatchMeta,
    *,
    reward_bias: float = 0.0,
    reward_scaling: float = 1.0,
    reward_clip: float = float("inf"),
    unpenalized_rewards: torch.Tensor | None = None,
    normalization_rewards: torch.Tensor | None = None,
    require_shaped_references: bool = False,
    reduce_group=None,
) -> torch.Tensor:
    """Normalize row scores against one reference per logical rollout.

    Shaped ``normalization_rewards``, when supplied, override raw references.
    Explicit references bypass row-length penalties; all scores share the
    actor's bias, scaling and clipping. Missing references require equal rows.
    """
    scores = ((row_rewards + reward_bias) * reward_scaling).clamp(
        min=-reward_clip, max=reward_clip
    )
    if norm.mean_level is None and norm.std_level is None:
        return scores.float()
    layout = resolve_logical_rollout_rewards(row_rewards.to(scores.dtype), meta)
    reference = layout.references
    member = layout.row_to_rollout
    if normalization_rewards is not None:
        if not isinstance(normalization_rewards, torch.Tensor):
            raise TypeError("normalization_rewards must be a tensor")
        if (
            normalization_rewards.shape != reference.shape
            or normalization_rewards.device != row_rewards.device
        ):
            raise ValueError(
                "normalization_rewards must match the logical rollout count and reward device"
            )
        if not torch.is_floating_point(normalization_rewards):
            raise TypeError("normalization_rewards must be floating-point")
        torch._assert_async(
            torch.all(torch.isfinite(normalization_rewards)),
            "normalization_rewards must be finite",
        )
        reference = normalization_rewards
        invalid_reference = torch.zeros((), dtype=torch.bool, device=row_rewards.device)
    else:
        equal_rows = row_rewards == reference[member]
        if unpenalized_rewards is not None:
            equal_rows &= (
                unpenalized_rewards == unpenalized_rewards[layout.first_rows][member]
            )
        invalid_reference = torch.any(~layout.explicit[member] & ~equal_rows)
        if require_shaped_references:
            invalid_reference |= layout.explicit.any()
    if dist.is_initialized() and (
        norm.mean_level == "batch" or norm.std_level == "batch"
    ):
        dist.all_reduce(invalid_reference, op=dist.ReduceOp.MAX, group=reduce_group)
    torch._assert_async(
        ~invalid_reference,
        "Split rollout row rewards differ; supply an explicit rollout_reward "
        "for reward normalization. Custom outcome shaping of explicit references "
        "requires normalization_rewards.",
    )
    reference = ((reference + reward_bias) * reward_scaling).clamp(
        min=-reward_clip, max=reward_clip
    )
    mean, scale = norm.affine_parameters(
        reference,
        group_sizes=meta.logical_group_sizes,
        reduce_group=reduce_group,
    )
    if norm.std_level is not None:
        # affine_parameters includes epsilon in the divisor.
        scale = torch.where(scale <= 2 * norm.eps, 1.0, scale)
    return ((scores - mean[member]) / scale[member]).float()


class Normalization:
    """
    Adaptive normalization with different levels.

    Supports independent specification of normalization level for mean and std:
    - "batch": normalize across entire batch (with optional all_reduce in distributed setting)
    - "group": normalize within fixed-size groups
    - None: no centering or no std scaling
    """

    def __init__(self, config: NormConfig):
        self.mean_level = config.mean_level
        self.mean_leave1out = config.mean_leave1out
        self.std_level = config.std_level
        self.std_unbiased = config.std_unbiased
        self.group_size = config.group_size
        self.eps = config.eps

    def _build_group_slices(
        self, bs: int, group_sizes: list[int] | None
    ) -> list[slice]:
        """Build slices for group-level normalization.

        When ``group_sizes`` (e.g. ``[8, 7, 8, ...]``) is provided it gives
        the actual sample count of each trajectory group, handling variable-size
        groups that arise when some rollout samples fail / are filtered. A fixed
        ``group_size`` slice would otherwise straddle two groups, or leave a tail
        of sequences whose std stays 0 → advantage blows up to (reward-mean)/eps.
        When *None*, fall back to fixed-``group_size`` slicing.
        """
        if group_sizes is not None:
            if any(sz <= 0 for sz in group_sizes):
                raise ValueError(f"group_sizes must be all positive, got {group_sizes}")
            if sum(group_sizes) != bs:
                raise ValueError(
                    f"group_sizes sum ({sum(group_sizes)}) must equal "
                    f"batch size ({bs}), got {group_sizes}"
                )
            slices: list[slice] = []
            offset = 0
            for sz in group_sizes:
                slices.append(slice(offset, offset + sz))
                offset += sz
            return slices
        return [
            slice(i * self.group_size, (i + 1) * self.group_size)
            for i in range(bs // self.group_size)
        ]

    @torch.no_grad()
    def __call__(
        self,
        x: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
        high_precision: bool = True,
        reduce_group=None,
        group_sizes: list[int] | None = None,
        group_member_counts: list[int] | None = None,
    ) -> torch.Tensor:
        if loss_mask is not None:
            has_valid = (loss_mask > 0).any().to(torch.int32)
            if dist.is_initialized() and (
                self.mean_level == "batch" or self.std_level == "batch"
            ):
                dist.all_reduce(has_valid, op=dist.ReduceOp.MAX, group=reduce_group)
            if has_valid.item() == 0:
                return x.float()
        mean, scale = self.affine_parameters(
            x,
            loss_mask,
            high_precision,
            reduce_group,
            group_sizes,
            group_member_counts,
        )
        if loss_mask is not None:
            centered = torch.where(loss_mask > 0, x - mean, 0.0) * loss_mask
        else:
            centered = x - mean
        return (centered / scale).float()

    @torch.no_grad()
    def affine_parameters(
        self,
        x: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
        high_precision: bool = True,
        reduce_group=None,
        group_sizes: list[int] | None = None,
        group_member_counts: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the baseline and divisor, retaining masked token statistics.

        Logical member counts only select singleton fallbacks; they do not
        change the token weights used for advantage normalization.
        """
        bs = x.size(0)
        eps = self.eps

        # Pre-compute group slices once (variable-size groups via group_sizes).
        group_slices = None
        if self.mean_level == "group" or self.std_level == "group":
            group_slices = self._build_group_slices(bs, group_sizes)
            if group_member_counts is not None and (
                len(group_member_counts) != len(group_slices)
                or any(count < 1 for count in group_member_counts)
            ):
                raise ValueError("group_member_counts must match the prompt groups")

        # Step 1: Compute mean
        if self.mean_level == "batch":
            mean = self._compute_mean(
                x,
                loss_mask,
                high_precision=high_precision,
                leave_one_out=self.mean_leave1out,
                all_reduce=True,
                reduce_group=reduce_group,
            )
            mean = mean.expand_as(x)
        elif self.mean_level == "group":
            mean = torch.zeros_like(x)
            for i, s in enumerate(group_slices):
                xx = x[s]
                m = loss_mask[s] if loss_mask is not None else None
                group_sz = (
                    group_member_counts[i]
                    if group_member_counts is not None
                    else s.stop - s.start
                )

                # A singleton group has no peer to leave out. Use itself as the
                # baseline so leave-one-out normalization outputs zero instead
                # of passing the raw reward/advantage through.
                if group_sz == 1 and self.mean_leave1out:
                    group_mean = xx.to(
                        torch.float64 if high_precision else torch.float32
                    )
                else:
                    group_mean = self._compute_mean(
                        xx,
                        m,
                        high_precision=high_precision,
                        leave_one_out=self.mean_leave1out,
                        all_reduce=False,
                        reduce_group=None,
                    )
                mean[s] = group_mean.expand_as(xx)
        else:  # mean_level == "none"
            mean = torch.zeros_like(x)

        # Step 2: Compute std
        if self.std_level == "batch":
            std = self._compute_std(
                x,
                loss_mask,
                mean,
                unbiased=self.std_unbiased,
                high_precision=high_precision,
                all_reduce=True,
                reduce_group=reduce_group,
            )
            std = std.expand_as(x)
        elif self.std_level == "group":
            std = torch.zeros_like(x)
            for i, s in enumerate(group_slices):
                xx = x[s]
                m = loss_mask[s] if loss_mask is not None else None
                group_mean_slice = mean[s]  # already computed and expanded
                group_sz = (
                    group_member_counts[i]
                    if group_member_counts is not None
                    else s.stop - s.start
                )

                # Special case: with group_size=1 and std_unbiased=True, std should be 1 for numerical stability
                if group_sz == 1 and self.std_unbiased:
                    dtype = torch.float64 if high_precision else torch.float32
                    group_std = torch.ones(
                        (1, *xx.shape[1:]), dtype=dtype, device=xx.device
                    )
                else:
                    group_std = self._compute_std(
                        xx,
                        m,
                        group_mean_slice,
                        unbiased=self.std_unbiased,
                        high_precision=high_precision,
                        all_reduce=False,
                        reduce_group=reduce_group,
                    )
                std[s] = group_std.expand_as(xx)
        else:
            std = torch.ones_like(x)
            eps = 0.0

        return mean, std + eps

    @staticmethod
    def _compute_mean(
        x: torch.Tensor,
        mask: torch.Tensor | None,
        high_precision: bool,
        leave_one_out: bool,
        all_reduce: bool,
        reduce_group,
    ) -> torch.Tensor:
        """Compute mean only, using masked_normalization internals."""
        dtype = torch.float64 if high_precision else torch.float32
        x = x.to(dtype)
        dim = tuple(range(len(x.shape)))

        if mask is None:
            factor = torch.tensor(
                np.prod([x.shape[d] for d in dim]), dtype=dtype, device=x.device
            )
            x_masked = x
            x_sum = x.sum(dim=dim, keepdim=True)
        else:
            mask = mask.to(dtype)
            x_masked = torch.where(mask > 0, x, 0.0) * mask
            factor = mask.sum(dim, keepdim=True)
            x_sum = x_masked.sum(dim=dim, keepdim=True)

        if dist.is_initialized() and all_reduce:
            dist.all_reduce(factor, op=dist.ReduceOp.SUM, group=reduce_group)
            dist.all_reduce(x_sum, op=dist.ReduceOp.SUM, group=reduce_group)

        if leave_one_out:
            if factor.item() <= 1:
                return torch.zeros_like(x_sum)
            # For leave-one-out, we need to compute mean excluding each element individually
            # This requires broadcasting: (total_sum - each_element) / (count - 1)
            if mask is None:
                # Broadcast x_sum to original shape and subtract each element
                x_sum_broadcast = x_sum.expand_as(x)
                leave_one_out_sum = x_sum_broadcast - x
                return leave_one_out_sum / (factor - 1)
            else:
                # For masked case, only subtract where mask is 1
                x_sum_broadcast = x_sum.expand_as(x)
                leave_one_out_sum = x_sum_broadcast - x_masked
                # Only compute leave-one-out where mask is 1, elsewhere return global mean
                regular_mean = x_sum / factor
                leave_one_out_mean = leave_one_out_sum / torch.clamp(
                    factor - mask, min=1.0
                )
                return torch.where(
                    mask > 0, leave_one_out_mean, regular_mean.expand_as(x)
                )

        if factor.item() == 0:
            return torch.zeros_like(x_sum)
        return x_sum / factor

    @staticmethod
    def _compute_std(
        x: torch.Tensor,
        mask: torch.Tensor | None,
        mean: torch.Tensor,
        unbiased: bool,
        high_precision: bool,
        all_reduce: bool,
        reduce_group,
    ) -> torch.Tensor:
        """Compute std only, given precomputed mean."""
        dtype = torch.float64 if high_precision else torch.float32
        x = x.to(dtype)
        mean = mean.to(dtype)
        dim = tuple(range(len(x.shape)))

        if mask is None:
            factor = torch.tensor(
                np.prod([x.shape[d] for d in dim]), dtype=dtype, device=x.device
            )
            x_centered = x - mean
            x_sum_sq = (x_centered**2).sum(dim=dim, keepdim=True)
        else:
            mask = mask.to(dtype)
            factor = mask.sum(dim, keepdim=True)
            x_centered = torch.where(mask > 0, x - mean, 0.0) * mask
            x_sum_sq = (x_centered**2).sum(dim=dim, keepdim=True)

        if dist.is_initialized() and all_reduce:
            dist.all_reduce(factor, op=dist.ReduceOp.SUM, group=reduce_group)
            dist.all_reduce(x_sum_sq, op=dist.ReduceOp.SUM, group=reduce_group)

        if unbiased:
            if factor.item() <= 1:
                return torch.ones_like(x_sum_sq)
            return (x_sum_sq / (factor - 1)).sqrt()

        if factor.item() == 0:
            return torch.ones_like(x_sum_sq)
        return (x_sum_sq / factor).sqrt()


class KLEstimator:
    """
    KL divergence estimator, supports k1, k2 and k3.
    """

    def __init__(self, kl_estimator: str = "k1", apply_clamp: bool = True):
        self.kl_estimator = kl_estimator
        if kl_estimator not in ["k1", "k2", "k3"]:
            raise ValueError(
                f"Invalid KL estimator: {kl_estimator}. Valid choices: k1, k2, k3"
            )
        self.apply_clamp = apply_clamp

    def __call__(
        self, log_probs: torch.Tensor, log_probs_base: torch.Tensor
    ) -> torch.Tensor:
        return self._compute_approx_kl(
            log_probs, log_probs_base, self.kl_estimator, self.apply_clamp
        )

    # adapted from https://github.com/OpenRLHF/OpenRLHF/blob/main/openrlhf/models/utils.py#L7
    @staticmethod
    def _compute_approx_kl(
        log_probs: torch.Tensor,
        log_probs_base: torch.Tensor,
        kl_estimator: str = "k1",
        apply_clamp: bool = True,
    ) -> torch.Tensor:
        """
        Compute the approximate KL divergence between two distributions.
        Schulman blog: http://joschu.net/blog/kl-approx.html

        Args:
            log_probs: Log probabilities of the new distribution.
            log_probs_base: Log probabilities of the base distribution.
        """

        if kl_estimator == "k1":
            log_ratio = log_probs.float() - log_probs_base.float()

        # The k2 estimator is the non negative kl approximation in
        # http://joschu.net/blog/kl-approx.html
        # The k2_loss is approximately equivalent to the
        # one-step KL divergence penalty with the k1 estimator
        # used in https://arxiv.org/pdf/2310.10505.
        if kl_estimator == "k2":
            log_ratio = log_probs.float() - log_probs_base.float()
            log_ratio = log_ratio**2 / 2.0

        # The k3 estimator is the non negative kl approximation in
        # http://joschu.net/blog/kl-approx.html
        if kl_estimator == "k3":
            log_ratio = log_probs.float() - log_probs_base.float()
            log_ratio = -log_ratio
            log_ratio = log_ratio.exp() - 1 - log_ratio

        if apply_clamp:
            log_ratio = log_ratio.clamp(min=-10, max=10)
        return log_ratio


def make_dummy_eval_item(
    template: dict[str, Any], *, active_attention: bool = False
) -> dict[str, Any]:
    """Create a zero-contribution dummy item matching *template*'s schema.

    Every tensor field is replaced with a minimal all-zeros tensor that
    preserves dtype, device, and all leading dimensions.  Keeping the
    trajectory group dimension is required when distributed ranks synchronize
    their microbatch counts: a padded rank must be able to create as many
    microbatches as a rank holding a real multi-sample trajectory.
    ``attention_mask`` and ``loss_mask`` are normally zero so downstream
    loss/metric code treats the item as contributing nothing.
    ``active_attention=True`` creates one attended token per sequence for
    pipeline evaluation; callers must discard its output.
    """
    from areal.infra.rpc.rtensor import RTensor

    def _minimal_tensor_like(
        tensor: torch.Tensor | RTensor, *, fill_value: int = 0
    ) -> torch.Tensor:
        if isinstance(tensor, RTensor):
            device = torch.device("cpu")
        else:
            device = tensor.device
        shape = (*tensor.shape[:-1], 1) if tensor.ndim > 0 else (1,)
        return torch.full(shape, fill_value, dtype=tensor.dtype, device=device)

    group_size = 1
    attention_mask = template.get("attention_mask")
    if isinstance(attention_mask, (torch.Tensor, RTensor)) and attention_mask.ndim >= 2:
        group_size = attention_mask.shape[0]

    dummy: dict[str, Any] = {}
    for key, value in template.items():
        if key in {"attention_mask", "loss_mask"}:
            if isinstance(value, (torch.Tensor, RTensor)):
                fill_value = int(active_attention and key == "attention_mask")
                dummy[key] = _minimal_tensor_like(value, fill_value=fill_value)
            else:
                dummy[key] = torch.full(
                    (1, 1),
                    int(active_attention and key == "attention_mask"),
                    dtype=torch.bool,
                )
            continue

        if key.startswith("multi_modal_input"):
            dummy[key] = [{} for _ in range(group_size)]
            continue

        if isinstance(value, (torch.Tensor, RTensor)):
            dummy[key] = _minimal_tensor_like(value)
        else:
            dummy[key] = copy.deepcopy(value)

    return dummy
