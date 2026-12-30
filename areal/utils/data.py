# SPDX-License-Identifier: Apache-2.0

# Pad/unpad operations are modified from flash-attention under BSD-3 license.
# Copyright (c) 2023, Tri Dao.

import copy
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from einops import rearrange
from torchdata.stateful_dataloader import StatefulDataLoader

from areal.api.cli_args import MicroBatchSpec, NormConfig
from areal.infra.platforms import current_platform
from areal.utils import logging, seqpack
from areal.utils.math import align
from areal.utils.seqpack import get_allocate_fn

logger = logging.getLogger("DataUtils")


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

    Padding is zero except for `sampler_head_logprobs`, which is filled with
    ``-inf`` so the padded slots carry no sampler probability mass.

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


#: Optional per-row vision keys. Rows without them are treated as text-only
#: rather than as a batching error.
VISION_PAYLOAD_KEYS = ("multi_modal_input", "mm_token_type_ids")


def normalize_vision_keys(
    tensor_dicts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Give every row the same vision keys so a mixed batch can be stacked.

    A batch may legitimately mix trajectories with and without images — some
    tasks carry a screenshot, others are text-only, and a multi-turn agent may
    attach an image partway through an episode. Rows that lack the vision keys
    get empty placeholders: an empty ``multi_modal_input`` entry per sequence
    (which the engines skip when gathering ``pixel_values``) and all-zero
    ``mm_token_type_ids`` (no token is multimodal).

    Returns the input unchanged when every row already agrees, so the common
    homogeneous case costs nothing.
    """
    if not tensor_dicts:
        return tensor_dicts

    needs_fill = {
        key
        for key in VISION_PAYLOAD_KEYS
        if any(key in td for td in tensor_dicts)
        and not all(key in td for td in tensor_dicts)
    }
    if not needs_fill:
        return tensor_dicts

    normalized = []
    for tensor_dict in tensor_dicts:
        if not needs_fill - set(tensor_dict):
            normalized.append(tensor_dict)
            continue
        tensor_dict = dict(tensor_dict)
        if "multi_modal_input" in needs_fill:
            tensor_dict.setdefault(
                "multi_modal_input", [{} for _ in range(get_batch_size(tensor_dict))]
            )
        if "mm_token_type_ids" in needs_fill and "mm_token_type_ids" not in tensor_dict:
            reference = tensor_dict.get("input_ids", tensor_dict.get("attention_mask"))
            if reference is None or reference.ndim != 2:
                raise ValueError(
                    "Cannot synthesize mm_token_type_ids for a text-only row "
                    "without a 2D input_ids or attention_mask to size it from."
                )
            tensor_dict["mm_token_type_ids"] = torch.zeros_like(
                reference, dtype=torch.long
            )
        normalized.append(tensor_dict)
    return normalized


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

    tensor_dicts = normalize_vision_keys(tensor_dicts)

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
            if key == "attention_mask":
                pv = 0.0
            elif key == "sampler_head_logprobs":
                # Only sampler log-probs pad with -inf (exp(-inf) == 0); other keys keep 0.0.
                pv = float("-inf")
            else:
                pv = pad_value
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


# Payloads laid out as [tokens, k]: the sequence dimension is dim 1, so padding
# must be trimmed there instead of on the (narrow) head axis.
_TOKEN_PAYLOAD_KEYS = (
    "routed_experts",
    "sampler_head_ids",
    "sampler_head_logprobs",
)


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
                splits = list(value.split(traj_group_sizes, dim=0))
                if key in _TOKEN_PAYLOAD_KEYS:
                    # Only trim when there is a real token axis to trim; a 2D
                    # [tokens, k] payload must keep its head width intact.
                    if value.ndim >= 3:
                        splits = _unpad_splits(splits, traj_seqlens, seq_dim=1)
                else:
                    splits = _unpad_splits(splits, traj_seqlens)
                for i, s in enumerate(splits):
                    split_result[i][key] = s
            else:
                for i in range(n_trajs):
                    split_result[i][key] = copy.deepcopy(value)
        return split_result
    return result


@dataclass
class TrajBatchMeta:
    """Metadata for reversing concat_batch: traj counts, group sizes, seqlens."""

    n_trajs: int
    traj_group_sizes: list[int]
    traj_seqlens: list[int]
    rollout_rewards: list[list[float | None] | None] = field(default_factory=list)


def concat_batch(
    data: list[dict[str, Any]],
) -> tuple[dict[str, Any], "TrajBatchMeta"]:
    """Concat list[dict] trajectories into a single batched dict with metadata."""
    assert isinstance(data, list) and all(isinstance(d, dict) for d in data), (
        f"Expected list[dict], got {type(data)}"
    )
    traj_group_sizes = [get_batch_size(d) for d in data]
    rollout_rewards = [d.get("rollout_rewards") for d in data]
    for rewards, rows in zip(rollout_rewards, traj_group_sizes):
        if rewards is not None:
            if not isinstance(rewards, list) or len(rewards) != rows:
                raise ValueError("rollout_rewards must contain one reference per row")
            if any(
                r is not None and (type(r) not in (int, float) or not math.isfinite(r))
                for r in rewards
            ):
                raise ValueError("rollout_reward must be finite")
    traj_seqlens = [d["attention_mask"].shape[-1] for d in data]
    meta = TrajBatchMeta(
        n_trajs=len(data),
        traj_group_sizes=traj_group_sizes,
        traj_seqlens=traj_seqlens,
        rollout_rewards=rollout_rewards,
    )
    tensors = [{k: v for k, v in d.items() if k != "rollout_rewards"} for d in data]
    return concat_padded_tensors(tensors), meta


def split_batch(
    result: Any,
    meta: TrajBatchMeta,
) -> list[Any] | None:
    """Inverse of concat_batch: split batched result back into per-trajectory list."""
    split = split_and_unpad_tensor(
        result, meta.n_trajs, meta.traj_group_sizes, meta.traj_seqlens
    )
    if isinstance(result, dict):
        for item, rewards in zip(split, meta.rollout_rewards):
            if rewards is not None:
                item["rollout_rewards"] = rewards
    return split


def batched_call(
    fn: Callable[[dict[str, Any]], Any],
    data: list[dict[str, Any]],
    *,
    unpack: bool = True,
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
    """
    batched, meta = concat_batch(data)
    result = fn(batched)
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


def allocate_balanced_mbs(mb_spec: MicroBatchSpec, lens: list[int]) -> list[list[int]]:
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
    allocate_fn = get_allocate_fn(getattr(mb_spec, "packing_algorithm", "ffd"))
    group_indices = allocate_fn(
        lens,
        mb_spec.max_tokens_per_mb,
        min_groups=mb_spec.n_mbs,
        n_groups_divisor=mb_spec.n_mbs_divisor,
    )
    group_indices = sorted([sorted(g) for g in group_indices])
    return group_indices


def allocate_balanced_mbs_synced(
    mb_spec: MicroBatchSpec,
    lens: list[int],
    group: dist.ProcessGroup | None = None,
) -> list[list[int]]:
    group_indices = allocate_balanced_mbs(mb_spec, lens)
    if not dist.is_initialized():
        return group_indices
    all_n_mbs = all_gather_int(len(group_indices), group=group)
    if all(mbs == len(group_indices) for mbs in all_n_mbs):
        return group_indices
    return allocate_balanced_mbs_synced(
        MicroBatchSpec.new(mb_spec, n_mbs=max(all_n_mbs)), lens, group=group
    )


def split_training_batch_into_microbatches(
    data: dict[str, Any],
    n_mbs: int,
    group: dist.ProcessGroup | None = None,
) -> list[dict[str, Any]]:
    """Split rows into common optimizer steps backed by real data on every rank.

    Unlike transport padding, capping the step count by the smallest DP shard
    needs no extra model forwards. Loss preparation uses the realized schedule
    length. Prepared trajectory/prompt modes retain full-update coefficients
    when the step count is capped.
    """
    if n_mbs < 1:
        raise ValueError(f"n_mbs must be positive, got {n_mbs}")
    batch_size = get_batch_size(data)
    if dist.is_initialized():
        device = (
            "cpu"
            if dist.get_backend(group) == "gloo"
            else current_platform.current_device()
        )
        minimum_rows = torch.tensor(batch_size, dtype=torch.int64, device=device)
        dist.all_reduce(minimum_rows, op=dist.ReduceOp.MIN, group=group)
        batch_size = int(minimum_rows.cpu())
    if batch_size < 1:
        raise ValueError("Cannot split an empty training batch")
    effective_n_mbs = min(n_mbs, batch_size)
    if effective_n_mbs < n_mbs:
        logger.warning(
            "Reducing PPO minibatches from %d to %d to keep real rows on every DP rank",
            n_mbs,
            effective_n_mbs,
        )
    return split_padded_tensor_dict_into_mb_list(
        data, MicroBatchSpec(n_mbs=effective_n_mbs), group=group
    ).mbs


def all_gather_int(value: int, group):
    world_size = dist.get_world_size(group=group)
    x = torch.tensor(
        [value], dtype=torch.int64, device=current_platform.current_device()
    )
    out = [torch.empty_like(x) for _ in range(world_size)]
    dist.all_gather(out, x, group=group)
    return [int(t.item()) for t in out]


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

    total_length = int(cu_seqlens[-1].item())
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
            packed_tensor = torch.empty(
                (total_length, *value.shape[2:]), dtype=value.dtype, device=value.device
            )
            # Fill the packed tensor with values from the original tensor
            for i in range(bs):
                start = cu_seqlens[i].item()
                end = cu_seqlens[i + 1].item()
                packed_tensor[start:end] = value[i][: end - start]
            packed_data[key] = packed_tensor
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


def _remember_cu_seqlens_host(
    cu: torch.Tensor | None,
    host: list[int] | None = None,
) -> None:
    """Cache a host-side copy of ``cu_seqlens`` for MindSpeed GDN kernels."""
    if cu is None or not torch.is_tensor(cu):
        return
    try:
        from areal.engine.megatron_utils.mindspeed_gdn_patch import remember_cu_seqlens
    except ImportError:
        return
    remember_cu_seqlens(cu, host=host)


def _move_tensor_container_remembering_cu_seqlens(container, *args, **kwargs):
    """``tensor_container_to`` that re-registers ``cu_seqlens`` after ``.to()``."""
    if not isinstance(container, dict):
        return tensor_container_to(container, *args, **kwargs)
    cu = container.get("cu_seqlens")
    if not torch.is_tensor(cu):
        return tensor_container_to(container, *args, **kwargs)
    try:
        from areal.engine.megatron_utils.mindspeed_gdn_patch import (
            cu_seqlens_host_list,
            remember_cu_seqlens,
        )
    except ImportError:
        return tensor_container_to(container, *args, **kwargs)
    host = cu_seqlens_host_list(cu)
    moved = tensor_container_to(container, *args, **kwargs)
    moved_cu = moved.get("cu_seqlens") if isinstance(moved, dict) else None
    if torch.is_tensor(moved_cu):
        remember_cu_seqlens(moved_cu, host=host)
    return moved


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

    if isinstance(d, list) or isinstance(d, tuple):
        return [tensor_container_to(v, *args, **kwargs) for v in d]

    if isinstance(d, dict):
        new_dict = {}
        for key, value in d.items():
            if isinstance(value, dict) or isinstance(value, list):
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
        mbs = [
            _move_tensor_container_remembering_cu_seqlens(mb, *args, **kwargs)
            for mb in self.mbs
        ]
        data = _move_tensor_container_remembering_cu_seqlens(self.data, *args, **kwargs)
        padded_mbs = None
        if self.padded_mbs is not None:
            padded_mbs = [
                _move_tensor_container_remembering_cu_seqlens(mb, *args, **kwargs)
                for mb in self.padded_mbs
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
        )


DEFAULT_MAX_TOKENS_PER_MB = int(1e12)


def split_padded_tensor_dict_into_mb_list(
    data: dict[str, Any],
    mb_spec: MicroBatchSpec,
    group: dist.ProcessGroup | None = None,
) -> MicroBatchList:
    """Split a padded dict of tensors into micro-batches based on the attention mask.

    Args:
        data (Dict): Dictionary containing padded tensors.
        mb_spec (MicroBatchSpec): Specification for micro-batch splitting.
        group (Optional[dist.ProcessGroup]): Process group for distributed synchronization.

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
    bs = data["attention_mask"].shape[0]
    if bs % granularity != 0:
        raise RuntimeError(f"Batch size {bs} cannot divide granularity {granularity}.")
    max_seqlen = data["attention_mask"].shape[1]
    seq_lens = data["attention_mask"].sum(1).long().cpu().numpy().tolist()
    input_lens = (
        data["attention_mask"]
        .view(bs // granularity, granularity, -1)
        .sum(dim=(1, 2))
        .long()
        .cpu()
        .numpy()
    )

    # check for multimodal input data
    multimodal_keys = {key for key in data if is_multi_modal_key(key)}

    # check tensor shape, split only 1d tensors with length "total_lens"
    to_split = {}
    not_to_split = {}
    for key, value in data.items():
        if key in multimodal_keys:
            continue
        if (
            key == "position_ids"
            or (torch.is_tensor(value) and value.numel() == bs * max_seqlen)
            or (
                # Also split 3D [bs, max_seqlen, k] sampler tensors so packing yields
                # [total_tokens, k]; ndim >= 3 avoids matching 2D [bs, seq] tensors.
                torch.is_tensor(value)
                and value.ndim >= 3
                and value.shape[0] == bs
                and value.shape[1] == max_seqlen
            )
        ):
            # NOTE: qwen2.5-vl position_ids.numel() == bs * max_seqlen * 3
            to_split[key] = value
        else:
            not_to_split[key] = value

    # split
    group_indices = allocate_balanced_mbs_synced(mb_spec, input_lens, group=group)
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
    for i, (mb, lens) in enumerate(zip(mbs, splitted_lens)):
        results.append({**mb, **not_to_split})

    return MicroBatchList(
        data=data,
        mb_spec=mb_spec,
        mbs=results,
        forward_indices=forward_indices,
        backward_indices=backward_indices.tolist(),
        group_lens=group_lens,
    )


N_TOKENS_PER_PAGE = 256


def pad_packed_tensor_dict(
    data: dict[str, Any],
    pad_to_length: int,
    pad_value: float = 0.0,
    seq_align_to: int | None = None,
) -> tuple[dict[str, Any], int, torch.Tensor, int]:
    """Pad a packed dict of tensors to a specified length.
    This function assumes that the input data contains "cu_seqlens" and "max_seqlen" key,
    and all other tensors of shape [total_length, ] will be padded to `pad_to_length`.
    This function will pad a new sequence filled with `pad_value` to the end of each tensor,
    and update the "cu_seqlens" and "max_seqlen" keys accordingly.

    Args:
        data (Dict): Dictionary containing tensors to be packed.
        pad_to_length (int): The length to pad the tensors to. All tensors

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
    # First pad sequences
    sequence_padded_data = {}
    align_to_length = None
    if seq_align_to is not None:
        input_lens = cu_seqlens[1:] - cu_seqlens[:-1]
        batch_size = input_lens.shape[0]
        # Align sequences to an integer multiple of seq_align_to
        pad_size = (-input_lens) % seq_align_to
        input_lens_padded = input_lens + pad_size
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
            elif key in ("sampler_head_ids", "sampler_head_logprobs"):
                fill = float("-inf") if key == "sampler_head_logprobs" else 0
                new_value = value.new_full((padded_shape[0], *value.shape[1:]), fill)
                for i in range(batch_size):
                    new_start = cu_seqlens_padded[i]
                    old_start, old_end = cu_seqlens[i], cu_seqlens[i + 1]
                    new_value[new_start : new_start + (old_end - old_start)] = value[
                        old_start:old_end
                    ]
                sequence_padded_data[key] = new_value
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
        # ensure pad_to_length is a integer multiple of both seq_align_to and N_TOKENS_PER_PAGE
        lcm = np.lcm(seq_align_to, N_TOKENS_PER_PAGE).item()
        pad_to_length = (pad_to_length + lcm - 1) // lcm * lcm

        cu_seqlens = data["cu_seqlens"]
        max_seqlen = data["max_seqlen"]
        total_length = data["cu_seqlens"][-1].item()
        if pad_to_length < total_length:
            # NOTE: In some occasion where sequence lengths, sequence padding will make total length
            # exceed expected `pad_to_length`. This happens more often when sequence lengths are small.
            # In this case, we increase pad_to_length.
            pad_to_length = (total_length + lcm - 1) // lcm * lcm

    # Pad batch
    pad_length = pad_to_length - total_length
    if pad_length < 0:
        raise ValueError(
            f"pad_to_length {pad_to_length} is smaller than total length {total_length}."
        )
    elif pad_length == 0:
        _remember_cu_seqlens_host(data["cu_seqlens"])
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
        elif key in ("sampler_head_ids", "sampler_head_logprobs"):
            fill = float("-inf") if key == "sampler_head_logprobs" else 0
            pad = value.new_full((pad_length, *value.shape[1:]), fill)
            padded_data[key] = torch.cat([value, pad], dim=0)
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
        elif torch.is_tensor(value) and value.numel() == total_length:
            # Pad the tensor to the new total length
            padded_tensor = torch.nn.functional.pad(
                value, (0, pad_length), value=pad_value
            )
            padded_data[key] = padded_tensor
        else:
            padded_data[key] = value
    _remember_cu_seqlens_host(padded_data["cu_seqlens"])
    return (
        padded_data,
        pad_length,
        old_cu_seqlens,
        align_to_length,
    )


def pad_mb_list(
    mb_list: MicroBatchList,
    pad_value: float = 0.0,
    pad_to_maximum: bool = False,
    batch_align_to: int | None = None,
    seq_align_to: int | None = None,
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

    Returns:
        MicroBatchList: The padded micro-batch list.
    """
    padded_mb_inputs, pad_lengths = [], []
    pad_to_lengths = []
    old_cu_seqlens_list = []
    align_to_lengths = []
    if pad_to_maximum and (
        mb_list.mb_spec.max_tokens_per_mb is None
        or mb_list.mb_spec.max_tokens_per_mb == DEFAULT_MAX_TOKENS_PER_MB
    ):
        logger.warning(
            "Unable to pad to maximum because max_tokens_per_mb is not properly set."
        )
        pad_to_maximum = False
    for mb, length in zip(mb_list.mbs, mb_list.group_lens):
        if pad_to_maximum and mb_list.mb_spec.max_tokens_per_mb is not None:
            pad_to_length = mb_list.mb_spec.max_tokens_per_mb
        else:
            # NOTE: GPU page size is 2MB
            # Take hidden size 4096 with bf16 dtype as an example,
            # the batch size of a page is 256
            pad_to_length = align(length, N_TOKENS_PER_PAGE)
            if batch_align_to is not None:
                pad_to_length = align(pad_to_length, batch_align_to)
        padded_mb, pad_len, old_cu_seqlens, align_to_length = pad_packed_tensor_dict(
            mb,
            pad_to_length,
            pad_value=pad_value,
            seq_align_to=seq_align_to,
        )
        padded_mb_inputs.append(padded_mb)
        pad_lengths.append(pad_len)
        pad_to_lengths.append(pad_to_length)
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


def broadcast_tensor_container(data, src_rank=0, group=None):
    if dist.get_rank() != src_rank:
        metadata = [None]
        dist.broadcast_object_list(metadata, src=src_rank, group=group)
        data_type, info = metadata[0]
        if data_type == "none":
            return None
        if data_type == "tensor":
            return broadcast_tensor(data, src_rank=src_rank, group=group)
        elif data_type == "list":
            length = info
            return [
                broadcast_tensor_container(None, src_rank=src_rank, group=group)
                for _ in range(length)
            ]
        elif data_type == "dict":
            keys = info
            return {
                k: broadcast_tensor_container(None, src_rank=src_rank, group=group)
                for k in keys
            }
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
            metadata = [("tensor", None)]
            dist.broadcast_object_list(metadata, src=src_rank, group=group)
            return broadcast_tensor(data, src_rank=src_rank, group=group)
        elif isinstance(data, list):
            metadata = [("list", len(data))]
            dist.broadcast_object_list(metadata, src=src_rank, group=group)
            return [
                broadcast_tensor_container(d, src_rank=src_rank, group=group)
                for d in data
            ]
        elif isinstance(data, dict):
            metadata = [("dict", list(data.keys()))]
            dist.broadcast_object_list(metadata, src=src_rank, group=group)
            return {
                k: broadcast_tensor_container(v, src_rank=src_rank, group=group)
                for k, v in data.items()
            }
        else:
            metadata = [("object", None)]
            dist.broadcast_object_list(metadata, src=src_rank, group=group)
            to_broadcast = [data]
            dist.broadcast_object_list(to_broadcast, src=src_rank, group=group)
            return to_broadcast[0]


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
        ]
        if mb_list
        else [None for _ in range(7)]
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
    )


def cycle_dataloader(dataloader: StatefulDataLoader, num_cycles: int = -1):
    """Cycle through a dataloader indefinitely."""
    epoch = 0
    while True:
        if hasattr(dataloader, "sampler") and hasattr(dataloader.sampler, "set_epoch"):
            dataloader.sampler.set_epoch(epoch)
        yield from dataloader
        epoch += 1
        if num_cycles > 0 and epoch >= num_cycles:
            break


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
    traj_starts: torch.Tensor | None = None,
    reduce_group=None,
) -> torch.Tensor:
    """Normalize row scores against one reference per logical rollout.

    Shaped ``normalization_rewards``, when supplied, override raw references.
    ``traj_starts`` defines membership; references remain row-aligned in metadata.
    Explicit references bypass row-length penalties; all scores share the
    actor's bias, scaling and clipping. Missing references require equal rows
    or shared unpenalized rewards for split trajectories.
    """
    scores = ((row_rewards + reward_bias) * reward_scaling).clamp(
        min=-reward_clip, max=reward_clip
    )
    if norm.mean_level is None and norm.std_level is None:
        return scores.float()
    if row_rewards.ndim != 1:
        raise ValueError("row_rewards must contain one value per row")
    if traj_starts is None:
        traj_starts = torch.ones_like(row_rewards, dtype=torch.int64)
    traj_starts = traj_starts.reshape(-1)
    if traj_starts.shape != row_rewards.shape:
        raise ValueError("traj_starts must match row_rewards")
    if traj_starts[0] == 0:
        raise ValueError("the first row must begin a trajectory")
    starts = traj_starts.nonzero(as_tuple=True)[0]
    member = traj_starts.long().cumsum(0) - 1
    repeats = torch.cat((starts[1:], starts.new_tensor([row_rewards.numel()]))) - starts
    group_sizes = meta.traj_group_sizes
    group_slices = norm._build_group_slices(row_rewards.numel(), group_sizes)
    boundaries = torch.tensor(
        [s.start for s in group_slices] + [row_rewards.numel()],
        dtype=torch.long,
        device=starts.device,
    )
    if not torch.all(traj_starts[boundaries[:-1]] != 0):
        raise ValueError("the first row of each group must begin a trajectory")
    group_sizes = torch.searchsorted(starts, boundaries).diff().cpu().tolist()
    explicit: list[float | None] = []
    groups = meta.rollout_rewards
    for group, rows in zip(groups, meta.traj_group_sizes):
        explicit.extend(group if group is not None else [None] * rows)
    supplied = torch.tensor(
        [r is not None for r in explicit], device=row_rewards.device, dtype=torch.bool
    )[starts]
    row_reference = scores.new_tensor([r if r is not None else 0.0 for r in explicit])
    reference = torch.where(supplied, row_reference[starts], row_rewards[starts])
    # Retain the existing reference policy for rows without an explicit outcome.
    original = row_rewards if unpenalized_rewards is None else unpenalized_rewards
    if unpenalized_rewards is not None:
        reference = torch.where(
            ~supplied & (repeats > 1), unpenalized_rewards[starts], reference
        )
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
        original_scores = ((original + reward_bias) * reward_scaling).clamp(
            min=-reward_clip, max=reward_clip
        )
        equal_rows = original_scores == original_scores[starts][member]
        invalid_reference = torch.any(~supplied[member] & ~equal_rows)
        row_reference = ((row_reference + reward_bias) * reward_scaling).clamp(
            min=-reward_clip, max=reward_clip
        )
        invalid_reference |= torch.any(~torch.isfinite(row_reference))
        if require_shaped_references:
            invalid_reference |= supplied.any()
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
        group_sizes=group_sizes,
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
    - "group": normalize within groups (explicit sizes or fixed-size fallback)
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
            slice(start, min(start + self.group_size, bs))
            for start in range(0, bs, self.group_size)
        ]

    @torch.no_grad()
    def __call__(
        self,
        x: torch.Tensor,
        loss_mask: torch.Tensor | None = None,
        high_precision: bool = True,
        reduce_group=None,
        traj_starts: torch.Tensor | None = None,
        group_sizes: list[int] | None = None,
        unpenalized_rewards: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Normalize row values while preserving their trajectory references.

        ``group_sizes`` counts rows in each prompt. ``unpenalized_rewards``
        supplies shared pre-penalty row rewards for split trajectories; singleton
        trajectories retain their ordinary penalized-reward statistics.
        """
        if traj_starts is not None:
            return self._normalize_per_trajectory(
                x,
                traj_starts,
                high_precision=high_precision,
                reduce_group=reduce_group,
                group_sizes=group_sizes,
                unpenalized_rewards=unpenalized_rewards,
            )
        if loss_mask is not None:
            # All DP peers must agree before skipping batch collectives.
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the baseline and divisor, retaining masked token statistics."""
        bs = x.size(0)
        eps = self.eps

        group_slices = (
            self._build_group_slices(bs, group_sizes)
            if self.mean_level == "group" or self.std_level == "group"
            else []
        )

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
            for s in group_slices:
                xx = x[s]
                m = loss_mask[s] if loss_mask is not None else None
                group_size = (
                    self.group_size if group_sizes is None else s.stop - s.start
                )

                # Special case: with group_size=1 and leave_one_out=True, mean should be 0
                if group_size == 1 and self.mean_leave1out:
                    dtype = torch.float64 if high_precision else torch.float32
                    group_mean = torch.zeros(
                        (1, *xx.shape[1:]), dtype=dtype, device=xx.device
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
            for s in group_slices:
                xx = x[s]
                m = loss_mask[s] if loss_mask is not None else None
                group_mean_slice = mean[s]  # already computed and expanded
                group_size = (
                    self.group_size if group_sizes is None else s.stop - s.start
                )

                # Special case: with group_size=1 and std_unbiased=True, std should be 1 for numerical stability
                if group_size == 1 and self.std_unbiased:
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

    @torch.no_grad()
    def _normalize_per_trajectory(
        self,
        x: torch.Tensor,
        traj_starts: torch.Tensor,
        high_precision: bool = True,
        reduce_group=None,
        group_sizes: list[int] | None = None,
        unpenalized_rewards: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute logical reward statistics, then transform each row separately.

        Split trajectories share an outcome reward before row-length penalties.
        Use that reward as their reference, so a penalty on any branch neither
        disappears nor changes the reference according to which row comes first.
        Single-row trajectories keep their existing penalized-reward reference.
        """
        if x.ndim != 1:
            raise ValueError(
                "traj_starts expects one value per row, i.e. a 1D tensor, "
                f"got shape {tuple(x.shape)}"
            )
        traj_starts = traj_starts.reshape(-1)
        if traj_starts.shape[0] != x.shape[0]:
            raise ValueError(
                f"traj_starts has {traj_starts.shape[0]} entries but x has "
                f"{x.shape[0]} rows; they must match one-to-one"
            )
        if traj_starts[0] == 0:
            raise ValueError(
                "the first row must begin a trajectory, but traj_starts[0] is 0"
            )
        # cumsum turns the start markers into a trajectory index per row:
        # starts [1,1,1,0,0,1] -> [0,1,2,2,2,3]
        row_to_traj = traj_starts.long().cumsum(0) - 1
        first_rows = traj_starts.nonzero(as_tuple=True)[0]
        if group_sizes is not None:
            group_slices = self._build_group_slices(x.size(0), group_sizes)
            boundaries = torch.tensor(
                [s.start for s in group_slices] + [x.size(0)],
                dtype=torch.long,
                device=first_rows.device,
            )
            if not torch.all(traj_starts[boundaries[:-1]] != 0):
                raise ValueError("the first row of each group must begin a trajectory")
            # Count trajectories within each original prompt, not fixed-size
            # windows over the concatenated trajectory rewards.
            group_sizes = (
                torch.searchsorted(first_rows, boundaries).diff().cpu().tolist()
            )
        if self.mean_level is None and self.std_level is None:
            return x.float()
        reference = x[first_rows]
        original = x if unpenalized_rewards is None else unpenalized_rewards
        invalid_reference = torch.any(original != original[first_rows][row_to_traj])
        if dist.is_initialized() and (
            self.mean_level == "batch" or self.std_level == "batch"
        ):
            dist.all_reduce(invalid_reference, op=dist.ReduceOp.MAX, group=reduce_group)
        torch._assert_async(
            ~invalid_reference,
            "Split trajectory row rewards differ; supply shared unpenalized_rewards "
            "for reward normalization.",
        )
        if unpenalized_rewards is not None:
            row_counts = (
                torch.cat((first_rows[1:], first_rows.new_tensor([x.numel()])))
                - first_rows
            )
            reference = torch.where(row_counts > 1, original[first_rows], reference)
        mean, scale = self.affine_parameters(
            reference,
            high_precision=high_precision,
            reduce_group=reduce_group,
            group_sizes=group_sizes,
        )
        if self.std_level is not None and unpenalized_rewards is not None:
            adjusted = torch.zeros_like(reference, dtype=torch.int64)
            adjusted.scatter_add_(
                0, row_to_traj, (x != reference[row_to_traj]).to(torch.int64)
            )
            # affine_parameters includes epsilon in the divisor. Only split
            # references can differ from row scores; retain ordinary singleton
            # and unmodified-row behavior when the reference variance is tiny.
            scale = torch.where((scale <= 2 * self.eps) & (adjusted > 0), 1.0, scale)
        return ((x - mean[row_to_traj]) / scale[row_to_traj]).float()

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


def make_dummy_eval_item(template: dict[str, Any]) -> dict[str, Any]:
    """Create a zero-contribution dummy item matching *template*'s schema.

    Every tensor field is replaced with a minimal all-zeros tensor that
    preserves dtype and device.  ``attention_mask`` and ``loss_mask`` are
    set to zero so that downstream loss/metric code treats the item as
    contributing nothing.
    """

    def _zero_tensor_like(tensor: torch.Tensor) -> torch.Tensor:
        return torch.zeros((1, 1), dtype=tensor.dtype, device=tensor.device)

    dummy: dict[str, Any] = {}
    for key, value in template.items():
        if key in {"attention_mask", "loss_mask"}:
            if isinstance(value, torch.Tensor):
                dummy[key] = _zero_tensor_like(value)
            else:
                dummy[key] = torch.zeros((1, 1), dtype=torch.bool)
            continue

        if key.startswith("multi_modal_input"):
            dummy[key] = [{}]
            continue

        if isinstance(value, torch.Tensor):
            dummy[key] = _zero_tensor_like(value)
        else:
            dummy[key] = copy.deepcopy(value)

    return dummy
