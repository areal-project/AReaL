# SPDX-License-Identifier: Apache-2.0
"""Plan whole-example packs and materialize them before the training boundary."""

import bisect

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from datasets import Dataset
from torch.utils.data import DistributedSampler

from areal.engine.megatron_utils.layout import packed_token_budget
from areal.utils.math import align

_DEFAULT_PACK_WINDOW_SIZE = 8


def _pack_window(window, lengths, budget):
    """Consume the window, taking the longest row that still fits."""
    window.sort(key=lengths.__getitem__)
    while window:
        remaining = budget
        pack = []
        while pos := bisect.bisect_right(window, remaining, key=lengths.__getitem__):
            row_id = window.pop(pos - 1)
            pack.append(row_id)
            remaining -= lengths[row_id]
        yield pack


def _permuted_index(index, size, seed):
    """Preserve AntLLM's six-round Feistel order across epochs and resume.

    Cycle walking keeps the permutation in range for non-power-of-two pack counts.
    """
    bits = (size - 1).bit_length()
    low = bits // 2
    masks = ((1 << (bits - low)) - 1, (1 << low) - 1)
    u64 = (1 << 64) - 1
    while True:
        left, right = index >> low, index & masks[1]
        for rnd in range(6):
            h = ((right ^ seed) * 0x9E3779B97F4A7C15) & u64
            h = ((h ^ (h >> 27)) * 0x94D049BB133111EB) & u64
            h = ((h ^ rnd) * 0xBF58476D1CE4E5B9) & u64
            left, right = right, (left ^ h ^ (h >> 31)) & masks[rnd % 2]
        index = (left << low) | right
        if index < size:
            return index


def _fixed_packs(lengths, window_size, seed, token_budget, alignment, budget):
    """Default to aligned placement. An explicit raw budget fixes pack membership."""
    if not lengths or min(lengths) < 1:
        raise ValueError("Packing requires nonempty rows")
    aligned = [align(n, alignment) for n in lengths]
    placement = aligned if token_budget is None else lengths
    limit = budget if token_budget is None else token_budget
    if max(placement) > limit:
        raise ValueError("Row lengths must fit the pack token budget")
    order = np.random.RandomState(seed).permutation(len(lengths)).tolist()
    packs = []
    for start in range(0, len(order), window_size):
        window = order[start : start + window_size]
        for pack in _pack_window(window, placement, limit):
            padded = sum(aligned[i] for i in pack)
            if padded > budget:
                raise ValueError(
                    f"Fixed pack requires {padded} aligned tokens, exceeding max_tokens_per_mb={budget}"
                )
            packs.append(pack)
    return packs


class PackSampler(DistributedSampler):
    """Keep the pack stream in sync with distributed sampling and checkpoint resume."""

    def __init__(
        self, dataset, num_replicas=None, rank=None, *, shuffle=False, drop_last=False
    ):
        if shuffle:
            raise ValueError("PackSampler controls its own shuffle order")
        super().__init__(
            dataset, num_replicas, rank, shuffle=False, drop_last=drop_last
        )
        if dataset.batch_size % self.num_replicas:
            raise ValueError(
                "Pack batch size must be divisible by the number of replicas"
            )
        self.total_size = align(len(dataset), dataset.batch_size)
        self.num_samples = self.total_size // self.num_replicas

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("Epoch must be nonnegative")
        super().set_epoch(epoch)

    def __iter__(self):
        # Continue the global stream into the next permutation to fill the last
        # batch. Stride by DP rank only after computing the absolute offset.
        start = self.epoch * self.total_size
        size = len(self.dataset)
        for offset in range(
            start + self.rank, start + self.total_size, self.num_replicas
        ):
            cycle, idx = divmod(offset, size)
            if cycle:
                idx = _permuted_index(idx, size, self.dataset.seed + cycle)
            yield idx


def _reject_video_inputs(dataset: Dataset) -> None:
    """Reject unsupported videos before planning, including mixed Arrow structs."""
    fields = ("video_grid_thw", "pixel_values_videos")
    columns = dataset.data
    message = "Packed SFT supports images only. Remove video inputs or disable packing."
    for key in fields:
        if key in columns.column_names and columns[key].null_count < len(dataset):
            raise ValueError(message)
    if "multi_modal_input" not in columns.column_names:
        return
    media = pc.list_flatten(columns.column("multi_modal_input"))
    if pa.types.is_struct(media.type):
        for key in fields:
            if key in media.type.names and pc.struct_field(media, key).null_count < len(
                media
            ):
                raise ValueError(message)


class PackedSFTDataset:
    """Build a fixed plan of independent windows indexed by physical pack ID."""

    def __init__(
        self,
        dataset: Dataset,
        budget,
        alignment,
        batch_size,
        *,
        window_size=_DEFAULT_PACK_WINDOW_SIZE,
        fixed_pack_token_budget=None,
        seed=0,
    ):
        if not isinstance(dataset, Dataset) or dataset._indices is not None:
            raise ValueError("Packing requires an unindexed Arrow dataset")
        if type(window_size) is not int or window_size <= 0:
            raise ValueError("window_size must be a positive integer")
        if min(budget, alignment, batch_size) <= 0 or (
            fixed_pack_token_budget is not None and fixed_pack_token_budget <= 0
        ):
            raise ValueError("Pack budgets, alignment and batch size must be positive")
        _reject_video_inputs(dataset)
        self.dataset = dataset
        self._has_token_types = False
        if "mm_token_type_ids" in dataset.column_names:
            column = dataset.data.column("mm_token_type_ids")
            if 0 < column.null_count < len(column):
                raise ValueError(
                    "mm_token_type_ids must be present for all rows or none"
                )
            self._has_token_types = column.null_count == 0
        self.lengths = pc.list_value_length(
            dataset.data.column("input_ids")
        ).to_pylist()
        self.packs = _fixed_packs(
            self.lengths, window_size, seed, fixed_pack_token_budget, alignment, budget
        )
        self.seed = seed
        self.batch_size = batch_size

    def __len__(self):
        return len(self.packs)

    def __getitem__(self, index):
        rows = self.packs[index]
        columns = self.dataset.data
        result = {}
        for key, dtype in (
            ("input_ids", torch.long),
            ("loss_mask", torch.bool),
            ("mm_token_type_ids", torch.long),
        ):
            if key == "mm_token_type_ids" and not self._has_token_types:
                continue
            values = []
            for i in rows:
                row = columns[key][i].values
                if key == "mm_token_type_ids" and (
                    pa.types.is_list(row.type)
                    or pa.types.is_large_list(row.type)
                    or pa.types.is_fixed_size_list(row.type)
                ):
                    if len(row) != 1:
                        raise ValueError(
                            f"Expected a single token type sequence in row {i}"
                        )
                    row = row[0].values
                value = row.to_numpy(zero_copy_only=False)
                values.append(value)
                if len(value) != self.lengths[i]:
                    raise ValueError(f"Invalid {key} length in row {i}")
                if key == "loss_mask" and (value[0] or not value.any()):
                    raise ValueError(f"Invalid causal supervision in row {i}")
            result[key] = torch.from_numpy(np.concatenate(values)).to(dtype)
        result["segment_lengths"] = torch.tensor(
            [self.lengths[i] for i in rows], dtype=torch.int32
        )
        if "multi_modal_input" in columns.column_names:
            result["multi_modal_input"] = _pack_images(
                columns["multi_modal_input"], rows
            )
        return result


def _pack_images(column, rows):
    """Combine images in placeholder order without materializing Python pixel lists."""
    grids, pixels = [], []
    for row in rows:
        for item in column[row].values:
            grids.append(torch.tensor(item["image_grid_thw"].as_py(), dtype=torch.long))
            patches = item["pixel_values"].values
            width = len(patches[0].values)
            pixels.append(patches.flatten().to_numpy().reshape(len(patches), width))
    if not grids:
        return {}
    return {
        "image_grid_thw": torch.cat(grids),
        "pixel_values": torch.from_numpy(np.concatenate(pixels)),
    }


def prepare_sft_dataset(dataset, config, allocation):
    """Opt in before constructing the loader so batch size and epochs count packs."""
    train = config.train_dataset
    opts = train.packing
    if not opts.enabled:
        return dataset
    if not isinstance(dataset, Dataset):
        raise ValueError(
            "Packing requires a local Arrow SFT dataset. Disable remote loading with train_dataset.scheduling_spec=null."
        )
    budget = config.actor.mb_spec.max_tokens_per_mb
    if allocation.backend != "megatron" or not budget:
        raise ValueError("Packed SFT requires Megatron and max_tokens_per_mb")
    if train.shuffle or train.num_workers:
        raise ValueError("Packed SFT requires shuffle=false and num_workers=0")
    parallel = allocation.parallel
    dp = parallel.data_parallel_size
    if train.batch_size % dp:
        raise ValueError(
            f"Packed SFT batch_size={train.batch_size} must be divisible by DP={dp}"
        )
    fp8 = config.actor.megatron.fp8_config
    budget, alignment, _ = packed_token_budget(
        budget,
        parallel.tensor_parallel_size,
        parallel.context_parallel_size,
        fp8=fp8,
        prepacked=True,
    )
    return PackedSFTDataset(
        dataset.flatten_indices() if dataset._indices is not None else dataset,
        budget,
        alignment,
        train.batch_size,
        window_size=opts.window_size,
        fixed_pack_token_budget=opts.fixed_token_budget,
        seed=config.seed,
    )
