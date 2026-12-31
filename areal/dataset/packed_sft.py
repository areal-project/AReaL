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
from areal.utils.data import validate_image_patch_count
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


def _is_list(dtype):
    return (
        pa.types.is_list(dtype)
        or pa.types.is_large_list(dtype)
        or pa.types.is_fixed_size_list(dtype)
    )


def _validate_tokens(columns, key, lengths=None):
    if key not in columns.column_names:
        raise ValueError(f"Packed SFT requires {key}")
    rows = columns[key]
    if rows.null_count or not _is_list(rows.type):
        raise ValueError(f"{key} must contain non-null token sequences")
    if key == "mm_token_type_ids" and _is_list(rows.type.value_type):
        if not pc.all(pc.equal(pc.list_value_length(rows), 1)).as_py():
            raise ValueError("Expected a single mm_token_type_ids sequence per row")
        rows = pc.list_flatten(rows)
    tokens = pc.list_flatten(rows)
    if (
        rows.null_count
        or tokens.null_count
        or not (
            pa.types.is_integer(tokens.type)
            or (
                key in ("attention_mask", "loss_mask")
                and pa.types.is_boolean(tokens.type)
            )
        )
    ):
        raise ValueError(f"{key} requires non-null integer tokens")
    sizes = pc.list_value_length(rows)
    if lengths is not None and not pc.all(pc.equal(sizes, lengths)).as_py():
        raise ValueError(f"Invalid {key} length, expected one value per input token")
    return sizes


def _validate_image_matrix(media, key):
    if key not in media.type.names:
        raise ValueError(f"Packed images require {key}")
    matrices = pc.struct_field(media, key)
    if (
        matrices.null_count
        or not _is_list(matrices.type)
        or not _is_list(matrices.type.value_type)
    ):
        raise ValueError(f"{key} must contain non-null 2D arrays")
    rows = pc.list_flatten(matrices)
    values = pc.list_flatten(rows)
    if (
        rows.null_count
        or values.null_count
        or not (
            pa.types.is_integer(values.type)
            or (key == "pixel_values" and pa.types.is_floating(values.type))
        )
    ):
        raise ValueError(f"Invalid {key} values or dtype")
    if not pc.min(pc.list_value_length(matrices)).as_py():
        raise ValueError(f"Empty {key} in packed image")
    widths = pc.min_max(pc.list_value_length(rows)).as_py()
    if (
        not widths["min"]
        or widths["min"] != widths["max"]
        or (key == "image_grid_thw" and widths["min"] != 3)
    ):
        raise ValueError(
            f"Invalid {key} width, expected [N, 3] grids and uniform patch widths"
        )


def _validate_media_columns(dataset: Dataset, *, has_token_types: bool) -> None:
    """Only nested image payloads can be materialized by _pack_images."""
    columns = dataset.data
    for key in ("pixel_values", "image_grid_thw"):
        if key not in columns.column_names or columns[key].null_count == len(dataset):
            continue
        if (
            not _is_list(columns[key].type)
            or pc.max(pc.list_value_length(columns[key])).as_py()
        ):
            raise ValueError(
                f"Packed SFT cannot use top-level {key}. Move images into "
                "multi_modal_input or disable packing."
            )

    fields = ("video_grid_thw", "pixel_values_videos")
    message = "Packed SFT supports images only. Remove video inputs or disable packing."
    for key in fields:
        if key in columns.column_names and columns[key].null_count < len(dataset):
            raise ValueError(message)
    if "multi_modal_input" not in columns.column_names:
        return
    column = columns["multi_modal_input"]
    if column.null_count == len(column):
        return
    if not _is_list(column.type):
        raise ValueError("multi_modal_input must be a list of image records per row")
    media = pc.list_flatten(column)
    if not len(media):
        return
    if media.null_count or not pa.types.is_struct(media.type):
        raise ValueError("multi_modal_input requires non-null image records")
    for key in fields:
        if key in media.type.names and pc.struct_field(media, key).null_count < len(
            media
        ):
            raise ValueError(message)
    for key in ("image_grid_thw", "pixel_values"):
        _validate_image_matrix(media, key)
    if not has_token_types:
        raise ValueError(
            "Packing images requires mm_token_type_ids for every row. "
            "Use zeros for text-only rows or disable packing."
        )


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
        for name, value in (
            ("window_size", window_size),
            ("budget", budget),
            ("alignment", alignment),
            ("batch_size", batch_size),
            ("fixed_pack_token_budget", fixed_pack_token_budget),
        ):
            if name == "fixed_pack_token_budget" and value is None:
                continue
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if "segment_lengths" in dataset.column_names:
            raise ValueError(
                "Packing requires individual examples without segment_lengths"
            )
        self.dataset = dataset
        self._has_token_types = False
        if "mm_token_type_ids" in dataset.column_names:
            column = dataset.data.column("mm_token_type_ids")
            if 0 < column.null_count < len(column):
                raise ValueError(
                    "mm_token_type_ids must be present for all rows or none"
                )
            self._has_token_types = column.null_count == 0
        _validate_media_columns(dataset, has_token_types=self._has_token_types)
        lengths = _validate_tokens(dataset.data, "input_ids")
        if not len(lengths) or pc.min(lengths).as_py() < 2:
            raise ValueError("Causal SFT requires at least two input_ids per row")
        _validate_tokens(dataset.data, "loss_mask", lengths)
        if "attention_mask" in dataset.column_names:
            _validate_tokens(dataset.data, "attention_mask", lengths)
            mask = pc.list_flatten(dataset.data["attention_mask"])
            if not pc.all(
                mask if pa.types.is_boolean(mask.type) else pc.equal(mask, 1)
            ).as_py():
                raise ValueError(
                    "Remove padding from attention_mask before packing SFT examples"
                )
        if self._has_token_types:
            _validate_tokens(dataset.data, "mm_token_type_ids", lengths)
        self.lengths = lengths.to_pylist()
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
                if key == "mm_token_type_ids" and _is_list(row.type):
                    row = row[0].values
                value = row.to_numpy(zero_copy_only=False)
                # Check before concatenation so another row's images cannot hide missing data.
                if key == "mm_token_type_ids":
                    images = (
                        columns["multi_modal_input"][i]
                        if "multi_modal_input" in columns.column_names
                        else None
                    )
                    _validate_image_spans(value, images, i)
                values.append(value)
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


def _validate_image_spans(token_types, images, row):
    if images is None or not images.is_valid or not len(images.values):
        if token_types.any():
            raise ValueError(f"Missing image data in row {row}")
        return

    is_image = token_types == 1
    spans = int(is_image[0]) + np.count_nonzero(is_image[1:] & ~is_image[:-1])
    grids = sum(len(item["image_grid_thw"].values) for item in images.values)
    if spans != grids:
        raise ValueError(f"Found {spans} image spans but {grids} grids in row {row}")


def _pack_images(column, rows):
    """Combine images in placeholder order without materializing Python pixel lists."""
    grids, pixels = [], []
    for row in rows:
        images = column[row]
        if not images.is_valid:
            continue
        for item in images.values:
            grid = torch.tensor(item["image_grid_thw"].as_py(), dtype=torch.long)
            patches = item["pixel_values"].values
            validate_image_patch_count(grid, len(patches), row)
            grids.append(grid)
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
    if dataset._indices is not None:
        # Resolve selected rows as Arrow slices. Rewriting them in batches can
        # overflow 32-bit list offsets when combining large image columns.
        # Reuse the selection's fingerprint to avoid hashing shared image buffers.
        dataset = Dataset(
            dataset.with_format("arrow")[:], fingerprint=dataset._fingerprint
        )
    return PackedSFTDataset(
        dataset,
        budget,
        alignment,
        train.batch_size,
        window_size=opts.window_size,
        fixed_pack_token_budget=opts.fixed_token_budget,
        seed=config.seed,
    )
