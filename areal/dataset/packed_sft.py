# SPDX-License-Identifier: Apache-2.0
"""Read indexed SFT batches from shared Arrow storage."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from datasets import Dataset, concatenate_datasets, load_from_disk
from datasets.table import ConcatenationTable, MemoryMappedTable, Table

from areal.api.cli_args import MicroBatchSpec
from areal.dataset.sft_packing import PackSchedule, plan_packs, windowed_packs
from areal.utils.data import (
    TRANSPORT_DUMMY_KEY,
    MicroBatchItem,
    MicroBatchList,
    align_mb_list_sequences,
)

# Preserve the original public packing imports alongside the Arrow reader.
__all__ = [
    "PackIndexDataset",
    "PackSchedule",
    "PackedSFTReader",
    "load_pack_vision",
    "pack_alignment",
    "packed_sft_has_images",
    "packed_sft_microbatches",
    "plan_packs",
    "sft_row_length",
    "shared_arrow_files",
    "windowed_packs",
]


def _is_file_backed_view(table: Table) -> bool:
    """Check file identity without comparing potentially large pixel buffers."""
    if isinstance(table, ConcatenationTable):
        return all(
            len(block) == 1 and _is_file_backed_view(block[0]) for block in table.blocks
        )
    # Workers reopen paths only. HF stores in-memory operations separately in
    # replays, so matching schemas and row counts cannot detect swapped labels.
    return isinstance(table, MemoryMappedTable) and all(
        op in {"replace_schema_metadata", "drop", "select"}
        for op, _, _ in table.replays
    )


def shared_arrow_files(dataset: Dataset, *, strict: bool = False) -> tuple[str, ...]:
    """Pass workers only the ordered file names, never decoded image tensors."""
    if not isinstance(dataset, Dataset) or dataset._indices is not None:
        raise ValueError("Packed SFT requires an unindexed, disk-backed Arrow dataset")
    files = tuple(
        str(Path(entry["filename"]).absolute()) for entry in dataset.cache_files
    )
    if not files or len(_open_split(files)) != len(dataset):
        raise ValueError("Packed SFT requires the complete shared Arrow split")
    if strict:
        # A projection may omit auxiliary columns, but not any SFT inputs.
        inputs = {
            "input_ids",
            "loss_mask",
            "attention_mask",
            "mm_token_type_ids",
            "multi_modal_input",
        }
        missing = set(_open_split(files).column_names) - set(dataset.column_names)
        if (
            inputs & missing
            or dataset.format["type"] == "custom"
            or not _is_file_backed_view(dataset.data)
        ):
            raise ValueError(
                "Indexed SFT workers reopen original Arrow files. Materialize transforms "
                "with map, save_to_disk and reload the split before training"
            )
    return files


@lru_cache(maxsize=2)
def _open_split(path):
    if isinstance(path, tuple):
        if not path:
            raise ValueError("Packed SFT requires shared Arrow files")
        return concatenate_datasets([Dataset.from_file(f) for f in path])
    ds = load_from_disk(path)
    if not isinstance(ds, Dataset):
        raise ValueError("Expected an Arrow split directory for packed SFT")
    return ds


class PackIndexDataset:
    """Only row IDs cross the controller boundary, never a step of image tensors."""

    def __init__(
        self,
        path: str | Path | tuple[str, ...],
        budget: int,
        alignment: int,
        batch_size: int,
        *,
        window_size: int | None = None,
        batches_per_epoch: int | None = None,
        fixed_pack_token_budget: int | None = None,
        seed: int = 0,
        shuffle_epochs: int | None = None,
    ) -> None:
        ds = _open_split(path)
        lengths = pc.list_value_length(ds.data.column("input_ids")).to_pylist()
        self.lengths = lengths
        self._schedule = PackSchedule(
            lengths,
            budget,
            alignment,
            batch_size,
            window_size=window_size,
            batches_per_epoch=batches_per_epoch,
            fixed_pack_token_budget=fixed_pack_token_budget,
            seed=seed,
            shuffle_epochs=shuffle_epochs,
        )

    @property
    def epoch_steps(self) -> tuple[int, ...]:
        return self._schedule.epoch_steps

    @property
    def packs(self) -> list[list[int]]:
        return self._schedule.packs

    def set_epoch(self, epoch: int) -> None:
        self._schedule.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.packs)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rows = self.packs[index]
        return {
            "sft_row_lengths": torch.tensor([self.lengths[i] for i in rows]),
            "sft_pack_indices": torch.tensor(rows, dtype=torch.long),
        }


def pack_alignment(tp: int, cp: int) -> int:
    """Use the same per-row alignment when planning and reading a pack."""
    return math.lcm(16, 2 * tp * cp)


def _attended_length(mask: pa.Array, size: int, row: int) -> int:
    if mask is None or len(mask) != size or mask.null_count:
        raise ValueError(f"Invalid attention_mask in SFT row {row}")
    values = mask.to_numpy(zero_copy_only=False)
    if values.dtype.kind not in "biu":
        raise ValueError(f"Expected integer or boolean attention_mask in SFT row {row}")
    length = np.count_nonzero(values)
    if not length or not (values[:length] == 1).all():
        raise ValueError(
            f"Expected a nonempty right-padded attention_mask in SFT row {row}"
        )
    return length


def sft_row_length(
    tokens: pa.Array,
    targets: pa.Array,
    row: int,
    attention: pa.ChunkedArray | None = None,
) -> int:
    """Validate Arrow rows before DP dispatch and when reopening shared files."""
    if (
        tokens is None
        or targets is None
        or tokens.null_count
        or targets.null_count
        or len(tokens) != len(targets)
        or not len(tokens)
    ):
        raise ValueError(f"Invalid packed SFT tokens or loss_mask in row {row}")
    length = len(tokens)
    if attention is not None:
        length = _attended_length(getattr(attention[row], "values", None), length, row)
    # A first token cannot be predicted from a preceding trajectory.
    supervised = targets.slice(1, length - 1).to_numpy(zero_copy_only=False)
    if not supervised.any():
        raise ValueError(f"Invalid causal supervision in row {row}")
    return length


def packed_sft_microbatches(data, path, mb_spec, alignment):
    """Form THD microbatches directly. Shift labels within each trajectory."""
    ds = _open_split(path)
    columns = ds.data
    mbs = []
    groups = []
    metadata = {}
    counts = data.get("sft_pack_counts")
    attention = (
        columns["attention_mask"]
        if counts is not None and "attention_mask" in ds.column_names
        else None
    )
    dummy_count = 0
    dummy_limit = 0
    if counts is not None:
        if (
            not counts.numel()
            or counts.shape != (len(data["sft_pack_indices"]), 2)
            or counts.dtype != torch.long
            or not counts.eq(counts[0]).all()
        ):
            raise ValueError("Inconsistent global SFT pack counts")
        real, scheduled = counts[0].tolist()
        if not 0 < real <= scheduled or scheduled % len(counts):
            raise ValueError("Invalid global SFT pack counts")
        metadata["sft_pack_counts"] = (real, scheduled)
        dummy_limit = scheduled - real
    for indices, valid in zip(
        data["sft_pack_indices"], data["attention_mask"], strict=True
    ):
        rows = indices[valid.bool()].tolist()
        if not rows:
            dummy_count += 1
            if (
                dummy_count > dummy_limit
                or indices.numel() == 0
                or indices[0] != -1
                or indices[1:].any()
                or data["sft_row_lengths"][len(groups)].any()
            ):
                raise ValueError("Invalid packed SFT row indices")
            # Never index Arrow with -1. Supply one synthetic token, aligned
            # by the reader exactly like a real sequence for TP/CP and FP8.
            mbs.append(
                {
                    "input_ids": torch.zeros(1, dtype=torch.long),
                    "input_token_loss_mask": torch.zeros(1, dtype=torch.bool),
                    "loss_mask": torch.zeros(1, dtype=torch.bool),
                    "cu_seqlens": torch.tensor([0, 1], dtype=torch.int32),
                    "max_seqlen": 1,
                    TRANSPORT_DUMMY_KEY: True,
                }
            )
            groups.append([])
            continue
        if min(rows) < 0 or max(rows) >= len(ds):
            raise ValueError("Invalid packed SFT row indices")
        ids = []
        masks = []
        planned = (
            data["sft_row_lengths"][len(groups)][valid.bool()].tolist()
            if counts is not None
            else None
        )
        for index, row in enumerate(rows):
            token_values = columns["input_ids"][row].values
            mask_values = columns["loss_mask"][row].values
            length = sft_row_length(token_values, mask_values, row, attention)
            if planned is not None and length != planned[index]:
                raise ValueError(f"Stale packed SFT length in row {row}")
            # Trim both channels before shifting labels and computing denominators.
            tokens = torch.tensor(
                token_values.slice(0, length).to_numpy(), dtype=torch.long
            )
            mask = torch.tensor(
                mask_values.slice(0, length).to_numpy(zero_copy_only=False),
                dtype=torch.bool,
            )
            if counts is None and mask[0]:
                raise ValueError(f"Invalid causal supervision in row {row}")
            ids.append(tokens)
            masks.append(mask)
        lengths = [len(t) for t in ids]
        if (
            sum(math.ceil(n / alignment) * alignment for n in lengths)
            > mb_spec.max_tokens_per_mb
        ):
            raise ValueError("Packed SFT batch exceeds the aligned token budget")
        original = torch.cat(masks)
        cu = torch.tensor([0, *lengths]).cumsum(0, dtype=torch.int32)
        shifted = original.roll(-1)
        # Ordinary SFT may mark the first token as supervised. Keep its
        # provenance, but never predict it from the preceding trajectory.
        if counts is not None:
            shifted[cu[1:] - 1] = False
        mbs.append(
            dict(
                input_ids=torch.cat(ids),
                input_token_loss_mask=original,
                loss_mask=shifted,
                cu_seqlens=cu,
                max_seqlen=max(lengths),
            )
        )
        groups.append(rows)
    return MicroBatchList(
        data=metadata,
        transport_dummy_count=dummy_count,
        mb_spec=mb_spec,
        mbs=mbs,
        group_lens=[len(m["input_ids"]) for m in mbs],
    ), groups


def packed_sft_has_images(path: tuple[str, ...]) -> bool:
    """Inspect only Arrow list offsets, without reading any pixel buffers."""
    ds = _open_split(path)
    if "multi_modal_input" not in ds.column_names:
        return False
    counts = pc.list_value_length(ds.data.column("multi_modal_input"))
    return bool(pc.max(counts).as_py())


def load_pack_vision(path, rows, *, pixels, plan_vision=None):
    """Keep global grids for mRoPE but read only this rank's Arrow patches."""
    ds = _open_split(path)
    if "multi_modal_input" not in ds.column_names:
        return {}
    grids = []
    buffers = []
    for row in rows:
        for item in ds.data["multi_modal_input"][row].values:
            grids.append(torch.tensor(item["image_grid_thw"].as_py(), dtype=torch.long))
            if pixels:
                buffers.append(item["pixel_values"].values)
    if not grids:
        return {}
    grid = torch.cat(grids)
    result = {"image_grid_thw": grid}
    if not pixels:
        return result
    start, stop = 0, sum(map(len, buffers))
    if plan_vision is not None:
        if stop != grid.prod(1).sum():
            raise ValueError("Packed SFT patch count differs from image grids")
        plan = plan_vision(grid)
        result["packed_image_plan"] = plan
        start, stop = plan.patches.start, plan.patches.stop
    values = []
    offset = 0
    for patches in buffers:
        lo, hi = max(start - offset, 0), min(stop - offset, len(patches))
        offset += len(patches)
        if hi <= lo:
            continue
        width = len(patches[lo].values)
        flat = patches.slice(lo, hi - lo).flatten().to_numpy()
        values.append(torch.from_numpy(flat.copy()).view(hi - lo, width))
    if not values:
        # A rank without images still needs an empty payload for all-to-all.
        empty = buffers[0].slice(0, 0).flatten().to_numpy()
        result["pixel_values"] = torch.from_numpy(empty.copy()).view(
            0, len(buffers[0][0].values)
        )
    else:
        result["pixel_values"] = torch.cat(values) if len(values) > 1 else values[0]
    return result


@dataclass(frozen=True)
class PackedSFTReader:
    """Read indexed training batches in two stages on each worker.

    Load token rows before loss normalization. Keep only their row IDs on
    the forward side until the pipeline consumes each aligned microbatch.
    """

    files: tuple[str, ...]
    alignment: int

    def microbatches(
        self,
        batch: dict[str, torch.Tensor],
        spec: MicroBatchSpec,
        *,
        pack_align_to: int | None,
        preferred_pack_align_to: int | None,
    ) -> MicroBatchList:
        required = pack_align_to or self.alignment
        if not spec.max_tokens_per_mb or spec.max_tokens_per_mb % required:
            raise ValueError(f"Packed SFT token budget must be divisible by {required}")
        batches, groups = packed_sft_microbatches(
            batch, self.files, spec, self.alignment
        )
        align_mb_list_sequences(
            batches,
            seq_align_to=self.alignment,
            pack_align_to=required,
            preferred_pack_align_to=preferred_pack_align_to,
        )
        for item, rows in zip(batches, groups, strict=True):
            item.padded_mb["sft_pack_indices"] = rows
        return batches

    def prepare_vision(
        self,
        source: MicroBatchItem,
        *,
        pixels: bool,
        plan_vision: Callable | None,
    ) -> MicroBatchItem:
        """Materialize this forward's vision inputs without mutating the source."""
        padded = dict(source.padded_mb)
        rows = padded.pop("sft_pack_indices")
        padded.update(
            load_pack_vision(self.files, rows, pixels=pixels, plan_vision=plan_vision)
        )
        return source._replace(padded_mb=padded)
