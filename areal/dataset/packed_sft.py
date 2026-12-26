# SPDX-License-Identifier: Apache-2.0
"""Plan fixed-count batches of variable-length sequences on shared Arrow storage."""

import bisect
import heapq
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from datasets import Dataset, concatenate_datasets, load_from_disk
from datasets.table import ConcatenationTable, MemoryMappedTable, Table

from areal.api.cli_args import MicroBatchSpec
from areal.utils.data import (
    TRANSPORT_DUMMY_KEY,
    MicroBatchItem,
    MicroBatchList,
    align_mb_list_sequences,
)


def plan_packs(lengths, budget, alignment, batch_size):
    """Fit whole rows into full global batches, without dropping or repeating rows."""
    if not lengths or min(budget, alignment, batch_size, min(lengths)) <= 0:
        raise ValueError("Positive lengths, budget, alignment and batch size required")
    sizes = [math.ceil(n / alignment) * alignment for n in lengths]
    if max(sizes) > budget:
        raise ValueError("An aligned sequence exceeds the microbatch budget")
    order = sorted(range(len(sizes)), key=sizes.__getitem__, reverse=True)
    # Start from the capacity lower bound. Distribute the longest rows first
    # and grow by one global batch if the shortest bin has no room.
    count = math.ceil(sum(sizes) / (batch_size * budget)) * batch_size
    while count <= len(sizes):
        heap = [(0, i) for i in range(count)]
        packs = [[] for _ in heap]
        for row in order:
            used, idx = heap[0]
            if used + sizes[row] > budget:
                break
            packs[idx].append(row)
            heapq.heapreplace(heap, (used + sizes[row], idx))
        else:
            return packs
        count += batch_size
    raise ValueError("Cannot produce full batches of nonempty packs")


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
                "Global SFT workers reopen original Arrow files. Materialize transforms "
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


def _pack_window(window, lengths, sizes, budget):
    """Consume the window, taking the longest row that still fits."""
    window.sort(key=lengths.__getitem__)
    while window:
        remaining = budget
        pack = []
        while pos := bisect.bisect_right(window, remaining, key=sizes.__getitem__):
            row_id = window.pop(pos - 1)
            pack.append(row_id)
            remaining -= sizes[row_id]
        yield pack


def _permuted_index(index, size, seed):
    """Six-round Feistel permutation with cycle walking for non-power-of-two sizes."""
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
    """Seal the final partial window. Runtime CP padding never changes membership."""
    if not lengths or min(lengths) < 1 or max(lengths) > token_budget:
        raise ValueError("Row lengths must fit the fixed pack token budget")
    order = (
        list(range(len(lengths)))
        if seed is None
        else np.random.RandomState(seed).permutation(len(lengths)).tolist()
    )
    packs = []
    for start in range(0, len(order), window_size):
        window = order[start : start + window_size]
        for pack in _pack_window(window, lengths, lengths, token_budget):
            padded = sum(math.ceil(lengths[i] / alignment) * alignment for i in pack)
            if padded > budget:
                raise ValueError(
                    f"Fixed pack requires {padded} aligned tokens, exceeding max_tokens_per_mb={budget}"
                )
            packs.append(pack)
    return packs


def _split_to_count(
    packs: list[list[int]], lengths: list[int], count: int
) -> list[list[int]]:
    """Split the largest eligible packs near their token midpoint in window order."""
    if count == len(packs):
        return packs
    # Key fragments by their starting position so a split stays in its window.
    fragments = {}
    heap = []

    def add(start: int, pack: list[int]) -> None:
        fragments[start] = pack
        if len(pack) > 1:
            heapq.heappush(heap, (-sum(lengths[i] for i in pack), start))

    start = 0
    for pack in packs:
        add(start, pack)
        start += len(pack)
    while len(fragments) < count:
        negative_size, start = heapq.heappop(heap)
        total = -negative_size
        pack = fragments[start]
        prefix = 0
        best = total
        cut = 1
        for i, row in enumerate(pack[:-1], 1):
            prefix += lengths[row]
            gap = abs(2 * prefix - total)
            if gap < best:
                best, cut = gap, i
        add(start, pack[:cut])
        add(start + cut, pack[cut:])
    return [fragments[i] for i in sorted(fragments)]


def windowed_packs(lengths, budget, alignment, window_size, seed):
    """Continuously shuffle rows per pass and best-fit within each fixed window."""
    if not lengths or min(budget, alignment, window_size, min(lengths)) <= 0:
        raise ValueError("Window, budget, alignment and row lengths must be positive")
    sizes = [math.ceil(n / alignment) * alignment for n in lengths]
    if max(sizes) > budget:
        raise ValueError("An aligned sequence exceeds the microbatch budget")

    window = []
    epoch = 0
    while True:
        # Match pandas sample(frac=1, random_state=seed + epoch).
        order = np.random.RandomState(seed + epoch).permutation(len(lengths))
        for row in order.tolist():
            window.append(row)
            if len(window) < window_size:
                continue
            yield from _pack_window(window, lengths, sizes, budget)
        epoch += 1


class PackSchedule:
    """Plan row membership and replay epochs from lengths alone."""

    def __init__(
        self,
        lengths: list[int],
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
        self._epoch = -1
        self._stream = None
        self._fixed = None
        self.epoch_steps: tuple[int, ...] = ()
        if (
            window_size is None
            and batches_per_epoch is None
            and fixed_pack_token_budget is None
            and shuffle_epochs is None
        ):
            self.packs = plan_packs(lengths, budget, alignment, batch_size)
            return
        if (
            not window_size
            or window_size < 1
            or alignment < 1
            or (batches_per_epoch is not None and batches_per_epoch < 1)
            or batch_size < 1
        ):
            raise ValueError(
                "Windowed packing requires a window and a positive batch count"
            )
        if shuffle_epochs is not None:
            if shuffle_epochs < 1:
                raise ValueError("Shuffled packing requires at least one epoch")
            sizes = lengths
            if fixed_pack_token_budget is None:
                sizes = [math.ceil(n / alignment) * alignment for n in lengths]
                fixed_pack_token_budget = budget
            self._plan = partial(
                _fixed_packs,
                sizes,
                window_size,
                token_budget=fixed_pack_token_budget,
                alignment=alignment,
                budget=budget,
            )
            self._seed = seed
            self._batch_size = batch_size
            self._lengths = lengths
            # Keep only counts for future epochs. Rebuild membership from
            # the epoch seed when the sampler advances or resumes.
            counts = []
            for epoch in range(shuffle_epochs):
                packs = self._plan(seed + epoch)
                steps = batches_per_epoch or math.ceil(len(packs) / batch_size)
                target = steps * batch_size
                if not len(packs) <= target <= len(lengths):
                    raise ValueError(
                        f"Epoch {epoch} needs {target} packs but can form "
                        f"{len(packs)} to {len(lengths)} without skipping or repeating rows"
                    )
                counts.append(steps)
                if epoch == 0:
                    self.packs = _split_to_count(packs, lengths, target)
                    self._epoch = 0
            self.epoch_steps = tuple(counts)
            return
        if fixed_pack_token_budget is not None:
            self._fixed = _fixed_packs(
                lengths, window_size, seed, fixed_pack_token_budget, alignment, budget
            )
            self._seed = seed
            if batches_per_epoch is None:
                batches_per_epoch = math.ceil(len(self._fixed) / batch_size)
        else:
            self._stream = (lengths, budget, alignment, window_size, seed)
            if batches_per_epoch is None:
                # Budget one shuffled pass, including its tail. The live stream
                # still carries incomplete windows into the next pass.
                aligned = [math.ceil(n / alignment) * alignment for n in lengths]
                first_pass = _fixed_packs(aligned, window_size, seed, budget, 1, budget)
                batches_per_epoch = math.ceil(len(first_pass) / batch_size)
        self._count = batch_size * batches_per_epoch
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        """Reconstruct the same stream on resume, including incomplete windows."""
        if epoch < 0:
            raise ValueError("Epoch must be nonnegative")
        if epoch == self._epoch:
            return
        if self.epoch_steps:
            if epoch >= len(self.epoch_steps):
                raise ValueError(f"Epoch {epoch} exceeds the shuffled packing schedule")
            target = self.epoch_steps[epoch] * self._batch_size
            self.packs = _split_to_count(
                self._plan(self._seed + epoch), self._lengths, target
            )
            self._epoch = epoch
            return
        if self._fixed is not None:
            start = epoch * self._count
            self.packs = []
            for offset in range(start, start + self._count):
                # A training epoch can end partway through a pass over the packs.
                cycle, idx = divmod(offset, len(self._fixed))
                if cycle:
                    idx = _permuted_index(idx, len(self._fixed), self._seed + cycle)
                self.packs.append(self._fixed[idx])
            self._epoch = epoch
            return
        if self._stream is None:
            return
        if self._epoch < 0 or epoch < self._epoch:
            self._iterator = windowed_packs(*self._stream)
            self._epoch = -1
        while self._epoch < epoch:
            self.packs = [next(self._iterator) for _ in range(self._count)]
            self._epoch += 1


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
