# SPDX-License-Identifier: Apache-2.0
"""Plan complete SFT microbatches on global row indices before DP dispatch."""

import math
from dataclasses import dataclass

import torch
from datasets import Dataset

from areal.api.alloc_mode import ParallelStrategy
from areal.api.cli_args import MicroBatchSpec, TrainDatasetConfig, ValidDatasetConfig
from areal.dataset.packed_sft import (
    pack_alignment,
    sft_row_length,
)
from areal.dataset.sft_packing import (
    PackingOptions,
    PackSchedule,
    _pack_window,
    _split_to_count,
)
from areal.utils.data import collate_samples_to_list
from areal.utils.math import align
from areal.utils.seqpack import balanced_greedy_partition, get_allocate_fn


def _row_lengths(dataset: Dataset) -> list[int]:
    """Validate supervision before DP dispatch, without decoding tokens or pixels."""
    columns = dataset.data
    attention = (
        columns["attention_mask"] if "attention_mask" in dataset.column_names else None
    )
    rows = zip(columns["input_ids"], columns["loss_mask"], strict=True)
    return [
        sft_row_length(tokens.values, targets.values, row, attention)
        for row, (tokens, targets) in enumerate(rows)
    ]


def _fit_without_padding(
    sizes: list[int], capacity: int, count: int
) -> list[list[int]] | None:
    """Try the largest aligned schedule that can run with real rows alone."""
    merges = len(sizes) - count

    # With r merges, at most 2r rows can belong to nonsingleton packs.
    # Swapping any of those rows with a shorter singleton preserves capacity.
    order = sorted(range(len(sizes)), key=sizes.__getitem__, reverse=True)
    fixed = max(0, len(sizes) - 2 * merges)
    tail = order[fixed:]
    # Bound search depth and work independently of batch size. Use a node
    # budget so independent SPMD replicas always make the same decision.
    if len(tail) > 64:
        return None
    groups: list[list[int]] = [[] for _ in range(count - fixed)]
    free = [capacity] * len(groups)
    remaining = 4096

    def place(pos: int) -> bool:
        nonlocal remaining
        if pos == len(tail):
            return True
        row = tail[pos]
        seen = set()
        for idx, space in enumerate(free):
            if remaining == 0:
                return False
            if space < sizes[row] or space in seen:
                continue
            seen.add(space)
            remaining -= 1
            groups[idx].append(row)
            free[idx] -= sizes[row]
            if place(pos + 1):
                return True
            groups[idx].pop()
            free[idx] = space
        return False

    if place(0):
        return [[i] for i in order[:fixed]] + [group for group in groups if group]
    return None


@dataclass(frozen=True)
class GlobalMicrobatchPlanner:
    """Align pack counts across replicas, keeping whole trajectories intact."""

    lengths: list[int]
    spec: MicroBatchSpec
    parallel: ParallelStrategy
    vpp_size: int = 1

    @property
    def alignment(self) -> int:
        return pack_alignment(self.parallel.tp_size, self.parallel.cp_size)

    @property
    def schedule_unit(self) -> int:
        # Plain 1F1B drains a short pipeline. Interleaving uses PP-sized groups.
        group = self.parallel.pp_size if (self.vpp_size or 1) > 1 else 1
        return self.parallel.dp_size * math.lcm(self.spec.n_mbs_divisor, group)

    def align_epoch(
        self, packs: list[list[int]], batch_size: int, window_size: int
    ) -> list[list[int]]:
        """Align an epoch of natural packs without moving rows across windows."""
        target = align(len(packs), self.schedule_unit)
        if target == len(packs):
            return packs
        if target > len(self.lengths):
            # The collator will supply the remaining empty slots.
            return _split_to_count(packs, self.lengths, len(self.lengths))

        # Work backwards at most one batch, stopping at the window boundary.
        # Only fall back to earlier windows if this one cannot supply the cuts.
        window_rows = (len(self.lengths) - 1) % window_size + 1
        start = len(packs)
        while window_rows > 0 and start > max(0, len(packs) - batch_size):
            start -= 1
            window_rows -= len(packs[start])
        window = packs[start:]
        if sum(map(len, window)) < target - start:
            return _split_to_count(packs, self.lengths, target)

        # Keep earlier updates intact. Try each eligible pack as the final
        # cut and score the actual DP assignment, using unpadded tokens.
        window = _split_to_count(window, self.lengths, target - start - 1)
        tail_size = (target - 1) % batch_size + 1
        prefix = packs[max(0, target - tail_size - batch_size) : start]
        dp = self.parallel.dp_size

        def imbalance(candidate: list[list[int]]) -> float:
            weights = [sum(self.lengths[i] for i in pack) for pack in candidate]
            shards = balanced_greedy_partition(weights, dp)
            loads = [sum(weights[i] for i in shard) for shard in shards]
            return max(loads) / min(loads)

        def score(candidate: list[list[int]]) -> tuple[float, float]:
            suffix = prefix + candidate
            tail = imbalance(suffix[-tail_size:])
            previous = suffix[:-tail_size]
            return (max(tail, imbalance(previous)) if previous else tail, tail)

        best = _split_to_count(window, self.lengths, len(window) + 1)
        best_score = score(best)
        for i, pack in enumerate(window):
            if best_score[0] == 1:
                break
            if len(pack) < 2:
                continue
            parts = _split_to_count([pack], self.lengths, 2)
            candidate = window[:i] + window[i + 1 :] + parts
            candidate_score = score(candidate)
            if candidate_score < best_score:
                best, best_score = candidate, candidate_score
        return packs[:start] + best

    def plan(
        self, items: list[list[int]], *, prepacked: bool, preserve_packs: bool = False
    ) -> list[list[int]]:
        """Prefer real pipeline work and retry compact packing before adding slots."""
        dp, pp = self.parallel.dp_size, self.parallel.pp_size
        unit = self.schedule_unit
        if prepacked:
            packs = items
        else:
            rows = [row for (row,) in items]
            sizes = [align(self.lengths[i], self.alignment) for i in rows]
            # Preserve the usual pipeline depth where enough trajectories exist.
            # Never add dummy work just to meet a throughput preference.
            preferred = max(self.spec.n_mbs or 1, 2 * pp if pp > 1 else 1)
            limit = len(rows) // unit * unit
            minimum = min(align(preferred * dp, unit), limit)
            allocate = get_allocate_fn(self.spec.packing_algorithm)
            budget = self.spec.max_tokens_per_mb
            groups = allocate(sizes, budget, max(1, minimum))
            if len(groups) > limit and sum(sizes) <= limit * budget:
                # Only retry when the next schedule would need empty slots.
                compact = list(
                    _pack_window(list(range(len(rows))), sizes, sizes, budget)
                )
                if len(compact) > limit:
                    compact = _fit_without_padding(sizes, budget, limit)
                if compact is not None:
                    groups = _split_to_count(compact, sizes, max(len(compact), minimum))
            packs = [[rows[i] for i in group] for group in groups]

        target = align(len(packs), unit)
        if target == len(packs):
            return packs
        # Explicit pack schedules own membership, including short tails.
        if not preserve_packs:
            available = sum(map(len, packs))
            packs = _split_to_count(packs, self.lengths, min(target, available))
        return packs + [[] for _ in range(target - len(packs))]


class IndexedSFTDataset:
    """One item per trajectory or natural pack. Epoch boundaries precede DP alignment."""

    def __init__(
        self,
        dataset: Dataset,
        config: TrainDatasetConfig | ValidDatasetConfig,
        spec: MicroBatchSpec,
        parallel: ParallelStrategy,
        *,
        vpp_size: int,
        epochs: int,
        seed: int,
        packing: PackingOptions | None = None,
    ) -> None:
        budget = spec.max_tokens_per_mb
        if not budget or budget <= 0 or config.batch_size <= 0:
            raise ValueError(
                "Indexed SFT requires positive batch and microbatch budgets"
            )
        if spec.n_mbs_divisor < 1:
            raise ValueError("Indexed SFT requires a positive n_mbs_divisor")
        if spec.granularity != 1:
            raise ValueError("Indexed SFT requires trajectory granularity 1")
        if isinstance(config, ValidDatasetConfig):
            # Validation counts trajectories even when training uses windows.
            packing = None
        elif packing is None:
            packing = PackingOptions.from_kwargs(config.dataset_kwargs or {})
        if not {"input_ids", "loss_mask"}.issubset(dataset.column_names):
            raise ValueError("Indexed SFT requires input_ids and loss_mask columns")
        self.lengths = _row_lengths(dataset)
        self.planner = GlobalMicrobatchPlanner(self.lengths, spec, parallel, vpp_size)
        alignment = self.planner.alignment
        if (
            not self.lengths
            or min(self.lengths) < 1
            or max(self.lengths) > budget
            or budget % alignment
        ):
            raise ValueError(
                "Indexed SFT needs nonempty rows within the aligned token budget"
            )
        self.seed = seed
        self.drop_last = config.drop_last
        self._batch_size = config.batch_size
        self.packs: list[list[int]] = []
        self._schedule: PackSchedule | None = None
        self._preserve_packs = packing is not None and packing.policy is not None
        self._stride = (
            self._preserve_packs
            and getattr(config, "microbatch_planner", "local") == "local"
        )
        self._legacy_alignment = False
        if packing is not None:
            policy = packing.policy
            if policy is None:
                # Historical global recipes aligned real packs before batching.
                if packing.batches is not None:
                    raise ValueError(
                        "Global SFT derives step counts. Remove pack_batches_per_epoch"
                    )
                policy = "drop" if config.drop_last else "keep"
                self._legacy_alignment = (
                    not config.drop_last
                    and config.batch_size % self.planner.schedule_unit == 0
                )
            self.drop_last = policy == "drop"
            self._schedule = PackSchedule(
                self.lengths,
                budget,
                alignment,
                config.batch_size,
                window_size=packing.window,
                batches_per_epoch=packing.batches,
                fixed_pack_token_budget=packing.token_budget,
                seed=seed,
                epochs=epochs,
                shuffle=config.shuffle,
                policy=policy,
            )
            self._epoch = -1
            self.set_epoch(0)
        elif self.drop_last and len(self.lengths) < config.batch_size:
            raise ValueError("drop_last leaves an empty SFT epoch")

    @property
    def prepacked(self) -> bool:
        return self._schedule is not None

    @property
    def epoch_steps(self) -> tuple[int, ...]:
        return self._schedule.epoch_steps if self._schedule is not None else ()

    def set_epoch(self, epoch: int) -> None:
        if self._schedule is None or epoch == self._epoch:
            return
        self._schedule.set_epoch(epoch)
        self.packs = self._schedule.packs
        if self._legacy_alignment:
            self.packs = self.planner.align_epoch(
                self.packs,
                self._batch_size,
                self._schedule.window_size or len(self.lengths),
            )
        self._epoch = epoch

    def __len__(self) -> int:
        return len(self.packs) if self.prepacked else len(self.lengths)

    def __getitem__(self, index: int) -> list[int]:
        return self.packs[index] if self.prepacked else [index]

    def collate(
        self, items: list[list[int]], *, rank: int | None = None
    ) -> list[dict[str, torch.Tensor]]:
        packs = self.planner.plan(
            items, prepacked=self.prepacked, preserve_packs=self._preserve_packs
        )
        scheduled = len(packs)
        real = sum(bool(pack) for pack in packs)
        if rank is not None and self._stride:
            packs = packs[rank :: self.planner.parallel.dp_size]
        elif rank is not None:
            weights = [sum(self.lengths[i] for i in pack) for pack in packs]
            shards = balanced_greedy_partition(weights, self.planner.parallel.dp_size)
            packs = [packs[i] for i in shards[rank]]
        # One masked index keeps even an all-dummy shard representable in RPC.
        # The two counts travel with every shard for auxiliary loss scaling.
        return collate_samples_to_list(
            [
                dict(
                    sft_pack_indices=pack or [-1],
                    sft_row_lengths=[self.lengths[i] for i in pack] or [0],
                    attention_mask=torch.full(
                        (len(pack) or 1,), bool(pack), dtype=torch.bool
                    ),
                    sft_pack_counts=[real, scheduled],
                )
                for pack in packs
            ]
        )


# Backwards-compatible name for the original global dataset constructor.
GlobalSFTDataset = IndexedSFTDataset
