# SPDX-License-Identifier: Apache-2.0
"""Deterministic SFT packing and epoch boundaries, independent of DP dispatch."""

import bisect
import heapq
import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from areal.utils.math import align, ceil_div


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


@dataclass(frozen=True)
class PackingOptions:
    """Resolve SFT dataset options once. Omitted policies retain legacy recipes."""

    window: int | None
    token_budget: int | None
    batches: int | None
    policy: str | None

    def __post_init__(self) -> None:
        # Existing YAMLs may spell a whole-token budget as a float.
        budget = self.token_budget
        if isinstance(budget, float) and budget.is_integer():
            budget = int(budget)
        for key, value in (
            ("pack_window_size", self.window),
            ("fixed_pack_token_budget", budget),
            ("pack_batches_per_epoch", self.batches),
        ):
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{key} must be a positive integer")
        if self.token_budget is not None and self.window is None:
            raise ValueError("fixed_pack_token_budget requires pack_window_size")
        if self.policy is not None:
            if self.policy not in ("keep", "drop", "split", "rollover"):
                raise ValueError(
                    "pack_tail_policy must be keep, drop, split or rollover"
                )
            if self.batches is not None and self.policy not in ("split", "rollover"):
                raise ValueError("pack_batches_per_epoch requires split or rollover")

    @classmethod
    def from_kwargs(cls, options: dict[str, Any]) -> "PackingOptions | None":
        packing = cls(
            window=options.get("pack_window_size"),
            token_budget=options.get("fixed_pack_token_budget"),
            batches=options.get("pack_batches_per_epoch"),
            policy=options.get("pack_tail_policy"),
        )
        if packing.window is None and not options.get("packing"):
            if packing.batches is not None or packing.policy is not None:
                raise ValueError(
                    "pack_tail_policy and pack_batches_per_epoch require packing"
                )
            return None
        return packing


class PackSchedule:
    """Build a stream of complete packs or one finite pass per training epoch.

    Plan future step counts without retaining every epoch's membership.
    Rollover also retains the first pass for deterministic replay.
    """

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
        policy: str | None = None,
        epochs: int = 1,
        shuffle: bool = False,
    ) -> None:
        if (
            min(budget, alignment, batch_size, epochs) < 1
            or not lengths
            or min(lengths) < 1
        ):
            raise ValueError(
                "Packing requires positive lengths, budgets, batch size and epochs"
            )
        PackingOptions(window_size, fixed_pack_token_budget, batches_per_epoch, policy)
        if policy is not None and shuffle_epochs is not None:
            raise ValueError("Use shuffle and epochs with an explicit pack_tail_policy")
        self._epoch = -1
        self.epoch_steps: tuple[int, ...] = ()
        self.packs: list[list[int]] = []
        self._batch_size = batch_size
        self._lengths = lengths
        self.window_size = window_size
        self._seed = seed
        self._budget = budget
        self._alignment = alignment
        self._token_budget = (
            budget if fixed_pack_token_budget is None else int(fixed_pack_token_budget)
        )
        self._sizes = (
            lengths
            if fixed_pack_token_budget is not None
            else [align(n, alignment) for n in lengths]
        )

        # Only legacy local recipes leave policy unset. Their static packs
        # use the sampler for shuffling, and streams have no finite epoch limit.
        if policy is None and window_size is None:
            if batches_per_epoch is not None or shuffle_epochs is not None:
                raise ValueError("Windowed packing requires a window")
            self.packs = plan_packs(lengths, budget, alignment, batch_size)
            self._mode = "static"
            return
        if shuffle_epochs is not None:
            if shuffle_epochs < 1:
                raise ValueError("Shuffled packing requires at least one epoch")
            policy, epochs, shuffle = "split", shuffle_epochs, True
        self._shuffle = shuffle if policy is not None else False
        if policy is None and fixed_pack_token_budget is None:
            self._mode = "stream"
            self._iterator: Iterator[list[int]] | None = None
            if batches_per_epoch is None:
                first = self._natural_packs(0, shuffled=True)
                batches_per_epoch = ceil_div(len(first), batch_size)
            self._count = batch_size * batches_per_epoch
        elif policy is None or policy == "rollover":
            self._mode = "rollover"
            self._plan_rollover(batches_per_epoch, epochs if policy else None)
        else:
            self._mode = policy
            self._plan_epochs(epochs, batches_per_epoch)
        self.set_epoch(0)

    def _plan_rollover(self, steps: int | None, epochs: int | None) -> None:
        # The AntLLM stream always starts with seeded windows. Without
        # per-pass reshuffling, replay those packs in permuted order.
        self._fixed = self._natural_packs(0, shuffled=True)
        steps = steps or ceil_div(len(self._fixed), self._batch_size)
        self._count = self._batch_size * steps
        if epochs is None:
            return
        self.epoch_steps = (steps,) * epochs
        if self._shuffle:
            # A raw token budget may overflow after per-row alignment on
            # a later pass. Validate every pass we will consume up front.
            self._offsets = [0, len(self._fixed)]
            while self._offsets[-1] < epochs * self._count:
                packs = self._natural_packs(len(self._offsets) - 1, shuffled=True)
                self._offsets.append(self._offsets[-1] + len(packs))

    def _plan_epochs(self, epochs: int, batches_per_epoch: int | None) -> None:
        batch_size = self._batch_size
        counts = []
        for epoch in range(epochs if self._shuffle else 1):
            packs = self._natural_packs(epoch, shuffled=self._shuffle)
            steps = ceil_div(len(packs), batch_size)
            if self._mode == "drop":
                steps = len(packs) // batch_size
                if not steps:
                    raise ValueError("drop_last leaves an empty SFT epoch")
            elif self._mode == "split":
                steps = batches_per_epoch or steps
                target = steps * batch_size
                if not len(packs) <= target <= len(self._lengths):
                    raise ValueError(
                        f"Epoch {epoch} needs {target} packs but can form "
                        f"{len(packs)} to {len(self._lengths)} without skipping or repeating rows"
                    )
            counts.append(steps)
            if epoch == 0:
                self.packs = self._finish(packs, steps)
                self._epoch = 0
        self.epoch_steps = tuple(counts if self._shuffle else counts * epochs)

    def _natural_packs(self, epoch: int, *, shuffled: bool) -> list[list[int]]:
        seed = self._seed + epoch if shuffled else None
        packs = _fixed_packs(
            self._sizes,
            self.window_size or len(self._sizes),
            seed,
            self._token_budget,
            self._alignment,
            self._budget,
        )
        if self.window_size is None and shuffled:
            # Whole-split length sorting otherwise orders updates by size.
            np.random.RandomState(seed).shuffle(packs)
        return packs

    def _finish(self, packs: list[list[int]], steps: int) -> list[list[int]]:
        if self._mode == "split":
            return _split_to_count(packs, self._lengths, steps * self._batch_size)
        return packs

    def _rollover(self, epoch: int) -> list[list[int]]:
        start = epoch * self._count
        end = start + self._count
        packs = []
        if self._shuffle:
            # Training epochs slice a continuous stream of independently
            # shuffled passes. Prefix counts make restore independent of history.
            while start < end:
                cycle = bisect.bisect_right(self._offsets, start) - 1
                current = (
                    self._fixed
                    if cycle == 0
                    else self._natural_packs(cycle, shuffled=True)
                )
                offset = start - self._offsets[cycle]
                packs.extend(current[offset : offset + end - start])
                start = min(end, self._offsets[cycle + 1])
            return packs
        for offset in range(start, end):
            cycle, idx = divmod(offset, len(self._fixed))
            if cycle:
                idx = _permuted_index(idx, len(self._fixed), self._seed + cycle)
            packs.append(self._fixed[idx])
        return packs

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("Epoch must be nonnegative")
        if self._mode == "static" or epoch == self._epoch:
            return
        if self.epoch_steps and epoch >= len(self.epoch_steps):
            raise ValueError(f"Epoch {epoch} exceeds the packing schedule")
        if self._mode == "stream":
            # Historical unbudgeted windows may span pass boundaries.
            if self._iterator is None or epoch < self._epoch:
                self._iterator = windowed_packs(
                    self._lengths,
                    self._budget,
                    self._alignment,
                    self.window_size,
                    self._seed,
                )
                self._epoch = -1
            while self._epoch < epoch:
                self.packs = [next(self._iterator) for _ in range(self._count)]
                self._epoch += 1
        elif self._mode == "rollover":
            self.packs = self._rollover(epoch)
        elif self._shuffle:
            self.packs = self._finish(
                self._natural_packs(epoch, shuffled=True), self.epoch_steps[epoch]
            )
        self._epoch = epoch
