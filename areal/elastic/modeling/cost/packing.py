# SPDX-License-Identifier: Apache-2.0

"""AReaL Actor DP dispatch and FFD microbatch packing (pure Python)."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from heapq import heappop, heapreplace
from typing import TYPE_CHECKING

from areal.elastic._validation import integer, nonnegative

from ..contracts import ActorConfig

if TYPE_CHECKING:
    from areal.elastic.replay.inputs import Turn


@dataclass(frozen=True)
class WorkloadStats:
    """One accepted Actor batch before PPO microbatch splitting."""

    n_seqs: int
    sequence_tokens: float
    loss_tokens: float | None = None
    sequence_lengths: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.sequence_lengths is not None:
            object.__setattr__(self, "sequence_lengths", tuple(self.sequence_lengths))
        integer("n_seqs", self.n_seqs, minimum=1)
        nonnegative("sequence_tokens", self.sequence_tokens, positive=True)
        if (
            self.sequence_lengths is not None
            and len(self.sequence_lengths) != self.n_seqs
        ):
            raise ValueError("sequence_lengths must have n_seqs entries")

    @classmethod
    def from_batch(cls, batch: tuple[tuple[Turn, ...], ...]) -> WorkloadStats:
        lengths = tuple(
            turn.input_tokens + turn.output_tokens
            for episode in batch
            for turn in episode
        )
        return cls(
            len(lengths),
            sum(lengths),
            loss_tokens=sum(turn.output_tokens for ep in batch for turn in ep),
            sequence_lengths=lengths,
        )

    def lengths(self) -> list[int]:
        if self.sequence_lengths is None:
            raise ValueError("Actor packing requires per-sequence lengths")
        return list(self.sequence_lengths)


def _align(value: int, multiple: int) -> int:
    return math.ceil(value / multiple) * multiple


def _dispatch_shards(lengths: list[int], config: ActorConfig) -> list[list[int]]:
    dp = config.parallel.dp
    if len(lengths) < dp:
        raise ValueError("Actor sequences are fewer than DP ranks")
    capacity = math.ceil(len(lengths) / dp)
    shards: list[list[int]] = [[] for _ in range(dp)]
    # Equal loads still pick the lowest rank. Full ranks leave the heap.
    available = [(0.0, rank) for rank in range(dp)]
    for length in sorted(lengths, reverse=True):
        load, chosen = available[0]
        shards[chosen].append(length)
        if len(shards[chosen]) == capacity:
            heappop(available)
        else:
            heapreplace(available, (load + config.sequence_work(length), chosen))
    return shards


def ffd(
    lengths: list[int], capacity: int, minimum: int, divisor: int = 1, align: int = 1
) -> list[list[int]]:
    minimum = max(minimum, divisor)
    # Megatron budgets aligned lengths, but resume needs the original sequences.
    sizes = lengths if align == 1 else [_align(n, align) for n in lengths]
    if any(n > capacity for n in sizes) or len(lengths) < minimum:
        raise ValueError("Workload exceeds token capacity or minimum microbatches")
    order = sorted(range(len(lengths)), key=lambda i: (-sizes[i], i))
    while True:
        bins: list[list[int]] = []
        ordered: list[tuple[int, int]] = []
        for item in order:
            value = sizes[item]
            if len(ordered) < minimum or ordered[0][0] + value > capacity:
                idx = len(bins)
                bins.append([item])
                bisect.insort(ordered, (value, idx))
            else:
                stop = bisect.bisect_right(ordered, (capacity - value, len(lengths)))
                sel = min(range(stop), key=lambda j: len(bins[ordered[j][1]]))
                total, idx = ordered.pop(sel)
                bins[idx].append(item)
                bisect.insort(ordered, (total + value, idx))
        if len(bins) % divisor == 0:
            return [[lengths[i] for i in g] for g in sorted(sorted(b) for b in bins)]
        minimum += divisor - minimum % divisor
        if len(lengths) < minimum:
            raise ValueError("Cannot satisfy microbatch divisor with this workload")


@dataclass(frozen=True)
class Microbatch:
    real_tokens: int
    compute_tokens: int
    attention_length_squared: int
    padding_tokens: int
    lengths: tuple[int, ...] = ()


@dataclass(frozen=True)
class PackingPlan:
    logprob: tuple[tuple[Microbatch, ...], ...]
    train: tuple[tuple[tuple[Microbatch, ...], ...], ...]


def _pad(lengths: list[int], config: ActorConfig, seq_align: int) -> Microbatch:
    aligned = [_align(n, seq_align) for n in lengths]
    total = sum(aligned)
    computed = (
        config.max_tokens_per_mb if config.pad_to_maximum else _align(sum(lengths), 256)
    )
    computed = _align(max(computed, total), math.lcm(seq_align, 256))
    if computed < total or computed % config.parallel.cp:
        raise ValueError("Packed microbatch cannot fit the token limit/layout")
    padding = computed - total
    return Microbatch(
        sum(lengths),
        computed,
        sum(n * n for n in aligned) + padding * padding,
        padding,
        tuple(lengths),
    )


def _pack_ranks(
    shards: list[list[int]], config: ActorConfig
) -> tuple[tuple[Microbatch, ...], ...]:
    p = config.parallel
    seq_align = p.tp * p.cp * 2 if p.cp > 1 else p.tp
    minimum = max(config.minimum_microbatches, 1)
    while True:
        grouped = [
            ffd(shard, config.max_tokens_per_mb, minimum, p.pp, align=seq_align)
            for shard in shards
        ]
        sync = max(len(bins) for bins in grouped)
        if all(len(bins) == sync for bins in grouped):
            break
        minimum = sync
    return tuple(
        tuple(_pad(group, config, seq_align) for group in groups) for groups in grouped
    )


def plan_workload(config: ActorConfig, workload: WorkloadStats) -> PackingPlan:
    shards = _dispatch_shards(workload.lengths(), config)
    logprob = _pack_ranks(shards, config) if config.recompute_logprob else ()
    if config.ppo_n_minibatches == 1:
        return PackingPlan(logprob, (logprob or _pack_ranks(shards, config),))
    parts = [ffd(shard, sum(shard), config.ppo_n_minibatches) for shard in shards]
    train = tuple(
        _pack_ranks([groups[i] for groups in parts], config)
        for i in range(config.ppo_n_minibatches)
    )
    return PackingPlan(logprob, train)
