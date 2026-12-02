# SPDX-License-Identifier: Apache-2.0

"""AReaL Actor DP dispatch and FFD microbatch packing (pure Python)."""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

from .contracts import ActorConfig
from .workload import WorkloadStats


def _align(value: int, multiple: int) -> int:
    return math.ceil(value / multiple) * multiple


def _dispatch_shards(lengths: list[int], dp: int) -> list[list[int]]:
    if len(lengths) < dp:
        raise ValueError("Actor sequences are fewer than DP ranks")
    capacity = math.ceil(len(lengths) / dp)
    shards: list[list[int]] = [[] for _ in range(dp)]
    sums = [0] * dp
    for length in sorted(lengths, reverse=True):
        chosen = min(
            (g for g in range(dp) if len(shards[g]) < capacity),
            key=lambda g: sums[g],
        )
        shards[chosen].append(length)
        sums[chosen] += length
    return shards


def ffd(
    lengths: list[int], capacity: int, minimum: int, divisor: int = 1
) -> list[list[int]]:
    minimum = max(minimum, divisor)
    if any(n > capacity for n in lengths) or len(lengths) < minimum:
        raise ValueError("Workload exceeds token capacity or minimum microbatches")
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    while True:
        bins: list[list[int]] = []
        ordered: list[tuple[int, int]] = []
        for item in order:
            value = lengths[item]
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


@dataclass(frozen=True)
class PackingPlan:
    logprob: tuple[tuple[Microbatch, ...], ...]
    train: tuple[tuple[tuple[Microbatch, ...], ...], ...]


def _pad(lengths: list[int], config: ActorConfig) -> Microbatch:
    p = config.parallel
    seq_align = p.tp * p.cp * 2 if p.cp > 1 else p.tp
    aligned = [_align(n, seq_align) for n in lengths]
    total = sum(aligned)
    computed = (
        config.max_tokens_per_mb if config.pad_to_maximum else _align(sum(lengths), 256)
    )
    computed = _align(max(computed, total), math.lcm(seq_align, 256))
    if computed < total or computed % p.cp:
        raise ValueError("Packed microbatch cannot fit the token limit/layout")
    padding = computed - total
    return Microbatch(
        sum(lengths),
        computed,
        sum(n * n for n in aligned) + padding * padding,
        padding,
    )


def _pack_ranks(
    shards: list[list[int]], config: ActorConfig
) -> tuple[tuple[Microbatch, ...], ...]:
    divisor = max(1, config.parallel.pp)
    minimum = max(config.minimum_microbatches, 1)
    while True:
        grouped = [
            ffd(shard, config.max_tokens_per_mb, minimum, divisor) for shard in shards
        ]
        sync = max(len(bins) for bins in grouped)
        if all(len(bins) == sync for bins in grouped):
            break
        minimum = sync
    return tuple(tuple(_pad(group, config) for group in groups) for groups in grouped)


def plan_workload(config: ActorConfig, workload: WorkloadStats) -> PackingPlan:
    shards = _dispatch_shards(workload.lengths(), config.parallel.dp)
    logprob = _pack_ranks(shards, config) if config.recompute_logprob else ()
    parts = [ffd(shard, sum(shard), config.ppo_n_minibatches) for shard in shards]
    train = tuple(
        _pack_ranks([groups[i] for groups in parts], config)
        for i in range(config.ppo_n_minibatches)
    )
    return PackingPlan(logprob, train)
