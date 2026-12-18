# SPDX-License-Identifier: Apache-2.0

"""Reconfiguration stage estimates for raw Megatron state and SGLang startup."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, fields
from functools import lru_cache
from math import gcd, log2

from areal.elastic.layout import ParallelLayout

from ..architecture import ModelShape
from ..contracts import (
    RolloutConfig,
    nonnegative,
    positive,
)
from .actor import ExpertActorModel
from .rollout import memory_per_rank


@dataclass(frozen=True)
class IOBandwidth:
    """Effective decimal GB/s per rank, per node and across shared storage."""

    rank: float
    node: float
    shared: float

    def __post_init__(self) -> None:
        for key in ("rank", "node", "shared"):
            positive(key, getattr(self, key))

    def seconds(self, peak_rank_gb: float, node_gb: dict[int, float]) -> float:
        return max(
            peak_rank_gb / self.rank,
            max(node_gb.values()) / self.node,
            sum(node_gb.values()) / self.shared,
        )


@dataclass(frozen=True)
class CutoverCosts:
    """Initial coefficients from the historical TH206 B300 Qwen3-4B cutover fit."""

    write_GBps: IOBandwidth = IOBandwidth(2.011737, 10.143212, 20.286423)
    read_GBps: IOBandwidth = IOBandwidth(2.996092, 16.108024, 61.210491)
    prefetch_node_GBps: float = 8.044936192 / 3.12
    actor_engine_s: float = 38.561
    actor_reshard_s: float = 5.0
    extra_source_s: float = 0.1
    # Subtract the modeled reference TP2 read from the fitted warm-start intercept.
    rollout_setup_s: float = 30.278 - (8.044936192 / 2) / 2.996092
    rollout_group_doubling_s: float = 3.0
    # Warm-node Qwen 27B, B300, TP2 PP1/PP2; extrapolated for other shapes.
    rollout_peer_ready_s: float = 21.0

    def __post_init__(self) -> None:
        positive("prefetch_node_GBps", self.prefetch_node_GBps)
        for item in fields(self):
            if item.name.endswith("_s"):
                nonnegative(item.name, getattr(self, item.name))

    @classmethod
    def from_settings(cls, settings: dict) -> CutoverCosts:
        values = dict(settings.get("cutover_costs", {}))
        for key in ("write_GBps", "read_GBps"):
            if key in values:
                values[key] = IOBandwidth(**values[key])
        return cls(**values)

    def _checkpoint_io(
        self,
        actor: ExpertActorModel,
        parallel: ParallelLayout,
        slots: tuple[int, ...],
        gpus_per_node: int,
        *,
        writing: bool,
    ) -> float:
        """Count unique writes and page-cache sharing on reads in TP-fastest rank order."""
        if len(slots) != parallel.world_size:
            raise ValueError("Actor checkpoint placement must include all ranks")
        shards = actor.parameters_per_stage_rank(parallel)
        dp_cp = parallel.dp * parallel.cp
        stage_width = dp_cp * parallel.tp
        node_gb: dict[int, float] = defaultdict(float)
        seen_weights: set[tuple[int, int, int]] = set()
        peak_rank_gb = 0.0
        for rank, slot in enumerate(slots):
            stage, local_rank = divmod(rank, stage_width)
            node = slot // gpus_per_node
            # BF16/FP16 model and three FP32 tensors (master weight and Adam moments).
            optimizer_gb = shards[stage] * 12e-9 / dp_cp
            weight_gb = (
                shards[stage] * 2e-9 if not writing or local_rank < parallel.tp else 0.0
            )
            peak_rank_gb = max(peak_rank_gb, optimizer_gb + weight_gb)
            node_gb[node] += optimizer_gb
            shard = (node, stage, local_rank % parallel.tp)
            if weight_gb and shard not in seen_weights:
                node_gb[node] += weight_gb
                seen_weights.add(shard)
        bandwidth = self.write_GBps if writing else self.read_GBps
        return bandwidth.seconds(peak_rank_gb, node_gb)

    def actor_save_seconds(
        self,
        actor: ExpertActorModel,
        parallel: ParallelLayout,
        slots: tuple[int, ...],
        gpus_per_node: int,
    ) -> float:
        return self._checkpoint_io(actor, parallel, slots, gpus_per_node, writing=True)

    @lru_cache(maxsize=512)
    def actor_restore_seconds(
        self,
        actor: ExpertActorModel,
        source: ParallelLayout,
        target: ParallelLayout,
        slots: tuple[int, ...],
        gpus_per_node: int,
    ) -> float:
        nodes = {slot // gpus_per_node for slot in slots}
        model_gb = actor.model.total_parameters * 2e-9
        # Live bringup prefetches the model once per target host alongside engine creation.
        prefetch = max(
            model_gb / self.prefetch_node_GBps,
            model_gb * len(nodes) / self.read_GBps.shared,
        )
        return max(self.actor_engine_s, prefetch) + self.actor_state_load_seconds(
            actor, source, target, slots, gpus_per_node
        )

    def actor_state_load_seconds(
        self, actor, source, target, slots, gpus_per_node
    ) -> float:
        load = self._checkpoint_io(actor, target, slots, gpus_per_node, writing=False)
        # Estimate extra source shards intersecting each new shard.
        assembly = self.extra_source_s * sum(
            (old - gcd(old, new)) / new
            for old, new in (
                (source.tp, target.tp),
                (source.pp, target.pp),
                (source.dp * source.cp, target.dp * target.cp),
            )
        )
        return load + assembly

    def rollout_ready_seconds(
        self,
        model: ModelShape,
        replicas: list[tuple[RolloutConfig, tuple[int, ...]]],
        gpus_per_node: int,
    ) -> list[float]:
        """Estimate startup for replicas launched together on shared storage."""
        node_gb: dict[int, float] = defaultdict(float)
        rank_gb = []
        for config, slots in replicas:
            weight_gb = memory_per_rank(model, config)[0] / 1e9
            rank_gb.append(weight_gb)
            for slot in slots:
                node_gb[slot // gpus_per_node] += weight_gb
        shared = sum(node_gb.values()) / self.read_GBps.shared
        return [
            self.rollout_setup_s
            + self.rollout_group_doubling_s * log2(config.tp * config.pp)
            + max(
                shared,
                weight_gb / self.read_GBps.rank,
                max(node_gb[slot // gpus_per_node] for slot in slots)
                / self.read_GBps.node,
            )
            for (config, slots), weight_gb in zip(replicas, rank_gb)
        ]
