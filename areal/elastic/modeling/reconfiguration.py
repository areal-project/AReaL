# SPDX-License-Identifier: Apache-2.0

"""Analytical reconfiguration cutover cost model for Actor and Rollout."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Mapping, Sequence, Set
from dataclasses import dataclass
from math import gcd, isfinite, log2
from operator import attrgetter

from .contracts import Layout, RoleLayout, nonnegative
from .workload import ExecutionConfig, parse_actor_parallel


@dataclass(frozen=True)
class Cutover:
    seconds: float
    gpu_seconds: float  # integral of GPUs occupied during the pause


@dataclass(frozen=True)
class RoleTiming:
    """Actor release includes save, rebuild includes load. Rollout rebuild includes rebind."""

    release: float
    rebuild: float

    def __post_init__(self) -> None:
        if not all(isfinite(t) and t >= 0 for t in (self.release, self.rebuild)):
            raise ValueError("Invalid release or rebuild duration")


@dataclass(frozen=True)
class IOBandwidth:
    """Effective decimal GB/s per rank, per host and across shared storage."""

    rank: float
    node: float
    shared: float

    def __post_init__(self) -> None:
        for key in ("rank", "node", "shared"):
            nonnegative(key, getattr(self, key), positive=True)

    def seconds(self, peak_rank_gb: float, host_gb: Mapping[Hashable, float]) -> float:
        return max(
            peak_rank_gb / self.rank,
            max(host_gb.values()) / self.node,
            sum(host_gb.values()) / self.shared,
        )


@dataclass(frozen=True)
class ActorStages:
    """Raw snapshot, distributed optimizer, Megatron TP-fastest rank order."""

    model_gb: float
    optimizer_gb: float  # includes master weights and both Adam moments
    write: IOBandwidth
    read: IOBandwidth
    release_s: float
    engine_s: float
    cold_engine_s: float = 0
    extra_source_s: float = 0
    expert_fraction: float = 0
    warm_nodes: Set[Hashable] = frozenset()

    def __post_init__(self) -> None:
        for key in (
            "model_gb",
            "optimizer_gb",
            "release_s",
            "engine_s",
            "cold_engine_s",
            "extra_source_s",
            "expert_fraction",
        ):
            nonnegative(key, getattr(self, key))
        if self.expert_fraction > 1:
            raise ValueError("expert_fraction must be at most one")

    def _io(
        self,
        parallel: tuple[int, int, int, int, int, int],
        nodes: Sequence[Hashable],
        *,
        writing: bool,
    ) -> float:
        dp, tp, pp, cp, ep, etp = parallel
        if len(nodes) != dp * tp * pp * cp:
            raise ValueError("Megatron placement must include all ranks")
        stage_size = len(nodes) // pp
        per_rank = self.optimizer_gb / len(nodes)
        rank_gb = [per_rank] * len(nodes)
        host_gb: dict[Hashable, float] = defaultdict(float)
        for host in nodes:
            host_gb[host] += per_rank
        for width, fraction in (
            (tp, 1 - self.expert_fraction),
            (ep * etp, self.expert_fraction),
        ):
            shard_gb = self.model_gb * fraction / (pp * width)
            seen = set()
            for rank, host in enumerate(nodes):
                stage, local = divmod(rank, stage_size)
                if writing and local >= width:
                    continue
                rank_gb[rank] += shard_gb
                shard = (host, stage, local % width)
                if shard not in seen:
                    host_gb[host] += shard_gb
                    seen.add(shard)
        bandwidth = self.write if writing else self.read
        return bandwidth.seconds(max(rank_gb), host_gb)

    def predict(
        self,
        source: Layout,
        target: Layout,
        old_nodes: Sequence[Hashable],
        new_nodes: Sequence[Hashable],
    ) -> RoleTiming:
        old = parse_actor_parallel(source.actor.backend)
        new = parse_actor_parallel(target.actor.backend)
        save = self._io(old, old_nodes, writing=True)
        load = self._io(new, new_nodes, writing=False)

        def extra(src: int, dst: int) -> float:
            return (src - gcd(src, dst)) / dst

        model_extra = (1 - self.expert_fraction) * extra(old[1], new[1])
        model_extra += self.expert_fraction * extra(old[4] * old[5], new[4] * new[5])
        assembly = self.extra_source_s * (
            model_extra + extra(len(old_nodes), len(new_nodes))
        )
        cold = set(new_nodes).difference(old_nodes, self.warm_nodes)
        engine = self.engine_s + (self.cold_engine_s if cold else 0)
        return RoleTiming(save + self.release_s, engine + load + assembly)


@dataclass(frozen=True)
class RolloutStages:
    """SGLang replicas launch concurrently; the slowest participating host gates ready."""

    release_s: float
    warm_start_s: float
    extra_replica_s: float
    group_doubling_s: float
    cold_jit_s: float
    warm_nodes: Set[Hashable] = frozenset()

    def __post_init__(self) -> None:
        for key in (
            "release_s",
            "warm_start_s",
            "extra_replica_s",
            "group_doubling_s",
            "cold_jit_s",
        ):
            nonnegative(key, getattr(self, key))

    def predict(
        self,
        source: Layout,
        target: Layout,
        old_nodes: Sequence[Hashable],
        new_nodes: Sequence[Hashable],
    ) -> RoleTiming:
        cfg = ExecutionConfig(target.actor.backend, target.rollout.backend)
        replicas, tp, pp = cfg.rollout_parallel
        width = tp * pp
        if len(new_nodes) != replicas * width:
            raise ValueError("SGLang placement must include all replica groups")
        groups = Counter(
            node
            for first in range(0, len(new_nodes), width)
            for node in set(new_nodes[first : first + width])
        )
        warm = set(old_nodes).union(self.warm_nodes)
        host_overhead = max(
            (count - 1) * self.extra_replica_s
            + (0 if node in warm else self.cold_jit_s)
            for node, count in groups.items()
        )
        return RoleTiming(
            self.release_s,
            self.warm_start_s + log2(width) * self.group_doubling_s + host_overhead,
        )


StageSource = (
    Mapping["RoleLayout", RoleTiming]
    | Callable[["Layout", "Layout", Sequence[Hashable], Sequence[Hashable]], RoleTiming]
)


@dataclass(frozen=True)
class ReconfigurationModel:
    """Stage seconds for one hardware/model/storage profile, with actual device placement."""

    actor: StageSource
    rollout: StageSource
    placement: Callable[[Layout], tuple[Sequence[Hashable], Sequence[Hashable]]]
    pause_disconnect: float
    reconnect_resume: float  # excludes the target layout's weight publication
    node_of: Callable[[Hashable], Hashable] = attrgetter("node")

    def predict(self, source: Layout, target: Layout, publication: float) -> Cutover:
        if source == target:
            return Cutover(0.0, 0.0)
        if not all(
            isfinite(t) and t >= 0
            for t in (self.pause_disconnect, self.reconnect_resume, publication)
        ):
            raise ValueError("Invalid pause, reconnection or publication duration")

        def devices(layout: Layout):
            try:
                actor, rollout = self.placement(layout)
            except KeyError as exc:
                raise ValueError(f"Missing device placement for {layout}") from exc
            if (len(actor), len(rollout)) != (
                layout.actor.gpus,
                layout.rollout.gpus,
            ) or len(set(actor).union(rollout)) != layout.gpus:
                raise ValueError("Placement must match both disjoint role layouts")
            return tuple(actor), tuple(rollout)

        def stages(profile, old, new, before, after):
            if old == new and before == after:
                return 0.0, 0.0
            if callable(profile):
                result = profile(
                    source,
                    target,
                    tuple(map(self.node_of, before)),
                    tuple(map(self.node_of, after)),
                )
                return result.release, result.rebuild
            try:
                return profile[old].release, profile[new].rebuild
            except KeyError as exc:
                raise ValueError(f"Missing reconfiguration timings for {exc}") from exc

        old_a, old_r = devices(source)
        new_a, new_r = devices(target)
        a_release, a_rebuild = stages(
            self.actor, source.actor, target.actor, old_a, new_a
        )
        r_release, r_rebuild = stages(
            self.rollout, source.rollout, target.rollout, old_r, new_r
        )
        a_start = max(a_release, r_release if set(new_a).intersection(old_r) else 0.0)
        r_start = max(r_release, a_release if set(new_r).intersection(old_a) else 0.0)
        migration = max(a_start + a_rebuild, r_start + r_rebuild)
        finish = migration + self.reconnect_resume + publication
        gpu_seconds = (
            source.gpus * self.pause_disconnect
            + len(old_a) * a_release
            + len(new_a) * (finish - a_start)
            + len(old_r) * r_release
            + len(new_r) * (finish - r_start)
        )
        return Cutover(self.pause_disconnect + finish, gpu_seconds)


def build_reconfiguration_model(
    parameters, models, place, warm_actor, warm_rollout
) -> ReconfigurationModel:
    stages = parameters.get("cutover_parameters")
    if not stages:
        raise ValueError(
            "Elastic settings require cutover_parameters for the hardware and model"
        )
    if any(stages[k] != parameters["profiles"][k] for k in ("hardware", "model")):
        raise ValueError(
            "Cutover parameters must match the hardware and model profiles"
        )
    shape = models.actor_model.model
    weight = shape.total_parameters * 2 / 1e9
    actor = ActorStages(
        weight,
        6 * weight,
        IOBandwidth(**stages["write_GBps"]),
        IOBandwidth(**stages["read_GBps"]),
        warm_nodes=frozenset(warm_actor),
        expert_fraction=shape.layers
        * shape.expert_parameters_per_layer
        / shape.total_parameters
        if shape.mlp_type == "moe"
        else 0.0,
        **stages["actor"],
    )
    rollout = RolloutStages(warm_nodes=frozenset(warm_rollout), **stages["rollout"])
    return ReconfigurationModel(
        actor.predict,
        rollout.predict,
        place,
        stages["pause_disconnect"],
        stages["reconnect_resume"],
    )
