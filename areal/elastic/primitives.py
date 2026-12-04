# SPDX-License-Identifier: Apache-2.0

"""Unified 6-primitive Elastic substrate, state views, schedule builders, and live facade."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import uuid4

from .layout import ExecutionConfig

ReplicaState = Literal["WARMING", "ACTIVE", "DRAINING", "RELEASING"]
AwexState = Literal["BOUND", "DETACHED"]
ActorRunState = Literal[
    "OFFLINE", "STARTING", "IDLE", "TRAINING", "SAVING", "PUBLISHING"
]
YieldMode = Literal["step_boundary", "immediate_mb"]


@dataclass(frozen=True)
class RequestRoutingQuery:
    request_id: str
    input_tokens: int
    remaining_output_tokens: int
    is_resumed_prefix: bool = False


@dataclass(frozen=True)
class InstanceRoutingView:
    instance_id: int
    state: ReplicaState
    tp: int
    pp: int
    slots: tuple[int, ...]
    active_requests: int
    max_batch_sequences: int
    reserved_kv_tokens: int
    kv_capacity_tokens: int
    paused: bool = False


@dataclass(frozen=True)
class InferenceState:
    now: float
    instances: tuple[InstanceRoutingView, ...]


@dataclass(frozen=True)
class ArrivalEvent:
    episode_id: str
    offered_at: float
    input_tokens: int


@dataclass(frozen=True)
class CompletionEvent:
    episode_id: str
    offered_at: float
    completed_at: float
    input_tokens: int
    output_tokens: int
    ttft_seconds: float
    tpot_seconds: float
    aborts: int = 0


@dataclass(frozen=True)
class InflightRequestSummary:
    episode_id: str
    instance_id: int | None
    input_tokens: int
    generated_tokens: int
    remaining_output_tokens: int
    offered_at: float | None = None


@dataclass(frozen=True)
class BufferedTrajectorySummary:
    episode_id: str
    version: int
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class TriggerSignal:
    reason: str
    arrival_rate: float
    rep_input_tokens: int
    rep_output_tokens: int
    waiting_requests: int = 0
    buffer_depth: int = 0


@dataclass(frozen=True)
class ClusterState:
    now: float
    gpu_pool: int
    gpus_per_node: int
    batch_size: int
    max_staleness: int
    buffer_capacity: int
    ttft_slo: float
    tpot_slo: float
    stage_timings: dict[str, float]
    actor_backend: str
    actor_state: ActorRunState
    actor_version: int
    actor_slots: tuple[int, ...]
    rollout_target_backend: str
    free_slots: tuple[int, ...]
    awex_state: AwexState
    transition_active: bool
    instances: tuple[InstanceRoutingView, ...]
    waiting_count: int
    inflight_requests: tuple[InflightRequestSummary, ...]
    ready_buffer: tuple[BufferedTrajectorySummary, ...]
    recent_arrivals: tuple[ArrivalEvent, ...]
    recent_completions: tuple[CompletionEvent, ...]
    replay_snapshot: BoundarySnapshot | None = field(
        default=None, repr=False, compare=False
    )


@dataclass(frozen=True)
class SnapshotInflightCall:
    episode_id: str
    phase: str
    offered_at: float
    orig_input_tokens: int
    orig_output_tokens: int
    cur_input_tokens: int
    cur_output_tokens: int
    prefilled: int
    generated: int
    retained: int
    first_token_at: float | None
    aborts: int
    reprefill_tokens: int
    assigned_instance_id: int | None


@dataclass(frozen=True)
class SnapshotReplica:
    instance_id: int
    tp: int
    pp: int
    slots: tuple[int, ...]
    version: int
    state: ReplicaState


@dataclass(frozen=True)
class BoundarySnapshot:
    """Exact state checkpoint s_t0 enabling stateful window replay on E_[t0, t1]."""

    t0: float
    actor_backend: str
    actor_state: ActorRunState
    actor_version: int
    actor_slots: tuple[int, ...]
    awex_state: AwexState
    rollout_target_backend: str
    replicas: tuple[SnapshotReplica, ...]
    inflight_calls: tuple[SnapshotInflightCall, ...] = field(default_factory=tuple)
    ready_buffer: tuple[BufferedTrajectorySummary, ...] = field(default_factory=tuple)

    @classmethod
    def from_cluster_state(
        cls, state: ClusterState, versions: dict[int, int] | None = None
    ) -> BoundarySnapshot:
        """Build a replay boundary from the per-request and per-replica observations."""
        if state.replay_snapshot is not None:
            return state.replay_snapshot
        versions = versions or {}
        arrivals = {e.episode_id: e.offered_at for e in state.recent_arrivals}
        replicas = tuple(
            SnapshotReplica(
                i.instance_id,
                i.tp,
                i.pp,
                i.slots,
                versions.get(i.instance_id, state.actor_version),
                i.state,
            )
            for i in state.instances
            if i.instance_id >= 0
        )
        calls = []
        for req in state.inflight_requests:
            if req.remaining_output_tokens <= 0:
                continue
            total_output = req.generated_tokens + req.remaining_output_tokens
            resident = req.instance_id is not None and req.generated_tokens > 0
            observed_at = req.offered_at if req.offered_at is not None else state.now
            calls.append(
                SnapshotInflightCall(
                    episode_id=req.episode_id,
                    phase="live",
                    offered_at=arrivals.get(req.episode_id, observed_at),
                    orig_input_tokens=req.input_tokens,
                    orig_output_tokens=total_output,
                    cur_input_tokens=req.input_tokens
                    if resident
                    else req.input_tokens + req.generated_tokens,
                    cur_output_tokens=total_output
                    if resident
                    else req.remaining_output_tokens,
                    prefilled=req.input_tokens if resident else 0,
                    generated=req.generated_tokens if resident else 0,
                    retained=0 if resident else req.generated_tokens,
                    first_token_at=state.now if req.generated_tokens else None,
                    aborts=0,
                    reprefill_tokens=0,
                    assigned_instance_id=req.instance_id,
                )
            )
        return cls(
            state.now,
            state.actor_backend,
            state.actor_state,
            state.actor_version,
            state.actor_slots,
            state.awex_state,
            state.rollout_target_backend,
            replicas,
            tuple(calls),
            state.ready_buffer,
        )

    @classmethod
    def from_dict(cls, s: dict[str, Any]) -> BoundarySnapshot:
        return cls(
            t0=float(s["t0"]),
            actor_backend=str(s["actor_backend"]),
            actor_state=s["actor_state"],
            actor_version=int(s["actor_version"]),
            actor_slots=tuple(int(x) for x in s["actor_slots"]),
            awex_state=s["awex_state"],
            rollout_target_backend=str(s["rollout_target_backend"]),
            replicas=tuple(
                SnapshotReplica(
                    int(r["instance_id"]),
                    int(r["tp"]),
                    int(r["pp"]),
                    tuple(int(x) for x in r["slots"]),
                    int(r["version"]),
                    r["state"],
                )
                for r in s.get("replicas", ())
            ),
            inflight_calls=tuple(
                SnapshotInflightCall(
                    str(c["episode_id"]),
                    str(c["phase"]),
                    float(c["offered_at"]),
                    int(c["orig_input_tokens"]),
                    int(c["orig_output_tokens"]),
                    int(c["cur_input_tokens"]),
                    int(c["cur_output_tokens"]),
                    int(c["prefilled"]),
                    int(c["generated"]),
                    int(c["retained"]),
                    None
                    if c.get("first_token_at") is None
                    else float(c["first_token_at"]),
                    int(c["aborts"]),
                    int(c["reprefill_tokens"]),
                    None
                    if c.get("assigned_instance_id") is None
                    else int(c["assigned_instance_id"]),
                )
                for c in s.get("inflight_calls", ())
            ),
            ready_buffer=tuple(
                BufferedTrajectorySummary(
                    str(b["episode_id"]),
                    int(b["version"]),
                    int(b["input_tokens"]),
                    int(b["output_tokens"]),
                )
                for b in s.get("ready_buffer", ())
            ),
        )


@runtime_checkable
class ElasticPrimitives(Protocol):
    def launch_rollout(
        self, tp: int, pp: int = 1, slots: tuple[int, ...] | None = None
    ) -> int: ...
    def release_rollout(self, instance_id: int, tau: float = 0.0) -> None: ...
    def detach_awex(self) -> None: ...
    def attach_awex(self) -> bool: ...
    def release_actor(self, yield_mode: YieldMode = "step_boundary") -> None: ...
    def launch_actor(
        self, actor_backend: str, slots: tuple[int, ...] | None = None
    ) -> None: ...


@dataclass(frozen=True)
class StageStep:
    name: str
    run: Callable[[ElasticPrimitives], tuple[int, ...] | None]
    required_free_gpus: int = 0
    intra_node_width: int = 1
    requires_actor_offline: bool = False
    waits_retire_ids: tuple[int, ...] = ()
    waits_actor_offline: bool = False
    waits_actor_ready: bool = False
    waits_attach: bool = False
    barrier: bool = True
    requires_actor_step_boundary: bool = False


@dataclass(frozen=True)
class TransitionPlan:
    target_actor: str
    target_rollout: str
    stages: tuple[StageStep, ...]
    reason: str = ""


@dataclass
class RunningSchedule:
    plan: TransitionPlan
    stage_idx: int = 0
    stage_issued: bool = False
    pending_warm_rids: set[int] = field(default_factory=set)
    pending_release_rids: set[int] = field(default_factory=set)
    waiting_actor_offline: bool = False
    waiting_actor_ready: bool = False
    waiting_attach: bool = False

    @property
    def has_pending_barriers(self) -> bool:
        return bool(
            self.pending_warm_rids
            or self.pending_release_rids
            or self.waiting_actor_offline
            or self.waiting_actor_ready
            or self.waiting_attach
        )

    def stage_ready(
        self,
        stage: StageStep,
        *,
        actor_state: ActorRunState,
        free_slots: set[int],
        gpus_per_node: int,
    ) -> bool:
        if stage.requires_actor_offline and actor_state != "OFFLINE":
            return False
        if stage.requires_actor_step_boundary and actor_state not in {
            "IDLE",
            "OFFLINE",
        }:
            return False
        if stage.required_free_gpus > 0:
            return (
                allocate_contiguous_slots(
                    free_slots,
                    stage.required_free_gpus,
                    gpus_per_node,
                    stage.intra_node_width,
                )
                is not None
            )
        return True


def allocate_contiguous_slots(
    free_slots: set[int], needed: int, gpus_per_node: int, intra_node_width: int
) -> tuple[int, ...] | None:
    if len(free_slots) < needed:
        return None
    if needed == 0:
        return ()
    if intra_node_width <= 1:
        return tuple(sorted(free_slots)[:needed])

    by_node: dict[int, list[int]] = {}
    for s in sorted(free_slots):
        by_node.setdefault(s // gpus_per_node, []).append(s)

    blocks: list[list[int]] = []
    for _, node_slots in sorted(by_node.items(), key=lambda kv: len(kv[1])):
        while len(node_slots) >= intra_node_width:
            blocks.append(node_slots[:intra_node_width])
            node_slots = node_slots[intra_node_width:]
    chosen: list[int] = []
    for blk in blocks:
        if len(chosen) + len(blk) <= needed:
            chosen.extend(blk)
        if len(chosen) == needed:
            return tuple(chosen)
    return None


def partition_rollout_delta(
    s_t: ClusterState, t_reps: int, t_tp: int, t_pp: int
) -> tuple[list[int], int]:
    matching = [
        i.instance_id
        for i in sorted(s_t.instances, key=lambda x: x.instance_id)
        if i.state == "ACTIVE" and i.tp == t_tp and i.pp == t_pp
    ]
    keep = set(matching[:t_reps])
    retire = [
        i.instance_id
        for i in sorted(s_t.instances, key=lambda x: x.instance_id)
        if i.instance_id not in keep and i.state in {"WARMING", "ACTIVE"}
    ]
    return retire, max(0, t_reps - len(keep))


def _add_step(n: int, tp: int, pp: int) -> StageStep:
    return StageStep(
        f"launch_rollout x{n} (tp={tp}, pp={pp})",
        lambda p, c=n, t=tp, q=pp: tuple(
            p.launch_rollout(tp=t, pp=q) for _ in range(c)
        ),
        required_free_gpus=n * tp * pp,
        intra_node_width=tp if pp == 1 else max(1, (tp * pp) // pp),
        barrier=True,
    )


def _remove_step(
    ids: tuple[int, ...], tau: float, *, barrier: bool = True
) -> StageStep:
    def _run(p: ElasticPrimitives, rids=ids, t=tau) -> None:
        for rid in rids:
            p.release_rollout(instance_id=rid, tau=t)

    return StageStep(
        f"release_rollout {ids} (tau={tau})",
        _run,
        waits_retire_ids=ids,
        barrier=barrier,
    )


def detach_awex_step() -> StageStep:
    return StageStep(
        "detach_awex",
        lambda p: p.detach_awex(),
        barrier=False,
        requires_actor_step_boundary=True,
    )


def attach_awex_step() -> StageStep:
    return StageStep(
        "attach_awex", lambda p: (p.attach_awex(), None)[1], waits_attach=True
    )


def build_prewarm_or_rolling_schedule(
    s_t: ClusterState,
    target_actor: str,
    target_rollout: str,
    *,
    tau: float,
    wave_size: int = 1,
    yield_mode: YieldMode = "step_boundary",
    reason: str = "",
) -> TransitionPlan:
    t_exec = ExecutionConfig(target_actor, target_rollout)
    cur_exec = ExecutionConfig(s_t.actor_backend, s_t.rollout_target_backend)
    t_reps, t_tp, t_pp = t_exec.rollout_parallel
    rep_gpus = t_tp * t_pp
    retire_ids, needed_new = partition_rollout_delta(s_t, t_reps, t_tp, t_pp)
    actor_changed = target_actor != s_t.actor_backend or s_t.actor_state == "OFFLINE"
    cur_a_gpus, t_a_gpus = len(s_t.actor_slots), t_exec.actor_gpus
    _, a_tp, _, a_cp = t_exec.actor_parallel
    t_a_intra = a_tp * a_cp
    shape_or_actor_changed = actor_changed or (t_tp, t_pp) != (
        cur_exec.rollout_tp,
        cur_exec.rollout_pp,
    )
    need_detach = shape_or_actor_changed or bool(retire_ids)
    need_attach = need_detach or needed_new > 0

    stages: list[StageStep] = []
    if need_detach and s_t.awex_state == "BOUND":
        stages.append(detach_awex_step())

    actor_handled = not actor_changed
    if actor_changed and t_a_gpus <= cur_a_gpus:
        if s_t.actor_state != "OFFLINE":
            stages.append(
                StageStep(
                    "release_actor",
                    lambda p, ym=yield_mode: (p.release_actor(ym), None)[1],
                    waits_actor_offline=True,
                    barrier=True,
                )
            )
        stages.append(
            StageStep(
                f"launch_actor({target_actor})",
                lambda p, ab=target_actor: (p.launch_actor(ab), None)[1],
                required_free_gpus=t_a_gpus,
                intra_node_width=t_a_intra,
                requires_actor_offline=True,
                waits_actor_ready=True,
                barrier=False,
            )
        )
        actor_handled = True

    sim_free = len(s_t.free_slots) + (
        max(0, cur_a_gpus - t_a_gpus) if actor_changed and t_a_gpus <= cur_a_gpus else 0
    )
    fit = min(needed_new, sim_free // rep_gpus)
    if fit > 0:
        stages.append(_add_step(fit, t_tp, t_pp))
        needed_new -= fit
        sim_free -= fit * rep_gpus

    cur = 0
    while needed_new > 0:
        batch_n = min(max(1, wave_size), needed_new)
        deficit = batch_n * rep_gpus - sim_free
        batch_ret, freed = [], 0
        while deficit > freed and cur < len(retire_ids):
            rid = retire_ids[cur]
            cur += 1
            freed += next(
                (i.tp * i.pp for i in s_t.instances if i.instance_id == rid), rep_gpus
            )
            batch_ret.append(rid)
        if batch_ret:
            stages.append(_remove_step(tuple(batch_ret), tau, barrier=True))
            sim_free += freed
        add_n = max(1, min(needed_new, sim_free // rep_gpus))
        stages.append(_add_step(add_n, t_tp, t_pp))
        needed_new -= add_n
        sim_free = max(0, sim_free - add_n * rep_gpus)

    if cur < len(retire_ids):
        stages.append(
            _remove_step(
                tuple(retire_ids[cur:]),
                tau,
                barrier=not actor_handled or need_attach,
            )
        )

    if not actor_handled:
        if s_t.actor_state != "OFFLINE":
            stages.append(
                StageStep(
                    "release_actor",
                    lambda p, ym=yield_mode: (p.release_actor(ym), None)[1],
                    waits_actor_offline=True,
                    barrier=True,
                )
            )
        stages.append(
            StageStep(
                f"launch_actor({target_actor})",
                lambda p, ab=target_actor: (p.launch_actor(ab), None)[1],
                required_free_gpus=t_a_gpus,
                intra_node_width=t_a_intra,
                requires_actor_offline=True,
                waits_actor_ready=True,
                barrier=True,
            )
        )

    if need_attach:
        if not need_detach and s_t.awex_state == "BOUND":
            stages.append(detach_awex_step())
        stages.append(attach_awex_step())
    return TransitionPlan(target_actor, target_rollout, tuple(stages), reason=reason)


def build_actor_lending_schedule(
    s_t: ClusterState,
    target_actor: str,
    target_rollout: str,
    *,
    tau: float,
    yield_mode: YieldMode = "step_boundary",
    reason: str = "actor_lending",
) -> TransitionPlan:
    t_exec = ExecutionConfig(target_actor, target_rollout)
    t_reps, t_tp, t_pp = t_exec.rollout_parallel
    rep_gpus = t_tp * t_pp
    _, a_tp, _, a_cp = t_exec.actor_parallel
    retire_ids, needed_new = partition_rollout_delta(s_t, t_reps, t_tp, t_pp)

    stages: list[StageStep] = []
    if s_t.awex_state == "BOUND":
        stages.append(detach_awex_step())
    if s_t.actor_state != "OFFLINE":
        stages.append(
            StageStep(
                "release_actor",
                lambda p, ym=yield_mode: p.release_actor(ym),
                waits_actor_offline=True,
            )
        )
    avail = len(s_t.free_slots) + len(s_t.actor_slots)
    cur = 0
    if avail < needed_new * rep_gpus:
        deficit, freed, def_ids = needed_new * rep_gpus - avail, 0, []
        while freed < deficit and cur < len(retire_ids):
            rid = retire_ids[cur]
            cur += 1
            freed += next(
                (i.tp * i.pp for i in s_t.instances if i.instance_id == rid), rep_gpus
            )
            def_ids.append(rid)
        if def_ids:
            stages.append(_remove_step(tuple(def_ids), tau, barrier=True))
    if needed_new > 0:
        stages.append(_add_step(needed_new, t_tp, t_pp))
    if cur < len(retire_ids):
        stages.append(_remove_step(tuple(retire_ids[cur:]), tau, barrier=True))

    stages.append(
        StageStep(
            f"launch_actor({target_actor})",
            lambda p, ab=target_actor: p.launch_actor(ab),
            required_free_gpus=t_exec.actor_gpus,
            intra_node_width=a_tp * a_cp,
            requires_actor_offline=True,
            waits_actor_ready=True,
            barrier=True,
        )
    )
    stages.append(attach_awex_step())
    return TransitionPlan(target_actor, target_rollout, tuple(stages), reason=reason)


def build_stop_the_world_schedule(
    s_t: ClusterState, target_actor: str, target_rollout: str
) -> TransitionPlan:
    t_exec = ExecutionConfig(target_actor, target_rollout)
    t_reps, t_tp, t_pp = t_exec.rollout_parallel
    _, a_tp, _, a_cp = t_exec.actor_parallel
    all_ids = tuple(
        i.instance_id
        for i in sorted(s_t.instances, key=lambda x: x.instance_id)
        if i.state in {"WARMING", "ACTIVE"}
    )
    actor_changed = target_actor != s_t.actor_backend or s_t.actor_state == "OFFLINE"
    need_susp = actor_changed and s_t.actor_state != "OFFLINE"

    def _teardown(p: ElasticPrimitives, rids=all_ids, susp=need_susp) -> None:
        if susp:
            p.release_actor("step_boundary")
        for rid in rids:
            p.release_rollout(rid, tau=0.0)

    def _bringup(
        p: ElasticPrimitives,
        chg=actor_changed,
        ab=target_actor,
        r=t_reps,
        tp=t_tp,
        pp=t_pp,
    ):
        if chg:
            p.launch_actor(ab)
        return tuple(p.launch_rollout(tp=tp, pp=pp) for _ in range(r))

    return TransitionPlan(
        target_actor,
        target_rollout,
        (
            *((detach_awex_step(),) if s_t.awex_state == "BOUND" else ()),
            StageStep(
                "stw_teardown",
                _teardown,
                waits_retire_ids=all_ids,
                waits_actor_offline=need_susp,
                barrier=True,
            ),
            StageStep(
                "stw_bringup",
                _bringup,
                required_free_gpus=(t_exec.actor_gpus if actor_changed else 0)
                + t_reps * t_tp * t_pp,
                intra_node_width=max(t_tp, a_tp * a_cp if actor_changed else 1),
                requires_actor_offline=actor_changed,
                waits_actor_ready=actor_changed,
                barrier=True,
            ),
            attach_awex_step(),
        ),
        reason="stop_the_world",
    )


def validate_transition_plan(
    plan: TransitionPlan, gpu_pool: int, gpus_per_node: int
) -> None:
    """Reject over-capacity or node-infeasible plans before mutating live/replay state."""
    t_exec = ExecutionConfig(plan.target_actor, plan.target_rollout)
    total_target = t_exec.actor_gpus + t_exec.rollout_gpus
    if total_target > gpu_pool:
        raise ValueError(
            f"TransitionPlan ({plan.target_actor}, {plan.target_rollout}) requires "
            f"{total_target} GPUs > gpu_pool={gpu_pool}"
        )
    _, a_tp, _, a_cp = t_exec.actor_parallel
    if a_tp * a_cp > gpus_per_node:
        raise ValueError(
            f"Target Actor {plan.target_actor} intra-node width {a_tp * a_cp} > gpus_per_node={gpus_per_node}"
        )
    if t_exec.rollout_pp == 1 and t_exec.rollout_tp > gpus_per_node:
        raise ValueError(
            f"Target Rollout {plan.target_rollout} TP={t_exec.rollout_tp} > gpus_per_node={gpus_per_node}"
        )
    full_pool = set(range(gpu_pool))
    for stg in plan.stages:
        if stg.required_free_gpus > gpu_pool or stg.intra_node_width > gpus_per_node:
            raise ValueError(
                f"Stage {stg.name!r} requires {stg.required_free_gpus} GPUs "
                f"(intra={stg.intra_node_width}) exceeding pool={gpu_pool} / node={gpus_per_node}"
            )
        if stg.required_free_gpus > 0 and (
            allocate_contiguous_slots(
                full_pool, stg.required_free_gpus, gpus_per_node, stg.intra_node_width
            )
            is None
        ):
            raise ValueError(
                f"Stage {stg.name!r} cannot pack {stg.required_free_gpus} contiguous slots on pool={gpu_pool}"
            )


class LivePrimitives:
    """Executes the 6 primitives against live AReaL v2 Actor, AWEX, and Rollout."""

    def __init__(
        self,
        actor: Any,
        rollout: Any,
        pool_slots: tuple[int, ...],
        gpus_per_node: int,
        run_dir: Path,
        *,
        trainer: Any | None = None,
        on_state_change: Callable[[], None] | None = None,
    ) -> None:
        self.actor = actor
        self.rollout = rollout
        self.trainer = trainer
        self.pool_slots = tuple(pool_slots)
        self.gpus_per_node = gpus_per_node
        self.run_dir = Path(run_dir).resolve()
        self._on_state_change = on_state_change
        self.awex_state: AwexState = "BOUND" if self._actor_connected() else "DETACHED"
        self.actor_state: ActorRunState = "IDLE"
        self.actor_backend: str = str(actor.config.backend)
        self._saved_actor_snapshot: str | None = None
        self.actor_slots: tuple[int, ...] = tuple(actor.config.gpu_devices or ())
        self.replica_slots: dict[int, tuple[int, ...]] = {
            int(iid): tuple(rec.gpu_slots)
            for iid, rec in sorted(getattr(rollout, "_replicas", {}).items())
            if rec.state != "RELEASING"
        }

    def _actor_connected(self) -> bool:
        return bool(
            getattr(
                self.actor,
                "is_weight_update_connected",
                getattr(self.actor, "_weight_update_connected", True),
            )
        )

    def _notify(self) -> None:
        if self._on_state_change is not None:
            self._on_state_change()

    def free_slots(self) -> set[int]:
        used = set(self.actor_slots)
        for s in self.replica_slots.values():
            used.update(s)
        return set(self.pool_slots) - used

    def launch_rollout(
        self, tp: int, pp: int = 1, slots: tuple[int, ...] | None = None
    ) -> int:
        needed = tp * pp
        free = self.free_slots()
        chosen = (
            allocate_contiguous_slots(
                free,
                needed,
                self.gpus_per_node,
                tp if pp == 1 else max(1, needed // pp),
            )
            if slots is None
            else tuple(slots)
        )
        if chosen is None or len(chosen) != needed or not set(chosen).issubset(free):
            raise RuntimeError(
                f"Insufficient free GPU slots for launch_rollout(tp={tp}, pp={pp})"
            )
        instance_id = self.rollout.spawn_replica(
            tp=tp,
            pp=pp,
            gpu_slots=list(chosen),
            activate=False,
        )
        self.replica_slots[instance_id] = chosen
        self._notify()
        return instance_id

    def release_rollout(self, instance_id: int, tau: float = 0.0) -> None:
        def _released() -> None:
            self.replica_slots.pop(instance_id, None)
            self._notify()

        self.rollout.drain_and_remove_replica(
            instance_id=instance_id, tau=tau, on_released=_released
        )

    def detach_awex(self) -> None:
        if self._actor_connected():
            self.actor.disconnect_engine()
        self.awex_state = "DETACHED"
        self._notify()

    def attach_awex(self) -> bool:
        if self.awex_state != "DETACHED" or self._actor_connected():
            raise ValueError("attach_awex requires detach_awex first")
        if self.actor_state != "IDLE":
            return False
        ready, target_urls, guard_addrs = self.rollout.active_homogeneous_replicas()
        if not ready:
            return False
        actor_ver = int(self.actor.get_version())
        meta = getattr(self.actor, "_weight_update_meta", None)
        if meta is not None and target_urls:
            meta = meta.with_version(actor_ver)
            self.actor.connect_engine(
                self.rollout,
                meta,
                inference_urls=target_urls,
                inf_guard_addrs=guard_addrs,
            )
            self.actor.update_weights(meta)
        if hasattr(self.rollout, "activate_synced_replicas"):
            self.rollout.activate_synced_replicas(actor_ver)
        self.awex_state = "BOUND"
        self._notify()
        return True

    def release_actor(self, yield_mode: YieldMode = "step_boundary") -> None:
        if self.actor_state == "OFFLINE":
            return
        import shutil

        from areal.api.io_struct import SaveLoadMeta
        from areal.infra.utils.concurrent import run_async_task

        if self.awex_state != "DETACHED" or self._actor_connected():
            raise ValueError("release_actor requires detach_awex first")
        snap_dir = (
            self.run_dir / f"actor-state-{self.actor.get_version()}-{uuid4().hex}"
        )
        state = SaveLoadMeta(path=str(snap_dir), weight_format="raw", with_optim=True)
        prev_snap = self._saved_actor_snapshot
        self.actor_state = "SAVING"
        self._notify()
        self.actor.hold_training()
        self.actor.save(state)
        run_async_task(self.actor._async_release_engines)
        self._saved_actor_snapshot = str(snap_dir)
        if prev_snap and prev_snap != str(snap_dir):
            shutil.rmtree(prev_snap, ignore_errors=True)
        self.actor_slots = ()
        self.actor_state = "OFFLINE"
        self._notify()

    def launch_actor(
        self, actor_backend: str, slots: tuple[int, ...] | None = None
    ) -> None:
        if self.actor_state != "OFFLINE" or self._saved_actor_snapshot is None:
            raise RuntimeError("launch_actor requires a prior release_actor snapshot")
        import shutil

        from areal.api.alloc_mode import ModelAllocation
        from areal.api.io_struct import SaveLoadMeta
        from areal.infra.utils.concurrent import run_async_task

        alloc = ModelAllocation.from_str(actor_backend, name="actor")
        needed = alloc.parallel.world_size
        free = self.free_slots()
        chosen = (
            allocate_contiguous_slots(
                free,
                needed,
                self.gpus_per_node,
                alloc.parallel.tp_size * alloc.parallel.cp_size,
            )
            if slots is None
            else tuple(slots)
        )
        if chosen is None or len(chosen) != needed or not set(chosen).issubset(free):
            raise RuntimeError(
                f"Insufficient free GPU slots for launch_actor({actor_backend})"
            )

        validated = self.actor._validate_engine_rebuild(actor_backend, list(chosen))
        snap_path = self._saved_actor_snapshot
        state = SaveLoadMeta(path=snap_path, weight_format="raw", with_optim=True)
        self.actor_state = "STARTING"
        self.actor_slots = chosen
        self._notify()

        async def _bringup() -> None:
            prefetch = asyncio.create_task(
                self.actor._async_prefetch_model_state(
                    state.path, self.actor.get_version(), list(chosen)
                )
            )
            try:
                await self.actor._async_create_engines(validated, list(chosen))
            finally:
                await prefetch
            await asyncio.to_thread(self.actor.load, state)

        run_async_task(_bringup)
        self.actor.release_training(allow_detached=(self.awex_state == "DETACHED"))
        self.actor_backend = str(validated)
        if self.trainer is not None:
            self.trainer.config.actor.backend = str(validated)
            self.trainer.config.actor.gpu_devices = list(chosen)
            self.trainer.actor_alloc = alloc
        self._saved_actor_snapshot = None
        shutil.rmtree(snap_path, ignore_errors=True)
        self.actor_state = "IDLE"
        self._notify()
