# SPDX-License-Identifier: Apache-2.0

"""Isomorphic 6-primitive event simulator for Online Serving RL."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import partial
from heapq import heapify, heappop, heappush
from itertools import count, cycle, islice
from math import ceil, inf
from time import monotonic
from typing import Any, Literal, Protocol

from areal.elastic.layout import ExecutionConfig, parse_actor_parallel
from areal.elastic.modeling.contracts import RolloutConfig
from areal.elastic.modeling.cost.actor import (
    ActorMemoryRejected,
    Operators,
    publication_seconds,
)
from areal.elastic.modeling.cost.packing import WorkloadStats
from areal.elastic.modeling.profiles import (
    LoadedProfiles,
    actor_config_and_gpus,
    single_replica_rollout_config,
)
from areal.elastic.policy.capacity import (
    _joint_duration,
    agentic_forecast,
    next_step_target,
)
from areal.elastic.policy.elastic_policy import ElasticPolicy
from areal.elastic.policy.router_policy import route as default_route
from areal.elastic.primitives import (
    ActorRunState,
    ArrivalEvent,
    AwexState,
    BoundarySnapshot,
    BufferedTrajectorySummary,
    ClusterState,
    CompletionEvent,
    InferenceState,
    InflightRequestSummary,
    InstanceRoutingView,
    ReplicaState,
    RequestRoutingQuery,
    RunningSchedule,
    SnapshotInflightCall,
    SnapshotReplica,
    TrajectoryArrival,
    TransitionPlan,
    TriggerSignal,
    YieldMode,
    allocate_contiguous_slots,
    allocate_rollout_slots,
    validate_transition_plan,
)

from .inputs import Request, Turn
from .objective import EpisodeRecord, EpisodeSnapshot, TraceLedger
from .sglang_sim import (
    SGLANG_SCHEDULER,
    ReplicaSimState,
    SimCall,
    schedule_replica_step,
)


class ReplayRecorder(Protocol):
    def record_layout(
        self, now: float, actor_gpus: int, rollout_gpus: int, actor: str, rollout: str
    ) -> None: ...
    def record_switch_start(
        self, now: float, actor: str, rollout: str, plan: TransitionPlan
    ) -> int | None: ...
    def record_switch_end(self, now: float, index: int = -1) -> None: ...
    def record_ppo_update(self, now: float) -> None: ...
    def record_poll(self, now: float, signal: TriggerSignal | None) -> None: ...
    def record_planner_result(self, started, ready_at, layer, target) -> None: ...
    def record_search(self, now: float, plan: TransitionPlan | None) -> None: ...


@dataclass
class ReplicaRuntime:
    rid: int
    tp: int
    pp: int
    slots: tuple[int, ...]
    rc: RolloutConfig
    version: int
    state: ReplicaState
    inner: ReplicaSimState
    generation: int = 0
    paused_until: float = 0.0
    health_ready: bool = True
    peer_copy: bool = False
    idle_prefixes: OrderedDict[str, tuple[int, int]] = field(
        default_factory=OrderedDict
    )
    idle_tokens: int = 0

    @property
    def gpus(self) -> int:
        return len(self.slots)


@dataclass
class ReplaySchedule(RunningSchedule):
    actor_only: bool = False
    publish_after_release: bool = False
    switch_index: int | None = None


class ReplaySimulator:
    """Event-driven 6-primitive simulator sharing contracts with live AReaL elastic."""

    def __init__(
        self,
        spec: dict,
        episodes: list[dict],
        profiles: LoadedProfiles,
        *,
        router_fn: Callable[[RequestRoutingQuery, InferenceState], int | None]
        | None = None,
        elastic_policy: Any | None = None,
        poll_interval_s: float = 10.0,
        snapshot: BoundarySnapshot | None = None,
        timeline: ReplayRecorder | None = None,
        gpu_limit: int | None = None,
        midstep_expansion: bool = False,
        midstep_shrink: bool = False,
        step_training: bool = False,
        actor_prefix: Literal["reuse", "segmented"] | None = None,
        rollout_kv_cache: bool = False,
        kv_routing: bool = False,
    ) -> None:
        self.timeline = timeline
        self.rollout_kv_cache = rollout_kv_cache or (
            snapshot is not None and snapshot.rollout_kv_cache
        )
        self.kv_routing = kv_routing and self.rollout_kv_cache
        self.prefill_tokens = self.kv_hit_tokens = 0
        self.kv_evicted = self.kv_invalidated = self.kv_released = 0
        self.actor_prefix = actor_prefix
        self.midstep_expansion = midstep_expansion
        self.midstep_shrink = midstep_shrink
        self.gradient_copy_GBps = spec["runtime"].get("gradient_copy_GBps", 32.0)
        if (midstep_expansion or midstep_shrink) and not self.gradient_copy_GBps > 0:
            raise ValueError("gradient_copy_GBps must be positive")
        self._step_rounds: list = []
        self.spec = spec
        self.router_fn = router_fn
        self.elastic_policy = elastic_policy
        self.poll_interval_s = poll_interval_s
        self.parallel_rollout_scale_out = (
            bool(spec["runtime"].get("parallel_rollout_scale_out"))
            and isinstance(elastic_policy, ElasticPolicy)
            and not elastic_policy.enable_heterogeneous
        )

        self.gpu_limit = gpu_limit
        self.gpu_pool = (
            int(spec["cluster"]["gpu_pool"]) if gpu_limit is None else gpu_limit
        )
        self.gpus_per_node: int = int(spec["cluster"].get("gpus_per_node", 8))
        self.batch_size: int = int(spec["runtime"]["batch_size"])
        self.max_staleness: int = int(spec["runtime"]["max_staleness"])
        self.concurrency_mode = spec["runtime"].get(
            "rollout_concurrency_mode", "shared"
        )
        if self.concurrency_mode not in {"shared", "per_replica"}:
            raise ValueError(
                f"Unknown rollout_concurrency_mode: {self.concurrency_mode}"
            )
        self._probe_only = bool(spec["runtime"].get("probe_serving_only", False))
        self._probe_cached = (
            spec["runtime"].get("probe_cached_tokens", 0) if self._probe_only else 0
        )
        self._probe_prefixes: dict[str, int] = {}
        self.step_training = step_training
        self._turn_history = deque(maxlen=self.batch_size)
        self.max_concurrent_sessions = (
            self.batch_size
            * (self.max_staleness if self._probe_only else self.max_staleness + 1)
            if self.concurrency_mode == "shared"
            else 0
        )
        self.rollout_per_replica_limit = (
            spec["runtime"].get("max_batch_sequences", self.batch_size)
            if self.concurrency_mode == "per_replica"
            else None
        )
        sequence_limit = (
            self.max_concurrent_sessions
            if self.rollout_per_replica_limit is None
            else self.rollout_per_replica_limit
        )
        if self.rollout_per_replica_limit is not None or sequence_limit:
            profiles = replace(
                profiles,
                rollout_template=replace(
                    profiles.rollout_template, max_batch_sequences=sequence_limit
                ),
            )
        self.profiles = profiles
        self.buffer_capacity = None
        self._pruned_at_version = None
        self.on_demand = (
            gpu_limit is None and spec["cluster"].get("pool_mode") == "on_demand"
        )
        self.timings: dict[str, float] = dict(spec["runtime"]["stage_timings"])

        start_t = snapshot.t0 if snapshot is not None else 0.0
        obj = spec["objective"]
        self.ledger = TraceLedger(
            gpu_pool=self.gpu_pool,
            ttft_slo=float(obj["ttft_seconds"]),
            tpot_slo=float(obj["tpot_seconds"]),
            k_serve=float(obj["k_serve"]),
            k_train=float(obj["k_train"]),
            max_staleness=self.max_staleness,
            start_time=start_t,
        )

        self.now: float = start_t
        self._serial = count()
        self.events: list[tuple[float, int, str, object]] = []
        self._next_rid = count()
        self._starting_rollouts: list[int] = []

        self.shapes: dict[str, tuple[Turn, ...]] = {}
        self._has_multiturn = False
        self._tool_returns: dict[str, tuple[float, int]] = {}
        self.waiting: dict[str, SimCall] = {}
        self._waiting_admitted: dict[str, None] = {}
        self.active_episodes: set[str] = set()
        self._admitted_episodes: set[str] = set()
        self._admission_times: dict[str, float] = {}
        self._next_actor: tuple[int, str, str, float | None] | None = None
        self.ready_buffer: deque[tuple[str, int]] = deque()
        self.routing_dirty: bool = True

        self._actor_step_token: int = 0
        self._step_start = self._step_end = start_t
        self._inflight_actor_batch: list[tuple[str, int]] = []
        self._pending_actor_suspend: Literal[
            "none", "immediate_mb", "step_boundary"
        ] = "none"
        self._attach_exclude: tuple[int, ...] = ()
        self._standby_actor_slots: tuple[int, ...] = ()
        self._standby_actor_backend: str | None = None
        self._standby_actor_incremental: bool = False
        self._recent_ep_arrivals: deque[float] = deque()
        self._emitted_tokens = 0
        self._output_samples = deque([(start_t, 0)])
        self._output_tps = None
        self._recent_call_arrivals: deque[ArrivalEvent] = deque()
        self._recent_prefills: deque[tuple[float, int, int]] = deque()
        self._recent_call_completions: deque[CompletionEvent] = deque()
        self._recent_traj_completions: deque[TrajectoryArrival] = deque()
        self._hold_next_step = False
        self._pending_attach_awex: bool = False
        self._search_in_progress = False
        self._deferred_target = None
        self._running_schedule: ReplaySchedule | None = None
        self._rollout_scale_out: ReplaySchedule | None = None

        if snapshot is None:
            init_actor = spec["initial_layout"]["actor"]
            init_rollout = spec["initial_layout"]["rollout"]
            self.actor_str: str = init_actor
            self.actor_cfg, a_gpus = actor_config_and_gpus(profiles, init_actor)
            self.actor_state: ActorRunState = "IDLE"
            self.actor_version: int = 0
            self.awex_state: AwexState = "BOUND"
            self.rollout_target_str: str = init_rollout

            init_reps, init_tp, init_pp = ExecutionConfig(
                init_actor, init_rollout
            ).rollout_parallel
            r_total = init_reps * init_tp * init_pp
            if a_gpus + r_total > self.gpu_pool:
                raise ValueError("Initial layout exceeds GPU pool")

            all_slots = set(range(self.gpu_pool))
            r_slots = sorted(all_slots)[:r_total]
            self.actor_slots: tuple[int, ...] = tuple(
                sorted(all_slots - set(r_slots))[:a_gpus]
            )
            self.replicas: dict[int, ReplicaRuntime] = {}
            rc0 = single_replica_rollout_config(profiles, init_tp, init_pp)
            w = init_tp * init_pp
            for i in range(init_reps):
                rid = next(self._next_rid)
                self.replicas[rid] = ReplicaRuntime(
                    rid,
                    init_tp,
                    init_pp,
                    tuple(r_slots[i * w : (i + 1) * w]),
                    rc0,
                    0,
                    "ACTIVE",
                    ReplicaSimState.for_config(rc0),
                )
        else:
            self._restore_from_snapshot(snapshot)
            if snapshot.inflight_calls or snapshot.ready_buffer:
                self._push(start_t, "snapshot_ready", None)

        if gpu_limit is not None and isinstance(elastic_policy, ElasticPolicy):
            # Test a full batch: even a DP that fits in memory may not pack it.
            cfg = self.actor_cfg
            p = cfg.parallel
            self._wake_actor = self.actor_str
            n, size = self.batch_size, cfg.max_tokens_per_mb
            work = WorkloadStats(n, n * size, sequence_lengths=(size,) * n)
            layout = ExecutionConfig(self.actor_str, self.rollout_target_str)
            available = self.gpu_pool - layout.rollout_tp * layout.rollout_pp
            max_dp = available // (p.tp * p.pp * p.cp)
            for dp in range(1, min(n, max_dp) + 1):
                candidate = replace(cfg, parallel=replace(p, dp=dp))
                if not profiles.actor_model.estimate(candidate, work).infeasible:
                    self._wake_actor = f"megatron:d{dp}t{p.tp}p{p.pp}c{p.cp}"
                    break
        self.arrivals_remaining = 0
        self._pending_arrivals = deque()
        self._probe_refills = None
        if self._probe_only and (width := spec["runtime"].get("probe_episodes")):
            self._probe_remaining = spec["runtime"]["probe_scored"]
            self._probe_refills = iter(episodes)
            episodes = islice(self._probe_refills, width)
        self._add_arrivals(
            ep
            for ep in episodes
            if float(ep["available_at"]) >= start_t - 1e-9
            and ep["episode_id"] not in self.ledger.episodes
        )
        if self.elastic_policy is not None:
            self._push(start_t + self.poll_interval_s, "poll", None)
        self._assert_slot_invariants()
        self._sync_ledger()

    def _add_arrivals(self, episodes) -> None:
        """Append one input block after the previous block has arrived."""
        arrivals = []
        for ep in episodes:
            eid = ep["episode_id"]
            if self._probe_only and ep.get("cached_tokens"):
                self._probe_prefixes[eid] = ep["cached_tokens"]
            if "turns" in ep:
                turns = tuple(Turn(**turn) for turn in ep["turns"])
                if (
                    not turns
                    or turns[-1].tool_seconds is not None
                    or any(turn.tool_seconds is None for turn in turns[:-1])
                ):
                    raise ValueError(f"Invalid tool waits for {eid}")
            else:
                turns = (Turn(int(ep["input_tokens"]), int(ep["output_tokens"])),)
            self._has_multiturn |= len(turns) > 1
            plen = sum(turn.input_tokens for turn in turns)
            rlen = sum(turn.output_tokens for turn in turns)
            at = max(self.now, float(ep["available_at"]))
            self.shapes[eid] = turns
            self.ledger.episodes[eid] = EpisodeRecord(
                eid, ep.get("phase", "window"), plen, rlen, float(ep["available_at"])
            )
            arrivals.append((at, next(self._serial), "arrival", (eid, at)))
        self.arrivals_remaining += len(arrivals)
        self._pending_arrivals.extend(sorted(arrivals))
        if self._pending_arrivals:
            heappush(self.events, self._pending_arrivals.popleft())

    def _offer_turn(self, eid: str, index: int, at: float) -> None:
        turns = self.shapes[eid]
        turn = turns[index]
        call_id = f"{eid}/turn-{index}" if len(turns) > 1 else eid
        if len(turns) > 1:
            ep = self.ledger.episodes[eid]
            ep.calls.append(
                EpisodeRecord(
                    call_id,
                    ep.phase,
                    turn.input_tokens,
                    turn.output_tokens,
                    at,
                )
            )
        if eid not in self.ledger.initial_buffer_ids:
            self._recent_call_arrivals.append(
                ArrivalEvent(call_id, at, turn.input_tokens)
            )
        self.waiting[eid] = SimCall(
            eid,
            index,
            next(self._serial),
            at,
            Request(f"turn-{index}", turn.input_tokens, turn.output_tokens),
            cached_tokens=min(
                self._probe_prefixes.pop(eid, self._probe_cached), turn.input_tokens - 1
            ),
        )
        if eid in self._admitted_episodes:
            self._waiting_admitted[eid] = None
        self.routing_dirty = True

    def _finish_turn(self, eid: str, call: SimCall, version: int) -> None:
        ep = self.ledger.episodes[eid]
        if ep.calls:
            record = ep.calls[-1]
            record.completed_at = self.now
            if record.policy_version is None:
                record.policy_version = version
        else:
            record = ep
            if record.policy_version is None:
                record.policy_version = version
        if call.version_tokens:
            record.version_tokens = dict(call.version_tokens)
        turns = self.shapes[eid]
        turn = turns[call.index]
        if eid not in self.ledger.initial_buffer_ids:
            self._recent_call_completions.append(
                CompletionEvent(
                    record.episode_id,
                    record.offered_at,
                    self.now,
                    record.input_tokens,
                    record.output_tokens,
                    record.ttft or 0.0,
                    record.tpot or 0.0,
                    record.aborts,
                )
            )
        wait = turn.tool_seconds
        if wait is not None:
            at, index = self.now + wait, call.index + 1
            self._tool_returns[eid] = (at, index)
            self._push(at, "tool_return", (eid, index))
        else:
            ep.completed_at = self.now
            record.completed_at = self.now
            if eid not in self.ledger.initial_buffer_ids:
                admitted = self._admission_times.pop(eid, ep.offered_at)
                if self.step_training:
                    self._turn_history.append(
                        tuple(
                            (
                                max(admitted, c.offered_at),
                                c.completed_at,
                                c.output_tokens,
                            )
                            for c in ep.calls or (ep,)
                        )
                    )
                self._recent_traj_completions.append(
                    TrajectoryArrival(
                        self.now,
                        tuple(
                            (turn.input_tokens, turn.output_tokens)
                            for turn in self._actor_turns(eid)
                        ),
                        max(0.0, self.now - admitted),
                    )
                )
            self.active_episodes.discard(eid)
            self._admitted_episodes.discard(eid)
            if ep.calls:
                version = min(
                    turn.policy_version
                    for turn in ep.calls
                    if turn.policy_version is not None
                )
            ep.policy_version = version
            self._enqueue_ready_episode(eid, version)

    def _restore_from_snapshot(self, snap: BoundarySnapshot) -> None:
        self.actor_str = snap.actor_backend
        self.actor_cfg, _ = actor_config_and_gpus(self.profiles, snap.actor_backend)
        self.actor_state = "OFFLINE" if snap.actor_state == "OFFLINE" else "IDLE"
        self.actor_version = snap.actor_version
        self.actor_slots = () if self.actor_state == "OFFLINE" else snap.actor_slots
        self.awex_state = snap.awex_state
        self.rollout_target_str = snap.rollout_target_backend

        self.replicas = {}
        max_rid = -1
        for srep in snap.replicas:
            max_rid = max(max_rid, srep.instance_id)
            state: ReplicaState = "ACTIVE" if srep.state == "WARMING" else srep.state
            if state == "RELEASING":
                continue
            rc = single_replica_rollout_config(self.profiles, srep.tp, srep.pp)
            self.replicas[srep.instance_id] = ReplicaRuntime(
                srep.instance_id,
                srep.tp,
                srep.pp,
                srep.slots,
                rc,
                srep.version,
                state,
                ReplicaSimState.for_config(rc),
                idle_prefixes=OrderedDict(
                    (eid, (i, n)) for eid, i, n in srep.idle_prefixes
                ),
                idle_tokens=sum(n for _, _, n in srep.idle_prefixes),
            )
        self._next_rid = count(max_rid + 1)

        self._has_multiturn = bool(snap.multiturn_episodes)
        for episode in snap.multiturn_episodes:
            eid = episode.record.episode_id
            self.shapes[eid] = episode.turns
            self.ledger.episodes[eid] = deepcopy(episode.record)
            if episode.tool_return is not None:
                at, index = episode.tool_return
                self.active_episodes.add(eid)
                self._admitted_episodes.add(eid)
                self._tool_returns[eid] = episode.tool_return
                self._push(at, "tool_return", (eid, index))

        for scall in snap.inflight_calls:
            eid = scall.episode_id
            if eid not in self.ledger.episodes:
                self.shapes[eid] = (
                    Turn(scall.orig_input_tokens, scall.orig_output_tokens),
                )
                self.ledger.episodes[eid] = EpisodeRecord(
                    eid,
                    scall.phase,
                    scall.orig_input_tokens,
                    scall.orig_output_tokens,
                    scall.offered_at,
                    first_token_at=scall.first_token_at,
                    aborts=scall.aborts,
                    reprefill_tokens=scall.reprefill_tokens,
                )
            index = max(0, len(self.ledger.episodes[eid].calls) - 1)
            self.active_episodes.add(eid)
            if (
                index > 0
                or scall.prefilled
                or scall.generated
                or scall.retained
                or scall.aborts
            ):
                self._admitted_episodes.add(eid)
            self.waiting[eid] = SimCall(
                eid,
                index,
                next(self._serial),
                scall.offered_at,
                Request(
                    f"turn-{index}", scall.cur_input_tokens, scall.cur_output_tokens
                ),
                prefilled=scall.prefilled,
                generated=scall.generated,
                retained=scall.retained,
                first=scall.first_token_at,
                cached_tokens=scall.cached_tokens,
                kv_version=scall.kv_version,
                prefill_started=bool(scall.prefilled),
            )
            if eid in self._admitted_episodes:
                self._waiting_admitted[eid] = None
            if (
                scall.assigned_instance_id is not None
                and scall.assigned_instance_id in self.replicas
            ):
                self._admit_to_replica(eid, scall.assigned_instance_id)

        for bitem in snap.ready_buffer:
            eid = bitem.episode_id
            self.ledger.initial_buffer_ids.add(eid)
            self.shapes.setdefault(
                eid, (Turn(bitem.input_tokens, bitem.output_tokens),)
            )
            if eid not in self.ledger.episodes:
                self.ledger.episodes[eid] = EpisodeRecord(
                    eid,
                    "buffered",
                    bitem.input_tokens,
                    bitem.output_tokens,
                    snap.t0,
                    completed_at=snap.t0,
                )
            self.ready_buffer.append((eid, bitem.version))

        for rec in self.ledger.episodes.values():
            if rec.episode_id in self.ledger.initial_buffer_ids:
                continue
            if rec.offered_at <= snap.t0 + 1e-9:
                self._recent_ep_arrivals.append(rec.offered_at)
            for c_rec in rec.calls or [rec]:
                if c_rec.offered_at <= snap.t0 + 1e-9:
                    self._recent_call_arrivals.append(
                        ArrivalEvent(
                            c_rec.episode_id, c_rec.offered_at, c_rec.input_tokens
                        )
                    )
                if (
                    c_rec.completed_at is not None
                    and c_rec.completed_at <= snap.t0 + 1e-9
                ):
                    self._recent_call_completions.append(
                        CompletionEvent(
                            c_rec.episode_id,
                            c_rec.offered_at,
                            c_rec.completed_at,
                            c_rec.input_tokens,
                            c_rec.output_tokens,
                            c_rec.ttft or 0.0,
                            c_rec.tpot or 0.0,
                            c_rec.aborts,
                        )
                    )
            if rec.completed_at is not None and rec.completed_at <= snap.t0 + 1e-9:
                self._recent_traj_completions.append(
                    TrajectoryArrival(
                        rec.completed_at,
                        tuple(
                            (turn.input_tokens, turn.output_tokens)
                            for turn in self._actor_turns(rec.episode_id)
                        ),
                    )
                )

    def _snap_call(
        self, eid: str, call: SimCall, rid: int | None
    ) -> SnapshotInflightCall:
        rec = self.ledger.episodes[eid]
        if rec.calls:
            rec = rec.calls[-1]
        return SnapshotInflightCall(
            eid,
            rec.phase,
            rec.offered_at,
            rec.input_tokens,
            rec.output_tokens,
            call.request.input_tokens,
            call.request.output_tokens,
            call.prefilled,
            call.generated,
            call.retained,
            rec.first_token_at,
            rec.aborts,
            rec.reprefill_tokens,
            rid,
            call.cached_tokens,
            call.kv_version,
        )

    def export_snapshot(self) -> BoundarySnapshot:
        s_replicas = tuple(
            SnapshotReplica(
                r.rid,
                r.tp,
                r.pp,
                r.slots,
                r.version,
                r.state,
                tuple((eid, i, n) for eid, (i, n) in r.idle_prefixes.items()),
            )
            for r in sorted(self.replicas.values(), key=lambda x: x.rid)
            if r.state != "RELEASING"
        )
        s_calls = [
            self._snap_call(eid, call, None) for eid, call in self.waiting.items()
        ]
        for rid, rep in sorted(self.replicas.items()):
            s_calls.extend(
                self._snap_call(eid, call, rid) for eid, call in rep.inner.rows.items()
            )
        s_buf = tuple(
            BufferedTrajectorySummary(
                eid,
                ver,
                self.ledger.episodes[eid].input_tokens,
                self.ledger.episodes[eid].output_tokens,
            )
            for eid, ver in self.ready_buffer
        )
        multiturn = ()
        if self._has_multiturn:
            # Keep enough episode history to resume a call, a tool wait, or PPO.
            episode_ids = [call.episode_id for call in s_calls]
            episode_ids.extend(self._tool_returns)
            episode_ids.extend(item.episode_id for item in s_buf)
            multiturn = tuple(
                EpisodeSnapshot(
                    deepcopy(self.ledger.episodes[eid]),
                    self.shapes[eid],
                    self._tool_returns.get(eid),
                )
                for eid in episode_ids
                if len(self.shapes[eid]) > 1
            )
        return BoundarySnapshot(
            self.now,
            self.actor_str,
            self.actor_state,
            self.actor_version,
            self.actor_slots,
            self.awex_state,
            self.rollout_target_str,
            s_replicas,
            tuple(s_calls),
            s_buf,
            multiturn,
            self.rollout_kv_cache,
        )

    # -- Physical GPU slot invariants & views -------------------------------

    def _free_slot_set(self) -> set[int]:
        used = set(self.actor_slots) | set(self._standby_actor_slots)
        for rep in self.replicas.values():
            used.update(rep.slots)
        return set(range(self.gpu_pool)) - used

    def _assert_slot_invariants(self) -> None:
        seen: set[int] = set()
        if self.actor_state == "OFFLINE":
            assert not self.actor_slots, "OFFLINE Actor must release all GPU slots"
        for s in (*self.actor_slots, *self._standby_actor_slots):
            assert 0 <= s < self.gpu_pool and s not in seen, (
                f"Actor slot conflict on GPU {s}"
            )
            seen.add(s)
        for rep in self.replicas.values():
            if rep.pp == 1 and rep.tp > 1:
                assert len({s // self.gpus_per_node for s in rep.slots}) == 1
            for s in rep.slots:
                assert 0 <= s < self.gpu_pool and s not in seen, (
                    f"Replica {rep.rid} conflict on GPU {s}"
                )
                seen.add(s)

    @property
    def occupied_gpus(self) -> int:
        return (
            len(self.actor_slots)
            + len(self._standby_actor_slots)
            + sum(len(r.slots) for r in self.replicas.values())
        )

    def _push(self, at: float, kind: str, payload: object = None) -> None:
        heappush(self.events, (at, next(self._serial), kind, payload))

    def _sync_ledger(self) -> None:
        has_active = any(r.state == "ACTIVE" for r in self.replicas.values())
        demand_open = (
            self.arrivals_remaining > 0
            or bool(self.waiting)
            or any(r.inner.rows for r in self.replicas.values())
        )
        occupied = self.occupied_gpus
        self.ledger.advance_clock(self.now, occupied, has_active, demand_open)
        if self.timeline is not None:
            actor_gpus = len(self.actor_slots) + len(self._standby_actor_slots)
            self.timeline.record_layout(
                self.now,
                actor_gpus,
                occupied - actor_gpus,
                self.actor_str,
                self.rollout_target_str,
            )

    def inference_state(self, call: SimCall | None = None) -> InferenceState:
        return InferenceState(
            now=self.now,
            instances=tuple(
                InstanceRoutingView(
                    rid,
                    rep.state,
                    rep.tp,
                    rep.pp,
                    rep.slots,
                    len(rep.inner.rows),
                    rep.rc.max_batch_sequences,
                    rep.inner.reserved_tokens,
                    rep.rc.kv_capacity_tokens,
                    rep.paused_until > self.now + 1e-9,
                    self._prefix_hit(rep, call) if call is not None else 0,
                )
                for rid, rep in sorted(self.replicas.items())
            ),
        )

    def cluster_state(
        self, lookback_s: float = 60.0, *, include_snapshot: bool = True
    ) -> ClusterState:
        inf = self.inference_state()
        snapshot = self.export_snapshot() if include_snapshot else None
        if snapshot is not None:
            inflight = tuple(
                InflightRequestSummary(
                    c.episode_id,
                    c.assigned_instance_id,
                    c.orig_input_tokens,
                    c.retained + c.generated,
                    max(0, c.cur_output_tokens - c.generated),
                    c.offered_at,
                )
                for c in snapshot.inflight_calls
            )
            s_buf = snapshot.ready_buffer
        else:
            inflight_list = []
            for eid, call in self.waiting.items():
                rec = self.ledger.episodes[eid]
                if rec.calls:
                    rec = rec.calls[-1]
                inflight_list.append(
                    InflightRequestSummary(
                        eid,
                        None,
                        rec.input_tokens,
                        call.retained + call.generated,
                        max(0, call.request.output_tokens - call.generated),
                        rec.offered_at,
                    )
                )
            for rid, rep in sorted(self.replicas.items()):
                for eid, call in rep.inner.rows.items():
                    rec = self.ledger.episodes[eid]
                    if rec.calls:
                        rec = rec.calls[-1]
                    inflight_list.append(
                        InflightRequestSummary(
                            eid,
                            rid,
                            rec.input_tokens,
                            call.retained + call.generated,
                            max(0, call.request.output_tokens - call.generated),
                            rec.offered_at,
                        )
                    )
            inflight = tuple(inflight_list)
            s_buf = tuple(
                BufferedTrajectorySummary(
                    eid,
                    ver,
                    self.ledger.episodes[eid].input_tokens,
                    self.ledger.episodes[eid].output_tokens,
                )
                for eid, ver in self.ready_buffer
            )

        # Keep up to max(lookback_s, 300s) in sliding deques so fallback lookups remain intact.
        retain_cutoff = self.now - max(lookback_s, 300.0)
        while self._recent_prefills and self._recent_prefills[0][0] < retain_cutoff:
            self._recent_prefills.popleft()
        while (
            self._recent_call_arrivals
            and self._recent_call_arrivals[0].offered_at < retain_cutoff
        ):
            self._recent_call_arrivals.popleft()
        while (
            self._recent_call_completions
            and self._recent_call_completions[0].completed_at < retain_cutoff
        ):
            self._recent_call_completions.popleft()
        while (
            self._recent_traj_completions
            and self._recent_traj_completions[0].ready_at < retain_cutoff
        ):
            self._recent_traj_completions.popleft()

        win_start = self.now - lookback_s
        win_end = self.now + 1e-9
        arrivals = tuple(
            ev
            for ev in self._recent_call_arrivals
            if win_start <= ev.offered_at <= win_end
        )
        completions = tuple(
            ev
            for ev in self._recent_call_completions
            if win_start <= ev.completed_at <= win_end
        )
        trajs = tuple(
            tr
            for tr in self._recent_traj_completions
            if win_start <= tr.ready_at <= win_end
        )
        return ClusterState(
            self.now,
            self.gpu_pool,
            self.gpus_per_node,
            self.batch_size,
            self.max_staleness,
            self.buffer_capacity,
            self.ledger.ttft_slo,
            self.ledger.tpot_slo,
            dict(self.timings),
            self.actor_str,
            self.actor_state,
            self.actor_version,
            self.actor_slots,
            self.rollout_target_str,
            tuple(sorted(self._free_slot_set())),
            self.awex_state,
            self._running_schedule is not None or self._rollout_scale_out is not None,
            inf.instances,
            len(self.waiting),
            inflight,
            s_buf,
            arrivals,
            completions,
            snapshot,
            rollout_concurrency_mode=self.concurrency_mode,
            rollout_per_replica_limit=self.rollout_per_replica_limit,
            rollout_output_tps=self._output_tps,
            recent_prefills=tuple(
                p for p in self._recent_prefills if p[0] >= win_start
            ),
            recent_trajectories=trajs,
        )

    # -- 6 Atomic Primitives ------------------------------------------------

    def _pub_seconds(self, rcs: tuple[RolloutConfig, ...]) -> float:
        am = self.profiles.actor_model
        return publication_seconds(
            am.model,
            am.hardware,
            self.actor_cfg.parallel,
            rcs,
            weight_bytes=am.model.total_parameters * 2,
            hbm_efficiency=am.efficiency.hbm,
            bandwidth=self.profiles.publication_GBps,
        )

    def launch_rollout(
        self,
        tp: int,
        pp: int = 1,
        slots: tuple[int, ...] | None = None,
        *,
        peer_copy: bool = False,
    ) -> int:
        free = self._free_slot_set()
        needed = tp * pp
        chosen = (
            allocate_rollout_slots(free, tp, pp, self.gpus_per_node)
            if slots is None
            else tuple(slots)
        )
        if chosen is None or len(chosen) != needed or not set(chosen).issubset(free):
            raise RuntimeError(
                f"launch_rollout(tp={tp}, pp={pp}) cannot allocate {needed} free slots"
            )
        rc = single_replica_rollout_config(self.profiles, tp, pp)
        rid = next(self._next_rid)
        self.replicas[rid] = ReplicaRuntime(
            rid,
            tp,
            pp,
            chosen,
            rc,
            0,
            "WARMING",
            ReplicaSimState.for_config(rc),
            health_ready=False,
            peer_copy=peer_copy,
        )
        self._assert_slot_invariants()
        self._sync_ledger()
        if not self._starting_rollouts:
            self._push(self.now, "rollouts_starting", None)
        self._starting_rollouts.append(rid)
        return rid

    def _schedule_rollout_ready(self) -> None:
        replicas = [
            self.replicas[rid]
            for rid in self._starting_rollouts
            if rid in self.replicas and self.replicas[rid].state == "WARMING"
        ]
        self._starting_rollouts.clear()
        costs = self.profiles.cutover
        cold = [rep for rep in replicas if not rep.peer_copy]
        for rep in replicas:
            if rep.peer_copy:
                self._push(
                    self.now + costs.rollout_peer_ready_s, "replica_warmed", rep.rid
                )
        if not cold:
            return
        ready_seconds = costs.rollout_ready_seconds(
            self.profiles.rollout_model.model,
            [(rep.rc, rep.slots) for rep in cold],
            self.gpus_per_node,
        )
        for rep, seconds in zip(cold, ready_seconds):
            self._push(self.now + seconds, "replica_warmed", rep.rid)

    def activate_clones(self, source: int) -> None:
        donor = self.replicas[source]
        for rep in self.replicas.values():
            if rep.peer_copy and rep.state == "WARMING":
                assert donor.state == "ACTIVE" and rep.health_ready
                assert (rep.tp, rep.pp) == (donor.tp, donor.pp)
                self._install_weights(rep, donor.version)
                rep.paused_until = donor.paused_until
                rep.peer_copy = False
                rep.state = "ACTIVE"
        self.routing_dirty = True
        self._sync_ledger()

    def release_rollout(self, instance_id: int, tau: float = 0.0) -> None:
        rep = self.replicas.get(instance_id)
        if rep is None or rep.state in {"DRAINING", "RELEASING"}:
            return
        if tau <= 1e-9 or not rep.inner.rows:
            self._abort_and_release_replica(instance_id)
            return
        rep.state = "DRAINING"
        self.routing_dirty = True
        self._push(self.now + tau, "drain_timeout", instance_id)

    def detach_awex(self) -> None:
        self.awex_state = "DETACHED"
        self._pending_attach_awex = False

    def _install_weights(self, rep: ReplicaRuntime, version: int) -> None:
        if rep.version == version:
            return
        rep.version = version
        if not self.rollout_kv_cache:
            return
        self.kv_invalidated += rep.idle_tokens
        rep.idle_prefixes.clear()
        rep.idle_tokens = 0
        # A routed request may still be waiting for its first prefill batch.
        for call in rep.inner.rows.values():
            if not call.prefill_started:
                self.kv_invalidated += call.cached_tokens
                rep.inner.tracked_kv -= call.cached_tokens
                call.cached_tokens = 0
                call.kv_version = version

    def _publish_step(self) -> None:
        # Resolve the recipients once, after any concurrent shrink has finished.
        active = [r for r in self.replicas.values() if r.state == "ACTIVE"]
        if (
            self.awex_state == "BOUND"
            and active
            and len({(r.tp, r.pp) for r in active}) == 1
        ):
            self.actor_state = "PUBLISHING"
            end = self.now + self._pub_seconds((active[0].rc,))
            for rep in active:
                rep.paused_until = max(rep.paused_until, end)
                self._install_weights(rep, self.actor_version)
                self._push(rep.paused_until, "replica_unpaused", rep.rid)
            self._push(end, "actor_published")
        else:
            self.actor_state = "IDLE"
            self._try_start_attach()
            self._advance_schedule()

    def attach_awex(self, exclude: tuple[int, ...] = ()) -> bool:
        if self.awex_state != "DETACHED":
            raise ValueError("attach_awex requires detach_awex first")
        self._attach_exclude = exclude
        self._pending_attach_awex = True
        self._try_start_attach()
        return False

    def _try_start_attach(self) -> None:
        if not self._pending_attach_awex or self.actor_state != "IDLE":
            return
        replicas = tuple(
            r
            for rid, r in self.replicas.items()
            if rid not in self._attach_exclude and not r.peer_copy
        )
        if not replicas or any(
            r.state in {"DRAINING", "RELEASING"} or not r.health_ready for r in replicas
        ):
            return
        if len({(r.tp, r.pp) for r in replicas}) > 1:
            return
        published_at = self.now + self._pub_seconds((replicas[0].rc,))
        self._pending_attach_awex = False
        self.actor_state = "PUBLISHING"
        for rep in replicas:
            rep.paused_until = max(rep.paused_until, published_at)
        self._push(published_at, "awex_attached", None)

    def prepare_actor(self, backend: str, *, incremental: bool = False) -> None:
        cfg, needed = actor_config_and_gpus(self.profiles, backend)
        cur_gpus = len(self.actor_slots)
        if incremental and cur_gpus > 0:
            self._standby_actor_incremental = True
            delta = needed - cur_gpus
            if delta <= 0:
                self._standby_actor_slots = ()
                if delta < 0 and self._resize_in_step(backend):
                    return
                self._standby_actor_backend = backend
                return
            slots = allocate_contiguous_slots(
                self._free_slot_set(),
                delta,
                self.gpus_per_node,
                cfg.parallel.tp * cfg.parallel.cp,
            )
            if slots is None:
                raise RuntimeError("Insufficient free slots to stage incremental Actor")
            self._standby_actor_slots = slots
            self._push(
                self.now + self.profiles.cutover.actor_engine_s,
                "actor_prepared",
                backend,
            )
            self._sync_ledger()
            return
        self._standby_actor_incremental = False
        slots = allocate_contiguous_slots(
            self._free_slot_set(),
            needed,
            self.gpus_per_node,
            cfg.parallel.tp * cfg.parallel.cp,
        )
        if slots is None:
            raise RuntimeError("Insufficient free slots to stage the new Actor")
        self._standby_actor_slots = slots
        self._push(
            self.now + self.profiles.cutover.actor_engine_s, "actor_prepared", backend
        )
        self._sync_ledger()

    def handoff_actor(self) -> None:
        if (
            self.actor_state != "IDLE"
            or self.awex_state != "DETACHED"
            or self._standby_actor_backend is None
        ):
            raise RuntimeError(
                "Actor handoff requires a prepared group at a detached PPO boundary"
            )
        if self._standby_actor_incremental:
            self.actor_state = "SAVING"
            self._push(
                self.now + self.profiles.cutover.actor_reshard_s, "actor_handoff"
            )
            return
        target, _ = actor_config_and_gpus(self.profiles, self._standby_actor_backend)
        model = self.profiles.actor_model
        cost = self.profiles.cutover
        save = cost.actor_save_seconds(
            model, self.actor_cfg.parallel, self.actor_slots, self.gpus_per_node
        )
        restore = cost.actor_state_load_seconds(
            model,
            self.actor_cfg.parallel,
            target.parallel,
            self._standby_actor_slots,
            self.gpus_per_node,
        )
        self.actor_state = "SAVING"
        self._push(self.now + save + restore, "actor_handoff")

    def release_actor(self, yield_mode: YieldMode = "step_boundary") -> None:
        if self.actor_state in {"OFFLINE", "SAVING"}:
            return
        if self.awex_state != "DETACHED":
            raise ValueError("release_actor requires detach_awex first")
        if self.actor_state == "IDLE" or yield_mode == "immediate_mb":
            self._suspend_actor_now()
        else:
            self._pending_actor_suspend = "step_boundary"

    def _suspend_actor_now(self) -> None:
        if self.actor_state in {"OFFLINE", "SAVING"}:
            return
        if self.actor_state == "TRAINING" and self._inflight_actor_batch:
            self._pruned_at_version = None
            for item in reversed(self._inflight_actor_batch):
                self.ready_buffer.appendleft(item)
            self._inflight_actor_batch = []
        self._actor_step_token += 1
        self.actor_state = "SAVING"
        save_s = self.profiles.cutover.actor_save_seconds(
            self.profiles.actor_model,
            self.actor_cfg.parallel,
            self.actor_slots,
            self.gpus_per_node,
        )
        self._push(
            self.now + save_s + self.timings["actor_release_s"],
            "actor_offline",
            None,
        )

    def launch_actor(
        self, actor_backend: str, slots: tuple[int, ...] | None = None
    ) -> None:
        if self.actor_state != "OFFLINE":
            raise RuntimeError(
                f"launch_actor requires Actor OFFLINE, got {self.actor_state}"
            )
        target_cfg, needed = actor_config_and_gpus(self.profiles, actor_backend)
        free = self._free_slot_set()
        chosen = (
            allocate_contiguous_slots(
                free,
                needed,
                self.gpus_per_node,
                target_cfg.parallel.tp * target_cfg.parallel.cp,
            )
            if slots is None
            else tuple(slots)
        )
        if chosen is None or len(chosen) != needed or not set(chosen).issubset(free):
            raise RuntimeError(
                f"launch_actor({actor_backend}) cannot allocate {needed} slots"
            )
        restore_s = self.profiles.cutover.actor_restore_seconds(
            self.profiles.actor_model,
            self.actor_cfg.parallel,
            target_cfg.parallel,
            chosen,
            self.gpus_per_node,
        )
        self.actor_cfg = target_cfg
        self.actor_str = actor_backend
        self.actor_slots = chosen
        self.actor_state = "STARTING"
        self._assert_slot_invariants()
        self._sync_ledger()
        self._push(self.now + restore_s, "actor_started", None)

    # -- TransitionPlan Executor & Event Loop -------------------------------

    def submit_plan(
        self, plan: TransitionPlan, *, rollout_scale_out: bool = False
    ) -> bool:
        if not plan.stages:
            return False
        actor_only = plan.reason in {"actor_release", "actor_wakeup"} or (
            plan.reason == "capacity"
            and plan.target_actor != self.actor_str
            and plan.target_rollout == self.rollout_target_str
        )
        running = self._running_schedule
        if rollout_scale_out:
            if self._rollout_scale_out is not None or (
                running is not None and not running.actor_only
            ):
                return False
        elif running is not None or (
            self._rollout_scale_out is not None and not actor_only
        ):
            return False
        pool = self.gpu_pool
        occupied = set(range(pool)) - self._free_slot_set()
        node = self.gpus_per_node
        # One fresh whole-node allocation per launch is a sufficient upper bound.
        bound = pool
        if self.on_demand:
            for stage in plan.stages:
                width = stage.intra_node_width
                if stage.required_free_gpus and 0 < width <= node:
                    bound += (
                        ceil(stage.required_free_gpus / (node // width * width)) * node
                    )
        while True:
            try:
                validate_transition_plan(
                    plan,
                    gpu_pool=pool,
                    gpus_per_node=node,
                    free_slots=set(range(pool)) - occupied,
                )
                break
            except ValueError:
                if pool >= bound:
                    raise
                pool = (pool // node + 1) * node
        self.gpu_pool = self.ledger.gpu_pool = pool
        schedule = ReplaySchedule(plan=plan, actor_only=actor_only)
        if self.timeline is not None:
            schedule.switch_index = self.timeline.record_switch_start(
                self.now, self.actor_str, self.rollout_target_str, plan
            )
        self.rollout_target_str = plan.target_rollout
        if rollout_scale_out:
            self._rollout_scale_out = schedule
        else:
            self._running_schedule = schedule
        self.ledger.transitions_triggered += 1
        self._advance_schedule(rollout_scale_out=rollout_scale_out)
        return True

    def _apply_target(self, target, *, rollout_scale_out: bool = False):
        # Bind the untouched side only at execution, after any earlier handoff.
        actor, rollout = target
        if (
            actor
            and self.actor_slots
            and (self.actor_state != "TRAINING" or self.gpu_limit is not None)
        ):
            actor = self._fit_ready_actor(actor)
        target = (actor or self.actor_str, rollout or self.rollout_target_str)
        if self.gpu_limit is not None and rollout:
            target = self._fit_rollout(*target)
        state = self.cluster_state(
            include_snapshot=not isinstance(self.elastic_policy, ElasticPolicy)
        )
        if rollout_scale_out:
            plan = self.elastic_policy._build_plan_for_target(
                state, *target, peer_copy_while_detached=True
            )
        else:
            plan = self.elastic_policy._build_plan_for_target(state, *target)
        if plan.stages:
            try:
                self.submit_plan(plan, rollout_scale_out=rollout_scale_out)
            except ValueError as exc:
                import logging

                logging.getLogger(__name__).warning(
                    "Rejected invalid TransitionPlan: %s", exc
                )

    submit_schedule = submit_plan

    def _fit_rollout(self, actor: str, rollout: str) -> tuple[str, str]:
        """Only grant whole replicas from slots free at execution time."""
        if self.actor_state == "OFFLINE":
            actor = self._wake_actor
        goal = ExecutionConfig(actor, rollout)
        n, tp, pp = goal.rollout_parallel
        old = ExecutionConfig(actor, self.rollout_target_str)
        current = old.rollout_replicas
        if n <= current or old.rollout_parallel[1:] != (tp, pp):
            return actor, rollout
        free = self._free_slot_set()
        _, atp, _, cp = goal.actor_parallel
        reserve = max(
            goal.actor_gpus, ExecutionConfig(self._wake_actor, rollout).actor_gpus
        )
        extra = max(0, reserve - len(self.actor_slots))
        while current < n:
            slots = allocate_rollout_slots(free, tp, pp, self.gpus_per_node)
            if (
                not slots
                or allocate_contiguous_slots(
                    free.difference(slots), extra, self.gpus_per_node, atp * cp
                )
                is None
            ):
                if self.timeline is not None:
                    self.timeline.record_planner_result(
                        self.now, self.now, "rollout_gpu_limit", (n, current)
                    )
                return actor, f"sglang:d{current}t{tp}p{pp}"
            free.difference_update(slots)
            current += 1
        return actor, rollout

    def _fit_ready_actor(self, backend: str) -> str:
        """Fit the DP choice to available slots and the actual next FIFO batch."""
        if not self.on_demand and self.gpu_limit is None:
            return backend
        cfg, _ = actor_config_and_gpus(self.profiles, backend)
        p = cfg.parallel
        limit = self.batch_size // (cfg.ppo_n_minibatches * cfg.minimum_microbatches)
        if self.gpu_limit is not None:
            free = self._free_slot_set()
            width = p.tp * p.pp * p.cp
            limit = min(limit, (len(self.actor_slots) + len(free)) // width)
            while (
                limit
                and allocate_contiguous_slots(
                    free,
                    max(0, limit * width - len(self.actor_slots)),
                    self.gpus_per_node,
                    p.tp * p.cp,
                )
                is None
            ):
                limit -= 1
            if not limit:
                raise ActorMemoryRejected("No complete Actor replica fits the GPU pool")
            if p.dp > limit:
                if self.timeline is not None:
                    self.timeline.record_planner_result(
                        self.now, self.now, "actor_gpu_limit", (p.dp, limit)
                    )
                backend = f"megatron:d{limit}t{p.tp}p{p.pp}c{p.cp}"
                p = replace(p, dp=limit)
                cfg = replace(cfg, parallel=p)
        if self.actor_state == "TRAINING" or len(self.ready_buffer) < self.batch_size:
            return backend
        work = WorkloadStats.from_batch(self._ready_batch(self.batch_size))
        model = self.profiles.actor_model
        estimate = model.estimate(cfg, work)
        if not estimate.infeasible:
            return backend
        # More ranks share optimizer state. Fewer may be needed for even packing.
        for dp in (*range(p.dp + 1, limit + 1), *range(min(limit, p.dp - 1), 0, -1)):
            candidate = replace(cfg, parallel=replace(p, dp=dp))
            if model.estimate(candidate, work).infeasible:
                continue
            target = f"megatron:d{dp}t{p.tp}p{p.pp}c{p.cp}"
            if self.timeline is not None:
                change = (self.actor_version, backend, target, estimate.reason)
                self.timeline.record_planner_result(
                    self.now, self.now, "actor_batch_fit", change
                )
            return target
        raise ActorMemoryRejected(f"No feasible DP for {backend}: {estimate.reason}")

    def _receive_target(self, kind: str, target: tuple[str, str]) -> None:
        pending_actor, pending_rollout = self._deferred_target or (None, None)
        if kind == "homogeneous_target":
            if target[1] == self.rollout_target_str:
                return
            if self.parallel_rollout_scale_out:
                current = ExecutionConfig(
                    self.actor_str, self.rollout_target_str
                ).rollout_parallel
                desired = ExecutionConfig(self.actor_str, target[1]).rollout_parallel
                tp, pp = desired[1:]
                if (
                    current[1:] == desired[1:]
                    and desired[0] > current[0]
                    and any(
                        rep.state == "ACTIVE" and (rep.tp, rep.pp) == (tp, pp)
                        for rep in self.replicas.values()
                    )
                ):
                    self._apply_target((None, target[1]), rollout_scale_out=True)
                    return
            target = (pending_actor, target[1])
        elif kind == "actor_dp_target":
            target = (target[0], pending_rollout)
        if self._running_schedule is None:
            self._apply_target(target)
        else:
            self._deferred_target = target

    def _poll_trigger(self, state):
        if not self.parallel_rollout_scale_out:
            return self.elastic_policy.trigger(state)
        gate = self.elastic_policy.trigger_gate
        actor_reference = gate.last_bound_signature
        signal = self.elastic_policy.trigger(
            replace(state, transition_active=False),
            rollout_busy=self._rollout_scale_out is not None,
            scale_out_only=self._running_schedule is not None,
        )
        if self._running_schedule is None:
            return signal
        # This poll is enabled by an Actor-only plan. Keep its reference until
        # Actor can plan again, while retaining the new load observations.
        gate.last_bound_signature = actor_reference
        if signal is not None and signal.rollout_action != "hold":
            return replace(
                signal, rollout_action="out", plan_actor=False, actor_rate=None
            )
        return None

    def _advance_schedule(self, *, rollout_scale_out: bool = False) -> None:
        rs = self._rollout_scale_out if rollout_scale_out else self._running_schedule
        if rs is None:
            return
        while rs.stage_idx < len(rs.plan.stages):
            stage = rs.plan.stages[rs.stage_idx]
            if not rs.stage_issued:
                if stage.waits_retire_ids and self.actor_state == "PUBLISHING":
                    return
                # Clones can start while weights are being published. Their
                # activation waits until the donor's published version is ready.
                if (
                    rollout_scale_out
                    and rs.stage_idx > 0
                    and self.actor_state == "PUBLISHING"
                ):
                    return
                if (
                    stage.requires_prepared_actor
                    and self._standby_actor_backend is None
                ):
                    return
                if rs.plan.reason == "capacity" and (
                    stage.requires_actor_step_boundary or stage.waits_attach
                ):
                    self._hold_next_step = True
                if not rs.stage_ready(
                    stage,
                    actor_state=self.actor_state,
                    free_slots=self._free_slot_set(),
                    gpus_per_node=self.gpus_per_node,
                ):
                    return
                if stage.waits_actor_offline and self.actor_state != "OFFLINE":
                    rs.waiting_actor_offline = True
                if stage.waits_actor_ready:
                    rs.waiting_actor_ready = True
                rs.pending_release_rids.update(
                    rid for rid in stage.waits_retire_ids if rid in self.replicas
                )
                spawned = stage.run(self)
                if spawned:
                    rs.pending_warm_rids.update(spawned)
                if stage.waits_attach and self.awex_state != "BOUND":
                    rs.waiting_attach = True
                rs.stage_issued = True
            if stage.barrier and rs.has_pending_barriers:
                return
            if stage.waits_attach:
                self._hold_next_step = False
            rs.stage_idx += 1
            rs.stage_issued = False
        if not rs.has_pending_barriers:
            if self.timeline is not None:
                if rs.switch_index is None:
                    self.timeline.record_switch_end(self.now)
                else:
                    self.timeline.record_switch_end(self.now, rs.switch_index)
            if rollout_scale_out:
                self._rollout_scale_out = None
            else:
                self._running_schedule = None

    def _choose_active_replica(self, call: SimCall) -> int | None:
        query = RequestRoutingQuery(
            call.group_id,
            call.request.input_tokens + call.generated,
            max(1, call.request.output_tokens - call.generated),
            call.retained > 0,
        )
        fn = self.router_fn if self.router_fn is not None else default_route
        chosen = fn(query, self.inference_state(call if self.kv_routing else None))
        if chosen is not None:
            rep = self.replicas.get(chosen)
            need = query.input_tokens + query.remaining_output_tokens - 1
            if (
                rep is not None
                and rep.state == "ACTIVE"
                and rep.paused_until <= self.now + 1e-9
                and len(rep.inner.rows) < rep.rc.max_batch_sequences
                and rep.inner.reserved_tokens + need <= rep.rc.kv_capacity_tokens
            ):
                return chosen
        return None

    def _prefix_hit(self, rep: ReplicaRuntime, call: SimCall) -> int:
        """Probe without consuming the prefix or changing the replica's LRU."""
        previous = rep.idle_prefixes.get(call.group_id)
        if previous is None or previous[0] >= call.index:
            return 0
        index, size = previous
        turns = self.shapes[call.group_id]
        hit = min(size, call.request.input_tokens - 1)
        for i in range(index + 1, call.index + 1):
            hit = min(hit, turns[i].prefix_from(turns[i - 1]))
            if not hit:
                break
        return hit

    def _reuse_prefix(self, rep: ReplicaRuntime, call: SimCall) -> None:
        call.kv_version = rep.version
        call.cached_tokens = self._prefix_hit(rep, call)
        previous = rep.idle_prefixes.pop(call.group_id, None)
        if previous is not None:
            rep.idle_tokens -= previous[1]

        # Keep full reservations for active requests. Only idle KV is evictable.
        while rep.idle_tokens + rep.inner.reserved_tokens > rep.rc.kv_capacity_tokens:
            _, (_, size) = rep.idle_prefixes.popitem(last=False)
            rep.idle_tokens -= size
            self.kv_evicted += size

    def _admit_to_replica(self, key: str, rid: int) -> None:
        if self.step_training:
            self._admission_times.setdefault(key, self.now)
        self._admitted_episodes.add(key)
        self._waiting_admitted.pop(key, None)
        rep = self.replicas[rid]
        call = self.waiting.pop(key)
        rep.inner.rows[key] = call
        rep.inner.tracked_reserved += (
            call.request.input_tokens + call.request.output_tokens - 1
        )
        if self.rollout_kv_cache and call.kv_version is None:
            self._reuse_prefix(rep, call)
        rep.inner.tracked_kv += call.kv_tokens
        if rep.inner.pipeline is not None:
            if call.prefilled:
                rep.inner.pipeline.pending_chunks += 1
            else:
                rep.inner.pipeline.pending_fresh += 1  # type: ignore[operator]

    def _abort_and_release_replica(self, rid: int) -> None:
        rep = self.replicas.get(rid)
        if rep is None or rep.state == "RELEASING":
            return
        for key, call in list(rep.inner.rows.items()):
            wasted = call.resume()
            rec = self.ledger.episodes[key]
            rec.aborts += 1
            rec.reprefill_tokens += wasted
            if rec.calls:
                rec.calls[-1].aborts += 1
                rec.calls[-1].reprefill_tokens += wasted
            self.waiting[key] = call
            if key in self._admitted_episodes:
                self._waiting_admitted[key] = None
        rep.inner.rows.clear()
        self.kv_released += rep.idle_tokens
        rep.idle_prefixes.clear()
        rep.idle_tokens = 0
        rep.inner.busy = False
        rep.inner.decode_span = None
        rep.generation += 1
        rep.state = "RELEASING"
        self.routing_dirty = True
        self._push(
            self.now + self.timings["rollout_release_s"], "replica_released", rid
        )

    def _episode_rate(self) -> float:
        window = self.elastic_policy.trigger_gate.lookback_s
        while (
            self._recent_ep_arrivals
            and self._recent_ep_arrivals[0] <= self.now - window
        ):
            self._recent_ep_arrivals.popleft()
        return len(self._recent_ep_arrivals) / window

    def _pipeline_busy(self):
        return (
            len(self._admitted_episodes)
            + len(self.ready_buffer)
            + len(self._inflight_actor_batch)
        )

    def _actor_lifecycle(self, state, rate, *, wake=None, eta=None):
        lifecycle = self.elastic_policy.actor_lifecycle_plan
        plan = lifecycle(state, self.profiles, rate, wake_actor=wake, batch_eta=eta)
        if plan and self.actor_state == "OFFLINE":
            fitted = self._fit_ready_actor(plan.target_actor)
            if fitted != plan.target_actor:
                plan = lifecycle(
                    state, self.profiles, rate, wake_actor=fitted, batch_eta=eta
                )
        return plan is not None and self.submit_plan(plan)

    def _pending_serverless_work(self):
        # The last rollout can finish before the last wake, PPO or release.
        return (
            isinstance(self.elastic_policy, ElasticPolicy)
            and self.elastic_policy.trajectory_scaling
            and self.elastic_policy.naive_on_demand
            and (
                self.actor_state != "OFFLINE"
                or len(self.ready_buffer) >= self.batch_size
            )
        )

    def _projected_actor_work(self, history, offset=0):
        """Fill only the unknown part of a FIFO batch from completed trajectories."""
        ready = self._ready_batch(offset + self.batch_size)
        batch = ready[offset:]
        if len(batch) < self.batch_size:
            sample = [
                tuple(Turn(i, o) for i, o in t.turn_lengths) for t in history
            ] or ready
            if not sample and self.step_training:
                sample = [
                    self._actor_turns(eid) for eid, _ in self._inflight_actor_batch
                ]
            if not sample:
                return None
            batch += tuple(islice(cycle(sample), self.batch_size - len(batch)))
        return WorkloadStats.from_batch(batch)

    def _wake_restore_delay(self, state):
        if self._projected_actor_work(self._recent_traj_completions) is None:
            return None, None
        wake = self._next_actor[2] if self._next_actor else self.actor_str
        dp = parse_actor_parallel(wake)[0]
        cfg, model = self.actor_cfg, self.profiles.actor_model
        p, costs = cfg.parallel, self.profiles.cutover
        width = p.tp * p.pp * p.cp
        limit = self.batch_size // (cfg.ppo_n_minibatches * cfg.minimum_microbatches)
        free = set(state.free_slots)
        if self.on_demand:
            maximum = limit
            free.update(
                range(self.gpu_pool, self.gpu_pool + limit * width + self.gpus_per_node)
            )
        else:
            maximum = min((len(free) + len(self.actor_slots)) // width, limit)
        if dp > maximum:
            return None, None
        chosen = allocate_contiguous_slots(
            free, dp * width, self.gpus_per_node, p.tp * p.cp
        )
        if chosen is None:
            return None, None
        target = replace(p, dp=dp)
        return wake, costs.actor_restore_seconds(
            model, p, target, chosen, self.gpus_per_node
        )

    def _agentic_plan(self, state, signal, *, step_start=False):
        policy = self.elastic_policy
        window = policy.trigger_gate.lookback_s
        if self.now < window and not step_start:
            return (
                self.rollout_target_str,
                None,
                None,
                dict(state=self.actor_state, rate=0.0),
            )
        rate = self._episode_rate()
        slots = self.max_concurrent_sessions - self._pipeline_busy()
        needed = (
            0
            if self.actor_state == "TRAINING"
            else max(0, self.batch_size - len(self.ready_buffer))
        )
        queued = []
        active = []
        for req in state.inflight_requests:
            eid = req.episode_id
            if eid not in self._admitted_episodes:
                queued.append(self.now - req.offered_at)
                continue
            # A one-turn episode and the first turn of a longer one look identical.
            turn = max(0, len(self.ledger.episodes[eid].calls) - 1)
            active.append((turn, False, req.generated_tokens))
        for eid in self._tool_returns:
            calls = self.ledger.episodes[eid].calls
            active.append((len(calls) - 1, True, self.now - calls[-1].completed_at))
        next_need = (
            max(0, self.batch_size - len(self.ready_buffer)) if step_start else needed
        )
        demand, ends = agentic_forecast(
            self._turn_history, active, rate, window, len(queued), slots, next_need
        )
        rollout, actor = self.rollout_target_str, None
        if signal:
            r, _ = policy.targets(
                state, self.profiles, replace(signal, plan_actor=False)
            )
            if r:
                rollout = r[1]
        info = dict(
            ready=len(self.ready_buffer),
            active=len(active),
            free=slots,
            waiting=len(queued),
            rate=rate,
            calls=demand,
            state=self.actor_state,
        )
        if (self._running_schedule and not step_start) or self.actor_state not in (
            "IDLE",
            "OFFLINE",
            "TRAINING",
        ):
            return rollout, None, None, info
        eta = 0.0 if not needed else inf
        if needed and len(ends) < needed:
            if not self._turn_history and rate:
                eta = needed / rate
            return rollout, actor, eta, info
        if not step_start:
            # A Serving poll may wake the planned layout, never reselect DP.
            if needed:
                eta = sorted(wait + service for wait, service in ends)[needed - 1]
            if self.actor_state == "OFFLINE":
                wake, restore = self._wake_restore_delay(state)
                if wake and eta <= restore + self.poll_interval_s:
                    actor = wake
            return rollout, actor, eta, info

        current, tp, pp = ExecutionConfig(
            self.actor_str, self.rollout_target_str
        ).rollout_parallel
        cfg = single_replica_rollout_config(self.profiles, tp, pp)
        roll_gpus = current * tp * pp
        publish = self._pub_seconds((cfg,))
        second = next_need <= len(ends)
        fills = [0.0]
        if second:
            finish = sorted(wait + service for wait, service in ends)
            fills.append(finish[next_need - 1] if next_need else 0.0)
        following = {}
        if second:
            work = self._projected_actor_work(self._recent_traj_completions)
            actor_cfg = self.actor_cfg
            limit = self.batch_size // (
                actor_cfg.ppo_n_minibatches * actor_cfg.minimum_microbatches
            )
            for dp in range(1, limit + 1):
                p = replace(actor_cfg.parallel, dp=dp)
                target = replace(actor_cfg, parallel=p)
                name = f"megatron:d{dp}t{p.tp}p{p.pp}c{p.cp}"
                following[name] = (
                    p.world_size,
                    partial(_joint_duration, self.profiles.actor_model, target, work),
                )
        # Use recent on-time TTFT as an estimate of time needed after admission.
        service = [
            c.ttft_seconds
            for c in state.recent_completions
            if c.ttft_seconds <= state.ttft_slo
        ]
        slack = state.ttft_slo - sum(service) / max(1, len(service))
        costs = self.profiles.cutover
        switch_s = (
            costs.actor_engine_s,
            costs.actor_reshard_s,
            self.timings["actor_release_s"],
        )
        first = self._step_end - self.now
        info.update(fills=fills, releases=[first], slack=slack)
        choice = following and next_step_target(
            following,
            len(self.actor_slots),
            first,
            fills[1],
            publish,
            switch_s,
            rate=rate,
            slots=slots,
            waiting=len(queued),
            slack=slack,
            batch_size=self.batch_size,
            budget=inf if self.on_demand else self.gpu_pool - roll_gpus,
        )
        if choice:
            nxt, prepare, finish_t, period, tier = choice
            info.update(
                next_actor=nxt,
                prepare_in=prepare,
                releases=[first, finish_t],
                period=period,
                tier=tier,
            )
        return rollout, self.actor_str, 0.0, info

    def _evict_stale_buffer(self) -> None:
        # Native AReaL StalenessManager bounds staleness upfront via the
        # (max_staleness + 1) * batch_size capacity gate rather than evicting
        # completed trajectories from the ready buffer.
        self._pruned_at_version = self.actor_version

    def _enqueue_ready_episode(self, eid: str, version: int) -> None:
        if self._probe_refills is not None:
            # Closed loop. Only a final turn frees one place, including tool waits.
            self._probe_remaining -= self.ledger.episodes[eid].phase == "scored"
            if self._probe_remaining:
                episode = next(self._probe_refills, None)
                if episode is not None:
                    self._add_arrivals((dict(episode, available_at=self.now),))
                else:
                    self._probe_remaining = (
                        -1
                    )  # Refill budget exhausted before scoring.
            return
        self.ready_buffer.append((eid, version))

    def _actor_turns(self, eid: str) -> tuple[Turn, ...]:
        """Preserve all outputs, counting one causal input per compatible run."""
        turns = self.shapes[eid]
        if not self.actor_prefix or len(turns) == 1:
            return turns
        packed = []
        length = outputs = 0
        for turn in turns:
            compatible = turn.prefix_compatible
            if compatible is None:
                compatible = (
                    self.actor_prefix != "segmented"
                )  # Legacy length-only probes.
            if length and (not compatible or turn.input_tokens < length):
                packed.append(Turn(length - outputs, outputs))
                outputs = 0
            length = turn.input_tokens + turn.output_tokens
            outputs += turn.output_tokens
        packed.append(Turn(length - outputs, outputs))
        return tuple(packed)

    def _ready_batch(self, size: int) -> tuple[tuple[Turn, ...], ...]:
        return tuple(
            self._actor_turns(eid) for eid, _ in islice(self.ready_buffer, size)
        )

    def _maybe_launch_actor_step(self) -> None:
        if self._next_actor:
            version, source, target, prepare_at = self._next_actor
            running = self.actor_state == "TRAINING" and self.actor_version == version
            between = self.actor_state == "IDLE" and self.actor_version == version + 1
            due = prepare_at is not None and self.now >= prepare_at
            if (
                self.actor_str != source
                or self.actor_version > version + 1
                or (self.actor_version > version and self.actor_state == "TRAINING")
            ):
                self._next_actor = None
            elif (running and due) or (
                between
                and (
                    prepare_at is None
                    or due
                    or len(self.ready_buffer) >= self.batch_size
                )
            ):
                if self._running_schedule is None:
                    self._next_actor = None
                    self._apply_target((target, None))
                    # Do not start on the old DP if warmup outlasts this step.
                    self._hold_next_step = self._running_schedule is not None
                elif self.step_training:
                    return
        if (
            self.actor_state != "IDLE"
            or self._pending_actor_suspend != "none"
            or self._hold_next_step
        ):
            return
        self._evict_stale_buffer()
        if len(self.ready_buffer) < self.batch_size:
            return
        size = self.batch_size
        batch_turns = self._ready_batch(size)
        rounds = [] if self.midstep_expansion or self.midstep_shrink else None
        est = self.profiles.actor_model.estimate(
            self.actor_cfg,
            WorkloadStats.from_batch(batch_turns),
            rounds=rounds,
        )
        if est.infeasible or not est.duration or est.duration <= 0:
            if (
                est.infeasible
                and (self.on_demand or self.gpu_limit is not None)
                and isinstance(self.elastic_policy, ElasticPolicy)
                and self._running_schedule is None
            ):
                # Revalidate the current layout even without a new traffic signal.
                self._apply_target((self.actor_str, None))
            return
        if rounds is not None:
            self._step_rounds, self._round_start = rounds, self.now
        batch_items = [self.ready_buffer.popleft() for _ in range(size)]
        self._inflight_actor_batch = batch_items
        self.actor_state = "TRAINING"
        self._step_start = self.now
        self._schedule_step_end(self.now + est.duration_seconds())
        if self.step_training:
            started = monotonic()
            state = self.cluster_state(include_snapshot=False)
            choice = self._agentic_plan(state, None, step_start=True)
            self._push(
                self.now + (monotonic() - started),
                "actor_step_target",
                (self.now, self.actor_version, choice),
            )

    def _schedule_step_end(self, end: float) -> None:
        self._step_end = end
        self._actor_step_token += 1
        self._push(
            end,
            "actor_step_done",
            (self._actor_step_token, [eid for eid, _ in self._inflight_actor_batch]),
        )

    def _remaining_work(
        self, ready: float, *, shrinking: bool = False
    ) -> tuple[float, float, int, WorkloadStats] | None:
        boundary = self._round_start
        for i, (seconds, _) in enumerate(self._step_rounds, 1):
            boundary += seconds
            if boundary >= ready:
                break
        else:
            return None
        lengths = tuple(n for _, group in self._step_rounds[i:] for n in group)
        if not lengths:
            return None
        model = self.profiles.actor_model
        cfg = self.actor_cfg
        # Each retained rank stages its own unsynced gradients on the host.
        grad_bytes = max(model.parameters_per_stage_rank(cfg.parallel)) * cfg.grad_bytes
        copy_s = 2 * grad_bytes / (self.gradient_copy_GBps * 1e9)
        resume = boundary + self.profiles.cutover.actor_reshard_s + copy_s
        if shrinking:
            # Retiring DP ranks contribute before their slots can be released.
            p = cfg.parallel
            resume += Operators(model.hardware, model.efficiency).collective(
                grad_bytes, p.dp, "dp", p.world_size, allreduce=True
            )
            if resume + self.timings["actor_release_s"] >= self._step_end:
                return None
        work = WorkloadStats(len(lengths), sum(lengths), sequence_lengths=lengths)
        return boundary, resume, i, work

    def _resize_in_step(self, backend: str) -> bool:
        shrinking = not self._standby_actor_slots
        if not (
            (self.midstep_shrink if shrinking else self.midstep_expansion)
            and self.actor_state == "TRAINING"
            and self._running_schedule is not None
            and self._running_schedule.actor_only
            and self._standby_actor_incremental
            and not (self.step_training and self._hold_next_step)
        ):
            return False
        pending = self._remaining_work(self.now, shrinking=shrinking)
        if pending is None:
            return False
        boundary, resume, i, work = pending
        cfg, _ = actor_config_and_gpus(self.profiles, backend)
        rounds = []
        est = self.profiles.actor_model.estimate(cfg, work, rounds=rounds, resume=True)
        if est.infeasible:
            return False
        end = resume + est.duration_seconds()
        if not shrinking and end >= self._step_end:
            return False
        if self.timeline is not None:
            self.timeline.record_planner_result(
                boundary,
                resume,
                "midstep_shrink" if shrinking else "midstep_expand",
                (
                    self.actor_version,
                    self.actor_str,
                    backend,
                    i,
                    work.n_seqs,
                    self._step_end,
                    end,
                ),
            )
        self._round_start, self._step_rounds = resume, rounds
        self._schedule_step_end(end)
        self._push(resume, "actor_handoff", backend)
        return True

    def _max_available_kv(self) -> int:
        return max(
            (
                rep.rc.kv_capacity_tokens - rep.inner.reserved_tokens
                for rep in self.replicas.values()
                if rep.state == "ACTIVE"
                and rep.paused_until <= self.now + 1e-9
                and len(rep.inner.rows) < rep.rc.max_batch_sequences
            ),
            default=-1,
        )

    def _step_rollout(self) -> None:
        if self.routing_dirty and self.waiting:
            use_default_router = (
                self.router_fn is None or self.router_fn is default_route
            )
            capacity = self._max_available_kv() if use_default_router else None
            pipeline_busy = (
                len(self._admitted_episodes)
                if self._probe_only
                else self._pipeline_busy()
            )
            at_limit = (
                bool(self.max_concurrent_sessions)
                and pipeline_busy >= self.max_concurrent_sessions
            )
            candidates = (
                list(self._waiting_admitted) if at_limit else list(self.waiting)
            )
            for key in candidates:
                if (
                    self.max_concurrent_sessions
                    and key not in self._admitted_episodes
                    and pipeline_busy >= self.max_concurrent_sessions
                ):
                    if not self._waiting_admitted:
                        break
                    # Only admitted sessions can still be routed; skip scanning
                    # the rest of the unadmitted waiting queue.
                    for adm_key in list(self._waiting_admitted):
                        call = self.waiting[adm_key]
                        if capacity is not None:
                            if capacity < 0:
                                break
                            need = call.request.input_tokens + max(
                                call.generated, call.request.output_tokens - 1
                            )
                            if need > capacity:
                                continue
                        rid = self._choose_active_replica(call)
                        if rid is not None:
                            self._admit_to_replica(adm_key, rid)
                            if use_default_router:
                                capacity = self._max_available_kv()
                    break
                call = self.waiting[key]
                if capacity is not None:
                    if capacity < 0:
                        break
                    need = call.request.input_tokens + max(
                        call.generated, call.request.output_tokens - 1
                    )
                    if need > capacity:
                        continue
                rid = self._choose_active_replica(call)
                if rid is not None:
                    was_new = key not in self._admitted_episodes
                    self._admit_to_replica(key, rid)
                    if was_new:
                        pipeline_busy += 1
                    if use_default_router:
                        capacity = self._max_available_kv()
            self.routing_dirty = False

        for rid, rep in self.replicas.items():
            if (
                rep.state not in {"ACTIVE", "DRAINING"}
                or rep.paused_until > self.now + 1e-9
            ):
                continue
            step_evt = schedule_replica_step(
                rep.inner,
                rep.rc,
                self.profiles.rollout_model,
                SGLANG_SCHEDULER,
                self.now,
            )
            if step_evt is not None:
                ev_kind, fire_at, items = step_evt
                self._push(
                    fire_at,
                    ev_kind,
                    (rep.generation, rid)
                    if ev_kind == "pp_tick"
                    else (rep.generation, rid, items),
                )

    def _advance_decode_fast(self, limit: float) -> None:
        if not self.events:
            return
        # A decode event in a stable span does not bound its own fast-forward.
        boundary = limit
        spans = []
        for idx, (when, _, kind, payload) in enumerate(self.events):
            if kind == "tokens":
                gen, rid, items = payload
                rep = self.replicas.get(rid)
                span = (
                    rep.inner.decode_span
                    if rep is not None and gen == rep.generation
                    else None
                )
                if (
                    span is not None
                    and span.resident_count == len(rep.inner.rows)
                    and rep.paused_until <= self.now + 1e-9
                ):
                    spans.append((idx, rid, rep, span, items))
                    boundary = min(boundary, span.end(span.limit))
                    continue
            boundary = min(boundary, when)

        moved = []
        for idx, rid, rep, span, items in spans:
            steps = span.steps_before(boundary)
            if steps > 0:
                rep.inner.tracked_kv += steps * len(items)
                self._emitted_tokens += steps * len(items)
                for (key, _), _ in items:
                    c = rep.inner.rows[key]
                    c.generated += steps
                    c.add_version_tokens(rep.version, steps)
                moved.append((span.end(steps), rid, idx))
                span.first_end = span.end(steps + 1)
                span.first_seconds += steps * span.increment
                span.limit -= steps
        if moved:
            for _, rid, idx in sorted(moved):
                self.events[idx] = (
                    self.replicas[rid].inner.decode_span.first_end,  # type: ignore[union-attr]
                    next(self._serial),
                    "tokens",
                    self.events[idx][3],
                )
            heapify(self.events)

    def hot_swap_policies(
        self,
        *,
        router_fn: Callable[[RequestRoutingQuery, InferenceState], int | None]
        | None = None,
        elastic_policy: Any | None = None,
    ) -> None:
        if router_fn is not None:
            self.router_fn = router_fn
            self.routing_dirty = True
        if elastic_policy is not None:
            was_none = self.elastic_policy is None
            self.elastic_policy = elastic_policy
            if was_none and (self.arrivals_remaining > 0 or self.active_episodes):
                self._push(self.now + self.poll_interval_s, "poll", None)

    def run(
        self, *, until_time: float | None = None, max_sim_seconds: float = 3600.0
    ) -> dict:
        limit = max_sim_seconds if until_time is None else until_time
        while self.events and self.now < limit:
            if until_time is not None and self.events[0][0] > until_time:
                break
            self.now = self.events[0][0]
            self._sync_ledger()

            while self.events and self.events[0][0] <= self.now + 1e-12:
                _, _, kind, payload = heappop(self.events)

                if kind in ("snapshot_ready", "actor_prepare_due"):
                    continue  # Apply the latest plan after all same-time events.
                if kind == "arrival":
                    if self._pending_arrivals:
                        heappush(self.events, self._pending_arrivals.popleft())
                    eid, at = payload
                    self.arrivals_remaining -= 1
                    self.active_episodes.add(eid)
                    self._recent_ep_arrivals.append(at)
                    self._offer_turn(eid, 0, at)

                elif kind == "tool_return":
                    eid, index = payload
                    self._tool_returns.pop(eid)
                    self._offer_turn(eid, index, self.now)

                elif kind in ("tokens", "pp_tick"):
                    if kind == "pp_tick":
                        gen, rid = payload
                        rep = self.replicas.get(rid)
                        if rep is None or gen != rep.generation:
                            continue
                        items = rep.inner.pipeline.finish_tick()  # type: ignore[union-attr]
                    else:
                        gen, rid, items = payload
                        rep = self.replicas.get(rid)
                        if rep is None or gen != rep.generation:
                            continue
                    rep.inner.busy = False
                    for (key, _), item in items:
                        call = rep.inner.rows[key]
                        rep.inner.tracked_kv += item.query_tokens
                        if item.kind == "prefill":
                            if not call.prefilled:
                                self.kv_hit_tokens += call.cached_tokens
                                if self.rollout_kv_cache and not self._probe_only:
                                    full = call.request.input_tokens
                                    self._recent_prefills.append(
                                        (self.now, full, full - call.cached_tokens)
                                    )
                            self.prefill_tokens += item.query_tokens
                            call.prefilled += item.query_tokens
                            if not item.emit_token:
                                call.slot = None
                                if rep.inner.pipeline is not None:
                                    rep.inner.pipeline.pending_chunks += 1
                        if not item.emit_token:
                            continue
                        if call.generated + call.retained == 0 and call.first is None:
                            call.first = self.now
                            ep = self.ledger.episodes[key]
                            if ep.first_token_at is None:
                                ep.first_token_at = self.now
                            if ep.calls:
                                ep.calls[-1].first_token_at = self.now
                                ep.calls[-1].policy_version = rep.version
                        call.generated += 1
                        self._emitted_tokens += 1
                        call.add_version_tokens(rep.version, 1)
                        if call.generated != call.request.output_tokens:
                            continue
                        rep.inner.tracked_reserved -= (
                            call.request.input_tokens + call.request.output_tokens - 1
                        )
                        rep.inner.tracked_kv -= call.kv_tokens
                        del rep.inner.rows[key]
                        # Calls spanning a weight update cannot seed the new cache.
                        if self.rollout_kv_cache and call.kv_version == rep.version:
                            rep.idle_prefixes[key] = (call.index, call.kv_tokens)
                            rep.idle_tokens += call.kv_tokens
                        self.routing_dirty = True
                        self._finish_turn(key, call, rep.version)
                    if rep.state == "DRAINING" and not rep.inner.rows:
                        self._abort_and_release_replica(rid)

                elif kind == "drain_timeout":
                    rep = self.replicas.get(payload)
                    if rep is not None and rep.state == "DRAINING":
                        self._abort_and_release_replica(payload)

                elif kind == "replica_released":
                    self.replicas.pop(payload, None)
                    rs = self._running_schedule
                    if rs is not None:
                        rs.pending_release_rids.discard(payload)
                        if rs.publish_after_release and not rs.pending_release_rids:
                            rs.publish_after_release = False
                            self._publish_step()
                    self._try_start_attach()
                    self._assert_slot_invariants()
                    self._sync_ledger()
                    self._advance_schedule()

                elif kind == "rollouts_starting":
                    self._schedule_rollout_ready()

                elif kind == "replica_warmed":
                    rep = self.replicas.get(payload)
                    if rep is not None and rep.state == "WARMING":
                        rep.health_ready = True
                        if self._running_schedule is not None:
                            self._running_schedule.pending_warm_rids.discard(payload)
                        if self._rollout_scale_out is not None:
                            self._rollout_scale_out.pending_warm_rids.discard(payload)
                        self._try_start_attach()
                        self._sync_ledger()
                        self._advance_schedule()

                elif kind == "actor_step_done":
                    tok, batch_eids = payload
                    if tok != self._actor_step_token or self.actor_state != "TRAINING":
                        continue
                    self._inflight_actor_batch = []
                    self.routing_dirty = True
                    trained_at_ver = self.actor_version
                    self.actor_version += 1
                    self.ledger.valid_ppo_updates += 1
                    if self.timeline is not None:
                        self.timeline.record_ppo_update(self.now)
                    for eid in batch_eids:
                        ep_rec = self.ledger.episodes[eid]
                        ep_rec.trained = True
                        ep_rec.trained_version = trained_at_ver

                    if self._pending_actor_suspend == "step_boundary":
                        self._pending_actor_suspend = "none"
                        self._suspend_actor_now()
                    elif (
                        self.awex_state == "BOUND"
                        and self._running_schedule is not None
                        and self._running_schedule.pending_release_rids
                    ):
                        self.actor_state = "PUBLISHING"
                        self._running_schedule.publish_after_release = True
                    else:
                        self._publish_step()

                elif kind == "actor_published":
                    if self.actor_state == "PUBLISHING":
                        self.actor_state = "IDLE"
                        if self._pending_actor_suspend == "step_boundary":
                            self._pending_actor_suspend = "none"
                            self._suspend_actor_now()
                        else:
                            self._try_start_attach()
                            self._advance_schedule()

                elif kind == "replica_unpaused":
                    self.routing_dirty = True

                elif kind == "awex_attached":
                    for rep in self.replicas.values():
                        if (
                            rep.rid not in self._attach_exclude
                            and not rep.peer_copy
                            and rep.health_ready
                            and rep.state in {"ACTIVE", "WARMING"}
                        ):
                            rep.state = "ACTIVE"
                            self._install_weights(rep, self.actor_version)
                    self.actor_state = "IDLE"
                    self.awex_state = "BOUND"
                    self._pending_attach_awex = False
                    self.routing_dirty = True
                    if self._running_schedule is not None:
                        self._running_schedule.waiting_attach = False
                    self._sync_ledger()
                    self._advance_schedule()

                elif kind == "actor_offline":
                    if self.actor_state == "SAVING":
                        self.actor_state = "OFFLINE"
                        self.actor_slots = ()
                        self._pending_actor_suspend = "none"
                        if self._running_schedule is not None:
                            self._running_schedule.waiting_actor_offline = False
                        self._assert_slot_invariants()
                        self._sync_ledger()
                        self._advance_schedule()

                elif kind == "actor_prepared":
                    if self._resize_in_step(payload):
                        continue
                    self._standby_actor_backend = payload
                    self._running_schedule.waiting_actor_ready = False
                    self._advance_schedule()

                elif kind == "actor_handoff":
                    target_backend = payload or self._standby_actor_backend
                    self._standby_actor_backend = None
                    target_cfg, needed = actor_config_and_gpus(
                        self.profiles, target_backend
                    )
                    if self._standby_actor_incremental:
                        self._standby_actor_incremental = False
                        self.actor_str = target_backend
                        self.actor_cfg = target_cfg
                        if payload is None:
                            self.actor_state = "IDLE"
                        else:
                            # Keep the same training step. Publish only at its end.
                            rs = self._running_schedule
                            rs.stage_idx = len(rs.plan.stages)
                            rs.waiting_actor_ready = True
                            self._hold_next_step = False
                        if needed >= len(self.actor_slots):
                            self.actor_slots = tuple(self.actor_slots) + tuple(
                                self._standby_actor_slots
                            )
                            self._standby_actor_slots = ()
                            if self._running_schedule is not None:
                                self._running_schedule.waiting_actor_ready = False
                            self._assert_slot_invariants()
                            self._sync_ledger()
                            self._try_start_attach()
                            self._advance_schedule()
                        else:
                            kept = self.actor_slots[:needed]
                            self._standby_actor_slots = self.actor_slots[needed:]
                            self.actor_slots = kept
                            self._push(
                                self.now + self.timings["actor_release_s"],
                                "old_actor_released",
                            )
                            self._assert_slot_invariants()
                            self._sync_ledger()
                            self._try_start_attach()
                    else:
                        self.actor_slots, self._standby_actor_slots = (
                            self._standby_actor_slots,
                            self.actor_slots,
                        )
                        self.actor_str = target_backend
                        self.actor_cfg = target_cfg
                        self.actor_state = "IDLE"
                        self._push(
                            self.now + self.timings["actor_release_s"],
                            "old_actor_released",
                        )
                        self._try_start_attach()

                elif kind == "old_actor_released":
                    self._standby_actor_slots = ()
                    self._running_schedule.waiting_actor_ready = False
                    self._advance_schedule()

                elif kind == "actor_started":
                    if self.actor_state == "STARTING":
                        self.actor_state = "IDLE"
                        if self._running_schedule is not None:
                            self._running_schedule.waiting_actor_ready = False
                        self._try_start_attach()
                        self._sync_ledger()
                        self._advance_schedule()

                elif kind in ("homogeneous_target", "actor_dp_target", "full_target"):
                    started, target = payload
                    if self.timeline is not None:
                        self.timeline.record_planner_result(
                            started, self.now, kind, target
                        )
                    if kind != "homogeneous_target":
                        self._search_in_progress = False
                    if target is not None:
                        self._receive_target(kind, target)

                elif kind in ("agentic_target", "actor_step_target"):
                    started, version, (rollout, actor, eta, info) = payload
                    step_plan = kind == "actor_step_target"
                    if not step_plan:
                        self._search_in_progress = False
                    if self.timeline is not None:
                        info.update(
                            rollout=rollout,
                            actor=actor,
                            eta=None if eta == inf else eta,
                        )
                        self.timeline.record_planner_result(
                            started, self.now, kind, info
                        )
                    changed = not step_plan and rollout != self.rollout_target_str
                    if changed:
                        self._receive_target(
                            "homogeneous_target", (self.actor_str, rollout)
                        )
                    if (
                        self.actor_version != version
                        or self.actor_state != info["state"]
                    ):
                        continue
                    if step_plan:
                        self._next_actor = None
                        nxt = info.get("next_actor")
                        if actor and nxt and nxt != actor:
                            delay = info["prepare_in"]
                            at = None if delay is None else started + delay
                            self._next_actor = (version, actor, nxt, at)
                            if at is not None and at > self.now:
                                self._push(at, "actor_prepare_due")
                        continue
                    if self._running_schedule is None:
                        submitted = self._actor_lifecycle(
                            self.cluster_state(include_snapshot=False),
                            info["rate"],
                            wake=actor if self.actor_state == "OFFLINE" else None,
                            eta=eta,
                        )
                        if (
                            not submitted
                            and actor
                            and self.actor_slots
                            and actor != self.actor_str
                        ):
                            self._apply_target((actor, None))

                elif kind == "poll":
                    # Keep sampling across reconfigurations even when planning is blocked.
                    is_ep = isinstance(self.elastic_policy, ElasticPolicy)
                    independent = is_ep and self.elastic_policy.trajectory_scaling
                    if is_ep and self.elastic_policy.tps_rollout_mode:
                        samples = self._output_samples
                        samples.append((self.now, self._emitted_tokens))
                        cutoff = (
                            self.now - self.elastic_policy.trigger_gate.short_lookback_s
                        )
                        while len(samples) > 1 and samples[1][0] <= cutoff:
                            samples.popleft()
                        start, tokens = samples[0]
                        self._output_tps = (self._emitted_tokens - tokens) / (
                            self.now - start
                        )
                    if (
                        self.elastic_policy is not None
                        and (
                            self._running_schedule is None
                            or (
                                self.parallel_rollout_scale_out
                                and self._running_schedule.actor_only
                            )
                        )
                        and not self._search_in_progress
                        and self._deferred_target is None
                    ):
                        s_t = self.cluster_state(include_snapshot=not is_ep)
                        time_trigger = self.step_training or independent
                        trigger_start = monotonic() if time_trigger else 0.0
                        signal = self._poll_trigger(s_t)
                        trigger_s = monotonic() - trigger_start if time_trigger else 0.0
                        if time_trigger and self.timeline is not None:
                            rps = (
                                self.elastic_policy.rollout_rps_forecast
                                if is_ep
                                else None
                            )
                            episodes = (
                                self.elastic_policy.rollout_episode_forecast
                                if is_ep
                                else None
                            )
                            layer = "rollout_trigger"
                            if episodes or rps:
                                layer = (
                                    "single_replica_episodes"
                                    if episodes
                                    else "single_replica_rps"
                                )
                            self.timeline.record_planner_result(
                                self.now,
                                self.now + trigger_s,
                                layer,
                                episodes
                                or rps
                                or (signal.rollout_action if signal else "hold"),
                            )
                        if (
                            signal is not None
                            and signal.plan_actor
                            and self._has_multiturn
                            and is_ep
                            and not independent
                        ):
                            actor_rate = self._episode_rate()
                            signal = replace(
                                signal, actor_rate=actor_rate, plan_actor=actor_rate > 0
                            )
                        if self.timeline is not None:
                            self.timeline.record_poll(self.now, signal)
                        any_target = False
                        if self.step_training:
                            self._search_in_progress = True
                            started = monotonic() - trigger_s
                            choice = self._agentic_plan(s_t, signal)
                            self._push(
                                self.now + (monotonic() - started),
                                "agentic_target",
                                (self.now, self.actor_version, choice),
                            )
                            any_target = True
                        elif signal is not None and is_ep:
                            # Targets take effect at their measured computation times on the
                            # simulation clock. Service and PPO events before then run normally.
                            self._search_in_progress = True
                            # Include the measured trigger once, excluding timeline I/O.
                            started = monotonic() - trigger_s
                            targets = self.elastic_policy.targets(
                                s_t, self.profiles, signal
                            )
                            final_event = (
                                "full_target"
                                if self.elastic_policy.enable_heterogeneous
                                else "actor_dp_target"
                            )
                            for event in ("homogeneous_target", final_event):
                                target = next(targets)
                                any_target = any_target or (target is not None)
                                self._push(
                                    self.now + (monotonic() - started),
                                    event,
                                    (self.now, target),
                                )
                        elif signal is not None:
                            plan = self.elastic_policy.plan(s_t, self.profiles, signal)
                            if self.timeline is not None:
                                self.timeline.record_search(self.now, plan)
                            if plan is not None:
                                any_target = True
                                self.submit_plan(plan)
                        # A persistently blocked expansion must not starve wakeup.
                        if (
                            any_target
                            and not self.step_training
                            and self.gpu_limit is not None
                            and is_ep
                            and self.actor_state == "OFFLINE"
                            and len(self.ready_buffer) >= self.batch_size
                        ):
                            wake = ExecutionConfig(
                                self._wake_actor, self.rollout_target_str
                            )
                            any_target = len(s_t.free_slots) >= (
                                wake.actor_gpus + wake.rollout_tp * wake.rollout_pp
                            )
                        if (
                            not any_target
                            and self._running_schedule is None
                            and is_ep
                            and self.elastic_policy.elastic_actor
                        ):
                            self._actor_lifecycle(
                                s_t, 0.0 if independent else self._episode_rate()
                            )
                    if (
                        self.arrivals_remaining > 0
                        or self.active_episodes
                        or (independent and until_time is not None)
                        or self._pending_serverless_work()
                    ):
                        self._push(self.now + self.poll_interval_s, "poll", None)

            if self._deferred_target is not None and self._running_schedule is None:
                target, self._deferred_target = self._deferred_target, None
                self._apply_target(target)
            if self._rollout_scale_out is not None:
                self._advance_schedule(rollout_scale_out=True)
            self._evict_stale_buffer()
            self._maybe_launch_actor_step()
            self._step_rollout()
            self._sync_ledger()

            if (
                until_time is None
                and self.arrivals_remaining == 0
                and not self.active_episodes
                and not self.waiting
                and self._running_schedule is None
                and self._rollout_scale_out is None
                and not self._search_in_progress
                and self.actor_state in {"IDLE", "OFFLINE"}
                and not self._pending_serverless_work()
            ):
                break

            self._advance_decode_fast(limit)

        if until_time is not None and self.now < until_time:
            self.now = until_time
            self._sync_ledger()
        summary = self.ledger.summary(eval_horizon=until_time)
        processed = self.kv_hit_tokens + self.prefill_tokens
        summary["rollout_kv"] = {
            "enabled": self.rollout_kv_cache,
            "hit_tokens": self.kv_hit_tokens,
            "prefill_tokens": self.prefill_tokens,
            "hit_pct": round(100 * self.kv_hit_tokens / max(1, processed), 3),
            "evicted_tokens": self.kv_evicted,
            "invalidated_tokens": self.kv_invalidated,
            "released_tokens": self.kv_released,
        }
        return summary


def simulate_candidate_plan(
    s_t: ClusterState,
    profiles: LoadedProfiles,
    episodes: list[dict],
    snapshot: BoundarySnapshot,
    plan: TransitionPlan | None,
    *,
    horizon_s: float,
) -> float:
    """Replay *plan* (or stay if ``None``) over *episodes* and return ``goodput_per_gpu_h``."""
    from areal.elastic.policy.router_policy import route

    pool = s_t.gpu_pool
    if plan is not None:
        # Keep snapshot slot IDs. Give each launch enough fresh, whole nodes even
        # if the retained workers leave fragmented free slots on the old nodes.
        node = s_t.gpus_per_node
        occupied = (
            *snapshot.actor_slots,
            *(s for r in snapshot.replicas for s in r.slots),
        )
        nodes = ceil((max(occupied, default=-1) + 1) / node)
        for stage in plan.stages:
            if stage.required_free_gpus:
                width = stage.intra_node_width
                if width > node:
                    raise ValueError(
                        f"Stage {stage.name} requires node width {width} > {node}"
                    )
                nodes += ceil(stage.required_free_gpus / (node // width * width))
        pool = max(pool, nodes * node)
    spec = {
        "cluster": {
            "gpu_pool": pool,
            "gpus_per_node": s_t.gpus_per_node,
        },
        "runtime": {
            "batch_size": s_t.batch_size,
            "max_staleness": s_t.max_staleness,
            "rollout_concurrency_mode": s_t.rollout_concurrency_mode,
            "max_batch_sequences": s_t.rollout_per_replica_limit or s_t.batch_size,
            "stage_timings": dict(s_t.stage_timings),
        },
        "objective": {
            "ttft_seconds": s_t.ttft_slo,
            "tpot_seconds": s_t.tpot_slo,
            "k_serve": 0.0,
            "k_train": 0.0,
        },
    }
    sim = ReplaySimulator(
        spec=spec,
        episodes=episodes,
        profiles=profiles,
        router_fn=route,
        snapshot=snapshot,
    )
    if plan is not None:
        sim.submit_plan(plan)
    summary = sim.run(until_time=s_t.now + horizon_s)
    return float(summary["goodput_per_gpu_h"])
