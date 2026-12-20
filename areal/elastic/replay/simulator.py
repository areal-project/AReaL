# SPDX-License-Identifier: Apache-2.0

"""Discrete-event 6-primitive simulator for Legato Serving and Training replay."""

from __future__ import annotations

from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field, replace
from functools import partial
from heapq import heapify, heappop, heappush
from itertools import count, cycle, islice
from math import ceil, inf
from time import monotonic  # noqa: F401
from typing import Any, Literal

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
    BufferedTrajectorySummary,
    ClusterState,
    CompletionEvent,
    InferenceState,
    InflightRequestSummary,
    InstanceRoutingView,
    ReplicaState,
    RequestRoutingQuery,
    RunningSchedule,
    TrajectoryArrival,
    TransitionPlan,
    TriggerSignal,
    allocate_contiguous_slots,
    allocate_rollout_slots,
    validate_transition_plan,
)
from areal.elastic.replay_timing import PLANNER_MS, trigger_stage

from .inputs import Request, Turn
from .objective import EpisodeRecord, TraceLedger
from .sglang_sim import (
    SGLANG_SCHEDULER,
    ReplicaSimState,
    SimCall,
    schedule_replica_step,
)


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


@dataclass
class ReplaySchedule(RunningSchedule):
    actor_only: bool = False
    publish_after_release: bool = False
    switch_index: int | None = None


class ReplaySimulator:
    """Event-driven 6-primitive simulator with episode affinity and resumable Actor steps."""

    def __init__(
        self,
        spec: dict,
        episodes: list[dict],
        profiles: LoadedProfiles,
        *,
        elastic_policy: ElasticPolicy | None = None,
        poll_interval_s: float = 10.0,
        timeline: Any = None,
        gpu_limit: int | None = None,
        midstep_expansion: bool | None = None,
        midstep_shrink: bool | None = None,
        actor_prefix: Literal["reuse", "segmented"] | None = None,
        rollout_kv_cache: bool = False,
    ) -> None:
        has_policy = elastic_policy is not None
        self.timeline = timeline
        self.elastic_policy = elastic_policy
        self._episode_affinity = has_policy
        self.concentrate = bool(has_policy and elastic_policy.concentrate)
        self.step_training = bool(has_policy and elastic_policy.step_training)
        self.rollout_kv_cache = rollout_kv_cache
        self.kv_routing = has_policy and self.rollout_kv_cache
        self.prefill_tokens = self.kv_hit_tokens = 0
        self.kv_evicted = self.kv_invalidated = self.kv_released = 0
        self.actor_prefix = actor_prefix
        self.midstep_expansion = (
            has_policy if midstep_expansion is None else midstep_expansion
        )
        self.midstep_shrink = has_policy if midstep_shrink is None else midstep_shrink
        self.gradient_copy_GBps = spec["runtime"].get("gradient_copy_GBps", 32.0)
        if (
            self.midstep_expansion or self.midstep_shrink
        ) and not self.gradient_copy_GBps > 0:
            raise ValueError("gradient_copy_GBps must be positive")
        self._step_rounds: list = []
        self.spec = spec
        self.poll_interval_s = poll_interval_s
        if has_policy:
            assert elastic_policy is not None
            elastic_policy.trigger_gate.poll_interval_s = poll_interval_s
        self.parallel_rollout_scale_out = (
            bool(spec["runtime"].get("parallel_rollout_scale_out")) and has_policy
        )

        # Episode-affinity and non-preemptive scale-in drain tracking.
        self._pending_width: tuple[float, tuple[float, int] | None] | None = None
        self._width: tuple[float, int] | None = None
        self.home: dict[str, int] = {}
        self.scale_events: list[dict] = []
        self.pending_event: dict[int, dict] = {}
        self.bound_at: dict[str, float] = {}
        self.bound: Counter[int] = Counter()
        self.closing: dict[int, float] = {}
        self.affinity: Counter[str] = Counter()
        self.router_fn = self._route_episode if has_policy else default_route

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
        self._probe_prefixes: dict[str, int] = {}
        self._turn_history: deque = deque(maxlen=self.batch_size)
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
        self.on_demand = (
            gpu_limit is None and spec["cluster"].get("pool_mode") == "on_demand"
        )
        self.timings: dict[str, float] = dict(spec["runtime"]["stage_timings"])

        obj = spec["objective"]
        self.ledger = TraceLedger(
            gpu_pool=self.gpu_pool,
            ttft_slo=float(obj["ttft_seconds"]),
            tpot_slo=float(obj["tpot_seconds"]),
            max_staleness=self.max_staleness,
        )

        self.now: float = 0.0
        self._serial = count()
        self.events: list[tuple[float, int, str, object]] = []
        self._next_rid = count()
        self._starting_rollouts: list[int] = []

        self.shapes: dict[str, tuple[Turn, ...]] = {}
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
        self._step_start = self._step_end = 0.0
        self._round_start = 0.0
        self._inflight_actor_batch: list[tuple[str, int]] = []
        self._pending_actor_suspend: bool = False
        self._attach_exclude: tuple[int, ...] = ()
        self._standby_actor_slots: tuple[int, ...] = ()
        self._standby_actor_backend: str | None = None
        # Ordered cumulative targets. Slots are reserved in the same order in
        # _standby_actor_slots, including ranks whose engines are still cold.
        self._growth: deque[tuple[float, str]] = deque()
        self._join_at: float | None = None
        self._recent_ep_arrivals: deque[float] = deque()
        self._emitted_tokens = 0
        self._output_samples = deque([(0.0, 0)])
        self._output_tps: float | None = None
        self._recent_call_arrivals: deque[ArrivalEvent] = deque()
        self._recent_prefills: deque[tuple[float, int, int]] = deque()
        self._recent_call_completions: deque[CompletionEvent] = deque()
        self._recent_traj_completions: deque[TrajectoryArrival] = deque()
        self._hold_next_step = False
        self._pending_attach_awex: bool = False
        self._search_in_progress = False
        self._deferred_target: tuple[str | None, str | None] | None = None
        self._running_schedule: ReplaySchedule | None = None
        self._rollout_scale_out: ReplaySchedule | None = None

        init_actor = spec["initial_layout"]["actor"]
        init_rollout = spec["initial_layout"]["rollout"]
        self.actor_str: str = init_actor
        self.actor_cfg, a_gpus = actor_config_and_gpus(profiles, init_actor)
        if self._probe_only:
            a_gpus = 0
            self.actor_state: ActorRunState = "OFFLINE"
            self.awex_state: AwexState = "DETACHED"
        else:
            self.actor_state = "IDLE"
            self.awex_state = "BOUND"
        self.actor_version: int = 0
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

        if gpu_limit is not None and has_policy:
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
        self._pending_arrivals: deque = deque()
        self._add_arrivals(episodes)
        if has_policy:
            self._push(self.poll_interval_s, "poll", None)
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
        self._recent_call_arrivals.append(ArrivalEvent(call_id, at, turn.input_tokens))
        self.waiting[eid] = SimCall(
            eid,
            index,
            next(self._serial),
            at,
            Request(f"turn-{index}", turn.input_tokens, turn.output_tokens),
            cached_tokens=min(self._probe_prefixes.pop(eid, 0), turn.input_tokens - 1),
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
        self._recent_call_completions.append(
            CompletionEvent(
                record.episode_id,
                record.offered_at,
                self.now,
                record.input_tokens,
                record.output_tokens,
                record.ttft or 0.0,
                record.tpot or 0.0,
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
                        (t.input_tokens, t.output_tokens)
                        for t in self._actor_turns(eid)
                    ),
                )
            )
            self.active_episodes.discard(eid)
            self._admitted_episodes.discard(eid)
            if ep.calls:
                version = min(
                    t.policy_version for t in ep.calls if t.policy_version is not None
                )
            ep.policy_version = version
            self.ready_buffer.append((eid, version))
            if self._episode_affinity:
                rid = self.home.pop(eid)
                self.bound[rid] -= 1
                if (
                    rid in self.closing
                    and not self.bound[rid]
                    and self.actor_state != "PUBLISHING"
                ):
                    self._end_drain(rid, reopen=False)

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

    def cluster_state(self, lookback_s: float = 60.0) -> ClusterState:
        inf_state = self.inference_state()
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
        s_buf = tuple(
            BufferedTrajectorySummary(
                eid,
                ver,
                self.ledger.episodes[eid].input_tokens,
                self.ledger.episodes[eid].output_tokens,
            )
            for eid, ver in self.ready_buffer
        )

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
            inf_state.instances,
            len(self.waiting),
            tuple(inflight_list),
            s_buf,
            arrivals,
            completions,
            recent_trajectories=trajs,
            rollout_concurrency_mode=self.concurrency_mode,
            rollout_per_replica_limit=self.rollout_per_replica_limit,
            rollout_output_tps=self._output_tps,
            recent_prefills=tuple(
                p for p in self._recent_prefills if p[0] >= win_start
            ),
        )

    # -- Episode Affinity & Concentrated Routing ----------------------------

    def _routing_width(self, now: float) -> int | None:
        if self._pending_width is not None and self._pending_width[0] <= now:
            _, self._width = self._pending_width
            self._pending_width = None
        if self._width is not None and self.elastic_policy is not None:
            started, width = self._width
            if now - started <= self.elastic_policy.trigger_gate.lookback_s:
                return width
        return None

    def _route_episode(
        self, query: RequestRoutingQuery, state: InferenceState
    ) -> int | None:
        owner = self.home.get(query.request_id)
        if owner is not None:
            # A temporarily full or paused home queues the call, even after a KV flush.
            home = tuple(i for i in state.instances if i.instance_id == owner)
            return default_route(query, replace(state, instances=home))
        # Only an actual scale-in closes a replica to new episodes.
        accepting = tuple(
            i
            for i in state.instances
            if i.state == "ACTIVE"
            and not i.paused
            and i.instance_id not in self.closing
        )
        width = self._routing_width(state.now) if self.concentrate else None
        if width is not None and width < len(accepting):
            # Match partition_rollout_delta's keep order for homogeneous S3.
            ordered = tuple(sorted(accepting, key=lambda i: i.instance_id))
            chosen = default_route(query, replace(state, instances=ordered[:width]))
            if chosen is not None:
                self.affinity["subset_episodes"] += 1
                return chosen
            # Spill only if every preferred replica fails KV or batch admission.
            chosen = default_route(query, replace(state, instances=ordered[width:]))
            if chosen is not None:
                self.affinity["spill_episodes"] += 1
            return chosen
        return default_route(query, replace(state, instances=accepting))

    def _release_empty_replica(self, rid: int) -> None:
        rep = self.replicas.get(rid)
        if rep is None or rep.state == "RELEASING":
            return
        assert not rep.inner.rows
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

    def _end_drain(self, rid: int, *, reopen: bool) -> None:
        self.pending_event.pop(rid).update(
            until=self.now, status="reopen" if reopen else "drain"
        )
        delay = self.now - self.closing.pop(rid)
        self.affinity["drain_gpu_s"] += delay * len(self.replicas[rid].slots)
        self.affinity["reopened" if reopen else "drained"] += 1
        if not reopen:
            assert not self.bound[rid] and not self.replicas[rid].inner.rows
            self._release_empty_replica(rid)
        self.routing_dirty = True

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

    def release_rollout(self, instance_id: int) -> None:
        rep = self.replicas.get(instance_id)
        if rep is None or rep.state == "RELEASING":
            return
        if instance_id not in self.closing:
            owned = [k for k, rid in self.home.items() if rid == instance_id]
            assert self.bound[instance_id] == len(owned)
            event = dict(
                at=self.now,
                rid=instance_id,
                gpus=len(rep.slots),
                owned=owned,
                tools=[k for k in owned if k in self._tool_returns],
                until=self.now if not owned else None,
                status="immediate" if not owned else "pending",
            )
            self.scale_events.append(event)
            if owned:
                self.pending_event[instance_id] = event
        if self.bound[instance_id]:
            self.closing.setdefault(instance_id, self.now)
            # Do not block Actor or future scale-outs on an external tool.
            if self._running_schedule is not None:
                self._running_schedule.pending_release_rids.discard(instance_id)
        else:
            self._release_empty_replica(instance_id)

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
            r.state == "RELEASING" or not r.health_ready for r in replicas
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

    def _warming_target(self) -> str | None:
        # A reserved round boundary does not prevent starting another engine.
        if not self._growth or (
            self._join_at is not None and self.now >= self._join_at
        ):
            return None
        return self._growth[-1][1]

    def _reserve_growth(self, backend: str, slots: tuple[int, ...]) -> None:
        previous = self._warming_target() or self.actor_str
        ready = self.now + self.profiles.cutover.actor_engine_s
        self._standby_actor_slots += slots
        self._growth.append((ready, backend))
        self._assert_slot_invariants()
        self._sync_ledger()
        if self.timeline is not None:
            self.timeline.record_planner_result(
                self.now,
                ready,
                "actor_warmup",
                dict(
                    source=previous,
                    target=backend,
                    added=len(slots),
                    append=len(self._growth) > 1,
                    version=self.actor_version,
                ),
            )
        self._push(ready, "actor_prepared", backend)

    def _append_growth(self, backend: str | None) -> None:
        # Serving may have taken some free slots since the common poll.
        current = self._warming_target()
        if not current or not backend:
            return
        old, tp, pp, cp = parse_actor_parallel(current)
        goal, *layout = parse_actor_parallel(backend)
        assert layout == [tp, pp, cp]
        if goal <= old:
            return
        width = tp * pp * cp
        free = self._free_slot_set()
        if self.on_demand:
            # Append paths bypass submit_plan. Add whole nodes only as needed.
            node = self.gpus_per_node
            if not 0 < tp * cp <= node:
                raise ValueError("Actor rank group cannot fit in one node")
            while (
                allocate_contiguous_slots(free, (goal - old) * width, node, tp * cp)
                is None
            ):
                pool = (self.gpu_pool // node + 1) * node
                free.update(range(self.gpu_pool, pool))
                self.gpu_pool = self.ledger.gpu_pool = pool
        for dp in range(goal, old, -1):
            slots = allocate_contiguous_slots(
                free, (dp - old) * width, self.gpus_per_node, tp * cp
            )
            if slots is not None:
                break
        else:
            dp = old
        if dp < goal and self.timeline is not None:
            self.timeline.record_planner_result(
                self.now, self.now, "actor_gpu_limit", (goal, dp)
            )
        if dp > old:
            self._reserve_growth(f"megatron:d{dp}t{tp}p{pp}c{cp}", slots)

    def _continue_growth(self) -> None:
        # A handoff consumes only its ready prefix. Subsequent ranks already
        # own slots and keep their original timers, so skip the prepare stage.
        assert self.elastic_policy is not None
        ready, backend = self._growth[0]
        state = self.cluster_state()
        plan = self.elastic_policy._build_plan_for_target(
            state, backend, self.rollout_target_str
        )
        assert plan.stages[0].name.startswith("prepare_actor(")
        if not self.submit_plan(replace(plan, stages=plan.stages[1:])):
            raise RuntimeError("Cannot hand off reserved Actor ranks")
        if ready <= self.now:
            self._accept_growth()

    def _accept_growth(self) -> None:
        if self._join_at is not None:
            return
        # Multiple groups may have finished during a previous handoff. They
        # can share the next transfer, but no unfinished rank may participate.
        target = next(b for t, b in reversed(self._growth) if t <= self.now + 1e-12)
        if target == self._standby_actor_backend:
            return
        rs = self._running_schedule
        assert rs and rs.actor_only
        if target != rs.plan.target_actor:
            rs.plan = replace(rs.plan, target_actor=target)
            if self.timeline is not None and rs.switch_index is not None:
                self.timeline.record_growth_target(rs.switch_index, target)
        self._standby_actor_backend = None
        if self._resize_in_step(target):
            return
        self._standby_actor_backend = target
        self._advance_schedule()

    def prepare_actor(self, backend: str) -> None:
        cfg, needed = actor_config_and_gpus(self.profiles, backend)
        delta = needed - len(self.actor_slots)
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
        if (
            self.step_training
            and self.midstep_expansion
            and self._running_schedule
            and self._running_schedule.actor_only
        ):
            self._reserve_growth(backend, slots)
            return
        self._standby_actor_slots = slots
        self._push(
            self.now + self.profiles.cutover.actor_engine_s,
            "actor_prepared",
            backend,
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
        self._join_at = self.now if self._growth else None
        self.actor_state = "SAVING"
        self._push(self.now + self.profiles.cutover.actor_reshard_s, "actor_handoff")

    def release_actor(self) -> None:
        if self.actor_state in {"OFFLINE", "SAVING"}:
            return
        if self.awex_state != "DETACHED":
            raise ValueError("release_actor requires detach_awex first")
        if self.actor_state == "IDLE":
            self._suspend_actor_now()
        else:
            self._pending_actor_suspend = True

    def _suspend_actor_now(self) -> None:
        if self.actor_state in {"OFFLINE", "SAVING"}:
            return
        if self.actor_state == "TRAINING" and self._inflight_actor_batch:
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

    def _apply_target(
        self, target: tuple[str | None, str | None], *, rollout_scale_out: bool = False
    ) -> None:
        assert self.elastic_policy is not None
        if target[1] and self.closing:
            n, tp, pp = ExecutionConfig(
                self.actor_str, self.rollout_target_str
            ).rollout_parallel
            wanted = ExecutionConfig(self.actor_str, target[1]).rollout_replicas
            for rid in sorted(self.closing)[: max(0, wanted - n)]:
                self._end_drain(rid, reopen=True)
                n += 1
            self.rollout_target_str = f"sglang:d{n}t{tp}p{pp}"
        # Bind the untouched side only at execution, after any earlier handoff.
        actor, rollout = target
        if (
            actor
            and self.actor_slots
            and (self.actor_state != "TRAINING" or self.gpu_limit is not None)
        ):
            actor = self._fit_ready_actor(actor)
        bound_target = (actor or self.actor_str, rollout or self.rollout_target_str)
        if self.gpu_limit is not None and rollout:
            bound_target = self._fit_rollout(*bound_target)
        state = self.cluster_state()
        plan = self.elastic_policy._build_plan_for_target(
            state, *bound_target, peer_copy_while_detached=rollout_scale_out
        )
        if plan.stages:
            try:
                self.submit_plan(plan, rollout_scale_out=rollout_scale_out)
            except ValueError as exc:
                import logging

                logging.getLogger(__name__).warning(
                    "Rejected invalid TransitionPlan: %s", exc
                )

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
            merged: tuple[str | None, str | None] = (pending_actor, target[1])
        else:
            merged = (target[0], pending_rollout)
        if self._running_schedule is None:
            self._apply_target(merged)
        else:
            self._deferred_target = merged

    def _poll_trigger(self, state: ClusterState) -> TriggerSignal | None:
        assert self.elastic_policy is not None
        if self.concentrate:
            self._routing_width(state.now)
        if not self.parallel_rollout_scale_out:
            signal = self.elastic_policy.trigger(state)
        else:
            signal = self.elastic_policy.trigger(
                replace(state, transition_active=False),
                rollout_busy=self._rollout_scale_out is not None,
                scale_out_only=self._running_schedule is not None,
            )
            if self._running_schedule is not None:
                if signal is not None and signal.rollout_action != "hold":
                    signal = replace(
                        signal, rollout_action="out", plan_actor=False, actor_rate=None
                    )
                else:
                    signal = None
        if self.concentrate:
            obs = self.elastic_policy.rollout_rps_forecast
            width = (state.now, obs["desired"]) if obs else None
            self._pending_width = (
                state.now + PLANNER_MS[trigger_stage(obs)] / 1000,
                width,
            )
        return signal

    def _advance_schedule(self, *, rollout_scale_out: bool = False) -> None:
        if self.closing and self.actor_state != "PUBLISHING":
            for rid in tuple(self.closing):
                if not self.bound[rid]:
                    self._end_drain(rid, reopen=False)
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
                self._join_at = None
                if self._growth:
                    self._continue_growth()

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
        if self._episode_affinity:
            if self.waiting[key].index == 0:
                assert key not in self.home and rid not in self.closing
                self.home[key] = rid
                self.bound_at[key] = self.now
                self.bound[rid] += 1
                self.affinity["episodes"] += 1
            else:
                assert self.home[key] == rid
                self.affinity["returns"] += 1
                if rid in self.closing:
                    self.affinity["returns_while_closing"] += 1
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

    def _episode_rate(self) -> float:
        assert self.elastic_policy is not None
        window = self.elastic_policy.trigger_gate.lookback_s
        while (
            self._recent_ep_arrivals
            and self._recent_ep_arrivals[0] <= self.now - window
        ):
            self._recent_ep_arrivals.popleft()
        return len(self._recent_ep_arrivals) / window

    def _pipeline_busy(self) -> int:
        return (
            len(self._admitted_episodes)
            + len(self.ready_buffer)
            + len(self._inflight_actor_batch)
        )

    def _actor_lifecycle(
        self, state: ClusterState, rate: float, *, wake=None, eta=None
    ) -> bool:
        assert self.elastic_policy is not None
        lifecycle = self.elastic_policy.actor_lifecycle_plan
        plan = lifecycle(state, self.profiles, rate, wake_actor=wake, batch_eta=eta)
        if plan and self.actor_state == "OFFLINE":
            fitted = self._fit_ready_actor(plan.target_actor)
            if fitted != plan.target_actor:
                plan = lifecycle(
                    state, self.profiles, rate, wake_actor=fitted, batch_eta=eta
                )
        return plan is not None and self.submit_plan(plan)

    def _pending_serverless_work(self) -> bool:
        # The last rollout can finish before the last wake, PPO or release.
        return (
            self.elastic_policy is not None
            and self.elastic_policy.naive_on_demand
            and (
                self.actor_state != "OFFLINE"
                or len(self.ready_buffer) >= self.batch_size
            )
        )

    def _projected_actor_work(self, history, offset: int = 0) -> WorkloadStats | None:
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

    def _wake_restore_delay(self, state: ClusterState):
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

    def _resident_plan(
        self, state: ClusterState, eta: float, rate: float, slots: int, waiting: int
    ) -> None:
        """Prewarm only if waiting another poll would exhaust admission slots."""
        costs = self.profiles.cutover
        startup = costs.actor_engine_s + costs.actor_reshard_s
        if eta > startup + self.poll_interval_s:
            return
        work = self._projected_actor_work(self._recent_traj_completions)
        if work is None:
            return
        cfg = self.actor_cfg
        model = self.profiles.actor_model
        cur = cfg.parallel
        current = _joint_duration(model, cfg, work)
        if current is None:
            return
        net = slots - waiting
        slack = state.ttft_slo
        observed = [
            c.ttft_seconds for c in state.recent_completions if c.ttft_seconds <= slack
        ]
        if observed:
            slack -= sum(observed) / len(observed)
        if rate * max(0, eta + current - slack) <= net:
            return

        limit = self.batch_size // (cfg.ppo_n_minibatches * cfg.minimum_microbatches)
        _, tp, pp = ExecutionConfig(
            self.actor_str, self.rollout_target_str
        ).rollout_parallel
        publish = self._pub_seconds(
            (single_replica_rollout_config(self.profiles, tp, pp),)
        )
        best = None
        for dp in range(1, limit + 1):
            trial = replace(cur, dp=dp)
            est = _joint_duration(model, replace(cfg, parallel=trial), work)
            if est is None:
                continue
            if best is None or est < best[0]:
                best = (est, dp)
            if rate * (est + publish) <= 0.8 * self.batch_size:
                best = (est, dp)
                break
        if best is None or best[1] <= cur.dp:
            return
        duration, dp = best
        planning_s = PLANNER_MS["actor_step_target"] / 1000
        later = (
            max(eta, self.poll_interval_s + planning_s + startup + publish) + duration
        )
        if rate * max(0, later - slack) <= net:
            return
        backend = f"megatron:d{dp}t{cur.tp}p{cur.pp}c{cur.cp}"
        detail = dict(
            grow=True,
            eta=eta,
            rate=rate,
            net=net,
            slack=slack,
            live_s=current,
            steady_s=duration,
            risk=True,
            ready=len(self.ready_buffer),
        )
        self._push(
            self.now + planning_s,
            "resident_target",
            (self.now, self.actor_version, self.actor_str, backend, detail),
        )

    def _agentic_plan(self, state: ClusterState, signal: TriggerSignal | None):
        assert self.elastic_policy is not None
        policy = self.elastic_policy
        window = policy.trigger_gate.lookback_s
        if self.now < window:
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
                queued.append(self.now - (req.offered_at or self.now))
                continue
            turn = max(0, len(self.ledger.episodes[eid].calls) - 1)
            active.append((turn, False, req.generated_tokens))
        for eid in self._tool_returns:
            calls = self.ledger.episodes[eid].calls
            active.append(
                (len(calls) - 1, True, self.now - (calls[-1].completed_at or self.now))
            )
        reserved = self._warming_target()
        idle_growth = reserved is not None and self.actor_state == "IDLE"
        next_need = max(
            0, (2 if idle_growth else 1) * self.batch_size - len(self.ready_buffer)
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
        info: dict = dict(
            ready=len(self.ready_buffer),
            active=len(active),
            free=slots,
            waiting=len(queued),
            rate=rate,
            calls=demand,
            state=self.actor_state,
        )
        if (
            self._running_schedule is not None and not reserved
        ) or self.actor_state not in (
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
        if self.actor_state != "TRAINING" and not idle_growth:
            if needed:
                eta = sorted(wait + service for wait, service in ends)[needed - 1]
            if self.actor_state == "IDLE":
                self._resident_plan(state, eta, rate, slots, len(queued))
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
        idle_work = None
        if reserved:
            info["reserved_actor"] = reserved
            if not second:
                return rollout, None, None, info
        if second:
            finish = sorted(wait + service for wait, service in ends)
            if idle_growth:
                fills[0] = finish[needed - 1] if needed else 0.0
                idle_work = self._projected_actor_work(self._recent_traj_completions)
            fills.append(finish[next_need - 1] if next_need else 0.0)
        following = {}
        if second:
            work = self._projected_actor_work(
                self._recent_traj_completions, self.batch_size if idle_growth else 0
            )
            if work is None or (idle_growth and idle_work is None):
                return rollout, None, None, info
            actor_cfg = self.actor_cfg
            limit = self.batch_size // (
                actor_cfg.ppo_n_minibatches * actor_cfg.minimum_microbatches
            )
            minimum = parse_actor_parallel(reserved)[0] if reserved else 1
            for dp in range(minimum, limit + 1):
                p = replace(actor_cfg.parallel, dp=dp)
                target = replace(actor_cfg, parallel=p)
                name = f"megatron:d{dp}t{p.tp}p{p.pp}c{p.cp}"
                following[name] = (
                    p.world_size,
                    partial(_joint_duration, self.profiles.actor_model, target, work),
                )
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
        first = 0.0 if idle_growth else self._step_end - self.now
        planning_s = PLANNER_MS["actor_step_target"] / 1000
        pending = {}

        def midstep_end(backend):
            shrinking = following[backend][0] < len(self.actor_slots)
            if not (self.midstep_shrink if shrinking else self.midstep_expansion):
                return None
            if shrinking not in pending:
                ready = self.now + planning_s
                if not shrinking:
                    ready += costs.actor_engine_s
                pending[shrinking] = self._remaining_work(ready, shrinking=shrinking)
            remaining = pending[shrinking]
            if remaining is None:
                return None
            end = self._midstep_end(backend, remaining, shrinking=shrinking)
            return None if end is None else end - self.now

        info.update(
            version=self.actor_version,
            step_start=self._step_start,
            fills=fills,
            releases=[first],
            original_first=first,
            slack=slack,
        )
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
            midstep_end=midstep_end,
            planning_s=planning_s,
            warming=reserved is not None,
        )
        if choice:
            info.update(
                next_actor=choice.name,
                prepare_in=choice.prepare,
                midstep=choice.midstep,
                releases=[choice.first, choice.second],
                period=choice.period,
                tier=choice.tier,
            )
        return rollout, self.actor_str, 0.0, info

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
                compatible = self.actor_prefix != "segmented"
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
                    # New ranks warm up independently. _advance_schedule holds
                    # the boundary only once the prepared group needs a handoff.
                    if not (self.midstep_expansion and self._standby_actor_slots):
                        self._hold_next_step = self._running_schedule is not None
                elif self.step_training:
                    return
        if (
            self.actor_state != "IDLE"
            or self._pending_actor_suspend
            or self._hold_next_step
            or len(self.ready_buffer) < self.batch_size
        ):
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
                and self.elastic_policy is not None
                and self._running_schedule is None
            ):
                self._apply_target((self.actor_str, None))
            return
        if rounds is not None:
            self._step_rounds, self._round_start = rounds, self.now
        batch_items = [self.ready_buffer.popleft() for _ in range(size)]
        self._inflight_actor_batch = batch_items
        self.actor_state = "TRAINING"
        self._step_start = self.now
        self._schedule_step_end(self.now + est.duration_seconds())
        if self.step_training and self.timeline is not None:
            self.timeline.record_planner_result(
                self.now,
                self.now,
                "ppo_start",
                dict(
                    version=self.actor_version,
                    actor=self.actor_str,
                    rollout=self.rollout_target_str,
                    original_first=self._step_end - self.now,
                ),
            )

    def _poll_agentic(
        self, state: ClusterState, signal: TriggerSignal | None, serving_ready: float
    ) -> None:
        self._search_in_progress = True
        choice = self._agentic_plan(state, signal)
        rollout, _, _, info = choice
        if "releases" in info:
            self._push(
                self.now + PLANNER_MS["actor_step_target"] / 1000,
                "actor_step_target",
                (self.now, self.actor_version, choice),
            )
            summary = {
                k: info[k]
                for k in (
                    "state",
                    "ready",
                    "active",
                    "waiting",
                    "free",
                    "rate",
                    "calls",
                )
            }
            choice = (rollout, None, None, summary)
        self._push(
            serving_ready + PLANNER_MS["agentic_target"] / 1000,
            "agentic_target",
            (self.now, self.actor_version, choice),
        )

    def _actor_plan_valid(
        self, version: int, actor: str | None, reserved: str | None = None
    ) -> bool:
        if reserved:
            return (
                self.actor_version == version
                and self.actor_str == actor
                and self._warming_target() == reserved
                and self.actor_state in ("IDLE", "TRAINING")
            )
        return (
            self.actor_state == "TRAINING"
            and self.actor_version == version
            and self.actor_str == actor
            and self._step_end > self.now
            and not (self._running_schedule and self._running_schedule.actor_only)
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
        rounds = self._step_rounds
        for i, (seconds, _) in enumerate(rounds, 1):
            boundary += seconds
            if boundary >= ready:
                break
        else:
            return None
        lengths = tuple(n for _, group in rounds[i:] for n in group)
        if not lengths:
            return None
        model = self.profiles.actor_model
        cfg = self.actor_cfg
        grad_bytes = max(model.parameters_per_stage_rank(cfg.parallel)) * cfg.grad_bytes
        copy_s = 2 * grad_bytes / (self.gradient_copy_GBps * 1e9)
        resume = boundary + self.profiles.cutover.actor_reshard_s + copy_s
        if shrinking:
            p = cfg.parallel
            resume += Operators(model.hardware, model.efficiency).collective(
                grad_bytes, p.dp, "dp", p.world_size, allreduce=True
            )
            if resume + self.timings["actor_release_s"] >= self._step_end:
                return None
        work = WorkloadStats(len(lengths), sum(lengths), sequence_lengths=lengths)
        return boundary, resume, i, work

    def _midstep_end(
        self, backend: str, pending, *, shrinking: bool, rounds=None
    ) -> float | None:
        """Predict the absolute completion time using only the untrained rounds."""
        _, resume, _, work = pending
        cfg, _ = actor_config_and_gpus(self.profiles, backend)
        est = self.profiles.actor_model.estimate(cfg, work, rounds=rounds, resume=True)
        if est.infeasible:
            return None
        end = resume + est.duration_seconds()
        if not shrinking and end >= self._step_end:
            return None
        return end

    def _resize_in_step(self, backend: str) -> bool:
        shrinking = not self._standby_actor_slots
        if not (
            (self.midstep_shrink if shrinking else self.midstep_expansion)
            and self.actor_state == "TRAINING"
            and self._running_schedule is not None
            and self._running_schedule.actor_only
            and self._running_schedule.plan.reason == "capacity"
        ):
            return False
        pending = self._remaining_work(self.now, shrinking=shrinking)
        if pending is None:
            return False
        rounds: list = []
        end = self._midstep_end(backend, pending, shrinking=shrinking, rounds=rounds)
        if end is None:
            return False
        boundary, resume, i, work = pending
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
        if self._growth:
            self._join_at = boundary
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
            if rep.state != "ACTIVE" or rep.paused_until > self.now + 1e-9:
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

                if kind == "actor_prepare_due":
                    continue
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

                    if self._pending_actor_suspend:
                        self._pending_actor_suspend = False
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
                        if self._pending_actor_suspend:
                            self._pending_actor_suspend = False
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
                        self._pending_actor_suspend = False
                        if self._running_schedule is not None:
                            self._running_schedule.waiting_actor_offline = False
                        self._assert_slot_invariants()
                        self._sync_ledger()
                        self._advance_schedule()

                elif kind == "actor_prepared":
                    if self._growth:
                        self._accept_growth()
                        continue
                    if self._resize_in_step(payload):
                        continue
                    self._standby_actor_backend = payload
                    assert self._running_schedule is not None
                    self._running_schedule.waiting_actor_ready = False
                    self._advance_schedule()

                elif kind == "actor_handoff":
                    target_backend = payload or self._standby_actor_backend
                    assert target_backend is not None
                    self._standby_actor_backend = None
                    target_cfg, needed = actor_config_and_gpus(
                        self.profiles, target_backend
                    )
                    self.actor_str = target_backend
                    self.actor_cfg = target_cfg
                    if payload is None:
                        self.actor_state = "IDLE"
                    else:
                        # Keep the same training step. Publish only at its end.
                        rs = self._running_schedule
                        assert rs is not None
                        rs.stage_idx = len(rs.plan.stages)
                        rs.waiting_actor_ready = True
                        self._hold_next_step = False
                    if needed >= len(self.actor_slots):
                        if self._growth:
                            while True:
                                ready, added = self._growth.popleft()
                                assert ready <= self.now + 1e-12
                                if added == target_backend:
                                    break
                        take = needed - len(self.actor_slots)
                        self.actor_slots = (
                            tuple(self.actor_slots) + self._standby_actor_slots[:take]
                        )
                        self._standby_actor_slots = self._standby_actor_slots[take:]
                        assert len(self.actor_slots) == needed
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

                elif kind == "old_actor_released":
                    self._standby_actor_slots = ()
                    assert self._running_schedule is not None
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

                elif kind in ("homogeneous_target", "actor_dp_target"):
                    started, target = payload
                    if self.timeline is not None:
                        self.timeline.record_planner_result(
                            started, self.now, kind, target
                        )
                    if kind == "actor_dp_target":
                        self._search_in_progress = False
                    if target is not None:
                        self._receive_target(kind, target)

                elif kind == "resident_target":
                    start, version, before, intent, detail = payload
                    valid = (
                        self.actor_version == version
                        and before == self.actor_str
                        and self._running_schedule is None
                        and self.actor_slots
                        and self.actor_state in ("IDLE", "TRAINING")
                        and (self.actor_state == "IDLE" or detail["grow"])
                    )
                    if self.timeline is not None:
                        self.timeline.record_planner_result(
                            start,
                            self.now,
                            "resident_target",
                            dict(
                                detail,
                                valid=bool(valid),
                                before=before,
                                target=intent,
                                version=version,
                            ),
                        )
                    if valid:
                        self._apply_target((intent, None))

                elif kind in ("agentic_target", "actor_step_target"):
                    started, version, (rollout, actor, eta, info) = payload
                    step_plan = kind == "actor_step_target"
                    if step_plan:
                        info["valid"] = self.actor_state == info[
                            "state"
                        ] and self._actor_plan_valid(
                            version, actor, info.get("reserved_actor")
                        )
                    else:
                        self._search_in_progress = False
                    if self.timeline is not None:
                        info.update(
                            rollout=rollout,
                            actor=actor,
                            eta=None if eta == inf else eta,
                        )
                        self.timeline.record_planner_result(
                            started,
                            self.now,
                            "warmup_review"
                            if step_plan and info.get("reserved_actor")
                            else kind,
                            info,
                        )
                    if not step_plan and rollout != self.rollout_target_str:
                        self._receive_target(
                            "homogeneous_target", (self.actor_str, rollout)
                        )
                    if (
                        self.actor_version != version
                        or self.actor_state != info["state"]
                    ):
                        continue
                    if step_plan:
                        if not info["valid"]:
                            continue
                        if info.get("reserved_actor"):
                            self._append_growth(info.get("next_actor"))
                            continue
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
                            self.cluster_state(),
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
                    assert self.elastic_policy is not None
                    if self.elastic_policy.tps_rollout_mode:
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
                        (
                            self._running_schedule is None
                            or (
                                self.parallel_rollout_scale_out
                                and self._running_schedule.actor_only
                            )
                        )
                        and not self._search_in_progress
                        and self._deferred_target is None
                    ):
                        s_t = self.cluster_state()
                        signal = self._poll_trigger(s_t)
                        use_arrivals = self.elastic_policy.actor_uses_arrivals
                        if use_arrivals and signal is not None and signal.plan_actor:
                            signal = replace(signal, actor_rate=self._episode_rate())
                        rps = self.elastic_policy.rollout_rps_forecast
                        stage = trigger_stage(rps)
                        ready_at = self.now + PLANNER_MS[stage] / 1000
                        if self.timeline is not None:
                            self.timeline.record_planner_result(
                                self.now,
                                ready_at,
                                stage,
                                rps or (signal.rollout_action if signal else "hold"),
                            )
                            self.timeline.record_poll(self.now, signal)
                        any_target = False
                        if self.step_training:
                            self._poll_agentic(s_t, signal, ready_at)
                            any_target = True
                        elif signal is not None:
                            self._search_in_progress = True
                            targets = self.elastic_policy.targets(
                                s_t, self.profiles, signal
                            )
                            for event in ("homogeneous_target", "actor_dp_target"):
                                target = next(targets)
                                any_target = any_target or (target is not None)
                                ready_at += PLANNER_MS[event] / 1000
                                self._push(ready_at, event, (self.now, target))
                        # A persistently blocked expansion must not starve wakeup.
                        if (
                            any_target
                            and not self.step_training
                            and self.gpu_limit is not None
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
                            and self.elastic_policy.elastic_actor
                        ):
                            self._actor_lifecycle(
                                s_t, self._episode_rate() if use_arrivals else 0.0
                            )
                    if (
                        self.arrivals_remaining > 0
                        or self.active_episodes
                        or until_time is not None
                        or self._pending_serverless_work()
                    ):
                        self._push(self.now + self.poll_interval_s, "poll", None)

            if self._deferred_target is not None and self._running_schedule is None:
                target, self._deferred_target = self._deferred_target, None
                self._apply_target(target)
            if self._rollout_scale_out is not None:
                self._advance_schedule(rollout_scale_out=True)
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
        if self.elastic_policy is not None:
            summary["planner_ms"] = PLANNER_MS.copy()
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
