# SPDX-License-Identifier: Apache-2.0

"""Isomorphic 6-primitive event simulator for Online Serving RL."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from itertools import count
from typing import Any, Literal, Protocol

from areal.elastic.layout import ExecutionConfig
from areal.elastic.modeling.contracts import RolloutConfig
from areal.elastic.modeling.cost.actor import publication_seconds
from areal.elastic.modeling.profiles import (
    LoadedProfiles,
    actor_config_and_gpus,
    single_replica_rollout_config,
)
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
    TransitionPlan,
    TriggerSignal,
    YieldMode,
    allocate_contiguous_slots,
    validate_transition_plan,
)

from .inputs import Request, Turn
from .objective import EpisodeRecord, TraceLedger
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
    ) -> None: ...
    def record_switch_end(self, now: float) -> None: ...
    def record_ppo_update(self, now: float) -> None: ...
    def record_poll(self, now: float, signal: TriggerSignal | None) -> None: ...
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

    @property
    def gpus(self) -> int:
        return len(self.slots)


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
    ) -> None:
        self.timeline = timeline
        self.spec = spec
        self.profiles = profiles
        self.router_fn = router_fn
        self.elastic_policy = elastic_policy
        self.poll_interval_s = poll_interval_s

        self.gpu_pool: int = int(spec["cluster"]["gpu_pool"])
        self.gpus_per_node: int = int(spec["cluster"].get("gpus_per_node", 8))
        self.batch_size: int = int(spec["runtime"]["batch_size"])
        self.max_staleness: int = int(spec["runtime"]["max_staleness"])
        self.buffer_capacity: int = (self.max_staleness + 1) * self.batch_size
        self.timings: dict[str, float] = dict(spec["runtime"]["stage_timings"])

        start_t = snapshot.t0 if snapshot is not None else 0.0
        obj = spec["objective"]
        self.ledger = TraceLedger(
            gpu_pool=self.gpu_pool,
            ttft_slo=float(obj["ttft_seconds"]),
            tpot_slo=float(obj["tpot_seconds"]),
            k_serve=float(obj["k_serve"]),
            k_train=float(obj["k_train"]),
            start_time=start_t,
        )

        self.now: float = start_t
        self._serial = count()
        self.events: list[tuple[float, int, str, object]] = []
        self._next_rid = count()
        self._starting_rollouts: list[int] = []

        self.shapes: dict[str, tuple[Turn, ...]] = {}
        self.waiting: dict[str, SimCall] = {}
        self.active_episodes: set[str] = set()
        self.ready_buffer: deque[tuple[str, int]] = deque()
        self.routing_dirty: bool = True

        self._actor_step_token: int = 0
        self._inflight_actor_batch: list[tuple[str, int]] = []
        self._pending_actor_suspend: Literal[
            "none", "immediate_mb", "step_boundary"
        ] = "none"
        self._pending_attach_awex: bool = False
        self._running_schedule: RunningSchedule | None = None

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

        future_eps = [
            ep
            for ep in episodes
            if float(ep["available_at"]) >= start_t - 1e-9
            and ep["episode_id"] not in self.ledger.episodes
        ]
        self.arrivals_remaining: int = len(future_eps)
        arrivals = []
        for ep in future_eps:
            eid = ep["episode_id"]
            plen, rlen = int(ep["input_tokens"]), int(ep["output_tokens"])
            at = max(start_t, float(ep["available_at"]))
            self.shapes[eid] = (Turn(plen, rlen),)
            self.ledger.episodes[eid] = EpisodeRecord(
                eid,
                ep.get("phase", "window"),
                plen,
                rlen,
                float(ep["available_at"]),
            )
            arrivals.append((at, next(self._serial), "arrival", (eid, at)))

        # Decode fast-forward only needs the first pending arrival in the heap.
        self._pending_arrivals = deque(sorted(arrivals))
        if self._pending_arrivals:
            heappush(self.events, self._pending_arrivals.popleft())
        if self.elastic_policy is not None:
            self._push(start_t + self.poll_interval_s, "poll", None)
        self._assert_slot_invariants()
        self._sync_ledger()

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
            )
        self._next_rid = count(max_rid + 1)

        for scall in snap.inflight_calls:
            eid = scall.episode_id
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
            self.active_episodes.add(eid)
            self.waiting[eid] = SimCall(
                eid,
                0,
                next(self._serial),
                scall.offered_at,
                Request("turn-0", scall.cur_input_tokens, scall.cur_output_tokens),
                prefilled=scall.prefilled,
                generated=scall.generated,
                retained=scall.retained,
                first=scall.first_token_at,
            )
            if (
                scall.assigned_instance_id is not None
                and scall.assigned_instance_id in self.replicas
            ):
                self._admit_to_replica(eid, scall.assigned_instance_id)

        for bitem in snap.ready_buffer:
            eid = bitem.episode_id
            self.shapes.setdefault(
                eid, (Turn(bitem.input_tokens, bitem.output_tokens),)
            )
            if eid not in self.ledger.episodes:
                self.ledger.initial_buffer_ids.add(eid)
                self.ledger.episodes[eid] = EpisodeRecord(
                    eid,
                    "buffered",
                    bitem.input_tokens,
                    bitem.output_tokens,
                    snap.t0,
                    completed_at=snap.t0,
                )
            self.ready_buffer.append((eid, bitem.version))

    def _snap_call(
        self, eid: str, call: SimCall, rid: int | None
    ) -> SnapshotInflightCall:
        rec = self.ledger.episodes[eid]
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
        )

    def export_snapshot(self) -> BoundarySnapshot:
        s_replicas = tuple(
            SnapshotReplica(r.rid, r.tp, r.pp, r.slots, r.version, r.state)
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
                self.shapes[eid][0].input_tokens,
                self.shapes[eid][0].output_tokens,
            )
            for eid, ver in self.ready_buffer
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
        )

    # -- Physical GPU slot invariants & views -------------------------------

    def _free_slot_set(self) -> set[int]:
        used = set(self.actor_slots)
        for rep in self.replicas.values():
            used.update(rep.slots)
        return set(range(self.gpu_pool)) - used

    def _assert_slot_invariants(self) -> None:
        seen: set[int] = set()
        if self.actor_state == "OFFLINE":
            assert not self.actor_slots, "OFFLINE Actor must release all GPU slots"
        for s in self.actor_slots:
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
        return len(self.actor_slots) + sum(len(r.slots) for r in self.replicas.values())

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
            actor_gpus = len(self.actor_slots)
            self.timeline.record_layout(
                self.now,
                actor_gpus,
                occupied - actor_gpus,
                self.actor_str,
                self.rollout_target_str,
            )

    def inference_state(self) -> InferenceState:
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
                )
                for rid, rep in sorted(self.replicas.items())
            ),
        )

    def cluster_state(self, lookback_s: float = 60.0) -> ClusterState:
        inf = self.inference_state()
        snapshot = self.export_snapshot()
        inflight = tuple(
            InflightRequestSummary(
                c.episode_id,
                c.assigned_instance_id,
                c.cur_input_tokens,
                c.retained + c.generated,
                max(0, c.cur_output_tokens - c.generated),
                c.offered_at,
            )
            for c in snapshot.inflight_calls
        )
        observed = [
            rec
            for rec in self.ledger.episodes.values()
            if rec.episode_id not in self.ledger.initial_buffer_ids
        ]
        arrivals = tuple(
            ArrivalEvent(rec.episode_id, rec.offered_at, rec.input_tokens)
            for rec in observed
            if self.now - lookback_s <= rec.offered_at <= self.now + 1e-9
        )
        completions = tuple(
            CompletionEvent(
                rec.episode_id,
                rec.offered_at,
                rec.completed_at,
                rec.input_tokens,
                rec.output_tokens,
                rec.ttft or 0.0,
                rec.tpot or 0.0,
                rec.aborts,
            )
            for rec in observed
            if rec.completed_at is not None
            and self.now - lookback_s <= rec.completed_at <= self.now + 1e-9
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
            self._running_schedule is not None,
            inf.instances,
            len(self.waiting),
            inflight,
            snapshot.ready_buffer,
            arrivals,
            completions,
            snapshot,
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
        self, tp: int, pp: int = 1, slots: tuple[int, ...] | None = None
    ) -> int:
        free = self._free_slot_set()
        needed = tp * pp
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
        model = self.profiles.rollout_model
        ready_seconds = self.profiles.cutover.rollout_ready_seconds(
            model.model, [(rep.rc, rep.slots) for rep in replicas], self.gpus_per_node
        )
        for rep, seconds in zip(replicas, ready_seconds):
            self._push(self.now + seconds, "replica_warmed", rep.rid)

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

    def attach_awex(self) -> bool:
        if self.awex_state != "DETACHED":
            raise ValueError("attach_awex requires detach_awex first")
        self._pending_attach_awex = True
        self._try_start_attach()
        return False

    def _try_start_attach(self) -> None:
        if not self._pending_attach_awex or self.actor_state != "IDLE":
            return
        replicas = tuple(self.replicas.values())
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

    def submit_plan(self, plan: TransitionPlan) -> bool:
        if not plan.stages:
            return False
        validate_transition_plan(
            plan, gpu_pool=self.gpu_pool, gpus_per_node=self.gpus_per_node
        )
        if self._running_schedule is not None:
            return False
        if self.timeline is not None:
            self.timeline.record_switch_start(
                self.now, self.actor_str, self.rollout_target_str, plan
            )
        self.rollout_target_str = plan.target_rollout
        self._running_schedule = RunningSchedule(plan=plan)
        self.ledger.transitions_triggered += 1
        self._advance_schedule()
        return True

    submit_schedule = submit_plan

    def _advance_schedule(self) -> None:
        rs = self._running_schedule
        if rs is None:
            return
        while rs.stage_idx < len(rs.plan.stages):
            stage = rs.plan.stages[rs.stage_idx]
            if not rs.stage_issued:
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
            rs.stage_idx += 1
            rs.stage_issued = False
        if not rs.has_pending_barriers:
            if self.timeline is not None:
                self.timeline.record_switch_end(self.now)
            self._running_schedule = None

    def _choose_active_replica(self, call: SimCall) -> int | None:
        query = RequestRoutingQuery(
            call.group_id,
            call.request.input_tokens + call.generated,
            max(1, call.request.output_tokens - call.generated),
            call.retained > 0,
        )
        fn = self.router_fn if self.router_fn is not None else default_route
        chosen = fn(query, self.inference_state())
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

    def _admit_to_replica(self, key: str, rid: int) -> None:
        rep = self.replicas[rid]
        call = self.waiting.pop(key)
        rep.inner.rows[key] = call
        rep.inner.tracked_kv += call.kv_tokens
        rep.inner.tracked_reserved += (
            call.request.input_tokens + call.request.output_tokens - 1
        )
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
            self.waiting[key] = call
        rep.inner.rows.clear()
        rep.inner.busy = False
        rep.inner.decode_span = None
        rep.generation += 1
        rep.state = "RELEASING"
        self.routing_dirty = True
        self._push(
            self.now + self.timings["rollout_release_s"], "replica_released", rid
        )

    def _evict_stale_buffer(self) -> None:
        while (
            self.ready_buffer
            and self.actor_version - self.ready_buffer[0][1] > self.max_staleness
        ):
            eid, _ = self.ready_buffer.popleft()
            self.ledger.episodes[eid].stale_dropped = True

    def _enqueue_ready_episode(self, eid: str, version: int) -> None:
        while len(self.ready_buffer) >= self.buffer_capacity:
            old_eid, _ = self.ready_buffer.popleft()
            self.ledger.episodes[old_eid].stale_dropped = True
        self.ready_buffer.append((eid, version))

    def _maybe_launch_actor_step(self) -> None:
        if self.actor_state != "IDLE" or self._pending_actor_suspend != "none":
            return
        self._evict_stale_buffer()
        if len(self.ready_buffer) < self.batch_size:
            return
        batch_turns = tuple(
            self.shapes[self.ready_buffer[i][0]] for i in range(self.batch_size)
        )
        est = self.profiles.actor_model.estimate_batch(self.actor_cfg, batch_turns)
        if est.infeasible or not est.duration or est.duration <= 0:
            return
        batch_items = [self.ready_buffer.popleft() for _ in range(self.batch_size)]
        self._inflight_actor_batch = batch_items
        self.actor_state = "TRAINING"
        self._actor_step_token += 1
        self._push(
            self.now + est.duration_seconds(),
            "actor_step_done",
            (self._actor_step_token, [eid for eid, _ in batch_items]),
        )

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
            for key in list(self.waiting):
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
                    self._admit_to_replica(key, rid)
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
                for (key, _), _ in items:
                    rep.inner.rows[key].generated += steps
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

                if kind == "snapshot_ready":
                    continue  # Schedule restored work below, alongside any arrivals at t0.
                if kind == "arrival":
                    if self._pending_arrivals:
                        heappush(self.events, self._pending_arrivals.popleft())
                    eid, at = payload
                    self.arrivals_remaining -= 1
                    self.active_episodes.add(eid)
                    t0 = self.shapes[eid][0]
                    self.waiting[eid] = SimCall(
                        eid,
                        0,
                        next(self._serial),
                        at,
                        Request("turn-0", t0.input_tokens, t0.output_tokens),
                    )
                    self.routing_dirty = True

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
                            call.prefilled += item.query_tokens
                            if not item.emit_token:
                                call.slot = None
                                if rep.inner.pipeline is not None:
                                    rep.inner.pipeline.pending_chunks += 1
                        if not item.emit_token:
                            continue
                        if call.generated + call.retained == 0 and call.first is None:
                            call.first = self.now
                            self.ledger.episodes[key].first_token_at = self.now
                        call.generated += 1
                        if call.generated != call.request.output_tokens:
                            continue
                        rep.inner.tracked_reserved -= (
                            call.request.input_tokens + call.request.output_tokens - 1
                        )
                        rep.inner.tracked_kv -= call.kv_tokens
                        del rep.inner.rows[key]
                        self.routing_dirty = True
                        self.ledger.episodes[key].completed_at = self.now
                        self.active_episodes.discard(key)
                        self._enqueue_ready_episode(key, rep.version)
                    if rep.state == "DRAINING" and not rep.inner.rows:
                        self._abort_and_release_replica(rid)

                elif kind == "drain_timeout":
                    rep = self.replicas.get(payload)
                    if rep is not None and rep.state == "DRAINING":
                        self._abort_and_release_replica(payload)

                elif kind == "replica_released":
                    self.replicas.pop(payload, None)
                    if self._running_schedule is not None:
                        self._running_schedule.pending_release_rids.discard(payload)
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
                        self._try_start_attach()
                        self._sync_ledger()
                        self._advance_schedule()

                elif kind == "actor_step_done":
                    tok, batch_eids = payload
                    if tok != self._actor_step_token or self.actor_state != "TRAINING":
                        continue
                    self._inflight_actor_batch = []
                    self.actor_version += 1
                    self.ledger.valid_ppo_updates += 1
                    if self.timeline is not None:
                        self.timeline.record_ppo_update(self.now)
                    for eid in batch_eids:
                        self.ledger.episodes[eid].trained = True

                    if self._pending_actor_suspend == "step_boundary":
                        self._pending_actor_suspend = "none"
                        self._suspend_actor_now()
                    else:
                        active_reps = [
                            r for r in self.replicas.values() if r.state == "ACTIVE"
                        ]
                        if (
                            self.awex_state == "BOUND"
                            and active_reps
                            and len({(r.tp, r.pp) for r in active_reps}) <= 1
                        ):
                            pub = self._pub_seconds((active_reps[0].rc,))
                            self.actor_state = "PUBLISHING"
                            for r in active_reps:
                                r.paused_until = max(r.paused_until, self.now + pub)
                                r.version = self.actor_version
                                self._push(r.paused_until, "replica_unpaused", r.rid)
                            self._push(self.now + pub, "actor_published", None)
                        else:
                            self.actor_state = "IDLE"
                            self._try_start_attach()
                            self._advance_schedule()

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
                        if rep.health_ready and rep.state in {"ACTIVE", "WARMING"}:
                            rep.state = "ACTIVE"
                            rep.version = self.actor_version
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

                elif kind == "actor_started":
                    if self.actor_state == "STARTING":
                        self.actor_state = "IDLE"
                        if self._running_schedule is not None:
                            self._running_schedule.waiting_actor_ready = False
                        self._try_start_attach()
                        self._sync_ledger()
                        self._advance_schedule()

                elif kind == "poll":
                    if (
                        self.elastic_policy is not None
                        and self._running_schedule is None
                    ):
                        s_t = self.cluster_state()
                        signal = self.elastic_policy.trigger(s_t)
                        if self.timeline is not None:
                            self.timeline.record_poll(self.now, signal)
                        if signal is not None:
                            plan = self.elastic_policy.plan(s_t, self.profiles, signal)
                            if self.timeline is not None:
                                self.timeline.record_search(self.now, plan)
                            if plan is not None:
                                self.submit_plan(plan)
                    if self.arrivals_remaining > 0 or self.active_episodes:
                        self._push(self.now + self.poll_interval_s, "poll", None)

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
                and self.actor_state == "IDLE"
            ):
                while len(self.ready_buffer) >= self.batch_size:
                    eid, _ = self.ready_buffer.popleft()
                    self.ledger.episodes[eid].stale_dropped = True
                break

            self._advance_decode_fast(limit)

        if until_time is not None and self.now < until_time:
            self.now = until_time
            self._sync_ledger()
        return self.ledger.summary(eval_horizon=until_time)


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

    spec = {
        "cluster": {
            "gpu_pool": s_t.gpu_pool,
            "gpus_per_node": s_t.gpus_per_node,
        },
        "runtime": {
            "batch_size": s_t.batch_size,
            "max_staleness": s_t.max_staleness,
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
        validate_transition_plan(plan, s_t.gpu_pool, s_t.gpus_per_node)
        sim.submit_plan(plan)
    summary = sim.run(until_time=s_t.now + horizon_s)
    return float(summary["goodput_per_gpu_h"])
