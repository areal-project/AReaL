# SPDX-License-Identifier: Apache-2.0

"""Isomorphic 6-primitive event simulator for Online Serving RL."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from heapq import heapify, heappop, heappush
from itertools import count
from math import ceil
from time import monotonic
from typing import Any, Literal, Protocol

from areal.elastic.layout import ExecutionConfig
from areal.elastic.modeling.contracts import RolloutConfig
from areal.elastic.modeling.cost.actor import publication_seconds
from areal.elastic.modeling.profiles import (
    LoadedProfiles,
    actor_config_and_gpus,
    single_replica_rollout_config,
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
        self.router_fn = router_fn
        self.elastic_policy = elastic_policy
        self.poll_interval_s = poll_interval_s

        self.gpu_pool: int = int(spec["cluster"]["gpu_pool"])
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
        self.max_concurrent_calls = (
            self.batch_size * self.max_staleness
            if self.concurrency_mode == "shared"
            else 0
        )
        per_replica = (
            self.batch_size
            if self.concurrency_mode == "per_replica"
            else self.max_concurrent_calls
        )
        if per_replica:
            profiles = replace(
                profiles,
                rollout_template=replace(
                    profiles.rollout_template, max_batch_sequences=per_replica
                ),
            )
        self.profiles = profiles
        self.buffer_capacity = None
        self._pruned_at_version = None
        self.on_demand = spec["cluster"].get("pool_mode") == "on_demand"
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
        self._attach_exclude: tuple[int, ...] = ()
        self._standby_actor_slots: tuple[int, ...] = ()
        self._standby_actor_backend: str | None = None
        self._hold_next_step = False
        self._pending_attach_awex: bool = False
        self._search_in_progress = False
        self._deferred_target = None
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

        self.arrivals_remaining = 0
        self._pending_arrivals = deque()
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
            plen, rlen = int(ep["input_tokens"]), int(ep["output_tokens"])
            at = max(self.now, float(ep["available_at"]))
            self.shapes[eid] = (Turn(plen, rlen),)
            self.ledger.episodes[eid] = EpisodeRecord(
                eid, ep.get("phase", "window"), plen, rlen, float(ep["available_at"])
            )
            arrivals.append((at, next(self._serial), "arrival", (eid, at)))
        self.arrivals_remaining += len(arrivals)
        self._pending_arrivals.extend(sorted(arrivals))
        if self._pending_arrivals:
            heappush(self.events, self._pending_arrivals.popleft())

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
                c.orig_input_tokens,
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
            rollout_concurrency_mode=self.concurrency_mode,
            recent_trajectories=tuple(
                TrajectoryArrival(
                    ev.completed_at, ((ev.input_tokens, ev.output_tokens),)
                )
                for ev in completions
            ),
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
                rep.version = donor.version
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
            r for rid, r in self.replicas.items() if rid not in self._attach_exclude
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

    def prepare_actor(self, backend: str) -> None:
        cfg, needed = actor_config_and_gpus(self.profiles, backend)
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

    def submit_plan(self, plan: TransitionPlan) -> bool:
        if not plan.stages or self._running_schedule is not None:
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
        if self.timeline is not None:
            self.timeline.record_switch_start(
                self.now, self.actor_str, self.rollout_target_str, plan
            )
        self.rollout_target_str = plan.target_rollout
        self._running_schedule = RunningSchedule(plan=plan)
        self.ledger.transitions_triggered += 1
        self._advance_schedule()
        return True

    def _apply_target(self, target):
        plan = self.elastic_policy._build_plan_for_target(self.cluster_state(), *target)
        if plan.stages:
            try:
                self.submit_plan(plan)
            except ValueError as exc:
                import logging

                logging.getLogger(__name__).warning(
                    "Rejected invalid TransitionPlan: %s", exc
                )

    submit_schedule = submit_plan

    def _advance_schedule(self) -> None:
        rs = self._running_schedule
        if rs is None:
            return
        while rs.stage_idx < len(rs.plan.stages):
            stage = rs.plan.stages[rs.stage_idx]
            if not rs.stage_issued:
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
        if self.actor_version == self._pruned_at_version:
            return
        self._pruned_at_version = self.actor_version
        valid = deque()
        for eid, version in self.ready_buffer:
            if self.actor_version - version > self.max_staleness:
                self.ledger.episodes[eid].stale_dropped = True
            else:
                valid.append((eid, version))
        self.ready_buffer = valid

    def _enqueue_ready_episode(self, eid: str, version: int) -> None:
        if self.actor_version - version > self.max_staleness:
            self.ledger.episodes[eid].stale_dropped = True
            return
        self.ready_buffer.append((eid, version))

    def _maybe_launch_actor_step(self) -> None:
        if (
            self.actor_state != "IDLE"
            or self._pending_actor_suspend != "none"
            or self._hold_next_step
        ):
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
            running = sum(len(r.inner.rows) for r in self.replicas.values())
            for key in list(self.waiting):
                if self.max_concurrent_calls and running >= self.max_concurrent_calls:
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
                    self._admit_to_replica(key, rid)
                    running += 1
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
                        if (
                            rep.rid not in self._attach_exclude
                            and rep.health_ready
                            and rep.state in {"ACTIVE", "WARMING"}
                        ):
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

                elif kind == "actor_prepared":
                    self._standby_actor_backend = payload
                    self._running_schedule.waiting_actor_ready = False
                    self._advance_schedule()

                elif kind == "actor_handoff":
                    self.actor_slots, self._standby_actor_slots = (
                        self._standby_actor_slots,
                        self.actor_slots,
                    )
                    self.actor_str = self._standby_actor_backend
                    self._standby_actor_backend = None
                    self.actor_cfg, _ = actor_config_and_gpus(
                        self.profiles, self.actor_str
                    )
                    self.actor_state = "IDLE"
                    self._push(
                        self.now + self.timings["actor_release_s"], "old_actor_released"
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
                        if self._running_schedule is None:
                            self._apply_target(target)
                        else:
                            self._deferred_target = target

                elif kind == "poll":
                    if (
                        self.elastic_policy is not None
                        and self._running_schedule is None
                        and not self._search_in_progress
                        and self._deferred_target is None
                    ):
                        s_t = self.cluster_state()
                        signal = self.elastic_policy.trigger(s_t)
                        if self.timeline is not None:
                            self.timeline.record_poll(self.now, signal)
                        if signal is not None and isinstance(
                            self.elastic_policy, ElasticPolicy
                        ):
                            # Targets take effect at their measured computation times on the
                            # simulation clock. Service and PPO events before then run normally.
                            self._search_in_progress = True
                            started = monotonic()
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
                                self.submit_plan(plan)
                    if self.arrivals_remaining > 0 or self.active_episodes:
                        self._push(self.now + self.poll_interval_s, "poll", None)

            if self._deferred_target is not None and self._running_schedule is None:
                target, self._deferred_target = self._deferred_target, None
                self._apply_target(target)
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
                and not self._search_in_progress
                and self.actor_state == "IDLE"
            ):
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
