# SPDX-License-Identifier: Apache-2.0

"""Coordinate elastic Trigger + Planner and non-blocking primitive execution."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict
from functools import cache
from itertools import combinations
from pathlib import Path
from threading import Condition, Event, Lock, Thread
from typing import Any

from areal.utils import logging
from areal.v2.reconfiguration import (
    Device,
    ExecutionLayout,
    RayDevicePool,
    sglang_gpus_per_node,
)

from .modeling.profiles import Catalog, LoadedProfiles, load_evaluator_settings
from .modeling.workload import ExecutionConfig
from .observation import LiveObservation
from .policy import ElasticPolicy
from .primitives import (
    BoundarySnapshot,
    BufferedTrajectorySummary,
    ClusterState,
    InflightRequestSummary,
    InstanceRoutingView,
    LivePrimitives,
    RunningSchedule,
    SnapshotInflightCall,
    SnapshotReplica,
    TransitionPlan,
    YieldMode,
    allocate_contiguous_slots,
    validate_transition_plan,
)

logger = logging.getLogger("ElasticController")

_DEFAULT_STAGE_TIMINGS: dict[str, float] = {
    "actor_save_s": 5.0,
    "actor_release_s": 1.0,
    "actor_load_s": 7.0,
    "rollout_release_s": 1.0,
    "rollout_warm_base_s": 10.0,
    "rollout_group_doubling_s": 1.5,
}


def configure_devices(config, supplied) -> list[Device]:
    """Set up event forwarding and initial GPU slots before PPOTrainer constructs its scheduler."""
    settings = config.elastic
    devices = [
        Device(n, int(i)) for n, _, i in (a.rpartition(":") for a in settings.devices)
    ]
    if supplied is not None:
        if devices and tuple(devices) != tuple(supplied):
            raise ValueError(
                "Conflicting automatic and explicit reconfiguration devices"
            )
        devices = list(supplied)
    if not devices:
        raise ValueError("Automatic elastic PPO requires an allocated device list")
    if not math.isfinite(settings.poll_seconds) or settings.poll_seconds <= 0:
        raise ValueError("Polling period must be positive")
    config.rollout.scheduling_spec[0].env_vars["AREAL_ELASTIC_EVENT_DIR"] = str(
        Path(settings.run_dir).resolve()
    )
    _set_initial_slots(config, tuple(devices))
    return devices


def _set_initial_slots(config, pool: tuple[Device, ...]) -> None:
    actor, rollout = config.actor, config.rollout
    if actor.gpu_devices is not None and rollout.gpu_devices is not None:
        return
    slots = RayDevicePool(pool) if config.scheduler.type == "ray" else None
    available = pool
    for role in (actor, rollout):
        if role.gpu_devices is not None:
            pinned = ExecutionLayout.from_gpu_slots(
                role.backend, role.gpu_devices, slots
            )
            available = tuple(d for d in available if d not in pinned.devices)
    layout = ExecutionConfig(actor.backend, rollout.backend)
    replicas, rtp, rpp = layout.rollout_parallel
    dp, tp, pp, cp = layout.actor_parallel[:4]
    for role, width, stages, groups in (
        (rollout, rtp, rpp, replicas),
        (actor, tp * cp, 1, dp * pp),
    ):
        if role.gpu_devices is None:
            devices = _pack_rollout(
                available, width, stages, groups, node_local_tp=True
            )
            if devices is None:
                raise ValueError(
                    f"Initial layout {role.backend} does not fit the available GPU pool"
                )
            role.gpu_devices = ExecutionLayout(role.backend, devices).gpu_slots(slots)
            available = tuple(d for d in available if d not in devices)


def _pack_rollout(
    devices: tuple[Device, ...],
    tp_size: int,
    pp_size: int,
    replicas: int,
    *,
    node_local_tp: bool = False,
) -> tuple[Device, ...] | None:
    by_node: dict[str, list[Device]] = defaultdict(list)
    for device in devices:
        by_node[device.node].append(device)
    replica_size = tp_size * pp_size
    slots = tuple(
        device
        for node_devices in by_node.values()
        for start in range(0, len(node_devices) - replica_size + 1, replica_size)
        for device in node_devices[start : start + replica_size]
    )
    required = replicas * replica_size
    if len(slots) >= required:
        return slots[:required]
    if node_local_tp and pp_size == 1:
        return None

    devices_by_node = tuple(by_node.values())
    capacities = tuple(map(len, devices_by_node))
    widths = []
    for nnodes in range(
        1, min(len(by_node), pp_size if node_local_tp else replica_size) + 1
    ):
        try:
            widths.append((nnodes, sglang_gpus_per_node(tp_size, pp_size, nnodes)))
        except ValueError:
            continue

    @cache
    def pack(available: tuple[int, ...], count: int) -> tuple[Device, ...] | None:
        if not count:
            return ()
        if sum(available) < count * replica_size:
            return None
        examined = set()
        for nnodes, local in widths:
            eligible = [i for i, cap in enumerate(available) if cap >= local]
            for nodes in combinations(eligible, nnodes):
                rem = list(available)
                for node in nodes:
                    rem[node] -= local
                shape = tuple(sorted(rem))
                if shape in examined:
                    continue
                examined.add(shape)
                placement = pack(tuple(rem), count - 1)
                if placement is not None:
                    return (
                        tuple(
                            dev
                            for node in nodes
                            for dev in devices_by_node[node][
                                capacities[node] - available[node] : capacities[node]
                                - rem[node]
                            ]
                        )
                        + placement
                    )
        return None

    return pack(capacities, replicas)


class _ControllerPrimitivesProxy:
    """Thin adapter passed to ``StageStep.run(p)`` inside ``ElasticController``."""

    def __init__(self, controller: ElasticController) -> None:
        self._ctrl = controller

    def add_rollout(
        self, tp: int, pp: int = 1, slots: tuple[int, ...] | None = None
    ) -> int:
        return self._ctrl._spawn_rollout_async(tp=tp, pp=pp, slots=slots)

    def remove_rollout(self, instance_id: int, tau: float = 2.5) -> None:
        self._ctrl._remove_rollout_async(instance_id=instance_id, tau=tau)

    def detach_awex(self) -> None:
        self._ctrl.primitives.detach_awex()

    def rebind_awex(self) -> bool:
        return self._ctrl._try_rebind_awex_locked()

    def suspend_actor(self, yield_mode: YieldMode = "step_boundary") -> None:
        self._ctrl._request_actor_suspend(yield_mode=yield_mode)

    def restore_actor(
        self, actor_backend: str, slots: tuple[int, ...] | None = None
    ) -> None:
        self._ctrl._restore_actor_locked(actor_backend=actor_backend, slots=slots)


class ElasticController:
    """Trainer-side controller hosting paired Trigger + Planner and non-blocking ScheduleExecutor."""

    def __init__(
        self,
        trainer,
        *,
        policy: ElasticPolicy | None = None,
        profiles: LoadedProfiles | None = None,
        start_thread: bool = True,
    ) -> None:
        self.trainer = trainer
        self.settings = trainer.config.elastic
        self.directory = Path(self.settings.run_dir).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "trainer-run").mkdir(exist_ok=True)
        self._snapshots_path = self.directory / "boundary-snapshots.jsonl"

        self.reader = LiveObservation(self.directory)
        self.policy = policy if policy is not None else ElasticPolicy()
        self.lock = Lock()
        self._step_lock = Lock()
        self._step_held = False
        self._actor_cond = Condition(self.lock)
        self.stop = Event()
        self.wake = Event()
        self.error: BaseException | None = None

        raw_settings: dict[str, Any] = {}
        self.profiles: LoadedProfiles | None = profiles
        if (
            profiles is None
            and getattr(self.settings, "settings", "")
            and getattr(self.settings, "catalog", "")
        ):
            spath, cpath = Path(self.settings.settings), Path(self.settings.catalog)
            if spath.is_file() and cpath.is_dir():
                raw_settings, self.profiles = load_evaluator_settings(
                    spath, Catalog(cpath)
                )

        slo_cfg = raw_settings.get("slo") or raw_settings.get("objective") or {}
        self.ttft_slo: float = float(slo_cfg.get("ttft_seconds", 1.6))
        self.tpot_slo: float = float(slo_cfg.get("tpot_seconds", 0.016))
        self.stage_timings: dict[str, float] = {
            **_DEFAULT_STAGE_TIMINGS,
            **(raw_settings.get("stage_timings") or {}),
        }

        pool_slots = tuple(
            getattr(trainer, "_reconfiguration_pool", None)
            or tuple(
                sorted(
                    set(trainer.actor.config.gpu_devices or ())
                    | set(trainer.rollout.config.gpu_devices or ())
                )
            )
        )
        gpus_per_node = int(
            getattr(getattr(trainer.config, "cluster", None), "n_gpus_per_node", 8) or 8
        )
        self.primitives = LivePrimitives(
            actor=trainer.actor,
            rollout=trainer.rollout,
            pool_slots=pool_slots,
            gpus_per_node=gpus_per_node,
            run_dir=self.directory / "trainer-run",
            trainer=trainer,
            on_state_change=self._on_primitive_state_change,
        )
        self.rollout_target_backend: str = str(trainer.rollout.config.backend)
        self._proxy = _ControllerPrimitivesProxy(self)

        self._pending_suspend_actor: bool = False
        self._pending_rebind_awex: bool = False
        self._running_schedule: RunningSchedule | None = None
        self._virtual_spawns: dict[int, tuple[int, int, tuple[int, ...]]] = {}
        self._next_virtual_id: int = -1
        self._bg_threads: list[Thread] = []
        self._instance_versions: dict[int, int] = {}
        self._last_snapshot_at: float = -1e9
        self._snapshot_interval_s: float = max(
            15.0, float(getattr(self.settings, "poll_seconds", 5.0)) * 3.0
        )

        self._thread: Thread | None = None
        if start_thread:
            self._thread = Thread(
                target=self._control_loop, name="ElasticControllerLoop", daemon=True
            )
            self._thread.start()

    def _on_primitive_state_change(self) -> None:
        with self._actor_cond:
            self._actor_cond.notify_all()
        self.wake.set()

    # -- Trainer Step-Boundary Handshake ------------------------------------

    def begin_training_step(self) -> None:
        while not self.stop.is_set():
            with self._actor_cond:
                if self.error is not None:
                    raise RuntimeError(
                        "ElasticController background error"
                    ) from self.error
                if self.primitives.actor_state != "IDLE" or self._pending_suspend_actor:
                    self._actor_cond.wait(timeout=0.25)
                    continue
            self._step_lock.acquire()
            with self.lock:
                if (
                    self.primitives.actor_state == "IDLE"
                    and not self._pending_suspend_actor
                ):
                    self._step_held = True
                    self.primitives.actor_state = "TRAINING"
                    return
            self._step_lock.release()

    def end_training_step(self) -> None:
        if self._step_held:
            with self.lock:
                self._step_held = False
                if self.primitives.actor_state == "TRAINING":
                    self.primitives.actor_state = "IDLE"
            self._step_lock.release()
            with self._actor_cond:
                self._actor_cond.notify_all()
            self.wake.set()

    def on_actor_batch(self, batch) -> None:
        for trajectory in batch:
            trajectory.pop("_elastic_session_id", None)

    def at_boundary(self) -> None:
        with self.lock:
            if self.error is not None:
                raise RuntimeError("ElasticController background error") from self.error

    # -- Live ClusterState & BoundarySnapshot Assembly ----------------------

    def _effective_free_slots(self) -> set[int]:
        free = self.primitives.free_slots()
        for _, _, slots in self._virtual_spawns.values():
            free -= set(slots)
        return free

    def build_cluster_state(self, *, at: float | None = None) -> ClusterState:
        now, recent_arrivals, recent_completions = self.reader.recent_events(at=at)
        router_payload = self.trainer.rollout.fetch_router_elastic_state()
        actor_ver = int(self.trainer.actor.get_version())
        max_seq, kv_cap = self.trainer.rollout._router_instance_caps()
        instances: list[InstanceRoutingView] = []
        inst_versions: dict[int, int] = {}

        if router_payload and "instances" in router_payload:
            for item in router_payload["instances"]:
                iid = int(item["instance_id"])
                inst_versions[iid] = int(item.get("version", actor_ver))
                instances.append(
                    InstanceRoutingView(
                        iid,
                        item["state"],
                        int(item["tp"]),
                        int(item["pp"]),
                        tuple(int(x) for x in item.get("slots", ())),
                        int(item.get("active_requests", 0)),
                        int(item.get("max_batch_sequences", max_seq)),
                        int(item.get("reserved_kv_tokens", 0)),
                        int(item.get("kv_capacity_tokens", kv_cap)),
                        bool(item.get("paused", False)),
                    )
                )
        else:
            for iid, rec in sorted(
                getattr(self.trainer.rollout, "_replicas", {}).items()
            ):
                iid_int = int(iid)
                inst_versions[iid_int] = int(getattr(rec, "version", actor_ver))
                instances.append(
                    InstanceRoutingView(
                        iid_int,
                        rec.state,
                        int(rec.tp),
                        int(rec.pp),
                        tuple(rec.gpu_slots),
                        0,
                        max_seq,
                        0,
                        kv_cap,
                        False,
                    )
                )
        self._instance_versions = inst_versions

        known_ids = {i.instance_id for i in instances}
        for vid, (tp, pp, slots) in sorted(self._virtual_spawns.items()):
            if vid not in known_ids:
                instances.append(
                    InstanceRoutingView(
                        vid, "WARMING", tp, pp, slots, 0, max_seq, 0, kv_cap, False
                    )
                )

        waiting_count = int(
            router_payload.get("waiting_count", 0) if router_payload else 0
        )
        inflight: list[InflightRequestSummary] = []
        if router_payload and "inflight_requests" in router_payload:
            for item in router_payload["inflight_requests"]:
                inflight.append(
                    InflightRequestSummary(
                        str(item["request_id"]),
                        None
                        if item.get("instance_id") is None
                        else int(item["instance_id"]),
                        max(1, int(item.get("input_tokens", 1024))),
                        0,
                        max(1, int(item.get("remaining_output_tokens", 512))),
                    )
                )
        else:
            idx = 0
            for inst in instances:
                for _ in range(inst.active_requests):
                    avg_kv = inst.reserved_kv_tokens // max(1, inst.active_requests)
                    rem_out = max(64, min(2048, avg_kv // 2))
                    inflight.append(
                        InflightRequestSummary(
                            f"live-{inst.instance_id}-{idx}",
                            inst.instance_id,
                            max(256, avg_kv - rem_out),
                            0,
                            rem_out,
                        )
                    )
                    idx += 1

        ring_items = self.trainer.rollout.ring_buffer_snapshot()
        ready_buf = tuple(
            BufferedTrajectorySummary(
                str(it.get("session_id") or f"buf-{i}"),
                int(actor_ver if it.get("version") is None else it["version"]),
                max(1, int(it.get("input_tokens") or 1024)),
                max(1, int(it.get("output_tokens") or 512)),
            )
            for i, it in enumerate(ring_items)
        )

        rb = self.trainer.rollout._ring_buffer
        return ClusterState(
            now,
            len(self.primitives.pool_slots),
            self.primitives.gpus_per_node,
            rb.batch_size,
            rb.max_staleness,
            rb.capacity,
            self.ttft_slo,
            self.tpot_slo,
            dict(self.stage_timings),
            self.primitives.actor_backend,
            self.primitives.actor_state,
            actor_ver,
            self.primitives.actor_slots,
            self.rollout_target_backend,
            tuple(sorted(self._effective_free_slots())),
            self.primitives.awex_state,
            self._running_schedule is not None,
            tuple(instances),
            waiting_count,
            tuple(inflight),
            ready_buf,
            recent_arrivals,
            recent_completions,
        )

    def export_boundary_snapshot(self, s_t: ClusterState) -> BoundarySnapshot:
        replicas = tuple(
            SnapshotReplica(
                inst.instance_id,
                inst.tp,
                inst.pp,
                inst.slots,
                self._instance_versions.get(inst.instance_id, s_t.actor_version),
                inst.state,
            )
            for inst in s_t.instances
            if inst.instance_id >= 0
        )
        inflight_calls = tuple(
            SnapshotInflightCall(
                req.episode_id,
                "live",
                s_t.now,
                req.input_tokens,
                req.generated_tokens + req.remaining_output_tokens,
                10.0,
                req.input_tokens,
                req.remaining_output_tokens,
                0,
                0,
                req.generated_tokens,
                None,
                0,
                0,
                req.instance_id,
            )
            for req in s_t.inflight_requests
        )
        return BoundarySnapshot(
            s_t.now,
            s_t.actor_backend,
            s_t.actor_state,
            s_t.actor_version,
            s_t.actor_slots,
            s_t.awex_state,
            s_t.rollout_target_backend,
            replicas,
            inflight_calls,
            s_t.ready_buffer,
        )

    def _maybe_record_boundary_snapshot(self, s_t: ClusterState) -> None:
        if s_t.now - self._last_snapshot_at < self._snapshot_interval_s:
            return
        self._last_snapshot_at = s_t.now
        with self._snapshots_path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(asdict(self.export_boundary_snapshot(s_t)), allow_nan=False)
                + "\n"
            )

    # -- Asynchronous Primitive Execution Helpers ---------------------------

    def _start_bg(self, name: str, fn) -> None:
        t = Thread(target=fn, name=name, daemon=True)
        with self.lock:
            self._bg_threads = [th for th in self._bg_threads if th.is_alive()]
            self._bg_threads.append(t)
        t.start()

    def _spawn_rollout_async(
        self, tp: int, pp: int = 1, slots: tuple[int, ...] | None = None
    ) -> int:
        needed = tp * pp
        with self.lock:
            free = self._effective_free_slots()
            chosen = (
                allocate_contiguous_slots(
                    free,
                    needed,
                    self.primitives.gpus_per_node,
                    tp if pp == 1 else max(1, needed // pp),
                )
                if slots is None
                else tuple(slots)
            )
            if (
                chosen is None
                or len(chosen) != needed
                or not set(chosen).issubset(free)
            ):
                raise RuntimeError(
                    f"Insufficient free GPU slots for async add_rollout(tp={tp}, pp={pp})"
                )
            vid = self._next_virtual_id
            self._next_virtual_id -= 1
            self._virtual_spawns[vid] = (tp, pp, chosen)

        def _worker() -> None:
            try:
                real_iid = self.primitives.add_rollout(tp=tp, pp=pp, slots=chosen)
                with self.lock:
                    self._virtual_spawns.pop(vid, None)
                    if self._running_schedule is not None:
                        self._running_schedule.pending_warm_rids.discard(vid)
                        rec = getattr(self.trainer.rollout, "_replicas", {}).get(
                            real_iid
                        )
                        if rec is not None and not getattr(
                            rec, "health_ready", rec.state == "ACTIVE"
                        ):
                            self._running_schedule.pending_warm_rids.add(real_iid)
            except BaseException as exc:
                with self.lock:
                    self._virtual_spawns.pop(vid, None)
                    if self.error is None:
                        self.error = exc
            finally:
                self.wake.set()

        self._start_bg(f"AddRollout-{vid}", _worker)
        return vid

    def _remove_rollout_async(self, instance_id: int, tau: float = 2.5) -> None:
        def _worker() -> None:
            try:
                self.primitives.remove_rollout(instance_id=instance_id, tau=tau)
                with self.lock:
                    if self._running_schedule is not None:
                        self._running_schedule.pending_release_rids.discard(instance_id)
            except BaseException as exc:
                with self.lock:
                    if self.error is None:
                        self.error = exc
            finally:
                self.wake.set()

        self._start_bg(f"RemoveRollout-{instance_id}", _worker)

    def _request_actor_suspend(self, yield_mode: YieldMode = "step_boundary") -> None:
        with self.lock:
            if self.primitives.actor_state == "OFFLINE":
                return
            self._pending_suspend_actor = True
        self._try_execute_pending_step_primitives()

    def _restore_actor_locked(
        self, actor_backend: str, slots: tuple[int, ...] | None = None
    ) -> None:
        with self._step_lock:
            self.primitives.restore_actor(actor_backend=actor_backend, slots=slots)
            with self._actor_cond:
                if self._running_schedule is not None:
                    self._running_schedule.waiting_actor_ready = False
                self._actor_cond.notify_all()
        self.wake.set()

    def _try_rebind_awex_locked(self) -> bool:
        if not self._step_lock.acquire(blocking=False):
            with self.lock:
                self._pending_rebind_awex = True
            return False
        try:
            ok = self.primitives.rebind_awex()
            with self.lock:
                self._pending_rebind_awex = not ok
                if ok and self._running_schedule is not None:
                    self._running_schedule.waiting_rebind = False
            return ok
        finally:
            self._step_lock.release()

    def _try_execute_pending_step_primitives(self) -> None:
        if not (self._pending_suspend_actor or self._pending_rebind_awex):
            return
        if not self._step_lock.acquire(blocking=False):
            return
        try:
            if self._pending_suspend_actor:
                if self.primitives.actor_state != "OFFLINE":
                    self.primitives.suspend_actor()
                with self._actor_cond:
                    self._pending_suspend_actor = False
                    if self._running_schedule is not None:
                        self._running_schedule.waiting_actor_offline = False
                    self._actor_cond.notify_all()
            if self._pending_rebind_awex and self.primitives.actor_state == "IDLE":
                ok = self.primitives.rebind_awex()
                with self.lock:
                    if ok:
                        self._pending_rebind_awex = False
                        if self._running_schedule is not None:
                            self._running_schedule.waiting_rebind = False
        finally:
            self._step_lock.release()

    # -- ScheduleExecutor & Background Control Loop -------------------------

    def submit_plan(self, plan: TransitionPlan) -> bool:
        if not plan.stages:
            return False
        validate_transition_plan(
            plan,
            gpu_pool=len(self.primitives.pool_slots),
            gpus_per_node=self.primitives.gpus_per_node,
        )
        with self.lock:
            if self._running_schedule is not None:
                return False
            self.rollout_target_backend = plan.target_rollout
            self._running_schedule = RunningSchedule(plan=plan)
        logger.info(
            "Submitted TransitionPlan -> (%s, %s) [%s]",
            plan.target_actor,
            plan.target_rollout,
            plan.reason,
        )
        self.step_once()
        return True

    def _refresh_schedule_barriers(self) -> None:
        with self.lock:
            rs = self._running_schedule
            if rs is None:
                return
            replicas = getattr(self.trainer.rollout, "_replicas", {})
            for rid in list(rs.pending_warm_rids):
                if rid >= 0 and (
                    replicas.get(rid) is None
                    or getattr(
                        replicas[rid], "health_ready", replicas[rid].state == "ACTIVE"
                    )
                ):
                    rs.pending_warm_rids.discard(rid)
            for rid in list(rs.pending_release_rids):
                if rid not in replicas and rid not in self.primitives.replica_slots:
                    rs.pending_release_rids.discard(rid)
            if rs.waiting_actor_offline and self.primitives.actor_state == "OFFLINE":
                rs.waiting_actor_offline = False
            if rs.waiting_actor_ready and self.primitives.actor_state in {
                "IDLE",
                "TRAINING",
            }:
                rs.waiting_actor_ready = False
            if (
                rs.waiting_rebind
                and not self._pending_rebind_awex
                and self.primitives.awex_state == "BOUND"
            ):
                rs.waiting_rebind = False

    def _advance_schedule(self) -> None:
        self._try_execute_pending_step_primitives()
        self._refresh_schedule_barriers()

        while True:
            with self.lock:
                rs = self._running_schedule
                if rs is None:
                    return
                if rs.stage_idx >= len(rs.plan.stages):
                    if not rs.has_pending_barriers:
                        logger.info(
                            "Completed TransitionPlan (%s, %s)",
                            rs.plan.target_actor,
                            rs.plan.target_rollout,
                        )
                        self._running_schedule = None
                    return

                stage = rs.plan.stages[rs.stage_idx]
                already_issued = rs.stage_issued
                if not already_issued:
                    if not rs.stage_ready(
                        stage,
                        actor_state=self.primitives.actor_state,
                        free_slots=self._effective_free_slots(),
                        gpus_per_node=self.primitives.gpus_per_node,
                    ):
                        return
                    if (
                        stage.waits_actor_offline
                        and self.primitives.actor_state != "OFFLINE"
                    ):
                        rs.waiting_actor_offline = True
                    if stage.waits_actor_ready:
                        rs.waiting_actor_ready = True
                    replicas = getattr(self.trainer.rollout, "_replicas", {})
                    rs.pending_release_rids.update(
                        rid
                        for rid in stage.waits_retire_ids
                        if rid in replicas or rid in self.primitives.replica_slots
                    )
                    rs.stage_issued = True

            if not already_issued:
                spawned = stage.run(self._proxy)
                with self.lock:
                    rs = self._running_schedule
                    if rs is None:
                        return
                    if spawned:
                        replicas = getattr(self.trainer.rollout, "_replicas", {})
                        for sid in spawned:
                            if sid in self._virtual_spawns or (
                                replicas.get(sid) is not None
                                and not getattr(
                                    replicas[sid],
                                    "health_ready",
                                    replicas[sid].state == "ACTIVE",
                                )
                            ):
                                rs.pending_warm_rids.add(sid)
                    if stage.waits_rebind and self._pending_rebind_awex:
                        rs.waiting_rebind = True

            self._try_execute_pending_step_primitives()
            self._refresh_schedule_barriers()

            with self.lock:
                rs = self._running_schedule
                if rs is None or (stage.barrier and rs.has_pending_barriers):
                    return
                rs.stage_idx += 1
                rs.stage_issued = False

    def step_once(self, *, at: float | None = None) -> TransitionPlan | None:
        self._advance_schedule()
        s_t = self.build_cluster_state(at=at)
        self._maybe_record_boundary_snapshot(s_t)
        if s_t.transition_active or self.profiles is None:
            return None
        signal = self.policy.trigger(s_t)
        if signal is None:
            return None
        plan = self.policy.plan(s_t, self.profiles, signal)
        if plan is not None and plan.stages:
            try:
                if self.submit_plan(plan):
                    return plan
            except ValueError as exc:
                logger.warning("Rejected invalid TransitionPlan: %s", exc)
        return None

    def _control_loop(self) -> None:
        poll_s = max(0.2, float(getattr(self.settings, "poll_seconds", 5.0)))
        while not self.stop.is_set():
            try:
                self.step_once()
            except BaseException as exc:
                logger.error("ElasticController loop error: %s", exc, exc_info=True)
                with self._actor_cond:
                    if self.error is None:
                        self.error = exc
                    self._actor_cond.notify_all()
                return
            self.wake.wait(timeout=poll_s)
            self.wake.clear()

    def close(self) -> None:
        self.stop.set()
        self.wake.set()
        with self._actor_cond:
            self._actor_cond.notify_all()
        self.end_training_step()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        for t in list(self._bg_threads):
            if t.is_alive():
                t.join(timeout=2.0)
