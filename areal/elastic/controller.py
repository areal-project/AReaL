# SPDX-License-Identifier: Apache-2.0

"""Coordinate elastic layout searches and cutovers alongside online PPO."""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import cache, partial
from itertools import combinations
from pathlib import Path
from threading import Event, Lock, Thread
from uuid import uuid4

from areal.elastic.autopilot.observation import job_constraints
from areal.utils import logging
from areal.v2.reconfiguration import (
    Device,
    ExecutionLayout,
    RayDevicePool,
    sglang_gpus_per_node,
)

from .modeling.contracts import Layout, RoleLayout
from .modeling.search_space import coordinates
from .modeling.workload import ExecutionConfig
from .observation import LiveObservation
from .policies import load_policy

logger = logging.getLogger("ElasticController")


def configure_devices(config, supplied, scaling):
    """Set up event forwarding before PPOTrainer constructs its scheduler."""
    settings = config.elastic
    devices = []
    for address in settings.devices:
        node, _, index = address.rpartition(":")
        devices.append(Device(node, int(index)))
    if supplied is not None:
        if devices and tuple(devices) != tuple(supplied):
            raise ValueError(
                "Conflicting automatic and explicit reconfiguration devices"
            )
        devices = list(supplied)
    if not devices:
        raise ValueError("Automatic elastic PPO requires an allocated device list")
    if not all(
        math.isfinite(x) and x > 0
        for x in (settings.poll_seconds, settings.forecast_seconds)
    ):
        raise ValueError("Polling and forecasting periods must be positive")
    directory = Path(settings.run_dir).resolve()
    config.rollout.scheduling_spec[0].env_vars["AREAL_ELASTIC_EVENT_DIR"] = str(
        directory
    )
    pool = tuple(devices)
    if scaling is None:
        _set_initial_slots(config, pool)
        return devices
    layout, (actors, rollouts) = initial_deployment(
        pool, config.train_dataset.batch_size, scaling
    )
    slots = RayDevicePool(pool) if config.scheduler.type == "ray" else None
    for engine, role, group in (
        (config.actor, layout.actor, actors),
        (config.rollout, layout.rollout, rollouts),
    ):
        engine.backend = role.backend
        engine.gpu_devices = ExecutionLayout(role.backend, group).gpu_slots(slots)
    config.sglang.dp_size = 1
    config.sglang.enable_dp_attention = False
    return devices


def _set_initial_slots(config, pool):
    """Place the configured parallel shapes, preserving any explicit GPU lists."""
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


def initial_deployment(devices, batch_size, scaling):
    place = _placement(tuple(devices), None, None, None, node_local_tp=True)
    return (
        load_policy("heteroscale")
        .Optimizer(batch_size, len(devices), scaling.plan, place)
        .initial()
    )


def _pack_rollout(
    devices: tuple[Device, ...],
    tp_size: int,
    pp_size: int,
    replicas: int,
    *,
    node_local_tp=False,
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
            local = sglang_gpus_per_node(tp_size, pp_size, nnodes)
        except ValueError:
            continue
        widths.append((nnodes, local))

    @cache
    def pack(available: tuple[int, ...], count: int) -> tuple[Device, ...] | None:
        if not count:
            return ()
        if sum(available) < count * replica_size:
            return None
        examined = set()
        for nnodes, local in widths:
            eligible = [i for i, capacity in enumerate(available) if capacity >= local]
            for nodes in combinations(eligible, nnodes):
                remainder = list(available)
                for node in nodes:
                    remainder[node] -= local
                # Node identity does not affect feasibility for node-local ranks.
                shape = tuple(sorted(remainder))
                if shape in examined:
                    continue
                examined.add(shape)
                placement = pack(tuple(remainder), count - 1)
                if placement is not None:
                    return (
                        tuple(
                            device
                            for node in nodes
                            for device in devices_by_node[node][
                                capacities[node] - available[node] : capacities[node]
                                - remainder[node]
                            ]
                        )
                        + placement
                    )
        return None

    return pack(capacities, replicas)


def _placement(
    pool: tuple[Device, ...],
    current: Layout | None,
    actor_layout: ExecutionLayout | None,
    rollout_layout: ExecutionLayout | None,
    *,
    node_local_tp=False,
) -> Callable[[Layout], tuple[tuple[Device, ...], tuple[Device, ...]]]:
    actor_devices = actor_layout.devices if actor_layout else ()
    rollout_devices = rollout_layout.devices if rollout_layout else ()
    active = set(actor_devices + rollout_devices)
    ordered = (
        rollout_devices
        + tuple(device for device in pool if device not in active)
        + actor_devices
    )
    active_actor = set(actor_devices)
    without_actor = tuple(device for device in ordered if device not in active_actor)

    def place(layout: Layout) -> tuple[tuple[Device, ...], tuple[Device, ...]]:
        if layout.gpus > len(pool):
            raise ValueError("Layout exceeds the GPU pool")
        keep_actor = current is not None and layout.actor == current.actor
        if current is not None and layout.rollout == current.rollout:
            rollouts = rollout_devices
        else:
            replicas, tp_size, pp_size = ExecutionConfig(
                layout.actor.backend, layout.rollout.backend
            ).rollout_parallel
            rollouts = (
                _pack_rollout(
                    without_actor,
                    tp_size,
                    pp_size,
                    replicas,
                    node_local_tp=node_local_tp,
                )
                if keep_actor
                else None
            )
            if rollouts is None:
                rollouts = _pack_rollout(
                    ordered, tp_size, pp_size, replicas, node_local_tp=node_local_tp
                )
            if rollouts is None:
                raise ValueError("The SGLang replicas do not fit in the GPU pool")
        occupied = set(rollouts)
        if keep_actor and active_actor.isdisjoint(occupied):
            return actor_devices, rollouts
        available = tuple(device for device in ordered if device not in occupied)
        if node_local_tp:
            dp, tp, pp, cp, _, _ = coordinates(layout.actor)
            width = tp * cp
            if width > 1:
                actors = _pack_rollout(available, width, 1, dp * pp, node_local_tp=True)
                if actors is None:
                    raise ValueError("Actor TP×CP groups do not fit within nodes")
                return actors, rollouts
        return available[-layout.actor.gpus :], rollouts

    return place


def _policy(trainer, binding, policy, factory, warm_nodes=None):
    actor, rollout, dp = binding
    current = Layout(
        RoleLayout(actor.backend, len(actor.devices)),
        RoleLayout(
            rollout.backend,
            len(rollout.devices),
            (("sglang_dp_size", dp),) if dp != 1 else (),
        ),
    )
    pool = tuple(trainer._reconfiguration_devices)
    place = _placement(pool, current, actor, rollout, node_local_tp=True)

    def place_candidate(candidate):
        return place(
            Layout(
                RoleLayout(**asdict(candidate.actor)),
                RoleLayout(**asdict(candidate.rollout)),
            )
        )

    runtime = policy
    if getattr(factory, "requires_workload", False):
        runtime = dict(
            config=trainer.config,
            layout=current,
            warm_nodes=warm_nodes
            or ({d.node for d in actor.devices}, {d.node for d in rollout.devices}),
        )
    reconfigurator = factory(
        runtime,
        trainer.config.train_dataset.batch_size,
        len(pool),
        place_candidate,
    )
    return reconfigurator, current, place


def mesh(layout):
    return coordinates(layout.actor)[:4], coordinates(layout.rollout)[:3]


class ElasticController:
    def __init__(
        self,
        trainer,
        scaling,
        *,
        autopilot=None,
        reconfigurator="v0",
    ):
        self.package = load_policy(reconfigurator)
        self.instance_plan = scaling.plan if reconfigurator == "heteroscale" else None
        self.consumed_sessions = set() if reconfigurator == "v0" else None
        self.autopilot = autopilot
        self.batch_sessions = ()
        self.trainer = trainer
        self.settings = trainer.config.elastic
        self.directory = Path(self.settings.run_dir).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        # Event streams belong to a single training invocation. Producers may
        # start first, so reserve ownership separately from creating the directory.
        (self.directory / "trainer-run").mkdir()
        if autopilot is not None:
            self._init_autopilot(autopilot)
        self.reader = LiveObservation(self.directory)
        self.scaling = scaling
        self.interval_seconds = (
            scaling.interval_seconds if scaling is not None else 10.0
        )
        self.last_cutover = -math.inf
        self.lock = Lock()
        self._step_lock = Lock()
        self._step_held = False
        self.stop = Event()
        self.wake = Event()
        self.binding = self._binding()
        self.warm_nodes = (set(), set())
        self.policy = self._bind(self.binding)
        self.version = trainer.actor.get_version()
        self.switching = False
        self.generation = 0
        self.running = None
        self.ready = None
        self.error = None
        self.thread = Thread(target=self._run, name="elastic-observe", daemon=True)
        self.thread.start()

    def _init_autopilot(self, autopilot):
        autopilot.start_trace()
        self.autopilot = autopilot
        self.pilot_batches = []
        self.pilot_events = []
        self.pilot_event_lock = Lock()

    def _pilot_event(self, kind, at, **data):
        with self.pilot_event_lock:
            event = dict(kind=kind, at=at, **data)
            self.pilot_events.append(event)
            with (self.directory / "autopilot-events.jsonl").open("a") as stream:
                print(json.dumps(event), file=stream)

    def _binding(self):
        pool = RayDevicePool.for_scheduler(self.trainer.scheduler)

        def read(role):
            return ExecutionLayout.from_gpu_slots(
                role.config.backend, role.config.gpu_devices, pool
            )

        return (
            read(self.trainer.actor),
            read(self.trainer.rollout),
            self.trainer.config.sglang.dp_size,
        )

    def _bind(self, binding):
        for nodes, role in zip(self.warm_nodes, binding[:2]):
            nodes.update(d.node for d in role.devices)
        return _policy(
            self.trainer,
            binding,
            self.scaling,
            self.package.Reconfigurator,
            self.warm_nodes,
        )

    def begin_training_step(self):
        """Block reconfiguration while Actor training / weight update is active."""
        self._step_lock.acquire()
        self._step_held = True

    def end_training_step(self):
        """Release the training-step lock so idle-period reconfiguration can run."""
        if self._step_held:
            self._step_held = False
            self._step_lock.release()
            self.wake.set()

    def on_actor_batch(self, batch):
        sessions = tuple(
            t["_elastic_session_id"] for t in batch if "_elastic_session_id" in t
        )
        with self.lock:
            self.batch_sessions = sessions
            if self.consumed_sessions is not None:
                self.consumed_sessions.update(sessions)
            if self.autopilot is not None:
                self.pilot_batches.append((time.time(), sessions))
        for trajectory in batch:
            trajectory.pop("_elastic_session_id", None)

    def _run(self):
        try:
            with ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="elastic-search"
            ) as worker:
                self._observe(worker)
        except Exception as exc:
            with self.lock:
                self.error = exc
            logger.exception("Automatic elastic search failed")

    def _observe(self, worker):
        next_poll = time.monotonic()
        while not self.stop.is_set():
            self.wake.clear()
            with self.lock:
                self._collect_search()
            self._try_apply_async()
            if time.monotonic() >= next_poll:
                next_poll = time.monotonic() + self.interval_seconds
                self._poll_trigger(worker)
            self.wake.wait(
                min(self.settings.poll_seconds, max(0, next_poll - time.monotonic()))
            )

    def _try_apply_async(self):
        """Apply a ready decision immediately whenever PPOTrainer is idle (e.g. prepare_batch)."""
        with self.lock:
            if self.ready is None or self.switching:
                return
        if not self._step_lock.acquire(blocking=False):
            return
        try:
            self._apply_ready()
        finally:
            self._step_lock.release()

    def _poll_trigger(self, worker):
        with self.lock:
            busy = self.switching or self.running is not None or self.ready is not None
            if busy:
                return
            at = time.time()
            batch_sessions = self.batch_sessions
            consumed = getattr(self, "consumed_sessions", None)
            if consumed is not None:
                consumed = frozenset(consumed)
            version, policy = self.version, self.policy
            elapsed = time.monotonic() - self.last_cutover
        observation = self.reader.offered_times(at)
        if observation is None:
            return
        now, arrivals = observation
        reconfigurator, layout, _ = policy
        snapshot = self.reader.snapshot(version, at=at)
        if snapshot is None:
            return
        obs = dict(workload=snapshot, batch_ids=self.reader.episode_ids(batch_sessions))
        if consumed is not None:
            obs["progress"] = lambda key: self.reader.progress(key, snapshot, consumed)
        proposal = reconfigurator.poll(layout, now, arrivals, elapsed, obs)
        if proposal is None:
            return
        signal, decide = proposal
        with self.lock:
            if self.switching or policy is not self.policy:
                return
            if self.autopilot is not None:
                features, _ = self.reader.autopilot_observation(
                    snapshot,
                    batch_sessions,
                    mesh(layout),
                    tuple(self.pilot_events),
                    self.autopilot.ttft_seconds,
                    self.autopilot.tpot_seconds,
                )
                features["job"] = job_constraints(
                    self.trainer.config,
                    self.trainer._reconfiguration_devices,
                    getattr(self, "instance_plan", None),
                )
                if self.autopilot.confirmed is not None:
                    start = self.autopilot.confirmed["at"]
                    self.pilot_batches = [
                        (t, ids)
                        for t, ids in self.pilot_batches
                        if t - self.reader.origin > start
                    ]
                    batches = [(t, ids) for t, ids in self.pilot_batches if t <= at]
                    keys = iter(
                        self.reader.episode_ids(
                            [sid for _, ids in batches for sid in ids]
                        )
                    )
                    history = [
                        (t - self.reader.origin, tuple(next(keys) for _ in ids))
                        for t, ids in batches
                    ]
                    features["workload_history"] = self.autopilot.workload_history(
                        snapshot, history
                    )
                self._pilot_event("search_started", now, trigger=signal)
                decide = partial(self.autopilot.search, decide, features, signal)
            future = worker.submit(decide)
            self.running = (future, self.generation, policy, at, signal)
            future.add_done_callback(lambda _: self.wake.set())

    def _collect_search(self):
        """Collect under the controller lock, including at the publication boundary."""
        if self.running is None or not self.running[0].done():
            return
        future, epoch, source, at, change = self.running
        self.running = None
        stale = (
            epoch != self.generation or source is not self.policy or self.stop.is_set()
        )
        if stale and (future.cancelled() or future.exception() is not None):
            return
        outcome = future.result()
        if self.autopilot is not None:
            decision, approval = outcome
            self._pilot_event(
                "apply_review" if approval["model_called"] else "initial_trigger",
                time.time() - self.reader.origin,
                stale=stale,
                proposed=mesh(decision.target)
                if decision is not None and decision.target is not None
                else None,
                **approval,
            )
            if approval["action"] != "apply":
                if not stale:
                    self._pilot_event(
                        "layout_held",
                        time.time() - self.reader.origin,
                        reason=approval["reason"],
                    )
                return
        else:
            decision = outcome
        if stale or decision is None:
            return
        logger.info(
            "Elastic decision %s: %s -> %s (%s)",
            epoch,
            decision.source,
            decision.target,
            decision.reason,
        )
        self.ready = (source, decision, at)
        self._layout_ready(decision)

    def _layout_ready(self, decision):
        if self.autopilot is None:
            return
        at = time.time() - self.reader.origin
        if decision.target is None or decision.target == decision.source:
            self._pilot_event("layout_held", at, reason=decision.reason)
        else:
            self._pilot_event(
                "layout_ready",
                at,
                source=mesh(decision.source),
                target=mesh(decision.target),
            )

    def at_boundary(self):
        """Propagate background errors and apply any ready decision at step end."""
        with self._step_lock:
            self._apply_ready(raise_error=True)

    def _apply_ready(self, *, raise_error: bool = False):
        """Apply a ready decision while holding _step_lock (idle Actor/Rollout)."""
        binding = self._binding()
        with self.lock:
            self.version = self.trainer.actor.get_version()
            if raise_error and self.error is not None:
                raise RuntimeError("Automatic elastic search failed") from self.error
            if binding != self.binding:
                self.binding = binding
                self.policy = self._bind(binding)
                self.generation += 1
                self.ready = None
                self.last_cutover = time.monotonic()
            self._collect_search()
            if self.ready is None:
                return
            source, decision, started = self.ready
            self.ready = None
            _, layout, place = source
            if (
                self.stop.is_set()
                or source is not self.policy
                or decision.source != layout
                or time.time() - started >= self.settings.forecast_seconds
            ):
                return
            if decision.target is None:
                return
            if decision.target == layout:
                if hasattr(decision, "change"):
                    source[0].trigger.bind(decision.change)
                return
            self.switching = True

        target = decision.target
        actors, rollouts = place(target)
        actor_layout = None
        rollout_layout = None
        state_path = None
        if target.actor != layout.actor or actors != binding[0].devices:
            actor_layout = ExecutionLayout(target.actor.backend, actors)
            state_path = str(
                self.directory / f"actor-state-{self.version}-{uuid4().hex}"
            )
        if target.rollout != layout.rollout or rollouts != binding[1].devices:
            dp = dict(target.rollout.options).get("sglang_dp_size")
            rollout_layout = ExecutionLayout(
                target.rollout.backend, rollouts, attention_dp_size=dp
            )
        if self.autopilot is not None:
            self._pilot_event(
                "cutover_started",
                time.time() - self.reader.origin,
                source=mesh(layout),
                target=mesh(target),
            )
        self.trainer._apply_reconfiguration(
            actor_layout=actor_layout,
            rollout_layout=rollout_layout,
            state_path=state_path,
        )
        binding = self._binding()
        with self.lock:
            self.binding = binding
            self.policy = self._bind(binding)
            if hasattr(decision, "change"):
                self.policy[0].trigger = source[0].trigger
                self.policy[0].trigger.bind(decision.change)
            self.generation += 1
            self.ready = None
            self.last_cutover = time.monotonic()
            self.switching = False
            if self.autopilot is not None:
                self._pilot_event(
                    "cutover_completed",
                    time.time() - self.reader.origin,
                    target=mesh(target),
                )
        logger.info(
            "Automatic elastic applied layout at version %s: %s",
            self.version,
            binding,
        )

    def close(self):
        self.stop.set()
        self.wake.set()
        self.end_training_step()
        self.thread.join()
