# SPDX-License-Identifier: Apache-2.0

"""Control-plane Trigger and Planner policy for Legato's orthogonal axes."""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from math import ceil, isfinite

from areal.elastic.layout import ExecutionConfig
from areal.elastic.modeling.profiles import LoadedProfiles, actor_config_and_gpus
from areal.elastic.policy.capacity import actor_target, single_replica_rps
from areal.elastic.policy.replay_policy import ReplayPolicy
from areal.elastic.policy.trigger import (
    WorkloadTrigger,
    _arrivals_in_window,
    _completed_in_window,
    _fmean,
    observed_lengths,
)
from areal.elastic.primitives import (
    ArrivalEvent,
    ClusterState,
    StageStep,
    TransitionPlan,
    TriggerSignal,
    attach_awex_step,
    detach_awex_step,
    partition_rollout_delta,
)

PROBE_WORKLOADS = ("observed", "mean", "poisson")
_POISSON_OFFSETS_CACHE: dict[int, tuple[float, ...]] = {}


def _poisson_unit_offsets(n_samples: int) -> tuple[float, ...]:
    cached = _POISSON_OFFSETS_CACHE.get(n_samples)
    if cached is not None:
        return cached
    rng = random.Random(20261209)
    gaps = [rng.expovariate(1.0) for _ in range(n_samples)]
    inv_total = 1.0 / sum(gaps)
    acc = 0.0
    offsets = []
    for g in gaps:
        offsets.append(acc)
        acc += g * inv_total
    res = tuple(offsets)
    _POISSON_OFFSETS_CACHE[n_samples] = res
    return res


@dataclass
class ElasticPolicy:
    """Resize Rollout replicas (S2/S3) and Actor DP (T2/T3/slo-driven)."""

    policy: ReplayPolicy
    single_replica_profiles: LoadedProfiles | None = field(default=None, repr=False)
    probe: str = "observed"
    arrival: bool = False
    resident: bool = False
    tps_output_capacity: float = 0.0
    tps_target_util: float = 0.80
    slo_target_util: float = 0.80
    trigger_gate: WorkloadTrigger = field(default_factory=WorkloadTrigger)
    rollout_rps_forecast: dict | None = field(default=None, init=False)
    _capacity_last_poll: float = field(default=-1e9, init=False)
    _low_polls: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.probe not in PROBE_WORKLOADS:
            raise ValueError(f"Unknown Rollout capacity workload: {self.probe}")
        if self.arrival and self.policy.training not in ("T2", "T3"):
            raise ValueError("Arrival sizing requires a T2 or T3 baseline")
        if self.resident and not self.step_training:
            raise ValueError("Resident ablation requires SLO-driven training")
        if not 0 < self.slo_target_util <= 1:
            raise ValueError("SLO probe target utilization must be in (0, 1]")
        if self.tps_rollout_mode and not (
            0 < self.tps_target_util <= 1
            and isfinite(self.tps_output_capacity)
            and self.tps_output_capacity > 0
        ):
            raise ValueError(
                "S2 needs a positive offline output TPS and utilization in (0, 1]"
            )

    @property
    def trajectory_scaling(self) -> bool:
        return True

    @property
    def tps_rollout_mode(self) -> bool:
        return self.policy.serving == "S2"

    @property
    def naive_on_demand(self) -> bool:
        return self.policy.training == "T3"

    @property
    def step_training(self) -> bool:
        return self.policy.training == "slo-driven"

    @property
    def concentrate(self) -> bool:
        return self.policy.routing == "concentrated"

    @property
    def elastic_actor(self) -> bool:
        return self.naive_on_demand or (self.step_training and not self.resident)

    @property
    def actor_uses_arrivals(self) -> bool:
        return self.arrival

    def _tps_desired_replicas(self, s_t: ClusterState) -> int:
        if s_t.rollout_output_tps is None:
            raise ValueError("S2 needs measured Rollout output TPS")
        target = self.tps_output_capacity * self.tps_target_util
        return max(1, ceil(s_t.rollout_output_tps / target))

    def _rollout_samples(self, state, arrivals, arrival_window, completion_window):
        completed = _completed_in_window(state, state.now - completion_window)
        if self.probe in ("mean", "poisson"):
            prompt_lengths = [
                event.input_tokens for event in arrivals if event.input_tokens > 0
            ]
            if not prompt_lengths or not completed:
                return (), ()
            inp = round(sum(prompt_lengths) / len(prompt_lengths))
            out = round(_fmean(event.output_tokens for event in completed))
            start = state.now - arrival_window
            if self.probe == "poisson":
                block = state.batch_size * state.max_staleness
                unit_offsets = _poisson_unit_offsets(max(64, 5 * block))
                arrivals = tuple(
                    ArrivalEvent(
                        f"capacity-probe-{idx}", start + u * arrival_window, inp
                    )
                    for idx, u in enumerate(unit_offsets)
                )
            else:
                arrivals = (ArrivalEvent("capacity-probe", start, inp),)
            lengths = ((inp, out),)
        else:
            lengths = observed_lengths(state, completed)
        return arrivals, lengths

    def _rps_demand(self, state: ClusterState, current: int):
        if self.single_replica_profiles is None:
            raise ValueError("S3 requires loaded performance profiles")
        window = self.trigger_gate.lookback_s
        arrivals = _arrivals_in_window(state, state.now - window)
        rate = len(arrivals) / window

        def replicas(capacity):
            return ceil(rate / (capacity * self.slo_target_util))

        desired, inp, out = 1, 0, 0
        low = high = None
        prefills = [
            (full, miss)
            for t, full, miss in state.recent_prefills
            if state.now - window < t <= state.now
        ]
        inputs = sum(full for full, _ in prefills)
        misses = sum(miss for _, miss in prefills)
        count = len(prefills)
        if arrivals:
            probes, lengths = self._rollout_samples(
                state, arrivals, window, self.trigger_gate.completion_lookback_s
            )
            if not lengths:
                return None
            inp, out = lengths[0]
            if count:
                inp = round(inputs / count)
                if self.probe in ("mean", "poisson"):
                    prefills = [(inp, round(misses / count))]
            low, high = single_replica_rps(
                state,
                self.single_replica_profiles,
                probes,
                lengths,
                window,
                replicas,
                prefills=prefills,
            )
            if not low:
                return None
            desired = replicas(low)
        self.rollout_rps_forecast = dict(
            rate=rate,
            prefill_calls=count,
            input_tokens=inputs,
            kv_miss_tokens=misses,
            mean_prefill_tokens=round(misses / count) if count else inp,
            mean_output_tokens=out,
            capacity_low=low,
            capacity_high=high,
            current=current,
            desired=desired,
        )
        return desired, rate, inp, out

    def trigger(
        self,
        s_t: ClusterState,
        *,
        rollout_busy: bool = False,
        scale_out_only: bool = False,
    ) -> TriggerSignal | None:
        serving = self._request_trigger(s_t, rollout_busy, scale_out_only)
        if s_t.transition_active or scale_out_only:
            return serving
        window = self.trigger_gate.completion_lookback_s
        if s_t.now < window or s_t.actor_state == "OFFLINE":
            return serving
        samples = self._actor_samples(s_t)
        if not samples:
            return serving
        rate = len(samples) / window
        if serving:
            return replace(serving, plan_actor=True, actor_rate=rate)
        return TriggerSignal(
            "trajectory_capacity",
            0.0,
            0,
            0,
            s_t.waiting_count,
            len(s_t.ready_buffer),
            rollout_action="hold",
            actor_rate=rate,
        )

    def _request_trigger(
        self, s_t: ClusterState, rollout_busy: bool, scale_out_only: bool
    ) -> TriggerSignal | None:
        gate = self.trigger_gate
        self.rollout_rps_forecast = None
        if s_t.transition_active or s_t.now < gate.lookback_s:
            self._low_polls = 0
            return None
        if rollout_busy:
            self._low_polls = 0
            return None
        current = ExecutionConfig(
            s_t.actor_backend, s_t.rollout_target_backend
        ).rollout_parallel[0]
        reason = "tps_feedback" if self.tps_rollout_mode else "workload_pattern"
        if self.tps_rollout_mode:
            desired = self._tps_desired_replicas(s_t)
            rate, inp, out = 0.0, 1, 1
        else:
            demand = self._rps_demand(s_t, current)
            if demand is None:
                self._low_polls = 0
                return None
            desired, rate, inp, out = demand
        if abs((s_t.now - self._capacity_last_poll) - gate.poll_interval_s) > 1e-6:
            self._low_polls = 0
        self._capacity_last_poll = s_t.now
        low = desired < current and not scale_out_only
        self._low_polls = self._low_polls + 1 if low else 0
        if desired <= current and self._low_polls < 3:
            return None
        self._low_polls = 0
        action = "out" if desired > current else "both"
        return TriggerSignal(
            reason,
            rate,
            inp,
            out,
            s_t.waiting_count,
            len(s_t.ready_buffer),
            rollout_action=action,
            plan_actor=False,
            rollout_replicas=desired,
        )

    def _actor_samples(self, state: ClusterState):
        start = state.now - self.trigger_gate.completion_lookback_s
        return [
            t
            for t in state.recent_trajectories
            if t.turn_lengths and start < t.ready_at <= state.now
        ]

    def targets(
        self, s_t: ClusterState, profiles: LoadedProfiles, signal: TriggerSignal
    ):
        """Yield Rollout sizing first, then include Actor sizing for the selected mode."""
        same_shape = None
        if signal.rollout_action != "hold":
            _, tp, pp = ExecutionConfig(
                s_t.actor_backend, s_t.rollout_target_backend
            ).rollout_parallel
            desired = signal.rollout_replicas
            if desired is None and self.tps_rollout_mode:
                desired = self._tps_desired_replicas(s_t)
            if desired is None:
                raise ValueError(
                    "S3 needs a replica count from the current capacity check"
                )
            same_shape = f"sglang:d{desired}t{tp}p{pp}"
        yield (s_t.actor_backend, same_shape) if same_shape else None
        if not signal.plan_actor:
            yield None
            return
        trajectories = self._actor_samples(s_t)
        # An external arrival rate of zero is an observation, not a missing value.
        actor_rate = signal.actor_rate
        if actor_rate is None or (not self.actor_uses_arrivals and not actor_rate):
            actor_rate = signal.arrival_rate
        actor = (
            actor_target(s_t, profiles, actor_rate, trajectories)
            if trajectories
            else s_t.actor_backend
        )
        if not self.trigger_gate.actor_resize_due(s_t, actor):
            actor = None
        rollout = same_shape or s_t.rollout_target_backend
        yield (
            (actor, rollout)
            if actor and (actor != s_t.actor_backend or same_shape)
            else None
        )

    def _build_plan_for_target(
        self,
        s_t: ClusterState,
        t_actor: str,
        t_rollout: str,
        *,
        peer_copy_while_detached: bool = False,
    ) -> TransitionPlan:
        target = ExecutionConfig(t_actor, t_rollout)
        current = ExecutionConfig(s_t.actor_backend, s_t.rollout_target_backend)
        n, tp, pp = target.rollout_parallel
        actor_offline = s_t.actor_state == "OFFLINE"
        actor_changed = (
            not actor_offline and current.actor_parallel != target.actor_parallel
        )
        rollout_changed = current.rollout_parallel != target.rollout_parallel
        stages = []
        retired_ids, launch = partition_rollout_delta(s_t, n, tp, pp)
        retired = tuple(retired_ids)
        # A pure shrink keeps a synced group. Refresh its membership at publication.
        shrink = (
            0 < n < current.rollout_parallel[0]
            and current.rollout_parallel[1:] == (tp, pp)
            and not launch
        )
        source = next(
            (
                i.instance_id
                for i in s_t.instances
                if i.state == "ACTIVE" and (i.tp, i.pp) == (tp, pp)
            ),
            None,
        )
        clone = (
            rollout_changed
            and launch > 0
            and not retired
            and source is not None
            and (s_t.awex_state == "BOUND" or peer_copy_while_detached or actor_offline)
        )
        if actor_changed:
            d_old, _, _, _ = current.actor_parallel
            d_new, atp, app, cp = target.actor_parallel
            stages.append(
                StageStep(
                    f"prepare_actor({t_actor})",
                    lambda p: p.prepare_actor(t_actor),
                    required_free_gpus=max(0, d_new - d_old) * atp * app * cp,
                    intra_node_width=atp * cp,
                    barrier=False,
                )
            )
        if rollout_changed and launch:
            stages.append(
                StageStep(
                    f"{'clone_rollout' if clone else 'launch_rollout'} x{launch} (tp={tp}, pp={pp})",
                    lambda p: tuple(
                        p.launch_rollout(tp, pp, peer_copy=True)
                        if clone
                        else p.launch_rollout(tp, pp)
                        for _ in range(launch)
                    ),
                    required_free_gpus=launch * tp * pp,
                    intra_node_width=tp,
                    rollout_shape=(tp, pp),
                )
            )
        if clone:
            stages.append(
                StageStep("activate_clones", lambda p: p.activate_clones(source))
            )
        elif rollout_changed:
            if not shrink and s_t.awex_state == "BOUND":
                stages.append(detach_awex_step())
            if launch and not actor_offline:
                stages.append(attach_awex_step(retired))
            if retired:

                def release_old(p):
                    for rid in retired:
                        p.release_rollout(rid)

                stages.append(
                    StageStep(
                        "release_rollout",
                        release_old,
                        waits_retire_ids=retired,
                        barrier=not launch or not actor_changed,
                    )
                )
            if not shrink and not launch and not actor_changed and not actor_offline:
                stages.append(attach_awex_step())
        if actor_changed:
            if (rollout_changed and launch) or (
                (not rollout_changed or shrink) and s_t.awex_state == "BOUND"
            ):
                stages.append(detach_awex_step(requires_prepared_actor=True))
            stages.append(
                StageStep(
                    "handoff_actor",
                    lambda p: p.handoff_actor(),
                    requires_prepared_actor=True,
                    requires_actor_step_boundary=True,
                    waits_actor_ready=True,
                )
            )
            stages.append(attach_awex_step())
        return TransitionPlan(t_actor, t_rollout, tuple(stages), reason="capacity")

    def actor_lifecycle_plan(
        self,
        s_t: ClusterState,
        profiles: LoadedProfiles,
        ep_rate: float,
        *,
        wake_actor: str | None = None,
        batch_eta: float | None = None,
    ) -> TransitionPlan | None:
        """Scale Actor to 0 GPUs during long idle waits and pre-warm before batch ready."""
        if not self.elastic_actor or s_t.now < self.trigger_gate.lookback_s:
            return None
        needed_eps = max(0, s_t.batch_size - len(s_t.ready_buffer))
        if s_t.actor_state == "IDLE" and needed_eps > 0:
            if self.naive_on_demand:
                should_release = True
            else:
                t_wait = batch_eta
                if t_wait is None:
                    t_wait = needed_eps / ep_rate if ep_rate > 0 else float("inf")
                cur_cfg, _ = actor_config_and_gpus(profiles, s_t.actor_backend)
                save_s = profiles.cutover.actor_save_seconds(
                    profiles.actor_model,
                    cur_cfg.parallel,
                    s_t.actor_slots,
                    s_t.gpus_per_node,
                )
                restore_s = profiles.cutover.actor_restore_seconds(
                    profiles.actor_model,
                    cur_cfg.parallel,
                    cur_cfg.parallel,
                    s_t.actor_slots,
                    s_t.gpus_per_node,
                )
                release_s = s_t.stage_timings.get("actor_release_s", 1.0)
                should_release = t_wait > (save_s + release_s + restore_s)
            if should_release:
                stages = []
                if s_t.awex_state == "BOUND":
                    stages.append(detach_awex_step())
                stages.append(
                    StageStep(
                        "release_actor",
                        lambda p: p.release_actor(),
                        requires_actor_step_boundary=True,
                        waits_actor_offline=True,
                    )
                )
                return TransitionPlan(
                    s_t.actor_backend,
                    s_t.rollout_target_backend,
                    tuple(stages),
                    reason="actor_release",
                )
        elif s_t.actor_state == "OFFLINE":
            if needed_eps > 0 and (batch_eta is None or wake_actor is None):
                return None
            trajectories = self._actor_samples(s_t)
            if not (self.naive_on_demand and self.actor_uses_arrivals):
                ep_rate = len(trajectories) / self.trigger_gate.completion_lookback_s
            if not trajectories:
                trajectories = [t for t in s_t.recent_trajectories if t.turn_lengths][
                    -s_t.batch_size :
                ]
            wake_rate = ep_rate if ep_rate > 0 else 1e-4
            target_actor = (
                wake_actor
                or (
                    actor_target(s_t, profiles, wake_rate, trajectories)
                    if trajectories
                    else None
                )
                or s_t.actor_backend
            )
            target_cfg, needed_gpus = actor_config_and_gpus(profiles, target_actor)
            intra = target_cfg.parallel.tp * target_cfg.parallel.cp
            stages = (
                StageStep(
                    f"launch_actor({target_actor})",
                    lambda p: p.launch_actor(target_actor),
                    required_free_gpus=needed_gpus,
                    intra_node_width=intra,
                    requires_actor_offline=True,
                    waits_actor_ready=True,
                ),
                attach_awex_step(),
            )
            return TransitionPlan(
                target_actor,
                s_t.rollout_target_backend,
                stages,
                reason="actor_wakeup",
            )
        return None
