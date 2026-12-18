# SPDX-License-Identifier: Apache-2.0

"""Thin control-plane Trigger + Planner policy (pi_theta^trigger, pi_theta^planner)."""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from math import ceil, isfinite
from statistics import mean

from areal.elastic.layout import ExecutionConfig
from areal.elastic.modeling.profiles import (
    LoadedProfiles,
    actor_config_and_gpus,
)
from areal.elastic.policy.capacity import (
    POISSON_PASS_RATIO,
    _routed_probe_samples,
    actor_target,
    rollout_targets,
    single_replica_rps,
)
from areal.elastic.policy.trigger import (
    WorkloadTrigger,
    _arrivals_in_window,
    _completed_in_window,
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


def _fmean(values) -> float:
    total = 0.0
    count = 0
    for v in values:
        total += v
        count += 1
    return total / count


@dataclass
class ElasticPolicy:
    """Resize Rollout replicas and Actor DP; optionally search different parallel layouts."""

    drain_tau_s: float = 0.0
    trigger_gate: WorkloadTrigger = field(default_factory=WorkloadTrigger)
    enable_heterogeneous: bool = False

    rollout_reference: tuple[float, int, int] | None = None
    pending_scale_out: tuple[int, float, int, int] | None = None
    mean_rollout_capacity: bool = False
    poisson_rollout_capacity: bool = False
    rollout_probe_pass_ratio: float | None = None
    incremental_actor_dp: bool = True
    elastic_actor: bool = False
    naive_on_demand: bool = False
    tps_rollout_mode: bool = False
    tps_target_util: float = 0.80
    tps_output_capacity: float = 0.0
    single_replica_profiles: LoadedProfiles | None = field(default=None, repr=False)
    rollout_rps_forecast: dict | None = field(default=None, init=False)
    rollout_episode_forecast: dict | None = field(default=None, init=False)
    slo_target_util: float = 1.0
    trajectory_scaling: bool = False
    _capacity_last_poll: float = -1e9
    _low_polls: int = 0

    def __post_init__(self) -> None:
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

    def _tps_desired_replicas(self, s_t: ClusterState) -> int:
        if s_t.rollout_output_tps is None:
            raise ValueError("S2 needs measured Rollout output TPS")
        target = self.tps_output_capacity * self.tps_target_util
        return max(1, ceil(s_t.rollout_output_tps / target))

    def _rps_demand(self, state, current):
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
                if self.mean_rollout_capacity or self.poisson_rollout_capacity:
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
        if not self.trajectory_scaling or s_t.transition_active or scale_out_only:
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

    def _request_trigger(self, s_t, rollout_busy, scale_out_only):
        if self.tps_rollout_mode or self.single_replica_profiles is not None:
            gate = self.trigger_gate
            regular = None if self.trajectory_scaling else gate.observe(s_t)
            self.rollout_rps_forecast = None
            if s_t.transition_active or s_t.now < gate.lookback_s:
                self._low_polls = 0
                return None
            hold = replace(regular, rollout_action="hold") if regular else None
            if rollout_busy:
                self._low_polls = 0
                return hold
            current = ExecutionConfig(
                s_t.actor_backend, s_t.rollout_target_backend
            ).rollout_parallel[0]
            reason = "tps_feedback" if self.tps_rollout_mode else "workload_pattern"
            if self.tps_rollout_mode:
                desired = self._tps_desired_replicas(s_t)
                rate, inp, out = 0.0, 1, 1
            else:
                if self.rollout_episode_forecast is not None:
                    obs = self.rollout_episode_forecast
                    reason = "episode_concurrency"
                    desired, rate, inp, out = obs["desired"], obs["rate"], 0, 0
                else:
                    demand = self._rps_demand(s_t, current)
                    if demand is None:
                        self._low_polls = 0
                        return hold
                    desired, rate, inp, out = demand
                if s_t.now - self._capacity_last_poll != 10:
                    self._low_polls = 0
                self._capacity_last_poll = s_t.now
            low = desired < current and not scale_out_only
            self._low_polls = self._low_polls + 1 if low else 0
            if desired <= current and self._low_polls < 3:
                return hold
            self._low_polls = 0
            action = "out" if desired > current else "both"
            if regular:
                return replace(regular, rollout_action=action, rollout_replicas=desired)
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
        gate = self.trigger_gate
        old = gate.last_bound_signature
        regular = gate.observe(s_t)
        if self.pending_scale_out:
            target, rate, inp, output = self.pending_scale_out
            if sum(i.state == "ACTIVE" for i in s_t.instances) == target:
                self.rollout_reference = (rate, inp, output)
                self.pending_scale_out = None
            elif not rollout_busy and not s_t.transition_active:
                self.pending_scale_out = None
        if s_t.transition_active:
            return None
        if rollout_busy:
            return replace(regular, rollout_action="hold") if regular else None
        if self.rollout_reference is None or (
            regular
            and old
            and (
                gate.last_bound_signature[1] > old[1]
                or (not scale_out_only and gate.last_bound_signature[1] < old[1])
            )
        ):
            return regular
        now = s_t.now
        base_rate, base_input, base_output = self.rollout_reference

        def rate(end, width):
            return (
                sum(end - width < ev.offered_at <= end for ev in s_t.recent_arrivals)
                / width
            )

        def input_mean(end, width):
            vals = [
                ev.input_tokens
                for ev in s_t.recent_arrivals
                if end - width < ev.offered_at <= end and ev.input_tokens > 0
            ]
            return round(mean(vals)) if vals else None

        def rising(first, second, reference):
            return (
                first is not None
                and second is not None
                and min(first, second) >= reference * (1 + gate.change_threshold)
            )

        def stable(first, second, reference, allow_drop):
            if first is None or second is None or abs(first - second) > 0.05 * first:
                return False
            return rising(first, second, reference) or (
                allow_drop and max(first, second) <= 0.80 * reference
            )

        w = gate.lookback_s
        prior, current = rate(now - w, w), rate(now, w)
        prior_input, current_input = input_mean(now - w, w), input_mean(now, w)
        output = gate.output_at(now)
        prior_output = gate.output_at(now - w)
        allow_drop = not scale_out_only
        if now >= 2 * w and (
            stable(prior, current, base_rate, allow_drop)
            or stable(prior_input, current_input, base_input, False)
            or stable(
                prior_output.mean,
                output.mean,
                base_output,
                allow_drop and output.has_completions and prior_output.has_completions,
            )
        ):
            action, demand, short_in, short_out = (
                "both",
                (current + prior) / 2,
                False,
                False,
            )
        else:
            sw = gate.short_lookback_s
            short_in = rising(input_mean(now - sw, sw), input_mean(now, sw), base_input)
            short_out = rising(
                gate.output_at(now - sw).short_mean,
                output.short_mean,
                base_output,
            )
            demand = rate(now, sw)
            rate_rising = rising(rate(now - sw, sw), demand, base_rate)
            if not (short_in or short_out or rate_rising):
                return replace(regular, rollout_action="hold") if regular else None
            action = "out"
        selected_input = (
            input_mean(now, gate.short_lookback_s) if short_in else current_input
        )
        selected_output = output.short_mean if short_out else output.mean
        if demand <= 0 or not selected_input or not selected_output:
            return regular
        return TriggerSignal(
            "stable_workload_shift" if action == "both" else "rollout_scale_out",
            demand,
            selected_input,
            selected_output,
            s_t.waiting_count,
            len(s_t.ready_buffer),
            rollout_action=action,
            short_input_window=short_in,
            short_output_window=short_out,
            plan_actor=regular is not None,
            actor_rate=regular.arrival_rate if regular else None,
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
            d_old, old_tp, old_pp, old_cp = current.actor_parallel
            d_new, atp, app, cp = target.actor_parallel
            incremental = self.incremental_actor_dp and (old_tp, old_pp, old_cp) == (
                atp,
                app,
                cp,
            )
            req_gpus = (
                max(0, d_new - d_old) * atp * app * cp
                if incremental
                else target.actor_gpus
            )
            stages.append(
                StageStep(
                    f"prepare_actor({t_actor})",
                    lambda p, inc=incremental: p.prepare_actor(
                        t_actor, incremental=inc
                    ),
                    required_free_gpus=req_gpus,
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
                        p.release_rollout(rid, tau=self.drain_tau_s)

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
                        lambda p: p.release_actor("step_boundary"),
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
            if self.trajectory_scaling:
                ep_rate = len(trajectories) / self.trigger_gate.completion_lookback_s
            if not trajectories:
                trajectories = [t for t in s_t.recent_trajectories if t.turn_lengths][
                    -s_t.batch_size :
                ]
            wake_rate = ep_rate if ep_rate > 0 else 1e-4
            target_actor = (
                wake_actor
                or (
                    actor_target(
                        s_t,
                        profiles,
                        wake_rate,
                        trajectories,
                        dp_only=not self.enable_heterogeneous,
                    )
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

    def _pass_ratio(self):
        return (
            self.rollout_probe_pass_ratio
            if self.rollout_probe_pass_ratio is not None
            else (POISSON_PASS_RATIO if self.poisson_rollout_capacity else 1.0)
        )

    def _rollout_samples(self, state, arrivals, arrival_window, completion_window):
        completed = _completed_in_window(state, state.now - completion_window)
        if self.mean_rollout_capacity or self.poisson_rollout_capacity:
            prompt_lengths = [
                event.input_tokens for event in arrivals if event.input_tokens > 0
            ]
            responses = completed
            if not responses and self.single_replica_profiles is None:
                responses = _completed_in_window(state, float("-inf"))
            if not prompt_lengths or not responses:
                return (), ()
            inp = round(sum(prompt_lengths) / len(prompt_lengths))
            out = round(_fmean(event.output_tokens for event in responses))
            start = state.now - arrival_window
            if self.poisson_rollout_capacity:
                block = (
                    state.batch_size * state.max_staleness
                    if self.single_replica_profiles is not None
                    else _routed_probe_samples(state)
                )
                unit_offsets = _poisson_unit_offsets(max(64, 5 * block))
                arrivals = tuple(
                    ArrivalEvent(
                        f"capacity-probe-{idx}", start + u * arrival_window, inp
                    )
                    for idx, u in enumerate(unit_offsets)
                )
            else:
                # A single zero-offset sample repeats at i / rate.
                arrivals = (ArrivalEvent("capacity-probe", start, inp),)
            lengths = ((inp, out),)
        else:
            lengths = observed_lengths(state, completed)
        return arrivals, lengths

    def _rollout_targets(
        self, state, profiles, rate, arrivals, arrival_window, completion_window
    ):
        arrivals, lengths = self._rollout_samples(
            state, arrivals, arrival_window, completion_window
        )
        if rate <= 0 or not arrivals or not lengths:
            if not (self.mean_rollout_capacity or self.poisson_rollout_capacity):
                raise ValueError(
                    "Capacity planning needs observed arrivals and call lengths"
                )
            yield from (None, None)
            return
        # Reserve capacity only in the probe. Triggers and Actor use measured demand.
        yield from rollout_targets(
            state,
            profiles,
            rate / self.slo_target_util,
            arrivals,
            lengths,
            arrival_window,
            min_pass_ratio=self._pass_ratio(),
        )

    def _actor_samples(self, state):
        start = state.now - self.trigger_gate.completion_lookback_s
        return [
            t
            for t in state.recent_trajectories
            if t.turn_lengths
            and start <= t.ready_at <= state.now
            and (not self.trajectory_scaling or t.ready_at > start)
        ]

    def targets(
        self, s_t: ClusterState, profiles: LoadedProfiles, signal: TriggerSignal
    ):
        """Yield Rollout sizing first, then include Actor sizing for the selected mode."""
        if self.tps_rollout_mode or self.single_replica_profiles is not None:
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
            actor = (
                actor_target(
                    s_t,
                    profiles,
                    signal.actor_rate or signal.arrival_rate,
                    trajectories,
                    dp_only=not self.enable_heterogeneous,
                )
                if trajectories
                else s_t.actor_backend
            )
            if self.trajectory_scaling and not self.trigger_gate.actor_resize_due(
                s_t, actor
            ):
                actor = None
            rollout = same_shape or s_t.rollout_target_backend
            yield (
                (actor, rollout)
                if actor and (actor != s_t.actor_backend or same_shape)
                else None
            )
            return
        window = self.trigger_gate.lookback_s
        arrival_window = (
            self.trigger_gate.short_lookback_s if signal.short_input_window else window
        )
        completion_window = (
            self.trigger_gate.short_lookback_s
            if signal.short_output_window
            else self.trigger_gate.completion_lookback_s
        )
        arrivals = _arrivals_in_window(s_t, s_t.now - arrival_window)
        sizes = None
        same_shape = None
        if signal.rollout_action != "hold":
            sizes = self._rollout_targets(
                s_t,
                profiles,
                signal.arrival_rate,
                arrivals,
                arrival_window,
                completion_window,
            )
            same_shape = next(sizes)
            current_count = sum(r.state == "ACTIVE" for r in s_t.instances)
            target_count = (
                ExecutionConfig(s_t.actor_backend, same_shape).rollout_parallel[0]
                if same_shape
                else 0
            )
            if signal.rollout_action == "out":
                if target_count <= current_count:
                    same_shape = None
                else:
                    self.pending_scale_out = (
                        target_count,
                        signal.arrival_rate,
                        signal.rep_input_tokens,
                        signal.rep_output_tokens,
                    )
            else:
                self.rollout_reference = (
                    signal.arrival_rate,
                    signal.rep_input_tokens,
                    signal.rep_output_tokens,
                )
        if same_shape and (
            not self.enable_heterogeneous or target_count > current_count
        ):
            yield s_t.actor_backend, same_shape
        else:
            yield None
        if not signal.plan_actor and not self.enable_heterogeneous:
            yield None
            return
        trajectories = self._actor_samples(s_t)
        actor_eff_rate = signal.actor_rate or signal.arrival_rate
        actor = (
            actor_target(
                s_t,
                profiles,
                actor_eff_rate,
                trajectories,
                dp_only=not self.enable_heterogeneous,
            )
            if trajectories and signal.plan_actor
            else s_t.actor_backend
        )
        rollout = (
            next(sizes)
            if self.enable_heterogeneous
            and sizes is not None
            and signal.rollout_action == "both"
            else same_shape or s_t.rollout_target_backend
        )
        yield (actor, rollout) if actor and rollout else None

    def plan(self, s_t, profiles, signal):
        homogeneous, final = self.targets(s_t, profiles, signal)
        target = final or homogeneous
        if target:
            plan = self._build_plan_for_target(s_t, *target)
            return plan if plan.stages else None
        return None
