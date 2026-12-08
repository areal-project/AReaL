# SPDX-License-Identifier: Apache-2.0

"""Thin control-plane Trigger + Planner policy (pi_theta^trigger, pi_theta^planner)."""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from statistics import mean

from areal.elastic.layout import ExecutionConfig
from areal.elastic.modeling.profiles import LoadedProfiles
from areal.elastic.policy.capacity import (
    _rollout_probe_samples,
    actor_target,
    rollout_targets,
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

    def trigger(
        self,
        s_t: ClusterState,
        *,
        rollout_busy: bool = False,
        scale_out_only: bool = False,
    ) -> TriggerSignal | None:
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
            short_in = rising(input_mean(now - 10, 10), input_mean(now, 10), base_input)
            short_out = rising(
                gate.output_at(now - 10).short_mean, output.short_mean, base_output
            )
            demand = rate(now, 10)
            if not (
                short_in or short_out or rising(rate(now - 10, 10), demand, base_rate)
            ):
                return replace(regular, rollout_action="hold") if regular else None
            action = "out"
        selected_input = input_mean(now, 10) if short_in else current_input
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
        actor_changed = current.actor_parallel != target.actor_parallel
        rollout_changed = current.rollout_parallel != target.rollout_parallel
        stages = []
        retired_ids, launch = partition_rollout_delta(s_t, n, tp, pp)
        retired = tuple(retired_ids)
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
            and (s_t.awex_state == "BOUND" or peer_copy_while_detached)
        )
        if actor_changed:
            _, atp, _, cp = target.actor_parallel
            stages.append(
                StageStep(
                    f"prepare_actor({t_actor})",
                    lambda p: p.prepare_actor(t_actor),
                    required_free_gpus=target.actor_gpus,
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
            if s_t.awex_state == "BOUND":
                stages.append(detach_awex_step())
            if launch:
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
            if not launch and not actor_changed:
                stages.append(attach_awex_step())
        if actor_changed:
            if (rollout_changed and launch) or (
                not rollout_changed and s_t.awex_state == "BOUND"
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

    def _rollout_targets(
        self,
        state,
        profiles,
        rate,
        arrivals,
        completed,
        arrival_window,
        completion_window,
    ):
        pass_ratio = (
            self.rollout_probe_pass_ratio
            if self.rollout_probe_pass_ratio is not None
            else (0.99 if self.poisson_rollout_capacity else 1.0)
        )
        if self.mean_rollout_capacity or self.poisson_rollout_capacity:
            prompt_lengths = [
                event.input_tokens for event in arrivals if event.input_tokens > 0
            ]
            responses = _completed_in_window(state, state.now - completion_window)
            if not responses:
                responses = _completed_in_window(state, float("-inf"))
            if rate <= 0 or not prompt_lengths or not responses:
                yield from (None, None)
                return
            inp = round(mean(prompt_lengths))
            out = round(mean(event.output_tokens for event in responses))
            start = state.now - arrival_window
            if self.poisson_rollout_capacity:
                rng = random.Random(20261209)
                n_samples = max(64, 5 * _rollout_probe_samples(state))
                gaps = [rng.expovariate(1.0) for _ in range(n_samples)]
                scale = arrival_window / sum(gaps)
                acc = 0.0
                probe_arrivals = []
                for idx, g in enumerate(gaps):
                    probe_arrivals.append(
                        ArrivalEvent(f"capacity-probe-{idx}", start + acc, inp)
                    )
                    acc += g * scale
                arrivals = tuple(probe_arrivals)
            else:
                # A single zero-offset sample repeats at i / rate.
                arrivals = (ArrivalEvent("capacity-probe", start, inp),)
            lengths = ((inp, out),)
        else:
            lengths = observed_lengths(state, completed)
            if not arrivals or not lengths:
                raise ValueError(
                    "Capacity planning needs observed arrivals and call lengths"
                )
        yield from rollout_targets(
            state,
            profiles,
            rate,
            arrivals,
            lengths,
            arrival_window,
            min_pass_ratio=pass_ratio,
        )

    def targets(
        self, s_t: ClusterState, profiles: LoadedProfiles, signal: TriggerSignal
    ):
        """Yield Rollout sizing first, then include Actor sizing for the selected mode."""
        window = self.trigger_gate.lookback_s
        arrival_window = 10 if signal.short_input_window else window
        completion_window = (
            10
            if signal.short_output_window
            else self.trigger_gate.completion_lookback_s
        )
        arrivals = _arrivals_in_window(s_t, s_t.now - arrival_window)
        completed = _completed_in_window(s_t, s_t.now - completion_window)
        sizes = None
        same_shape = None
        if signal.rollout_action != "hold":
            sizes = self._rollout_targets(
                s_t,
                profiles,
                signal.arrival_rate,
                arrivals,
                completed,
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
        trajectories = [
            t
            for t in s_t.recent_trajectories
            if t.turn_lengths
            and s_t.now - self.trigger_gate.completion_lookback_s
            <= t.ready_at
            <= s_t.now
        ]
        actor = (
            actor_target(
                s_t,
                profiles,
                signal.actor_rate or signal.arrival_rate,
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
