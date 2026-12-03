# SPDX-License-Identifier: Apache-2.0

"""Thin control-plane Trigger + Planner policy (pi_theta^trigger, pi_theta^planner)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from areal.elastic.modeling.profiles import LoadedProfiles, ModelAdvisor
from areal.elastic.modeling.workload import ExecutionConfig
from areal.elastic.primitives import (
    ClusterState,
    TransitionPlan,
    TriggerSignal,
    YieldMode,
    build_actor_lending_schedule,
    build_prewarm_or_rolling_schedule,
    build_stop_the_world_schedule,
    partition_rollout_delta,
)

CANDIDATE_ACTORS = (
    "megatron:d2t2p1c1",
    "megatron:d2t2p1c2",
    "megatron:d4t2p1c1",
    "megatron:d4t2p1c2",
    "megatron:d8t2p1c1",
)
CANDIDATE_ROLLOUT_TPS = (2, 4, 8)


@dataclass
class WorkloadTrigger:
    """O(1) gate filtering short spikes and detecting rate/shape shifts or backlog."""

    lookback_s: float = 12.0
    completion_lookback_s: float = 35.0
    last_bound_signature: tuple[float, int, int] | None = None

    def observe(self, s_t: ClusterState) -> TriggerSignal | None:
        if s_t.transition_active:
            return None
        recent_in = [
            ev
            for ev in s_t.recent_arrivals
            if s_t.now - self.lookback_s <= ev.offered_at <= s_t.now + 1e-9
        ]
        if len(recent_in) < 3:
            return None
        rate = len(recent_in) / self.lookback_s
        s_in = sorted(ev.input_tokens for ev in recent_in)
        rep_in = s_in[min(len(s_in) - 1, int(0.8 * len(s_in)))]

        recent_out = [
            ev
            for ev in s_t.recent_completions
            if s_t.now - self.completion_lookback_s <= ev.completed_at <= s_t.now + 1e-9
        ]
        s_out = sorted(ev.output_tokens for ev in recent_out)
        rep_out = s_out[min(len(s_out) - 1, int(0.75 * len(s_out)))] if s_out else 768

        q_in = int(math.ceil(rep_in / 512.0) * 512)
        q_out = int(math.ceil(rep_out / 256.0) * 256)
        if s_t.waiting_count > 0 or self.last_bound_signature is None:
            return TriggerSignal(
                "backlog_or_init",
                rate,
                q_in,
                q_out,
                s_t.waiting_count,
                len(s_t.ready_buffer),
            )
        base_rate, base_in, base_out = self.last_bound_signature
        if (
            abs(rate - base_rate) / max(0.05, base_rate) >= 0.15
            or q_in != base_in
            or q_out != base_out
        ):
            return TriggerSignal(
                "workload_shift",
                rate,
                q_in,
                q_out,
                s_t.waiting_count,
                len(s_t.ready_buffer),
            )
        return None


@dataclass
class ElasticPolicy:
    """Paired Trigger + Planner policy evolved online by AutoPilot."""

    shrink_confirm_s: float = 25.0
    mode: str = "adaptive"
    fixed_tau: float = 3.0
    wave_size: int = 1
    trigger_gate: WorkloadTrigger = field(default_factory=WorkloadTrigger)
    advisor: ModelAdvisor = field(default_factory=ModelAdvisor)
    _shrink_candidate: tuple[str, str] | None = None
    _shrink_since: float | None = None

    def trigger(self, s_t: ClusterState) -> TriggerSignal | None:
        return self.trigger_gate.observe(s_t)

    def _select_target_layout(
        self, s_t: ClusterState, profiles: LoadedProfiles, sig: TriggerSignal
    ) -> tuple[str, str] | None:
        rate, plen, rlen = sig.arrival_rate, sig.rep_input_tokens, sig.rep_output_tokens
        max_in = max(
            [plen]
            + [r.input_tokens for r in s_t.inflight_requests]
            + [b.input_tokens for b in s_t.ready_buffer]
        )
        max_out = max(
            [rlen]
            + [
                r.generated_tokens + r.remaining_output_tokens
                for r in s_t.inflight_requests
            ]
            + [b.output_tokens for b in s_t.ready_buffer]
        )
        eff_rate = rate * (1.15 if s_t.waiting_count >= 3 else 1.05)
        cur_exec = ExecutionConfig(s_t.actor_backend, s_t.rollout_target_backend)
        cur_gpus = cur_exec.actor_gpus + cur_exec.rollout_gpus

        feasible: list[tuple[int, int, str, str]] = []
        for a_str in CANDIDATE_ACTORS:
            a_ok, a_gpus = self.advisor.actor_rate_ok(
                profiles, a_str, s_t.batch_size, max_in, max_out, eff_rate
            )
            if not a_ok:
                continue
            for tp in CANDIDATE_ROLLOUT_TPS:
                max_reps = (s_t.gpu_pool - a_gpus) // tp
                for reps in (
                    r
                    for r in (1, 2, 4, 6, 8, 12)
                    if 1 <= r <= max_reps and (r * tp) in {4, 8, 16, 24}
                ):
                    if self.advisor.rollout_rate_ok(
                        profiles,
                        reps,
                        tp,
                        plen,
                        rlen,
                        eff_rate,
                        s_t.ttft_slo,
                        s_t.tpot_slo,
                    ):
                        churn = int(a_str != s_t.actor_backend) + int(
                            tp != cur_exec.rollout_tp
                        )
                        feasible.append(
                            (a_gpus + reps * tp, churn, a_str, f"sglang:d{reps}t{tp}p1")
                        )
                        break

        if feasible:
            best_g, _, best_a, best_r = min(feasible)
        else:
            half = s_t.gpu_pool // 2
            if half >= 16:
                best_a = (
                    "megatron:d4t2p1c2"
                    if (plen >= 16384 or s_t.batch_size < 8)
                    else "megatron:d8t2p1c1"
                )
            elif half >= 8:
                best_a = (
                    "megatron:d2t2p1c2"
                    if (plen >= 16384 or s_t.batch_size < 4)
                    else "megatron:d4t2p1c1"
                )
            elif half >= 4 and s_t.batch_size >= 2:
                best_a = "megatron:d2t2p1c1"
            else:
                best_a = s_t.actor_backend
            a_gpus = ExecutionConfig(best_a, "sglang:d1t1p1").actor_gpus
            rem = s_t.gpu_pool - a_gpus
            r_tp = 4 if (plen >= 16384 and rem >= 4) else (2 if rem >= 2 else 1)
            r_reps = rem // r_tp
            if r_reps < 1:
                return None
            best_r = f"sglang:d{r_reps}t{r_tp}p1"
            best_g = a_gpus + r_reps * r_tp

        if (best_a, best_r) == (s_t.actor_backend, s_t.rollout_target_backend):
            self._shrink_candidate = self._shrink_since = None
            self.trigger_gate.last_bound_signature = (rate, plen, rlen)
            return None

        cur_a_ok, _ = self.advisor.actor_rate_ok(
            profiles, s_t.actor_backend, s_t.batch_size, plen, rlen, rate
        )
        cur_r_ok = self.advisor.rollout_rate_ok(
            profiles,
            cur_exec.rollout_replicas,
            cur_exec.rollout_tp,
            plen,
            rlen,
            rate,
            s_t.ttft_slo,
            s_t.tpot_slo,
        )
        if best_g < cur_gpus and cur_a_ok and cur_r_ok and s_t.waiting_count == 0:
            if self._shrink_candidate != (best_a, best_r):
                self._shrink_candidate, self._shrink_since = (best_a, best_r), s_t.now
                return None
            if s_t.now - (self._shrink_since or s_t.now) < self.shrink_confirm_s:
                return None

        self._shrink_candidate = self._shrink_since = None
        self.trigger_gate.last_bound_signature = (rate, plen, rlen)
        return best_a, best_r

    @staticmethod
    def _adaptive_tau(s_t: ClusterState) -> float:
        tpot_est = min(s_t.tpot_slo, 0.012)
        active_ids = {i.instance_id for i in s_t.instances if i.state == "ACTIVE"}
        rem_s = sorted(
            r.remaining_output_tokens * tpot_est
            for r in s_t.inflight_requests
            if r.instance_id in active_ids
        )
        if not rem_s:
            return 0.0
        return round(
            min(
                3.5, max(1.0, rem_s[min(len(rem_s) - 1, int(0.75 * len(rem_s)))] + 0.4)
            ),
            2,
        )

    def plan(
        self, s_t: ClusterState, profiles: LoadedProfiles, signal: TriggerSignal
    ) -> TransitionPlan | None:
        target = self._select_target_layout(s_t, profiles, signal)
        if target is None:
            return None
        t_actor, t_rollout = target
        if self.mode == "stop_the_world":
            return build_stop_the_world_schedule(s_t, t_actor, t_rollout)
        t_exec = ExecutionConfig(t_actor, t_rollout)
        if self.mode == "fixed_tau":
            wave = (
                t_exec.rollout_replicas
                if len(s_t.free_slots) >= t_exec.rollout_gpus
                else self.wave_size
            )
            return build_prewarm_or_rolling_schedule(
                s_t,
                t_actor,
                t_rollout,
                tau=self.fixed_tau,
                wave_size=wave,
                reason=f"fixed_tau_{self.fixed_tau}",
            )

        cur_exec = ExecutionConfig(s_t.actor_backend, s_t.rollout_target_backend)
        _, needed_new = partition_rollout_delta(
            s_t, t_exec.rollout_replicas, t_exec.rollout_tp, t_exec.rollout_pp
        )
        need_new_r = needed_new * t_exec.rollout_tp * t_exec.rollout_pp
        if len(s_t.free_slots) >= need_new_r + max(
            0, t_exec.actor_gpus - len(s_t.actor_slots)
        ):
            return build_prewarm_or_rolling_schedule(
                s_t,
                t_actor,
                t_rollout,
                tau=25.0,
                wave_size=max(1, t_exec.rollout_replicas),
                reason="free_pool_prewarm",
            )
        if t_exec.actor_gpus < len(s_t.actor_slots):
            return build_prewarm_or_rolling_schedule(
                s_t,
                t_actor,
                t_rollout,
                tau=12.0,
                wave_size=max(1, t_exec.rollout_replicas),
                reason="actor_shrink_handover",
            )

        rem_buf = s_t.buffer_capacity - len(s_t.ready_buffer)
        est_borrow_s = (
            s_t.stage_timings["actor_save_s"]
            + s_t.stage_timings["rollout_warm_base_s"]
            + s_t.stage_timings["actor_load_s"]
            + 6.0
        )
        est_inflow = len(s_t.inflight_requests) + signal.arrival_rate * est_borrow_s
        if (
            cur_exec.rollout_tp < t_exec.rollout_tp
            and len(s_t.actor_slots) >= need_new_r
            and est_inflow < 0.85 * rem_buf
        ):
            tau = round(
                min(
                    6.0,
                    max(
                        2.0,
                        (0.85 * rem_buf - est_inflow) / max(0.1, signal.arrival_rate),
                    ),
                ),
                2,
            )
            ym: YieldMode = (
                "step_boundary"
                if len(s_t.ready_buffer) >= s_t.batch_size
                else "immediate_mb"
            )
            return build_actor_lending_schedule(
                s_t,
                t_actor,
                t_rollout,
                tau=tau,
                yield_mode=ym,
                reason="actor_gpu_lending",
            )

        return build_prewarm_or_rolling_schedule(
            s_t,
            t_actor,
            t_rollout,
            tau=self._adaptive_tau(s_t),
            wave_size=1,
            reason="rolling_wave",
        )
