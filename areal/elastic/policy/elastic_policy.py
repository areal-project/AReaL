# SPDX-License-Identifier: Apache-2.0

"""Thin control-plane Trigger + Planner policy (pi_theta^trigger, pi_theta^planner)."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from areal.elastic.modeling.profiles import LoadedProfiles
from areal.elastic.modeling.workload import ExecutionConfig
from areal.elastic.primitives import (
    BoundarySnapshot,
    ClusterState,
    SnapshotReplica,
    StageStep,
    TransitionPlan,
    TriggerSignal,
    partition_rollout_delta,
    validate_transition_plan,
)


def _pow2_up_to(limit: int) -> tuple[int, ...]:
    vals: list[int] = []
    v = 1
    while v <= limit:
        vals.append(v)
        v *= 2
    return tuple(vals)


def _legal_actor_candidates(s_t: ClusterState, profiles: LoadedProfiles) -> list[str]:
    model = profiles.actor_model.model
    out: list[str] = [s_t.actor_backend]
    seen = {s_t.actor_backend}
    max_a = max(1, s_t.gpu_pool - 1)
    for tp in _pow2_up_to(min(s_t.gpus_per_node, model.kv_heads)):
        if model.kv_heads % tp:
            continue
        for cp in _pow2_up_to(s_t.gpus_per_node // tp):
            for pp in _pow2_up_to(min(max_a // (tp * cp), model.layers)):
                if model.layers % pp:
                    continue
                for dp in _pow2_up_to(min(max_a // (tp * cp * pp), s_t.batch_size)):
                    if s_t.batch_size % dp:
                        continue
                    spec = f"megatron:d{dp}t{tp}p{pp}c{cp}"
                    if spec not in seen:
                        seen.add(spec)
                        out.append(spec)
    return out


def _legal_rollout_candidates(
    s_t: ClusterState, profiles: LoadedProfiles, cur_exec: ExecutionConfig
) -> list[tuple[int, int, int]]:
    model = profiles.rollout_model.model
    cur_r = (cur_exec.rollout_replicas, cur_exec.rollout_tp, cur_exec.rollout_pp)
    out: list[tuple[int, int, int]] = [cur_r]
    seen = {cur_r}
    max_r = max(1, s_t.gpu_pool - 1)
    for tp in _pow2_up_to(min(s_t.gpus_per_node, model.kv_heads)):
        if model.kv_heads % tp:
            continue
        for pp in _pow2_up_to(min(max_r // tp, model.layers)):
            if model.layers % pp:
                continue
            for reps in range(1, max_r // (tp * pp) + 1):
                cand = (reps, tp, pp)
                if cand not in seen:
                    seen.add(cand)
                    out.append(cand)
    return out


@dataclass
class WorkloadTrigger:
    """O(1) gate filtering short spikes and detecting rate/shape shifts or backlog."""

    lookback_s: float = 10.0
    completion_lookback_s: float = 30.0
    change_threshold: float = 0.15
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
        rep_in = max(
            1, int(round(sum(ev.input_tokens for ev in recent_in) / len(recent_in)))
        )

        recent_out = [
            ev
            for ev in s_t.recent_completions
            if s_t.now - self.completion_lookback_s <= ev.completed_at <= s_t.now + 1e-9
        ]
        rep_out = (
            max(
                1,
                int(
                    round(sum(ev.output_tokens for ev in recent_out) / len(recent_out))
                ),
            )
            if recent_out
            else 768
        )

        if s_t.waiting_count > 0 or self.last_bound_signature is None:
            return TriggerSignal(
                "backlog_or_init",
                rate,
                rep_in,
                rep_out,
                s_t.waiting_count,
                len(s_t.ready_buffer),
            )
        base_rate, base_in, base_out = self.last_bound_signature
        if (
            abs(rate - base_rate) / max(0.05, base_rate) >= self.change_threshold
            or abs(rep_in - base_in) / max(1, base_in) >= self.change_threshold
            or abs(rep_out - base_out) / max(1, base_out) >= self.change_threshold
        ):
            return TriggerSignal(
                "workload_shift",
                rate,
                rep_in,
                rep_out,
                s_t.waiting_count,
                len(s_t.ready_buffer),
            )
        return None


@dataclass
class ElasticPolicy:
    """Paired Trigger + Planner policy using budgeted 300s ReplaySimulator binary search."""

    shrink_confirm_s: float = 25.0
    sim_horizon_s: float = 300.0
    sim_budget: int = 16
    drain_tau_s: float = 2.5
    mode: str = "adaptive"
    trigger_gate: WorkloadTrigger = field(default_factory=WorkloadTrigger)
    _shrink_candidate: tuple[str, str] | None = None
    _shrink_since: float | None = None

    def trigger(self, s_t: ClusterState) -> TriggerSignal | None:
        return self.trigger_gate.observe(s_t)

    def _build_plan_for_target(
        self, s_t: ClusterState, t_actor: str, t_rollout: str, arrival_rate: float
    ) -> TransitionPlan:
        """Translate (cur -> target) into 4 steps: Detach -> Release -> Allocate -> Rebind."""
        del arrival_rate
        t_exec = ExecutionConfig(t_actor, t_rollout)
        t_reps, t_tp, t_pp = t_exec.rollout_parallel
        _, a_tp, _, a_cp = t_exec.actor_parallel
        retire_ids, needed_new = partition_rollout_delta(s_t, t_reps, t_tp, t_pp)
        actor_changed = t_actor != s_t.actor_backend or s_t.actor_state == "OFFLINE"
        tau = self.drain_tau_s

        stages: list[StageStep] = []
        if actor_changed or retire_ids:
            stages.append(
                StageStep(
                    "detach_awex", lambda p: (p.detach_awex(), None)[1], barrier=False
                )
            )
        if actor_changed and s_t.actor_state != "OFFLINE":
            stages.append(
                StageStep(
                    "suspend_actor",
                    lambda p: (p.suspend_actor("step_boundary"), None)[1],
                    waits_actor_offline=True,
                    barrier=True,
                )
            )
        if retire_ids:
            rids = tuple(retire_ids)
            stages.append(
                StageStep(
                    f"remove_rollout {list(rids)}",
                    lambda p, ids=rids: (
                        [p.remove_rollout(rid, tau=tau) for rid in ids],
                        None,
                    )[1],
                    waits_retire_ids=rids,
                    barrier=True,
                )
            )
        if actor_changed:
            stages.append(
                StageStep(
                    f"restore_actor({t_actor})",
                    lambda p, ab=t_actor: (p.restore_actor(ab), None)[1],
                    required_free_gpus=t_exec.actor_gpus,
                    intra_node_width=a_tp * a_cp,
                    requires_actor_offline=True,
                    waits_actor_ready=True,
                    barrier=False,
                )
            )
        if needed_new > 0:
            stages.append(
                StageStep(
                    f"add_rollout x{needed_new} (tp={t_tp}, pp={t_pp})",
                    lambda p, c=needed_new: tuple(
                        p.add_rollout(t_tp, t_pp) for _ in range(c)
                    ),
                    required_free_gpus=needed_new * t_tp * t_pp,
                    intra_node_width=t_tp,
                    barrier=False,
                )
            )
        stages.append(
            StageStep(
                "rebind_awex",
                lambda p: (p.rebind_awex(), None)[1],
                waits_rebind=True,
                barrier=True,
            )
        )

        return TransitionPlan(
            t_actor, t_rollout, tuple(stages), reason="translate_primitives"
        )

    def _simulate_plan(
        self,
        s_t: ClusterState,
        profiles: LoadedProfiles,
        episodes: list[dict],
        u0_map: dict[tuple[int, int], float],
        spec: dict,
        snapshot: BoundarySnapshot,
        plan: TransitionPlan | None,
    ) -> float:
        from areal.elastic.policy.router_policy import route
        from areal.elastic.replay.simulator import ReplaySimulator

        sim = ReplaySimulator(
            spec=spec,
            episodes=episodes,
            profiles=profiles,
            u0_map=u0_map,
            router_fn=route,
            snapshot=snapshot,
        )
        if plan is not None:
            validate_transition_plan(plan, s_t.gpu_pool, s_t.gpus_per_node)
            sim.submit_plan(plan)
        summary = sim.run(until_time=s_t.now + self.sim_horizon_s)
        return float(summary["goodput_per_gpu_h"])

    def plan(
        self, s_t: ClusterState, profiles: LoadedProfiles, signal: TriggerSignal
    ) -> TransitionPlan | None:
        rate, plen, rlen = (
            signal.arrival_rate,
            signal.rep_input_tokens,
            signal.rep_output_tokens,
        )
        cur_exec = ExecutionConfig(s_t.actor_backend, s_t.rollout_target_backend)
        cur_gpus = cur_exec.actor_gpus + cur_exec.rollout_gpus

        # Group all legal (actor, rollout) candidates by total GPU count
        by_gpus: dict[int, list[tuple[str, str]]] = {}
        actors = [
            (a_str, ExecutionConfig(a_str, "sglang:d1t1p1").actor_gpus)
            for a_str in _legal_actor_candidates(s_t, profiles)
        ]
        rollouts = [
            (f"sglang:d{reps}t{tp}p{pp}", reps * tp * pp)
            for reps, tp, pp in _legal_rollout_candidates(s_t, profiles, cur_exec)
        ]
        for a_str, a_gpus in actors:
            for r_str, r_gpus in rollouts:
                total_g = a_gpus + r_gpus
                if total_g <= s_t.gpu_pool:
                    by_gpus.setdefault(total_g, []).append((a_str, r_str))
        if not by_gpus:
            return None

        # Build shared 300s synthetic arrival stream & starting snapshot
        eff_rate = max(0.05, rate)
        n_eps = max(16, min(600, int(round(eff_rate * self.sim_horizon_s))))
        dt = self.sim_horizon_s / n_eps
        episodes = [
            {
                "episode_id": f"plan-{i}",
                "phase": "plan",
                "available_at": s_t.now + (i + 0.5) * dt,
                "input_tokens": plen,
                "output_tokens": rlen,
            }
            for i in range(n_eps)
        ]
        u0_map = {(plen, rlen): 1.0}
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
        snapshot = BoundarySnapshot(
            t0=s_t.now,
            actor_backend=s_t.actor_backend,
            actor_state="IDLE",
            actor_version=s_t.actor_version,
            actor_slots=s_t.actor_slots,
            awex_state=s_t.awex_state,
            rollout_target_backend=s_t.rollout_target_backend,
            replicas=tuple(
                SnapshotReplica(
                    i.instance_id, i.tp, i.pp, i.slots, s_t.actor_version, i.state
                )
                for i in s_t.instances
            ),
            ready_buffer=s_t.ready_buffer,
        )

        # Budget 1: evaluate current layout (stay) as baseline
        best_score = self._simulate_plan(
            s_t, profiles, episodes, u0_map, spec, snapshot, None
        )
        best_target = (s_t.actor_backend, s_t.rollout_target_backend)
        best_g = cur_gpus
        best_plan: TransitionPlan | None = None
        budget_left = max(0, self.sim_budget - 1)
        rng = random.Random(int(s_t.now * 100))
        tried: set[tuple[str, str]] = {best_target}

        def eval_level(g: int) -> float:
            nonlocal best_score, best_target, best_g, best_plan, budget_left
            pool = [c for c in by_gpus[g] if c not in tried]
            if not pool or budget_left <= 0:
                return -1.0
            a_str, r_str = rng.choice(pool)
            tried.add((a_str, r_str))
            budget_left -= 1
            try:
                cand_plan = self._build_plan_for_target(s_t, a_str, r_str, rate)
                score = self._simulate_plan(
                    s_t, profiles, episodes, u0_map, spec, snapshot, cand_plan
                )
            except ValueError:
                return -1.0
            if score > best_score:
                best_score = score
                best_target = (a_str, r_str)
                best_g = g
                best_plan = cand_plan
            return score

        # 3-stage budgeted search (1 baseline + 5 coarse + 4 refine + 6 local):
        gpu_levels = sorted(by_gpus.keys())
        n_lvl = len(gpu_levels)
        level_best: dict[int, float] = {}

        def probe_idx(idx: int) -> float:
            g = gpu_levels[idx]
            sc = eval_level(g)
            if sc >= 0.0:
                level_best[idx] = max(level_best.get(idx, -1.0), sc)
            return sc

        # Stage 1 (coarse): up to 5 evenly spaced GPU-count anchors
        if n_lvl <= 5:
            anchors = list(range(n_lvl))
        else:
            anchors = sorted({round(i * (n_lvl - 1) / 4.0) for i in range(5)})
        for idx in anchors:
            if budget_left <= 0:
                break
            probe_idx(idx)

        # Stage 2 (refine): midpoints on left/right of best anchor + 2 extra samples at peak
        if level_best and budget_left > 0:
            peak_idx = max(level_best, key=lambda k: level_best[k])
            pos = anchors.index(peak_idx) if peak_idx in anchors else 0
            mids: list[int] = []
            if pos > 0:
                m_left = (anchors[pos - 1] + peak_idx) // 2
                if m_left != peak_idx:
                    mids.append(m_left)
            if pos + 1 < len(anchors):
                m_right = (peak_idx + anchors[pos + 1]) // 2
                if m_right != peak_idx:
                    mids.append(m_right)
            for idx in mids:
                if budget_left <= 0:
                    break
                probe_idx(idx)
            for _ in range(2):
                if budget_left <= 0 or probe_idx(peak_idx) < 0.0:
                    break

        # Stage 3 (local): spend remaining budget sampling at best GPU count and its neighbors
        if level_best and budget_left > 0:
            best_idx = max(level_best, key=lambda k: level_best[k])
            local_ring = [
                i for i in (best_idx, best_idx - 1, best_idx + 1) if 0 <= i < n_lvl
            ]
            cursor = 0
            stalled = 0
            while budget_left > 0 and stalled < len(local_ring):
                idx = local_ring[cursor % len(local_ring)]
                cursor += 1
                if probe_idx(idx) < 0.0:
                    stalled += 1
                else:
                    stalled = 0

        if best_plan is None or best_target == (
            s_t.actor_backend,
            s_t.rollout_target_backend,
        ):
            self._shrink_candidate = self._shrink_since = None
            self.trigger_gate.last_bound_signature = (rate, plen, rlen)
            return None

        if best_g < cur_gpus and s_t.waiting_count == 0:
            if self._shrink_candidate != best_target:
                self._shrink_candidate, self._shrink_since = best_target, s_t.now
                return None
            if s_t.now - (self._shrink_since or s_t.now) < self.shrink_confirm_s:
                return None

        self._shrink_candidate = self._shrink_since = None
        self.trigger_gate.last_bound_signature = (rate, plen, rlen)
        return best_plan
