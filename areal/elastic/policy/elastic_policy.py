# SPDX-License-Identifier: Apache-2.0

"""Thin control-plane Trigger + Planner policy (pi_theta^trigger, pi_theta^planner)."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from itertools import count, cycle, islice
from math import ceil

from areal.elastic.layout import ExecutionConfig, parse_actor_parallel
from areal.elastic.modeling.architecture import ModelShape
from areal.elastic.modeling.profiles import LoadedProfiles, actor_config_and_gpus
from areal.elastic.primitives import (
    ArrivalEvent,
    BoundarySnapshot,
    ClusterState,
    CompletionEvent,
    StageStep,
    TransitionPlan,
    TriggerSignal,
    attach_awex_step,
    detach_awex_step,
    partition_rollout_delta,
    validate_transition_plan,
)
from areal.elastic.replay.inputs import Turn


def _tp_sizes(model: ModelShape, node: int) -> list[int]:
    return [
        tp
        for tp in range(1, min(node, model.attention_heads) + 1)
        if model.attention_heads % tp == 0
        and (model.kv_heads % tp == 0 or tp % model.kv_heads == 0)
    ]


def _legal_actor_candidates(s_t: ClusterState, profiles: LoadedProfiles) -> list[str]:
    model = profiles.actor_model.model
    current = parse_actor_parallel(s_t.actor_backend)
    out = [s_t.actor_backend]
    budget, node = s_t.gpu_pool - 1, s_t.gpus_per_node
    tps = _tp_sizes(model, node)
    for pp in range(1, min(budget, model.layers) + 1):
        cfg, _ = actor_config_and_gpus(profiles, f"megatron:p{pp}")
        # DP shards may differ in size; each must supply its pipeline microbatches.
        max_dp = s_t.batch_size // (cfg.ppo_n_minibatches * cfg.minimum_microbatches)
        for tp in tps:
            if model.intermediate_size % tp or model.vocab_size % tp:
                continue
            for cp in range(1, node // tp + 1):
                if node % (tp * cp):
                    continue
                for dp in range(1, min(budget // (tp * cp * pp), max_dp) + 1):
                    if (dp, tp, pp, cp) != current:
                        out.append(f"megatron:d{dp}t{tp}p{pp}c{cp}")
    return out


def _legal_rollout_candidates(
    s_t: ClusterState, profiles: LoadedProfiles, cur_exec: ExecutionConfig
) -> list[tuple[int, int, int]]:
    model = profiles.rollout_model.model
    cur_r = cur_exec.rollout_parallel
    out = [cur_r]
    budget, node = s_t.gpu_pool - 1, s_t.gpus_per_node
    for tp in _tp_sizes(model, node):
        for pp in range(1, min(budget // tp, model.layers) + 1):
            if pp == 1 and node % tp:
                continue
            # Each participating SGLang node hosts the same number of complete TP stages.
            if not any(
                pp % n == 0 and tp * (pp // n) <= min(node, s_t.gpu_pool - start)
                for n, start in enumerate(range(0, s_t.gpu_pool, node), 1)
            ):
                continue
            for reps in range(1, budget // (tp * pp) + 1):
                cand = (reps, tp, pp)
                if cand != cur_r:
                    out.append(cand)
    return out


def _arrivals_in_window(s_t: ClusterState, window_start: float) -> list[ArrivalEvent]:
    return [
        ev
        for ev in s_t.recent_arrivals
        if window_start <= ev.offered_at <= s_t.now + 1e-9
    ]


def _completed_in_window(
    s_t: ClusterState, window_start: float
) -> list[CompletionEvent]:
    return [
        ev
        for ev in s_t.recent_completions
        if window_start <= ev.completed_at <= s_t.now + 1e-9
        and ev.offered_at <= ev.completed_at
        and ev.input_tokens > 0
        and ev.output_tokens > 0
    ]


@dataclass
class WorkloadTrigger:
    """Detect workload shifts once rate and token lengths are observed."""

    lookback_s: float = 30.0
    completion_lookback_s: float = 30.0
    change_threshold: float = 0.15
    last_bound_signature: tuple[float, int, int] | None = None

    def _stable_change(
        self, recent: float, earlier: float, reference: float, *, floor: float
    ) -> bool:
        threshold = self.change_threshold
        scale = max(floor, reference)
        recent_change = (recent - reference) / scale
        earlier_change = (earlier - reference) / scale
        return (
            min(recent_change, earlier_change) >= threshold
            or max(recent_change, earlier_change) <= -threshold
        ) and abs(recent - earlier) / max(floor, earlier) <= threshold

    def observe(self, s_t: ClusterState) -> TriggerSignal | None:
        if s_t.transition_active:
            return None
        window_start = s_t.now - self.lookback_s
        recent_in = _arrivals_in_window(s_t, window_start)
        if len(recent_in) < 3:
            return None
        completion_start = s_t.now - self.completion_lookback_s
        completed = _completed_in_window(s_t, completion_start)
        if not completed:
            return None

        inputs = [ev.input_tokens for ev in recent_in if ev.input_tokens > 0]
        if not inputs:
            inputs = [ev.input_tokens for ev in completed]
        rate = len(recent_in) / self.lookback_s
        rep_in = round(sum(inputs) / len(inputs))
        rep_out = round(sum(ev.output_tokens for ev in completed) / len(completed))

        reason = "initial_workload"
        if self.last_bound_signature is None:
            self.last_bound_signature = (rate, rep_in, rep_out)
        else:
            base_rate, base_in, base_out = self.last_bound_signature
            earlier_start = window_start - self.lookback_s
            earlier_rate = (
                sum(
                    earlier_start <= ev.offered_at < window_start
                    for ev in s_t.recent_arrivals
                )
                / self.lookback_s
            )
            rate_changed = earlier_start >= 0 and self._stable_change(
                rate, earlier_rate, base_rate, floor=0.05
            )
            input_changed = (
                abs(rep_in - base_in) / max(1, base_in) >= self.change_threshold
            )
            earlier_completion_start = completion_start - self.completion_lookback_s
            earlier_outputs = [
                ev.output_tokens
                for ev in _completed_in_window(s_t, earlier_completion_start)
                if ev.completed_at < completion_start
            ]
            output_changed = (
                earlier_completion_start >= 0
                and bool(earlier_outputs)
                and self._stable_change(
                    rep_out,
                    round(sum(earlier_outputs) / len(earlier_outputs)),
                    base_out,
                    floor=1.0,
                )
            )
            if not (rate_changed or input_changed or output_changed):
                return None
            reason = "workload_shift"
            self.last_bound_signature = (
                (earlier_rate + rate) / 2 if rate_changed else base_rate,
                rep_in if input_changed else base_in,
                rep_out if output_changed else base_out,
            )

        return TriggerSignal(
            reason, rate, rep_in, rep_out, s_t.waiting_count, len(s_t.ready_buffer)
        )


@dataclass
class ElasticPolicy:
    """Paired Trigger + Planner policy using budgeted 300s ReplaySimulator binary search."""

    sim_horizon_s: float = 300.0
    sim_budget: int = 16
    drain_tau_s: float = 0.0
    mode: str = "adaptive"
    trigger_gate: WorkloadTrigger = field(default_factory=WorkloadTrigger)

    def trigger(self, s_t: ClusterState) -> TriggerSignal | None:
        return self.trigger_gate.observe(s_t)

    def _build_plan_for_target(
        self, s_t: ClusterState, t_actor: str, t_rollout: str, arrival_rate: float
    ) -> TransitionPlan:
        """Release or launch workers, then attach AWEX to the target layout."""
        del arrival_rate
        t_exec = ExecutionConfig(t_actor, t_rollout)
        t_reps, t_tp, t_pp = t_exec.rollout_parallel
        _, a_tp, _, a_cp = t_exec.actor_parallel
        retire_ids, needed_new = partition_rollout_delta(s_t, t_reps, t_tp, t_pp)
        actor_changed = t_actor != s_t.actor_backend or s_t.actor_state == "OFFLINE"
        detach_first = s_t.awex_state == "BOUND" and (actor_changed or bool(retire_ids))
        tau = self.drain_tau_s

        stages: list[StageStep] = []
        if detach_first:
            stages.append(detach_awex_step())
        if actor_changed and s_t.actor_state != "OFFLINE":
            stages.append(
                StageStep(
                    "release_actor",
                    lambda p: (p.release_actor("step_boundary"), None)[1],
                    waits_actor_offline=True,
                    barrier=True,
                )
            )
        if retire_ids:
            rids = tuple(retire_ids)
            stages.append(
                StageStep(
                    f"release_rollout {list(rids)}",
                    lambda p, ids=rids: (
                        [p.release_rollout(rid, tau=tau) for rid in ids],
                        None,
                    )[1],
                    waits_retire_ids=rids,
                    barrier=True,
                )
            )
        if actor_changed:
            stages.append(
                StageStep(
                    f"launch_actor({t_actor})",
                    lambda p, ab=t_actor: (p.launch_actor(ab), None)[1],
                    required_free_gpus=t_exec.actor_gpus,
                    intra_node_width=a_tp * a_cp,
                    requires_actor_offline=True,
                    waits_actor_ready=True,
                    barrier=needed_new == 0,
                )
            )
        if needed_new > 0:
            stages.append(
                StageStep(
                    f"launch_rollout x{needed_new} (tp={t_tp}, pp={t_pp})",
                    lambda p, c=needed_new: tuple(
                        p.launch_rollout(t_tp, t_pp) for _ in range(c)
                    ),
                    required_free_gpus=needed_new * t_tp * t_pp,
                    intra_node_width=t_tp,
                )
            )
        if actor_changed or retire_ids or needed_new:
            if s_t.awex_state == "BOUND" and not detach_first:
                stages.append(detach_awex_step())
            stages.append(attach_awex_step())

        return TransitionPlan(
            t_actor, t_rollout, tuple(stages), reason="translate_primitives"
        )

    def _simulate_plan(
        self,
        s_t: ClusterState,
        profiles: LoadedProfiles,
        episodes: list[dict],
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
        rate = signal.arrival_rate
        cur_exec = ExecutionConfig(s_t.actor_backend, s_t.rollout_target_backend)

        observed = sorted(
            _completed_in_window(
                s_t, s_t.now - self.trigger_gate.completion_lookback_s
            ),
            key=lambda ev: ev.offered_at,
        )
        if not observed:
            raise ValueError("Planner replay requires observed completed requests")
        batch = tuple(
            (Turn(ev.input_tokens, ev.output_tokens),)
            for ev in islice(cycle(observed), s_t.batch_size)
        )
        actors = []
        for a_str in _legal_actor_candidates(s_t, profiles):
            cfg, gpus = actor_config_and_gpus(profiles, a_str)
            if not profiles.actor_model.estimate_batch(cfg, batch).infeasible:
                actors.append((a_str, gpus))

        # Group feasible (actor, rollout) candidates by total GPU count.
        by_gpus: dict[int, list[tuple[str, str]]] = {}
        rollouts = [
            (
                s_t.rollout_target_backend
                if (reps, tp, pp) == cur_exec.rollout_parallel
                else f"sglang:d{reps}t{tp}p{pp}",
                reps * tp * pp,
            )
            for reps, tp, pp in _legal_rollout_candidates(s_t, profiles, cur_exec)
        ]
        for a_str, a_gpus in actors:
            for r_str, r_gpus in rollouts:
                total_g = a_gpus + r_gpus
                if total_g <= s_t.gpu_pool:
                    by_gpus.setdefault(total_g, []).append((a_str, r_str))
        if not by_gpus:
            return None

        snapshot = BoundarySnapshot.from_cluster_state(s_t)
        occupied = {c.episode_id for c in snapshot.inflight_calls} | {
            b.episode_id for b in snapshot.ready_buffer
        }
        ids = (f"plan-{i}" for i in count())
        fresh_ids = (eid for eid in ids if eid not in occupied)
        period = self.trigger_gate.lookback_s
        window_start = s_t.now - period
        arrivals = _arrivals_in_window(s_t, window_start)
        if not arrivals:
            raise ValueError("Planner replay requires observed arrivals")
        arrival_offsets = sorted(
            (ev.offered_at - window_start) % period for ev in arrivals
        )
        length_samples = cycle(observed)

        episodes = []
        for repeat in range(ceil(self.sim_horizon_s / period)):
            for arrival_offset in arrival_offsets:
                offset = repeat * period + arrival_offset
                if offset >= self.sim_horizon_s:
                    break
                ev = next(length_samples)
                episodes.append(
                    {
                        "episode_id": next(fresh_ids),
                        "phase": "plan",
                        "available_at": s_t.now + offset,
                        "input_tokens": ev.input_tokens,
                        "output_tokens": ev.output_tokens,
                    }
                )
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
        # Budget 1: evaluate current layout (stay) as baseline
        best_score = self._simulate_plan(s_t, profiles, episodes, spec, snapshot, None)
        best_plan: TransitionPlan | None = None
        budget_left = max(0, self.sim_budget - 1)
        rng = random.Random(0)
        tried = {(s_t.actor_backend, s_t.rollout_target_backend)}

        def eval_level(g: int) -> float | None:
            nonlocal best_score, best_plan, budget_left
            pool = [c for c in by_gpus[g] if c not in tried]
            if not pool or budget_left <= 0:
                return None
            a_str, r_str = rng.choice(pool)
            tried.add((a_str, r_str))
            budget_left -= 1
            try:
                cand_plan = self._build_plan_for_target(s_t, a_str, r_str, rate)
                score = self._simulate_plan(
                    s_t, profiles, episodes, spec, snapshot, cand_plan
                )
            except ValueError:
                return -1.0
            if score > best_score:
                best_score = score
                best_plan = cand_plan
            return score

        # 3-stage budgeted search (1 baseline + 5 coarse + 4 refine + 6 local):
        gpu_levels = sorted(by_gpus.keys())
        n_lvl = len(gpu_levels)
        level_best: dict[int, float] = {}

        def probe_idx(idx: int) -> float | None:
            g = gpu_levels[idx]
            sc = eval_level(g)
            if sc is not None and sc >= 0.0:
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
                if budget_left <= 0:
                    break
                sc = probe_idx(peak_idx)
                if sc is None or sc < 0.0:
                    break

        # Stage 3 (local): spend remaining budget sampling at best GPU count and its neighbors
        if level_best and budget_left > 0:
            best_idx = max(level_best, key=lambda k: level_best[k])
            local_ring = [
                i for i in (best_idx, best_idx - 1, best_idx + 1) if 0 <= i < n_lvl
            ]
            cursor = 0
            empty_levels = 0
            while budget_left > 0 and empty_levels < len(local_ring):
                idx = local_ring[cursor % len(local_ring)]
                cursor += 1
                if probe_idx(idx) is None:
                    empty_levels += 1
                else:
                    empty_levels = 0

        return best_plan
