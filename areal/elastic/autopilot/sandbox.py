# SPDX-License-Identifier: Apache-2.0

"""Isomorphic Multi-Window Sandbox Replay Verifier and Non-Degradation Guardrail.

Compiles a candidate ``PolicyBundle`` (``router_policy.py`` + ``elastic_policy.py``),
evaluates it in parallel on the recent rolling window ``(s_t0, E_[t0, t1])`` and
historical anchor regression windows, and enforces the strict guardrail:
  - J(candidate) < J(current) - min_j_improvement on the recent window
  - Zero Serving SLO or Training retention degradation on the recent window
  - Zero regression on historical anchor windows
"""

from __future__ import annotations

import sys
import types
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from areal.elastic.modeling.profiles import LoadedProfiles
from areal.elastic.primitives import InferenceState, RequestRoutingQuery
from areal.elastic.replay.simulator import ReplaySimulator

from .experience_pool import PolicyBundle
from .telemetry import ReplayWindow


@dataclass(frozen=True)
class CompiledPolicyBundle:
    """In-memory instantiated factory for ``(router_fn, ElasticPolicy())``."""

    bundle: PolicyBundle
    router_fn: Callable[[RequestRoutingQuery, InferenceState], int | None]
    elastic_policy_cls: type[Any]

    def instantiate(self) -> tuple[Callable, Any]:
        return self.router_fn, self.elastic_policy_cls()


def compile_policy_bundle(bundle: PolicyBundle) -> CompiledPolicyBundle:
    """Compile and validate a ``PolicyBundle`` in isolated synthetic modules."""
    safe_tag = bundle.bundle_id.replace("-", "_")
    r_name = f"_autopilot_router_{safe_tag}"
    e_name = f"_autopilot_elastic_{safe_tag}"

    router_mod = types.ModuleType(r_name)
    elastic_mod = types.ModuleType(e_name)
    sys.modules[r_name] = router_mod
    sys.modules[e_name] = elastic_mod
    try:
        router_code = compile(
            bundle.router_source, f"router_policy[{bundle.bundle_id}].py", "exec"
        )
        exec(router_code, router_mod.__dict__)
        router_fn = getattr(router_mod, "route", None)
        if not callable(router_fn):
            raise ValueError(
                "router_policy.py must define a callable route(query, s_inf)"
            )

        elastic_code = compile(
            bundle.elastic_source, f"elastic_policy[{bundle.bundle_id}].py", "exec"
        )
        exec(elastic_code, elastic_mod.__dict__)
        policy_cls = getattr(elastic_mod, "ElasticPolicy", None)
        if not isinstance(policy_cls, type):
            raise ValueError("elastic_policy.py must define class ElasticPolicy")
        inst = policy_cls()
        if not callable(getattr(inst, "trigger", None)) or not callable(
            getattr(inst, "plan", None)
        ):
            raise ValueError(
                "ElasticPolicy instance must expose callable trigger(s_t) and plan(s_t, profiles, signal)"
            )
    finally:
        sys.modules.pop(r_name, None)
        sys.modules.pop(e_name, None)
    return CompiledPolicyBundle(
        bundle=bundle, router_fn=router_fn, elastic_policy_cls=policy_cls
    )


@dataclass(frozen=True)
class GuardrailVerdict:
    """Detailed evaluation outcome of one candidate ``PolicyBundle``."""

    bundle: PolicyBundle
    passed: bool
    delta_j: float
    recent_summary: dict[str, Any]
    baseline_summary: dict[str, Any]
    anchor_deltas: dict[str, float]
    rejection_reason: str = ""
    compiled: CompiledPolicyBundle | None = None


class SandboxVerifier:
    """Parallel multi-window replay evaluator over ``ReplaySimulator``."""

    def __init__(
        self,
        spec: dict[str, Any],
        profiles: LoadedProfiles,
        u0_map: dict[tuple[int, int], float],
        *,
        min_j_improvement: float = 10.0,
        anchor_j_tolerance_ratio: float = 0.05,
        slo_tolerance_pct: float = 0.0,
        retention_tolerance_pct: float = 0.0,
        max_workers: int = 4,
    ) -> None:
        self.spec = spec
        self.profiles = profiles
        self.u0_map = u0_map
        self.min_j_improvement = min_j_improvement
        self.anchor_j_tolerance_ratio = anchor_j_tolerance_ratio
        self.slo_tolerance_pct = slo_tolerance_pct
        self.retention_tolerance_pct = retention_tolerance_pct
        self.max_workers = max(1, max_workers)

    def replay_window(
        self, compiled: CompiledPolicyBundle, window: ReplayWindow
    ) -> dict[str, Any]:
        router_fn, elastic_policy = compiled.instantiate()
        sim = ReplaySimulator(
            spec=self.spec,
            episodes=list(window.episodes),
            profiles=self.profiles,
            u0_map=self.u0_map,
            router_fn=router_fn,
            elastic_policy=elastic_policy,
            snapshot=window.snapshot,
        )
        # Run with until_time=None so all arrivals admitted in [t0, t1] drain to completion,
        # preventing candidates from masking service blackout or backlog behind window cutoff!
        return sim.run(until_time=None)

    def evaluate_candidate(
        self,
        candidate_bundle: PolicyBundle,
        *,
        baseline_compiled: CompiledPolicyBundle,
        recent_window: ReplayWindow,
        baseline_recent_summary: dict[str, Any] | None = None,
        anchors: tuple[ReplayWindow, ...] = (),
        baseline_anchor_summaries: dict[str, dict[str, Any]] | None = None,
    ) -> GuardrailVerdict:
        try:
            compiled = compile_policy_bundle(candidate_bundle)
        except Exception as exc:
            return GuardrailVerdict(
                bundle=candidate_bundle,
                passed=False,
                delta_j=0.0,
                recent_summary={},
                baseline_summary=baseline_recent_summary or {},
                anchor_deltas={},
                rejection_reason=f"compile_error: {type(exc).__name__}: {exc}",
            )

        base_recent = (
            baseline_recent_summary
            if baseline_recent_summary is not None
            else self.replay_window(baseline_compiled, recent_window)
        )
        try:
            cand_recent = self.replay_window(compiled, recent_window)
        except Exception as exc:
            return GuardrailVerdict(
                bundle=candidate_bundle,
                passed=False,
                delta_j=0.0,
                recent_summary={},
                baseline_summary=base_recent,
                anchor_deltas={},
                rejection_reason=f"runtime_replay_error: {type(exc).__name__}: {exc}",
            )

        base_j = float(base_recent["j_total_gpu_s"])
        cand_j = float(cand_recent["j_total_gpu_s"])
        delta_j = round(cand_j - base_j, 2)

        reasons: list[str] = []
        if (
            float(cand_recent["diagnostics"]["blackout_seconds"])
            > float(base_recent["diagnostics"]["blackout_seconds"]) + 1e-6
        ):
            reasons.append(
                f"introduced service blackout ({cand_recent['diagnostics']['blackout_seconds']}s)"
            )
        if (
            float(cand_recent["serving_slo_pct"]) + self.slo_tolerance_pct
            < float(base_recent["serving_slo_pct"]) - 1e-6
        ):
            reasons.append(
                f"serving SLO degraded ({base_recent['serving_slo_pct']:.2f}% -> {cand_recent['serving_slo_pct']:.2f}%)"
            )
        if (
            float(cand_recent["training_retention_pct"]) + self.retention_tolerance_pct
            < float(base_recent["training_retention_pct"]) - 1e-6
        ):
            reasons.append(
                f"training retention degraded ({base_recent['training_retention_pct']:.2f}% -> {cand_recent['training_retention_pct']:.2f}%)"
            )
        if cand_j > base_j - self.min_j_improvement:
            reasons.append(
                f"insufficient J improvement (base_J={base_j:.1f}, cand_J={cand_j:.1f}, delta_J={delta_j:+.1f}, need <= -{self.min_j_improvement:.1f})"
            )

        anchor_deltas: dict[str, float] = {}
        anchor_j_surplus = 0.0
        if not reasons and anchors:
            for aw in anchors:
                b_sum = (
                    baseline_anchor_summaries[aw.window_id]
                    if baseline_anchor_summaries
                    and aw.window_id in baseline_anchor_summaries
                    else self.replay_window(baseline_compiled, aw)
                )
                try:
                    c_sum = self.replay_window(compiled, aw)
                except Exception as exc:
                    reasons.append(
                        f"anchor[{aw.window_id}] runtime_error: {type(exc).__name__}: {exc}"
                    )
                    break
                bj = float(b_sum["j_total_gpu_s"])
                cj = float(c_sum["j_total_gpu_s"])
                adj = round(cj - bj, 2)
                anchor_deltas[aw.window_id] = adj
                anchor_j_surplus += adj
                if (
                    float(c_sum["diagnostics"]["blackout_seconds"])
                    > float(b_sum["diagnostics"]["blackout_seconds"]) + 1e-6
                ):
                    reasons.append(
                        f"anchor[{aw.window_id}] introduced blackout ({c_sum['diagnostics']['blackout_seconds']}s)"
                    )
                elif (
                    float(c_sum["serving_slo_pct"]) + self.slo_tolerance_pct
                    < float(b_sum["serving_slo_pct"]) - 1e-6
                ):
                    reasons.append(
                        f"anchor[{aw.window_id}] SLO regression ({b_sum['serving_slo_pct']:.2f}% -> {c_sum['serving_slo_pct']:.2f}%)"
                    )
                elif (
                    float(c_sum["training_retention_pct"])
                    + self.retention_tolerance_pct
                    < float(b_sum["training_retention_pct"]) - 1e-6
                ):
                    reasons.append(
                        f"anchor[{aw.window_id}] retention regression ({b_sum['training_retention_pct']:.2f}% -> {c_sum['training_retention_pct']:.2f}%)"
                    )
                elif cj > bj * (1.0 + self.anchor_j_tolerance_ratio) + 15.0 and (
                    delta_j + anchor_j_surplus > -self.min_j_improvement
                ):
                    reasons.append(
                        f"anchor[{aw.window_id}] J regression (base={bj:.1f} -> cand={cj:.1f}) outweighs recent gain"
                    )

        passed = len(reasons) == 0
        return GuardrailVerdict(
            bundle=candidate_bundle,
            passed=passed,
            delta_j=delta_j,
            recent_summary=cand_recent,
            baseline_summary=base_recent,
            anchor_deltas=anchor_deltas,
            rejection_reason="; ".join(reasons),
            compiled=compiled if passed else None,
        )

    def evaluate_batch(
        self,
        candidates: list[PolicyBundle],
        *,
        baseline_compiled: CompiledPolicyBundle,
        recent_window: ReplayWindow,
        baseline_recent_summary: dict[str, Any] | None = None,
        anchors: tuple[ReplayWindow, ...] = (),
    ) -> tuple[dict[str, Any], list[GuardrailVerdict]]:
        """Evaluate multiple candidates in parallel and return ``(baseline_summary, verdicts)``."""
        base_recent = (
            baseline_recent_summary
            if baseline_recent_summary is not None
            else self.replay_window(baseline_compiled, recent_window)
        )
        base_anchors = {
            aw.window_id: self.replay_window(baseline_compiled, aw) for aw in anchors
        }
        if not candidates:
            return base_recent, []
        if len(candidates) == 1 or self.max_workers == 1:
            verdicts = [
                self.evaluate_candidate(
                    c,
                    baseline_compiled=baseline_compiled,
                    recent_window=recent_window,
                    baseline_recent_summary=base_recent,
                    anchors=anchors,
                    baseline_anchor_summaries=base_anchors,
                )
                for c in candidates
            ]
            return base_recent, verdicts

        with ThreadPoolExecutor(
            max_workers=min(self.max_workers, len(candidates))
        ) as pool:
            futs = [
                pool.submit(
                    self.evaluate_candidate,
                    c,
                    baseline_compiled=baseline_compiled,
                    recent_window=recent_window,
                    baseline_recent_summary=base_recent,
                    anchors=anchors,
                    baseline_anchor_summaries=base_anchors,
                )
                for c in candidates
            ]
            verdicts = [f.result() for f in futs]
        return base_recent, verdicts
