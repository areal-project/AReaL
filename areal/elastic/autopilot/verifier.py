# SPDX-License-Identifier: Apache-2.0

"""Isomorphic Multi-Window Sandbox Replay Verifier and Non-Degradation Guardrail.

Compiles a candidate ``PolicyBundle`` (``router_policy.py`` + ``elastic_policy.py``),
evaluates it in parallel on the recent rolling window ``(s_t0, E_[t0, t1])`` and
historical anchor regression windows, and enforces the unified-objective guardrail:
  - J(candidate) < J(current) - min_j_improvement on the recent window
  - Net J non-regression across historical anchor windows
"""

from __future__ import annotations

import ast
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
from .trigger import ReplayWindow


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

        filename = f"elastic_policy[{bundle.bundle_id}].py"
        elastic_tree = ast.parse(bundle.elastic_source, filename=filename)
        for node in ast.walk(elastic_tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr
                in {
                    "add_rollout",
                    "remove_rollout",
                    "suspend_actor",
                    "restore_actor",
                    "bind_awex",
                    "rebind_awex",
                }
            ) or (
                isinstance(node, ast.keyword)
                and node.arg in {"waits_bind", "waits_rebind"}
            ):
                raise ValueError(
                    "Policy uses the old ElasticPrimitives API. Use launch/release "
                    "for Actor and Rollout, and explicit detach_awex/attach_awex "
                    "stages with waits_attach=True on the attach stage."
                )
        elastic_code = compile(elastic_tree, filename, "exec")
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
    delta_goodput: float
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
        *,
        min_goodput_improvement: float = 0.5,
        anchor_tolerance_ratio: float = 0.05,
        max_workers: int = 4,
    ) -> None:
        self.spec = spec
        self.profiles = profiles
        self.min_goodput_improvement = min_goodput_improvement
        self.anchor_tolerance_ratio = anchor_tolerance_ratio
        self.max_workers = max(1, max_workers)

    def replay_window(
        self, compiled: CompiledPolicyBundle, window: ReplayWindow
    ) -> dict[str, Any]:
        router_fn, elastic_policy = compiled.instantiate()
        sim = ReplaySimulator(
            spec=self.spec,
            episodes=list(window.episodes),
            profiles=self.profiles,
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
                delta_goodput=0.0,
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
                delta_goodput=0.0,
                recent_summary={},
                baseline_summary=base_recent,
                anchor_deltas={},
                rejection_reason=f"runtime_replay_error: {type(exc).__name__}: {exc}",
            )

        base_gp = float(base_recent["goodput_per_gpu_h"])
        cand_gp = float(cand_recent["goodput_per_gpu_h"])
        delta_gp = round(cand_gp - base_gp, 2)

        reasons: list[str] = []
        if cand_gp < base_gp + self.min_goodput_improvement:
            reasons.append(
                f"insufficient Goodput/GPU·h improvement (base={base_gp:.2f}, cand={cand_gp:.2f}, delta={delta_gp:+.2f}, need >= +{self.min_goodput_improvement:.2f})"
            )

        anchor_deltas: dict[str, float] = {}
        anchor_gp_surplus = 0.0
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
                bgp = float(b_sum["goodput_per_gpu_h"])
                cgp = float(c_sum["goodput_per_gpu_h"])
                adgp = round(cgp - bgp, 2)
                anchor_deltas[aw.window_id] = adgp
                anchor_gp_surplus += adgp
                if cgp < bgp * (1.0 - self.anchor_tolerance_ratio) and (
                    delta_gp + anchor_gp_surplus < self.min_goodput_improvement
                ):
                    reasons.append(
                        f"anchor[{aw.window_id}] Goodput/GPU·h regression (base={bgp:.2f} -> cand={cgp:.2f}) outweighs recent gain"
                    )

        passed = len(reasons) == 0
        return GuardrailVerdict(
            bundle=candidate_bundle,
            passed=passed,
            delta_goodput=delta_gp,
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
