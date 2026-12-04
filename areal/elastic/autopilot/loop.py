# SPDX-License-Identifier: Apache-2.0

"""Two-Tier AutoPilot Online Evolution Loop."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from .experience_pool import ExperiencePool, PolicyBundle
from .proposer import BestOfNSynthesizer
from .trigger import BottleneckReport, ReplayWindow, analyze_window_telemetry
from .verifier import (
    CompiledPolicyBundle,
    GuardrailVerdict,
    SandboxVerifier,
    compile_policy_bundle,
)

progress = logging.getLogger("areal.elastic.autopilot.progress.AutoPilot")


@dataclass(frozen=True)
class EvolutionOutcome:
    """Audit receipt for one AutoPilot invocation on a rolling window."""

    window_id: str
    triggered: bool
    trigger_kind: str
    tier_hit: str  # "none" | "tier1_experience" | "tier2_synthesis"
    promoted: bool
    active_bundle_id: str
    delta_goodput: float
    elapsed_wall_s: float
    rounds_run: int
    candidates_evaluated: int
    reason: str


class AutoPilotLoop:
    """Two-Tier AutoPilot policy evolution engine."""

    def __init__(
        self,
        *,
        verifier: SandboxVerifier,
        experience_pool: ExperiencePool,
        initial_bundle: PolicyBundle | None = None,
        synthesizer: BestOfNSynthesizer | None = None,
        tier1_top_k: int = 4,
        max_refinement_rounds: int = 2,
    ) -> None:
        self.verifier = verifier
        self.pool = experience_pool
        self.synthesizer = synthesizer
        self.tier1_top_k = max(1, tier1_top_k)
        self.max_refinement_rounds = max(1, min(2, max_refinement_rounds))

        bundle = initial_bundle or PolicyBundle.from_repo_defaults()
        self.active_bundle: PolicyBundle = bundle
        self.active_compiled: CompiledPolicyBundle = compile_policy_bundle(bundle)
        self.history: list[EvolutionOutcome] = []

    def review_window(
        self,
        window: ReplayWindow,
        observed_summary: dict[str, Any] | None = None,
        *,
        ttft_hits: int = 0,
        tpot_hits: int = 0,
        register_as_anchor: bool = True,
    ) -> EvolutionOutcome:
        """Inspect ``window``; if triggered, run Tier-1 then Tier-2 and promote on guardrail pass."""
        t_start = perf_counter()
        summary = (
            observed_summary
            if observed_summary is not None
            else self.verifier.replay_window(self.active_compiled, window)
        )
        gpu_pool = int(self.verifier.spec["cluster"]["gpu_pool"])
        report = analyze_window_telemetry(
            window,
            summary,
            gpu_pool=gpu_pool,
            ttft_hits=ttft_hits,
            tpot_hits=tpot_hits,
        )
        if report is None:
            outcome = EvolutionOutcome(
                window_id=window.window_id,
                triggered=False,
                trigger_kind="healthy",
                tier_hit="none",
                promoted=False,
                active_bundle_id=self.active_bundle.bundle_id,
                delta_goodput=0.0,
                elapsed_wall_s=round(perf_counter() - t_start, 4),
                rounds_run=0,
                candidates_evaluated=0,
                reason="window healthy; AutoPilot stayed asleep",
            )
            self.history.append(outcome)
            return outcome

        outcome = self._evolve_on_report(window, report, t_start)
        if register_as_anchor and (outcome.promoted or len(self.pool.anchors) == 0):
            self.pool.register_anchor_window(window)
        self.history.append(outcome)
        return outcome

    def _select_best_passing(
        self, verdicts: list[GuardrailVerdict]
    ) -> GuardrailVerdict | None:
        passing = [v for v in verdicts if v.passed and v.compiled is not None]
        if not passing:
            return None
        passing.sort(key=lambda v: -v.delta_goodput)
        return passing[0]

    def _evolve_on_report(
        self, window: ReplayWindow, report: BottleneckReport, t_start: float
    ) -> EvolutionOutcome:
        anchors = tuple(
            aw for aw in self.pool.anchors if aw.window_id != window.window_id
        )

        def log(message, *args):
            progress.info(
                message,
                *args,
                extra={"sim_time": window.t1 + (perf_counter() - t_start)},
            )

        evaluated_cnt = 0

        # ---------------------------------------------------------------------
        # Tier-1 Fast Path (<1s): Experience Retrieval & Direct Replay
        # ---------------------------------------------------------------------
        retrieved = self.pool.retrieve_accepted(
            report.signature,
            exclude_bundle_id=self.active_bundle.bundle_id,
            top_k=self.tier1_top_k,
        )
        if retrieved:
            log(
                "Tier-1 | %s | 回放 %d 个历史候选",
                report.trigger_kind,
                len(retrieved),
            )
            t1_bundles = [e.bundle for e in retrieved]
            _, t1_verdicts = self.verifier.evaluate_batch(
                t1_bundles,
                baseline_compiled=self.active_compiled,
                recent_window=window,
                anchors=anchors,
            )
            evaluated_cnt += len(t1_verdicts)
            best_t1 = self._select_best_passing(t1_verdicts)
            if best_t1 is not None and best_t1.compiled is not None:
                self.active_bundle = best_t1.bundle
                self.active_compiled = best_t1.compiled
                self.pool.record_outcome(
                    accepted=True,
                    signature=report.signature,
                    bundle=best_t1.bundle,
                    delta_goodput=best_t1.delta_goodput,
                    reason=f"tier1_reuse:{best_t1.bundle.description}",
                )
                return EvolutionOutcome(
                    window_id=window.window_id,
                    triggered=True,
                    trigger_kind=report.trigger_kind,
                    tier_hit="tier1_experience",
                    promoted=True,
                    active_bundle_id=self.active_bundle.bundle_id,
                    delta_goodput=best_t1.delta_goodput,
                    elapsed_wall_s=round(perf_counter() - t_start, 4),
                    rounds_run=0,
                    candidates_evaluated=evaluated_cnt,
                    reason=f"Tier-1 Experience Pool hit ({best_t1.bundle.bundle_id}, delta_goodput={best_t1.delta_goodput:+.2f})",
                )

        # ---------------------------------------------------------------------
        # Tier-2 Synthesis Path: Experience-Guided Best-of-N (R <= 2 rounds)
        # ---------------------------------------------------------------------
        if self.synthesizer is None:
            return EvolutionOutcome(
                window_id=window.window_id,
                triggered=True,
                trigger_kind=report.trigger_kind,
                tier_hit="none",
                promoted=False,
                active_bundle_id=self.active_bundle.bundle_id,
                delta_goodput=0.0,
                elapsed_wall_s=round(perf_counter() - t_start, 4),
                rounds_run=0,
                candidates_evaluated=evaluated_cnt,
                reason="Tier-1 missed and no Tier-2 synthesizer configured",
            )

        anti_patterns = self.pool.retrieve_anti_patterns(report.signature, top_k=4)
        feedback: list[str] = []
        rounds_run = 0

        for r_idx in range(1, self.max_refinement_rounds + 1):
            rounds_run = r_idx
            log(
                "Tier-2 | %s | 第 %d/%d 轮 | 正在请求模型生成候选",
                report.trigger_kind,
                r_idx,
                self.max_refinement_rounds,
            )
            proposals, patch_errors = self.synthesizer.propose_candidates(
                current_bundle=self.active_bundle,
                report=report,
                positive_priors=retrieved,
                anti_patterns=anti_patterns,
                round_feedback=feedback if feedback else None,
            )
            feedback = list(patch_errors)
            log(
                "Tier-2 | 本轮得到 %d 个待回放候选 | %d 个错误",
                len(proposals),
                len(patch_errors),
            )
            if not proposals:
                continue

            reason_by_id = {p.bundle.bundle_id: p.reason for p in proposals}
            _, verdicts = self.verifier.evaluate_batch(
                [p.bundle for p in proposals],
                baseline_compiled=self.active_compiled,
                recent_window=window,
                anchors=anchors,
            )
            evaluated_cnt += len(verdicts)

            best = self._select_best_passing(verdicts)
            log(
                "Tier-2 | 回放完成 | %d/%d 个候选通过",
                sum(v.passed for v in verdicts),
                len(verdicts),
            )
            for v in verdicts:
                if not v.passed:
                    prop_reason = reason_by_id.get(
                        v.bundle.bundle_id, v.bundle.description
                    )
                    self.pool.record_outcome(
                        accepted=False,
                        signature=report.signature,
                        bundle=v.bundle,
                        delta_goodput=v.delta_goodput,
                        reason=prop_reason,
                        rejection_diagnostics=v.rejection_reason,
                    )
                    feedback.append(f"{prop_reason} -> REJECTED: {v.rejection_reason}")

            if best is not None and best.compiled is not None:
                prop_reason = reason_by_id.get(
                    best.bundle.bundle_id, best.bundle.description
                )
                self.active_bundle = best.bundle
                self.active_compiled = best.compiled
                self.pool.record_outcome(
                    accepted=True,
                    signature=report.signature,
                    bundle=best.bundle,
                    delta_goodput=best.delta_goodput,
                    reason=prop_reason,
                )
                return EvolutionOutcome(
                    window_id=window.window_id,
                    triggered=True,
                    trigger_kind=report.trigger_kind,
                    tier_hit="tier2_synthesis",
                    promoted=True,
                    active_bundle_id=self.active_bundle.bundle_id,
                    delta_goodput=best.delta_goodput,
                    elapsed_wall_s=round(perf_counter() - t_start, 4),
                    rounds_run=rounds_run,
                    candidates_evaluated=evaluated_cnt,
                    reason=f"Tier-2 Best-of-N promoted in round {r_idx}: {prop_reason} (delta_goodput={best.delta_goodput:+.2f})",
                )
            # Refresh anti-patterns with newly rejected candidates for Round 2
            anti_patterns = self.pool.retrieve_anti_patterns(report.signature, top_k=4)

        return EvolutionOutcome(
            window_id=window.window_id,
            triggered=True,
            trigger_kind=report.trigger_kind,
            tier_hit="none",
            promoted=False,
            active_bundle_id=self.active_bundle.bundle_id,
            delta_goodput=0.0,
            elapsed_wall_s=round(perf_counter() - t_start, 4),
            rounds_run=rounds_run,
            candidates_evaluated=evaluated_cnt,
            reason="; ".join(feedback[:3])
            if feedback
            else "no candidate cleared guardrail",
        )
