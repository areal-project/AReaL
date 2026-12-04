# SPDX-License-Identifier: Apache-2.0

"""Unified equivalent GPU-time objective J and physical metric ledger."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class EpisodeRecord:
    episode_id: str
    phase: str
    input_tokens: int
    output_tokens: int
    offered_at: float
    first_token_at: float | None = None
    completed_at: float | None = None
    aborts: int = 0
    reprefill_tokens: int = 0
    trained: bool = False
    stale_dropped: bool = False

    @property
    def ttft(self) -> float | None:
        if self.first_token_at is None:
            return None
        return self.first_token_at - self.offered_at

    @property
    def tpot(self) -> float | None:
        if self.first_token_at is None or self.completed_at is None:
            return None
        if self.output_tokens <= 1:
            return 0.0
        return (self.completed_at - self.first_token_at) / (self.output_tokens - 1)

    def passed_serving(self, ttft_slo: float, tpot_slo: float) -> bool:
        if self.ttft is None or self.tpot is None:
            return False
        return self.ttft <= ttft_slo and self.tpot <= tpot_slo


@dataclass
class LedgerCursor:
    """Mutable checkpoint for incremental window-level ``TraceLedger`` summaries."""

    g_used_gpu_seconds: float = 0.0
    blackout_seconds: float = 0.0
    transitions_triggered: int = 0
    completed_ids: set[str] = field(default_factory=set)
    dropped_ids: set[str] = field(default_factory=set)


@dataclass
class TraceLedger:
    gpu_pool: int
    ttft_slo: float
    tpot_slo: float
    k_serve: float
    k_train: float
    start_time: float = 0.0
    episodes: dict[str, EpisodeRecord] = field(default_factory=dict)
    initial_buffer_ids: set[str] = field(default_factory=set, init=False)
    g_used_gpu_seconds: float = 0.0
    blackout_seconds: float = 0.0
    peak_gpus_used: int = 0
    valid_ppo_updates: int = 0
    transitions_triggered: int = 0
    _last_time: float = 0.0
    _current_gpus: int = 0
    _has_active_rollout: bool = True

    def __post_init__(self) -> None:
        self._last_time = self.start_time

    def advance_clock(
        self,
        now: float,
        occupied_gpus: int,
        has_active_rollout: bool,
        demand_open: bool,
    ) -> None:
        if now < self._last_time - 1e-9:
            raise ValueError(
                f"Non-monotonic simulation clock: {now} < {self._last_time}"
            )
        dt = max(0.0, now - self._last_time)
        if dt > 0:
            self.g_used_gpu_seconds += dt * self._current_gpus
            if demand_open and not self._has_active_rollout:
                self.blackout_seconds += dt
        if not 0 <= occupied_gpus <= self.gpu_pool:
            raise AssertionError(
                f"GPU pool invariant violated at t={now:.2f}s: "
                f"occupied={occupied_gpus}, pool={self.gpu_pool}"
            )
        self._last_time = now
        self._current_gpus = occupied_gpus
        self._has_active_rollout = has_active_rollout
        self.peak_gpus_used = max(self.peak_gpus_used, occupied_gpus)

    def summary(
        self,
        k_serve: float | None = None,
        k_train: float | None = None,
        *,
        eval_horizon: float | None = None,
    ) -> dict:
        del k_serve, k_train
        serving_eps = [
            ep
            for eid, ep in self.episodes.items()
            if eid not in self.initial_buffer_ids
        ]
        if eval_horizon is not None:
            eval_serve_eps = [
                ep
                for ep in serving_eps
                if ep.completed_at is not None
                or (eval_horizon - ep.offered_at) > self.ttft_slo
            ]
        else:
            eval_serve_eps = serving_eps
        total = len(eval_serve_eps)
        v_serve = [
            ep
            for ep in eval_serve_eps
            if not ep.passed_serving(self.ttft_slo, self.tpot_slo)
        ]
        v_train = sum(ep.stale_dropped for ep in self.episodes.values())
        completed = sum(ep.completed_at is not None for ep in serving_eps)
        train_completed = completed + len(self.initial_buffer_ids)
        total_processed_tokens = sum(
            ep.input_tokens + ep.output_tokens + ep.reprefill_tokens
            for ep in serving_eps
        )
        reprefill_tokens = sum(ep.reprefill_tokens for ep in serving_eps)

        n_good = sum(
            ep.passed_serving(self.ttft_slo, self.tpot_slo) and not ep.stale_dropped
            for ep in eval_serve_eps
        )
        gpu_hours = self.g_used_gpu_seconds / 3600.0
        goodput_per_gpu_h = n_good / max(1e-6, gpu_hours)
        # Minimizing j_total_gpu_s is strictly equivalent to maximizing goodput_per_gpu_h
        j_total = (
            self.g_used_gpu_seconds * max(1, total) / n_good
            if n_good > 0
            else self.g_used_gpu_seconds * (max(1, total) + 1)
        )
        serve_penalty = 0.0
        train_penalty = 0.0

        return {
            "episodes_total": total,
            "episodes_completed": completed,
            "serving_slo_pct": round(100.0 * (total - len(v_serve)) / max(1, total), 2),
            "training_retention_pct": round(
                100.0 * (train_completed - v_train) / max(1, train_completed), 2
            ),
            "valid_ppo_updates": self.valid_ppo_updates,
            "v_serve_count": len(v_serve),
            "v_train_count": v_train,
            "g_used_gpu_s": round(self.g_used_gpu_seconds, 1),
            "gpu_hours": round(gpu_hours, 4),
            "goodput_per_gpu_h": round(goodput_per_gpu_h, 2),
            "j_total_gpu_s": round(j_total, 1),
            "serve_penalty_gpu_s": round(serve_penalty, 1),
            "train_penalty_gpu_s": round(train_penalty, 1),
            "peak_gpus": self.peak_gpus_used,
            "transitions": self.transitions_triggered,
            "diagnostics": {
                "blackout_seconds": round(self.blackout_seconds, 2),
                "reprefill_tokens": reprefill_tokens,
                "reprefill_waste_pct": round(
                    100.0 * reprefill_tokens / max(1, total_processed_tokens), 2
                ),
                "aborted_requests": sum(ep.aborts > 0 for ep in serving_eps),
            },
        }

    def window_summary(
        self, cursor: LedgerCursor, *, eval_horizon: float
    ) -> tuple[dict, int, int, int]:
        """Compute incremental window summary over ``[prev_cursor, eval_horizon]`` and advance ``cursor``."""
        training_completions = [
            ep
            for eid, ep in self.episodes.items()
            if ep.completed_at is not None and eid not in cursor.completed_ids
        ]
        newly_completed = [
            ep
            for ep in training_completions
            if ep.episode_id not in self.initial_buffer_ids
        ]
        overdue_inflight = [
            ep
            for eid, ep in self.episodes.items()
            if ep.completed_at is None
            and (eval_horizon - ep.offered_at) > self.ttft_slo
            and eid not in cursor.completed_ids
        ]
        eval_eps = newly_completed + overdue_inflight
        newly_dropped = [
            ep
            for eid, ep in self.episodes.items()
            if ep.stale_dropped and eid not in cursor.dropped_ids
        ]
        for ep in training_completions:
            cursor.completed_ids.add(ep.episode_id)
        for ep in newly_dropped:
            cursor.dropped_ids.add(ep.episode_id)

        win_g_used = self.g_used_gpu_seconds - cursor.g_used_gpu_seconds
        win_blackout = self.blackout_seconds - cursor.blackout_seconds
        win_trans = self.transitions_triggered - cursor.transitions_triggered
        cursor.g_used_gpu_seconds = self.g_used_gpu_seconds
        cursor.blackout_seconds = self.blackout_seconds
        cursor.transitions_triggered = self.transitions_triggered

        v_serve_eps = [
            ep for ep in eval_eps if not ep.passed_serving(self.ttft_slo, self.tpot_slo)
        ]
        ttft_hits = sum(
            1 for ep in eval_eps if ep.ttft is None or ep.ttft > self.ttft_slo
        )
        tpot_hits = sum(
            1 for ep in newly_completed if ep.tpot is None or ep.tpot > self.tpot_slo
        )
        win_n_good = sum(
            ep.passed_serving(self.ttft_slo, self.tpot_slo) and not ep.stale_dropped
            for ep in eval_eps
        )
        win_gpu_h = win_g_used / 3600.0
        win_goodput_per_gpu_h = win_n_good / max(1e-6, win_gpu_h)
        win_j_total = (
            win_g_used * max(1, len(eval_eps)) / win_n_good
            if win_n_good > 0
            else win_g_used * (max(1, len(eval_eps)) + 1)
        )
        total_toks = sum(
            ep.input_tokens + ep.output_tokens + ep.reprefill_tokens
            for ep in newly_completed
        )
        repref_toks = sum(ep.reprefill_tokens for ep in newly_completed)

        summary = {
            "episodes_total": len(eval_eps),
            "episodes_completed": len(newly_completed),
            "serving_slo_pct": (
                round(100.0 * (len(eval_eps) - len(v_serve_eps)) / len(eval_eps), 2)
                if eval_eps
                else 100.0
            ),
            "training_retention_pct": (
                round(
                    100.0
                    * (len(training_completions) - len(newly_dropped))
                    / len(training_completions),
                    2,
                )
                if training_completions
                else 100.0
            ),
            "v_serve_count": len(v_serve_eps),
            "v_train_count": len(newly_dropped),
            "g_used_gpu_s": round(win_g_used, 1),
            "goodput_per_gpu_h": round(win_goodput_per_gpu_h, 2),
            "j_total_gpu_s": round(win_j_total, 1),
            "transitions": win_trans,
            "diagnostics": {
                "blackout_seconds": round(win_blackout, 2),
                "reprefill_tokens": repref_toks,
                "reprefill_waste_pct": round(
                    100.0 * repref_toks / max(1, total_toks), 2
                ),
                "aborted_requests": sum(ep.aborts > 0 for ep in newly_completed),
            },
        }
        return summary, len(newly_completed), ttft_hits, tpot_hits
