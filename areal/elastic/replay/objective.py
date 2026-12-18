# SPDX-License-Identifier: Apache-2.0

"""Service, PPO consumption and occupied GPU time for a replay."""

from __future__ import annotations

from dataclasses import dataclass, field

from .inputs import Turn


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
    calls: list[EpisodeRecord] = field(default_factory=list)
    policy_version: int | None = None
    trained_version: int | None = None
    version_tokens: dict[int, int] = field(default_factory=dict)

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
        if self.calls:
            return self.completed_at is not None and all(
                call.passed_serving(ttft_slo, tpot_slo) for call in self.calls
            )
        if self.ttft is None or self.tpot is None:
            return False
        return self.ttft <= ttft_slo and self.tpot <= tpot_slo


@dataclass(frozen=True)
class EpisodeSnapshot:
    record: EpisodeRecord
    turns: tuple[Turn, ...]
    tool_return: tuple[float, int] | None = None


@dataclass
class TraceLedger:
    gpu_pool: int
    ttft_slo: float
    tpot_slo: float
    k_serve: float
    k_train: float
    max_staleness: int = 2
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

    def fresh_tokens(self, ep: EpisodeRecord, call: EpisodeRecord) -> int:
        tv = ep.trained_version
        if tv is None:
            return call.output_tokens
        if call.version_tokens:
            return sum(
                cnt
                for ver, cnt in call.version_tokens.items()
                if tv - ver <= self.max_staleness
            )
        cv = (
            call.policy_version
            if call.policy_version is not None
            else ep.policy_version
        )
        return call.output_tokens if cv is None or tv - cv <= self.max_staleness else 0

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
            and (eval_horizon is None or ep.offered_at <= eval_horizon)
        ]
        total = len(serving_eps)
        v_serve = [
            ep
            for ep in serving_eps
            if not ep.passed_serving(self.ttft_slo, self.tpot_slo)
        ]
        v_train = sum(ep.stale_dropped for ep in self.episodes.values())
        completed = sum(ep.completed_at is not None for ep in serving_eps)
        trained = sum(ep.trained for ep in serving_eps)
        train_completed = completed + len(self.initial_buffer_ids)
        total_processed_tokens = sum(
            ep.input_tokens + ep.output_tokens + ep.reprefill_tokens
            for ep in serving_eps
        )
        reprefill_tokens = sum(ep.reprefill_tokens for ep in serving_eps)

        calls = [call for ep in serving_eps for call in (ep.calls or [ep])]
        hits = [
            call for call in calls if call.passed_serving(self.ttft_slo, self.tpot_slo)
        ]
        served_tokens = sum(call.output_tokens for call in hits)
        good_tokens = 0
        fresh_trained_output_tokens = 0
        total_trained_output_tokens = 0
        fresh_good_tokens = 0
        for ep in serving_eps:
            if not ep.trained:
                continue
            for call in ep.calls or [ep]:
                slo_ok = call.passed_serving(self.ttft_slo, self.tpot_slo)
                if slo_ok:
                    good_tokens += call.output_tokens
                total_trained_output_tokens += call.output_tokens
                fresh_toks = self.fresh_tokens(ep, call)
                fresh_trained_output_tokens += fresh_toks
                if slo_ok:
                    fresh_good_tokens += fresh_toks
        trained_tokens = sum(
            ep.input_tokens + ep.output_tokens
            for ep in self.episodes.values()
            if ep.trained
        )
        duration = self._last_time - self.start_time
        gpu_hours = self.g_used_gpu_seconds / 3600.0
        fresh_rate_pct = (
            round(100.0 * fresh_trained_output_tokens / total_trained_output_tokens, 3)
            if total_trained_output_tokens
            else 100.0
        )

        return {
            "episodes_total": total,
            "episodes_completed": completed,
            "episodes_trained": trained,
            "calls_offered": len(calls),
            "calls_completed": sum(call.completed_at is not None for call in calls),
            "calls_slo_pct": round(100 * len(hits) / max(1, len(calls)), 3),
            "actor_utilization_pct": round(100.0 * trained / completed, 3)
            if completed
            else None,
            "training_token_fresh_pct": fresh_rate_pct,
            "serving_slo_pct": round(100.0 * (total - len(v_serve)) / max(1, total), 2),
            "training_retention_pct": round(
                100.0 * (train_completed - v_train) / max(1, train_completed), 2
            ),
            "valid_ppo_updates": self.valid_ppo_updates,
            "v_serve_count": len(v_serve),
            "v_train_count": v_train,
            "g_used_gpu_s": round(self.g_used_gpu_seconds, 1),
            "gpu_hours": round(gpu_hours, 4),
            "rollout_output_tps_within_slo": round(served_tokens / duration, 2)
            if duration
            else 0.0,
            "actor_tps": round(trained_tokens / duration, 2) if duration else 0.0,
            "good_output_tokens": good_tokens,
            "fresh_good_output_tokens": fresh_good_tokens,
            "goodput_per_gpu_h": round(fresh_good_tokens / gpu_hours, 2)
            if gpu_hours
            else 0.0,
            "fresh_goodput_per_gpu_h": round(fresh_good_tokens / gpu_hours, 2)
            if gpu_hours
            else 0.0,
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
