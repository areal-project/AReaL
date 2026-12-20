# SPDX-License-Identifier: Apache-2.0
"""Sliding-window arrival/completion helpers and Actor scale-in hysteresis."""

from __future__ import annotations

from dataclasses import dataclass

from areal.elastic.layout import parse_actor_parallel
from areal.elastic.primitives import (
    ArrivalEvent,
    ClusterState,
    CompletionEvent,
)


def _fmean(values) -> float:
    total = 0.0
    count = 0
    for v in values:
        total += v
        count += 1
    return total / count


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


def observed_lengths(state: ClusterState, completed: list[CompletionEvent]):
    """Keep completions as the baseline. Prefixes can raise the estimate."""
    done = [(ev.offered_at, ev.input_tokens, ev.output_tokens) for ev in completed]
    active = [
        (
            req.offered_at if req.offered_at is not None else state.now,
            req.input_tokens,
            req.generated_tokens,
        )
        for req in state.inflight_requests
        if req.generated_tokens > 0 and req.input_tokens > 0
    ]
    if active and (
        not done or _fmean(v[2] for v in active) > _fmean(v[2] for v in done)
    ):
        done.extend(active)
    return [(inp, out) for _, inp, out in sorted(done, key=lambda row: row[0])]


@dataclass
class WorkloadTrigger:
    """Window horizons and consecutive-poll shrink hysteresis for Actor sizing."""

    lookback_s: float = 30.0
    completion_lookback_s: float = 30.0
    short_lookback_s: float = 30.0
    poll_interval_s: float = 10.0
    actor_low_polls: int = 0
    actor_last_poll: float = -1e9

    def actor_resize_due(self, state: ClusterState, target: str | None) -> bool:
        """Grow immediately. Only consecutive capacity checks can justify a shrink."""
        if abs((state.now - self.actor_last_poll) - self.poll_interval_s) > 1e-6:
            self.actor_low_polls = 0
        self.actor_last_poll = state.now
        current = parse_actor_parallel(state.actor_backend)[0]
        desired = parse_actor_parallel(target)[0] if target else current
        if desired < current:
            self.actor_low_polls += 1
            if self.actor_low_polls < 3:
                return False
        self.actor_low_polls = 0
        return desired != current
