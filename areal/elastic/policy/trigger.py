# SPDX-License-Identifier: Apache-2.0
"""Observe recent arrivals, completions and partial output lengths."""

from dataclasses import dataclass, field
from statistics import mean

from areal.elastic.layout import parse_actor_parallel
from areal.elastic.primitives import (
    ArrivalEvent,
    ClusterState,
    CompletionEvent,
    TriggerSignal,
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


def observed_lengths(state, completed):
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


@dataclass(frozen=True)
class OutputWindow:
    mean: int | None = None
    short_mean: int | None = None
    has_completions: bool = False


@dataclass
class WorkloadTrigger:
    """Detect workload shifts once rate and token lengths are observed."""

    lookback_s: float = 30.0
    completion_lookback_s: float = 30.0
    short_lookback_s: float = 30.0
    change_threshold: float = 0.15
    last_bound_signature: tuple[float, int, int] | None = None
    actor_low_polls: int = 0
    actor_last_poll: float = -1e9

    output_history: dict[int, OutputWindow] = field(default_factory=dict)

    def output_at(self, at: float) -> OutputWindow:
        # Use the nearest 10 s polling tick on both the live and replay clocks.
        return self.output_history.get(round(at / 10), OutputWindow())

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

    def actor_resize_due(self, state: ClusterState, target: str | None) -> bool:
        """Grow immediately. Only consecutive capacity checks can justify a shrink."""
        if state.now - self.actor_last_poll != 10:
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

    def observe(self, s_t: ClusterState) -> TriggerSignal | None:
        completed = _completed_in_window(s_t, s_t.now - self.completion_lookback_s)
        lengths = observed_lengths(s_t, completed)
        short = observed_lengths(
            s_t,
            [e for e in completed if e.completed_at > s_t.now - self.short_lookback_s],
        )

        def output_mean(rows):
            return round(_fmean(out for _, out in rows)) if rows else None

        self.output_history = {
            t: v
            for t, v in self.output_history.items()
            if t >= round((s_t.now - self.completion_lookback_s) / 10)
        }
        self.output_history[round(s_t.now / 10)] = OutputWindow(
            output_mean(lengths), output_mean(short), bool(completed)
        )
        if s_t.transition_active or s_t.now < self.lookback_s:
            return None
        window_start = s_t.now - self.lookback_s
        recent_in = _arrivals_in_window(s_t, window_start)
        if len(recent_in) < 3:
            return None
        completion_start = s_t.now - self.completion_lookback_s
        if not lengths:
            return None

        inputs = [ev.input_tokens for ev in recent_in if ev.input_tokens > 0]
        if not inputs:
            inputs = [ev.input_tokens for ev in completed]
        if not inputs:
            return None
        rate = len(recent_in) / self.lookback_s
        rep_in = round(sum(inputs) / len(inputs))
        rep_out = self.output_at(s_t.now).mean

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
            earlier_inputs = [
                ev.input_tokens
                for ev in s_t.recent_arrivals
                if earlier_start <= ev.offered_at < window_start and ev.input_tokens > 0
            ]
            input_changed = (
                earlier_start >= 0
                and bool(earlier_inputs)
                and self._stable_change(
                    rep_in, sum(earlier_inputs) / len(earlier_inputs), base_in, floor=1
                )
            )
            earlier_completion_start = completion_start - self.completion_lookback_s
            earlier_outputs = [
                ev.output_tokens
                for ev in _completed_in_window(s_t, earlier_completion_start)
                if ev.completed_at < completion_start
            ]
            previous = self.output_at(completion_start).mean
            if previous is None and earlier_outputs:
                previous = round(mean(earlier_outputs))
            output_changed = (
                earlier_completion_start >= 0
                and previous is not None
                and (bool(completed) or rep_out > base_out)
                and self._stable_change(
                    rep_out,
                    previous,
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
