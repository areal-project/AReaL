# SPDX-License-Identifier: Apache-2.0

"""Detect workload changes against the observation bound to the deployed layout."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from math import isclose

from areal.elastic.modeling.workload import (
    EpisodeView,
    OnlineObservation,
    WorkloadPattern,
)


@dataclass(frozen=True)
class WorkloadChange:
    reasons: tuple[str, ...]
    rate: float
    shapes: dict[str, float]
    pattern: WorkloadPattern
    rate_delta: float | None = None
    shape_delta: float | None = None
    shape_window_end: int | None = None


class StableWorkloadTrigger:
    """Use three arrival windows and observed, complete rollout shapes."""

    window_seconds = 10
    window_count = 3
    stability_spread = 0.20
    rate_change_threshold = 0.20
    shape_window_seconds = 20
    shape_change_threshold = 0.20
    tool_time_floor_seconds = 1.0

    def __init__(self):
        self.baseline: WorkloadChange | None = None
        self._shape_reference: int | None = None

    def bind(self, change: WorkloadChange | None) -> None:
        """Commit an accepted observation. A rate-only decision keeps the shape reference."""
        self.baseline = change
        if change is None:
            self._shape_reference = None
        elif change.shape_window_end is not None:
            self._shape_reference = change.shape_window_end

    @staticmethod
    def _shape(batch: tuple[EpisodeView, ...]) -> dict[str, float]:
        turns = tuple(turn for episode in batch for turn in episode.completed_turns)
        return {
            "mean_turns": len(turns) / len(batch),
            "mean_input_tokens": sum(turn.input_tokens for turn in turns) / len(turns),
            "mean_output_tokens": sum(turn.output_tokens for turn in turns)
            / len(turns),
            "mean_tool_seconds": sum(turn.tool_seconds or 0 for turn in turns)
            / len(turns),
        }

    def _request_change(self, view):
        """Compare three closed arrival cohorts using only receipts visible at this poll."""
        width = self.shape_window_seconds
        last = int(view.now // width) - 1
        if last < 2:
            return None
        first = 0 if self._shape_reference is None else self._shape_reference - 2
        windows = defaultdict(list)
        for episode in view.episodes:
            index = int(episode.available_at // width)
            if first <= index <= last:
                windows[index].append(episode)

        # Attribute requests to their arrival cohort. A mean over only the first
        # receipts would favor short requests and change as late receipts arrive.
        mature = {
            j: rows
            for j, rows in windows.items()
            if all(
                ep.completed_at is not None
                and ep.completed_at <= view.now
                and ep.completed_turns
                for ep in rows
            )
        }
        if self._shape_reference is None:
            for end in sorted(mature):
                if end - 2 in mature and end - 1 in mature:
                    self._shape_reference = end
                    break
        ref = self._shape_reference
        if ref is None or last < ref + 3:
            return None
        if not all(j in mature for j in range(ref - 2, ref + 1)):
            return None
        reference = self._shape(
            tuple(ep for j in range(ref - 2, ref + 1) for ep in mature[j])
        )
        means = {j: self._shape(rows) for j, rows in mature.items() if j > ref}
        for end in sorted(means, reverse=True):
            if end - 2 not in means or end - 1 not in means:
                continue
            indices = range(end - 2, end + 1)
            evidence = {}
            strongest = 0.0
            for metric, baseline in reference.items():
                scale = (
                    max(baseline, self.tool_time_floor_seconds)
                    if metric == "mean_tool_seconds"
                    else baseline
                )
                if scale == 0:
                    # Zero-length inputs can occur. Use a one-token unit at zero.
                    scale = 1.0
                changes = [(means[j][metric] - baseline) / scale for j in indices]
                # Least change supported in all three windows, preserving direction.
                if min(changes) > 0:
                    sustained = min(changes)
                elif max(changes) < 0:
                    sustained = max(changes)
                else:
                    continue
                if abs(sustained) >= self.shape_change_threshold or isclose(
                    abs(sustained), self.shape_change_threshold, rel_tol=1e-12
                ):
                    evidence[f"{metric}_sustained_delta"] = sustained
                    strongest = max(strongest, abs(sustained))
            if evidence:
                evidence.update(
                    request_windows_start=(end - 2) * width,
                    request_windows_end=(end + 1) * width,
                )
                templates = tuple(ep for j in indices for ep in mature[j])
                return end, strongest, templates, evidence
        return None

    def observe(
        self, view: OnlineObservation, episode_ids: tuple[str, ...]
    ) -> WorkloadChange | None:
        now = view.now
        period = self.window_count * self.window_seconds
        if view.input_closed or now < period:
            return None
        arrivals = sorted(
            (e.available_at, e.family)
            for e in view.episodes
            if now - period < e.available_at <= now
        )
        total = len(arrivals)
        if not total:
            return None
        times = [at for at, _ in arrivals]
        edges = [
            bisect_right(times, now - i * self.window_seconds)
            for i in range(self.window_count - 1, 0, -1)
        ]
        boundaries = (0, *edges, total)
        counts = [end - start for start, end in zip(boundaries, boundaries[1:])]
        stable_rate = (
            max(counts) - min(counts)
            <= self.stability_spread * total / self.window_count
        )
        rate = total / period
        baseline = self.baseline
        rate_delta = (
            None if baseline is None else abs(rate - baseline.rate) / baseline.rate
        )
        reasons = []
        if stable_rate:
            if baseline is None:
                reasons.append("initial_workload")
            elif rate_delta >= self.rate_change_threshold or isclose(
                rate_delta, self.rate_change_threshold, rel_tol=1e-12
            ):
                reasons.append("arrival_rate_change")

        shape_change = self._request_change(view)
        end = shape_delta = None
        evidence = {}
        if shape_change:
            end, shape_delta, templates, evidence = shape_change
            reasons.append("workload_shape_change")
        elif reasons:
            # Preserve the normal rate-trigger forecast when an Actor batch exists.
            # Before the first batch, use observed request completions.
            complete = {
                ep.episode_id: ep
                for ep in view.episodes
                if ep.available_at <= now
                and ep.completed_at is not None
                and ep.completed_at <= now
                and ep.completed_turns
            }
            if episode_ids and all(key in complete for key in episode_ids):
                templates = tuple(complete[key] for key in episode_ids)
            else:
                templates = tuple(
                    sorted(complete.values(), key=lambda ep: ep.completed_at)[-128:]
                )
        else:
            return None
        if not templates:
            return None
        shapes = {**self._shape(templates), **evidence}
        offsets = tuple(
            sorted(((at - now) % period, family) for at, family in arrivals)
        )
        return WorkloadChange(
            tuple(reasons),
            rate,
            shapes,
            WorkloadPattern(period, offsets, templates),
            rate_delta=rate_delta,
            shape_delta=shape_delta,
            shape_window_end=end,
        )
