# SPDX-License-Identifier: Apache-2.0
"""Task-local quality metrics, carried through prefetch and dynamic filtering.

Quality scalars describe attempts consumed while forming a batch, including rejected
attempts. Their ``__count`` values count observations, not final training rows.
Group metrics (e.g. pass@k) count groups; episode reward counts recorded episodes.
Tensor distributions, operational metrics and proxy PRM keep their existing scopes.
"""

from threading import Lock
from typing import Any

import torch

from areal.utils import stats_tracker
from areal.utils.episode_turns import is_turn_distribution, publish_turn_distribution
from areal.utils.scalar_capture import Metrics, suspend_scalar_capture
from areal.utils.stats_tracker import DistributedStatsTracker, ReduceType

_DENOMINATORS = {
    "reward": "reward_sample_count",
    "accepted": "group_attempt_count",
    "task_attempt/success": "task_attempt_count",
    "harness_success": "task_result_count",
}
_COUNTERS = {"accepted", "rejected", "filter_rejected"}


def get_arena_stream_name(data: dict[str, Any] | None) -> str | None:
    """Return the configured Arena stream name, falling back to its stream ID."""
    if not data:
        return None
    name = data.get("arena_stream_name") or data.get("stream_id")
    return str(name) if name else None


def _publish_count(tracker: DistributedStatsTracker, key: str, value: float) -> None:
    tracker.stat_compact(
        torch.ones(1, dtype=torch.bool),
        ReduceType.SUM,
        **{key: torch.tensor([value], dtype=torch.float64)},
    )


def _publish_metrics(tracker: DistributedStatsTracker, metrics: Metrics) -> None:
    """Use the same reduction definitions for local and distributed consumers."""
    for key, values in metrics.items():
        if not values:
            continue
        if is_turn_distribution(key):
            publish_turn_distribution(key, values, tracker=tracker)
        elif key.endswith("/num_turns_missing_count"):
            _publish_count(tracker, key, sum(values))
        else:
            for value in values:
                tracker.scalar(**{key: value})
        # Public counts retain the aggregate and per-stream denominators.
        for metric in _DENOMINATORS.keys() | _COUNTERS:
            suffix = f"/{metric}"
            if not key.endswith(suffix):
                continue
            scope = key.removesuffix(suffix)
            if scope != "rollout" and not scope.startswith("rollout/stream/"):
                continue
            if metric in _DENOMINATORS:
                _publish_count(tracker, f"{scope}/{_DENOMINATORS[metric]}", len(values))
            if metric in _COUNTERS:
                _publish_count(tracker, f"{scope}/{metric}_count", sum(values))


class ConsumedMetrics:
    """Per-consumer buffer; rejected attempts count but pending results do not."""

    def __init__(self, *, publish_to_tracker: bool = False) -> None:
        # Controllers own an isolated export/reset window. SPMD publishes on DP
        # heads into the actor tracker, whose existing export owns DP reduction.
        self._tracker = None if publish_to_tracker else DistributedStatsTracker()
        self._lock = Lock()

    def record(self, metrics: Metrics | None) -> None:
        """Record consumed observations without interpreting workflow results."""
        if not metrics:
            return
        with self._lock, suspend_scalar_capture():
            tracker = (
                self._tracker if self._tracker is not None else stats_tracker.get()
            )
            _publish_metrics(tracker, metrics)

    def export(self) -> dict[str, float]:
        with self._lock:
            return self._tracker.export() if self._tracker is not None else {}
