# SPDX-License-Identifier: Apache-2.0
"""Training-only group admission and bounded waits for sparse Harbor rewards."""

import math
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from functools import wraps
from typing import Any

# Workers construct one workflow per submission. Share only the current
# rejection streak within a run and process, never across evaluation or runs.
_lock = threading.Lock()
_rejections: dict[str, int] = {}


def filter_mixed_reward_group(
    sample: Mapping[str, Any],
    *,
    run_key: str,
    max_consecutive_rejections: int = 64,
) -> bool:
    """Accept groups with finite, different grades before normalization."""
    from areal.infra.workflow_executor import WorkflowContractError

    raw = sample.get("original_rewards")
    if raw is None:
        raw = sample.get("rewards")
    if raw is None:
        raise WorkflowContractError("Missing Harbor group rewards")
    if hasattr(raw, "detach"):
        raw = raw.detach().reshape(-1).tolist()
    values = [float(x) for x in raw]
    if not values or not all(map(math.isfinite, values)):
        raise WorkflowContractError("Harbor group requires nonempty finite rewards")
    accept = max(values) - min(values) > 1e-6
    with _lock:
        if accept:
            _rejections.pop(run_key, None)
        else:
            streak = _rejections.get(run_key, 0) + 1
            if 0 < max_consecutive_rejections <= streak:
                _rejections.pop(run_key, None)
                raise WorkflowContractError(
                    f"Rejected {streak} consecutive constant-reward groups. "
                    "Inspect verifier grades and task difficulty before continuing."
                )
            _rejections[run_key] = streak
    return accept


@contextmanager
def watch_collection(trainer: Any, timeout: float) -> Iterator[None]:
    """Fail stalled prepare_batch calls, including when no group reaches the filter."""
    if timeout <= 0:
        yield
        return

    original = trainer.actor.prepare_batch

    @wraps(original)
    def guarded(*args, **kwargs):
        stop = threading.Event()
        rollout = trainer.rollout
        start = rollout.staleness_manager.get_stats().accepted

        def watch() -> None:
            last, since = start, time.monotonic()
            while not stop.wait(min(1.0, timeout / 4)):
                stats = rollout.staleness_manager.get_stats()
                if stats.accepted > last:
                    last, since = stats.accepted, time.monotonic()
                elif time.monotonic() - since >= timeout:
                    rollout.dispatcher.fail(
                        RuntimeError(
                            f"Harbor training collection stalled for {timeout}s "
                            f"without an accepted group ({stats=})"
                        )
                    )
                    return

        thread = threading.Thread(target=watch, name="harbor-collection", daemon=True)
        thread.start()
        try:
            return original(*args, **kwargs)
        finally:
            stop.set()
            thread.join(timeout=5.0)

    trainer.actor.prepare_batch = guarded
    try:
        yield
    finally:
        trainer.actor.prepare_batch = original
