# SPDX-License-Identifier: Apache-2.0
"""Track the worker-side cleanup of rollout tasks cancelled by the controller.

The v1 single-controller ``RolloutController`` does not run rollout workflows
itself: cancelling a task only forwards the cancellation to the worker that
runs it. The controller's own bookkeeping is quiescent as soon as that
forwarding returns, while the worker may still be aborting the in-flight
inference requests of the cancelled rollout. Training or a weight sync must
not start before that cleanup ends, so every forwarded cancellation is
recorded here and the worker is polled (with a non-blocking RPC, so its
engine thread is never held by the wait) until it reports the task as
quiescent.

Only the standard library and the AReaL logger are used, so the tracker is
unit-testable without Ray, torch or a running cluster.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from areal.utils import logging

__all__ = [
    "WorkerCancelTarget",
    "WorkerCancelTracker",
    "WORKER_CANCEL_POLL_INTERVAL_SECONDS",
    "WORKER_CANCEL_HTTP_TIMEOUT_SECONDS",
    "SUBMIT_CANCEL_WARN_SECONDS",
    "cancel_after_submit",
]

logger = logging.getLogger("WorkerCancelTracker")

WORKER_CANCEL_POLL_INTERVAL_SECONDS = 0.05
WORKER_CANCEL_HTTP_TIMEOUT_SECONDS = 5.0
# Seconds a cancelled task waits for its submit RPC before the delay is logged.
# The worker-side cancel itself is only sent once the RPC has returned or
# failed, however long that takes.
SUBMIT_CANCEL_WARN_SECONDS = 5.0


@dataclass
class WorkerCancelTarget:
    """A cancelled rollout task whose cancellation was forwarded to a worker."""

    worker_id: str
    engine_name: str
    # Whether the submit RPC of the task has returned or failed. A cancel that
    # reaches the worker earlier finds no task: the worker then reports
    # quiescence while the delayed submit starts a rollout nobody observes.
    # No RPC is sent for the target until the submit has settled.
    submit_settled: bool = True
    # Whether the worker acknowledged the cancel RPC. Until then the cancel
    # is sent again on every poll round.
    cancel_acknowledged: bool = False


class WorkerCancelTracker:
    """Bookkeeping of cancelled rollout tasks per worker.

    Parameters
    ----------
    call_engine : Callable
        Synchronous engine RPC, e.g. ``scheduler.call_engine``, called as
        ``call_engine(worker_id, method, engine_name=..., **kwargs)``. It may
        block for up to its ``http_timeout`` and raises on transport failure.
    poll_interval : float
        Sleep between poll rounds while a worker is still cleaning up.
    http_timeout : float
        Timeout of a single poll RPC (clamped to the remaining wait).
    """

    def __init__(
        self,
        call_engine: Callable[..., Any],
        *,
        poll_interval: float = WORKER_CANCEL_POLL_INTERVAL_SECONDS,
        http_timeout: float = WORKER_CANCEL_HTTP_TIMEOUT_SECONDS,
    ):
        self._call_engine = call_engine
        self._poll_interval = max(0.0, float(poll_interval))
        self._http_timeout = max(0.1, float(http_timeout))
        self._lock = threading.Lock()
        self._targets: dict[int, WorkerCancelTarget] = {}

    def record(
        self,
        task_id: int,
        worker_id: str,
        engine_name: str,
        *,
        submit_settled: bool = True,
    ) -> WorkerCancelTarget:
        """Start tracking a cancellation; idempotent for the same task.

        ``submit_settled=False`` marks a task whose submit RPC is still in
        flight; the caller sets the flag on the returned target once the RPC
        has returned or failed.
        """

        with self._lock:
            return self._targets.setdefault(
                task_id,
                WorkerCancelTarget(
                    worker_id=worker_id,
                    engine_name=engine_name,
                    submit_settled=submit_settled,
                ),
            )

    def __len__(self) -> int:
        with self._lock:
            return len(self._targets)

    def poll(self, deadline: float | None = None) -> bool:
        """Run one poll round; ``True`` when no cancelled task waits on a worker.

        A worker whose cancel has not been acknowledged gets the cancel again,
        except for a task whose submit RPC is still in flight: no RPC is sent
        for it and the round reports "not quiet". The round stops early
        (returning ``False``) when the ``deadline`` (``time.perf_counter()``
        based) passes or a worker cannot be reached; the caller retries until
        its own deadline.
        """

        with self._lock:
            targets = dict(self._targets)
        quiet = True
        for task_id, target in targets.items():
            if not target.submit_settled:
                quiet = False
                continue
            http_timeout = self._http_timeout
            if deadline is not None:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return False
                http_timeout = min(http_timeout, max(0.1, remaining))
            try:
                if not target.cancel_acknowledged:
                    self._call_engine(
                        target.worker_id,
                        "cancel_task",
                        engine_name=target.engine_name,
                        task_id=task_id,
                        http_timeout=http_timeout,
                        max_retries=1,
                        retry_delay=0.0,
                    )
                    target.cancel_acknowledged = True
                # Non-blocking on the worker: reports in-flight cleanup
                # without holding up its engine thread.
                worker_quiescent = self._call_engine(
                    target.worker_id,
                    "wait_quiesce",
                    engine_name=target.engine_name,
                    timeout=0.0,
                    http_timeout=http_timeout,
                    max_retries=1,
                    retry_delay=0.0,
                )
            except Exception as exc:  # noqa: BLE001 - retried until the deadline
                logger.debug(
                    "Worker %s did not answer for cancelled rollout task %s: %s",
                    target.worker_id,
                    task_id,
                    exc,
                )
                return False
            if not worker_quiescent:
                quiet = False
                continue
            with self._lock:
                self._targets.pop(task_id, None)
        return quiet

    def wait(
        self, timeout: float, before: Callable[[float], bool] | None = None
    ) -> bool:
        """Block until every tracked worker reports quiescence.

        ``before`` runs first with the remaining time (e.g. the controller's
        own ``dispatcher.wait_quiesce``) and again after every poll; a falsy
        result ends the wait and an exception propagates. Returns ``False``
        when the workers are not all quiescent after ``timeout``.
        """

        deadline = time.perf_counter() + max(0.0, timeout)
        while True:
            # Also checked between the polls, not only first: ``before`` raises
            # when the dispatcher recorded a failure while this wait was
            # polling, so a worker that died is reported through that failure
            # instead of a timeout.
            if before is not None and not before(deadline - time.perf_counter()):
                return False
            if self.poll(deadline):
                return True
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return False
            time.sleep(min(self._poll_interval, remaining))


async def cancel_after_submit(
    submit_task: asyncio.Future | None,
    target: WorkerCancelTarget,
    cancel: Callable[[], Awaitable[None]],
    task_id: int,
    *,
    warn_after: float = SUBMIT_CANCEL_WARN_SECONDS,
    on_submit_failure: Callable[[BaseException], None] | None = None,
) -> None:
    """Cancel a rollout task on its worker once its submit RPC has settled.

    A cancel that reaches the worker before the submit it refers to finds no
    task to cancel: the worker then reports the task as quiescent while the
    delayed submit starts a rollout nobody observes. The submit RPC is
    therefore awaited until it returns or fails (bounded by its own HTTP
    timeout) before ``cancel`` is sent; ``target`` keeps the tracker from
    sending the cancel earlier. A submit that fails is handed to
    ``on_submit_failure``, which the caller uses to report it like the failure
    of an uncancelled submit; the cancel is still sent, because a submit that
    failed on its way back may have registered the task on the worker. The
    exception is consumed here so it is not logged as never retrieved.

    The caller runs this coroutine shielded: a repeated cancellation must not
    abandon the wait, or the worker-side cancel would never be sent.

    Parameters
    ----------
    submit_task : asyncio.Future | None
        The task running the submit RPC, or ``None`` when no submit was sent.
    target : WorkerCancelTarget
        The tracked cancellation; marked as settled right before ``cancel``.
    cancel : Callable
        Sends the cancel RPC to the worker, e.g. the controller's
        ``_cancel_worker_task``.
    task_id : int
        Id of the cancelled rollout task, for the log messages.
    warn_after : float
        Seconds after which an unsettled submit RPC is reported.
    on_submit_failure : Callable | None
        Receives the exception of a failed submit RPC, if it fails.
    """

    if submit_task is not None:
        if not submit_task.done():
            done, _ = await asyncio.wait({submit_task}, timeout=warn_after)
            if not done:
                logger.warning(
                    "Rollout task %s was cancelled while its submit RPC is still "
                    "in flight; the worker-side cancel waits for it to settle",
                    task_id,
                )
                # asyncio.wait leaves the RPC running when this coroutine is
                # cancelled again.
                await asyncio.wait({submit_task})
        if not submit_task.cancelled():
            exc = submit_task.exception()
            if exc is not None:
                logger.warning(
                    "The submit RPC of cancelled rollout task %s failed: %s. "
                    "If its worker still registers the task, the rollout is not "
                    "cancelled by the request that follows",
                    task_id,
                    exc,
                )
                if on_submit_failure is not None:
                    try:
                        on_submit_failure(exc)
                    except Exception as report_exc:  # noqa: BLE001
                        # Reporting must not keep the cancel from being sent:
                        # the task may have been registered on the worker.
                        logger.warning(
                            "Reporting the failed submit RPC of cancelled rollout "
                            "task %s failed: %s",
                            task_id,
                            report_exc,
                        )
    target.submit_settled = True
    await cancel()
