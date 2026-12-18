# SPDX-License-Identifier: Apache-2.0
"""Cancellation and quiescence fences shared by RollPacker workflows.

Everything in this module is pure Python (standard library only) so it can be
imported by the engine layer and unit-tested without torch/Ray/NPU.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import time
from collections.abc import Awaitable, Callable
from typing import Any

__all__ = [
    "SessionClosedError",
    "SessionFence",
    "current_session_fence",
    "ensure_session_open",
    "set_current_session_fence",
    "reset_current_session_fence",
    "abort_with_retry",
    "confirm_quiescent",
    "RequestCancelFence",
]


class SessionClosedError(RuntimeError):
    """Raised when a cancelled/closed rollout session issues a new request."""


class SessionFence:
    """One-shot close fence for a single rollout session (episode/candidate).

    Once closed, :meth:`check_open` rejects any late inference request with
    :class:`SessionClosedError`. Closing is idempotent and thread-safe enough
    for asyncio single-loop usage.
    """

    __slots__ = ("label", "_closed", "_closed_event")

    def __init__(self, label: str = ""):
        self.label = label
        self._closed = False
        self._closed_event: asyncio.Event | None = None

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        self._closed = True
        event = self._closed_event
        if event is not None and not event.is_set():
            event.set()

    def check_open(self) -> None:
        if self._closed:
            suffix = f" ({self.label})" if self.label else ""
            raise SessionClosedError(f"Rollout session is closed{suffix}")

    def get_closed_event(self) -> asyncio.Event:
        if self._closed_event is None:
            self._closed_event = asyncio.Event()
            if self._closed:
                self._closed_event.set()
        return self._closed_event

    async def wait_closed(self) -> None:
        await self.get_closed_event().wait()


_current_session_fence: contextvars.ContextVar[SessionFence | None] = (
    contextvars.ContextVar("rollpacker_session_fence", default=None)
)


def current_session_fence() -> SessionFence | None:
    """Return the active session fence in this context, if any."""

    return _current_session_fence.get()


def ensure_session_open() -> None:
    """Raise :class:`SessionClosedError` if the current session was closed."""

    fence = _current_session_fence.get()
    if fence is not None:
        fence.check_open()


def set_current_session_fence(fence: SessionFence | None) -> contextvars.Token:
    return _current_session_fence.set(fence)


def reset_current_session_fence(token: contextvars.Token) -> None:
    _current_session_fence.reset(token)


async def abort_with_retry(
    abort_fn: Callable[[], Any | Awaitable[Any]],
    *,
    max_retries: int = 3,
    retry_delay: float = 0.05,
    label: str = "request",
    logger: Any = None,
) -> bool:
    """Best-effort abort with retries.

    ``abort_fn`` may be synchronous or return an awaitable. Every exception is
    caught and retried up to ``max_retries`` times. Returns ``True`` when abort
    was acknowledged, ``False`` otherwise. The helper never swallows
    ``asyncio.CancelledError`` of the caller.
    """

    attempts = max(1, int(max_retries))
    for attempt in range(attempts):
        try:
            result = abort_fn()
            if inspect.isawaitable(result):
                result = await result
            # ``False`` is an explicit negative acknowledgement (for example a
            # backend without a per-request abort endpoint); retry it rather
            # than reporting success.
            if result is not False:
                return True
            failure: Any = "abort_fn returned False"
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - abort is best effort
            failure = exc
        if logger is not None:
            logger.warning(
                "RollPacker abort attempt %d/%d failed for %s: %s",
                attempt + 1,
                attempts,
                label,
                failure,
            )
        if attempt + 1 < attempts:
            await asyncio.sleep(retry_delay)
    return False


async def confirm_quiescent(
    check_fn: Callable[[], bool | Awaitable[bool]],
    *,
    timeout: float = 1.0,
    interval: float = 0.02,
) -> bool:
    """Poll ``check_fn`` until it reports quiet or ``timeout`` elapses."""

    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        result = check_fn()
        if inspect.isawaitable(result):
            result = await result
        if result:
            return True
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(interval)


class RequestCancelFence:
    """Tracks in-flight inference requests of a rollout session for cancel.

    Used by packed workflows to cancel the slow trajectories of a group and to
    wait until every cancelled request has confirmed quiescence before the
    control plane returns the batch.
    """

    def __init__(self, label: str = ""):
        self.label = label
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        # Cancelled tasks stay tracked until they actually finish cleanup so
        # ``quiesce`` can wait for them.
        self._cancelled_tasks: dict[str, asyncio.Task[Any]] = {}
        self._abort_fns: dict[str, Callable[[], Any]] = {}

    def register(
        self,
        request_id: str,
        task: asyncio.Task[Any] | None = None,
        abort_fn: Callable[[], Any] | None = None,
    ) -> None:
        if task is not None:
            self._tasks[request_id] = task
        if abort_fn is not None:
            self._abort_fns[request_id] = abort_fn

    def unregister(self, request_id: str) -> None:
        self._tasks.pop(request_id, None)
        self._cancelled_tasks.pop(request_id, None)
        self._abort_fns.pop(request_id, None)

    async def cancel(self, request_id: str, *, abort_retries: int = 3) -> bool:
        """Cancel one tracked request: cancel its task and abort on server."""

        task = self._tasks.pop(request_id, None)
        if task is not None:
            if not task.done():
                task.cancel()
                self._cancelled_tasks[request_id] = task
        abort_fn = self._abort_fns.pop(request_id, None)
        if abort_fn is not None:
            return await abort_with_retry(
                abort_fn,
                max_retries=abort_retries,
                label=f"{self.label}:{request_id}",
            )
        return task is None or task.cancelled() or task.done()

    async def cancel_all(self, *, abort_retries: int = 3) -> int:
        ids = list(set(self._tasks) | set(self._abort_fns))
        for rid in ids:
            await self.cancel(rid, abort_retries=abort_retries)
        return len(ids)

    async def quiesce(self, timeout: float = 1.0) -> bool:
        """Wait until all tracked (including cancelled) tasks finished."""

        tasks = [
            t
            for t in (*self._tasks.values(), *self._cancelled_tasks.values())
            if not t.done()
        ]
        if tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True), timeout=timeout
                )
            except TimeoutError:
                return False
        self._tasks.clear()
        self._cancelled_tasks.clear()
        self._abort_fns.clear()
        return True

    @property
    def in_flight(self) -> int:
        return len(self._tasks)
