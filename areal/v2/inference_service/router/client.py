# SPDX-License-Identifier: Apache-2.0

"""Reusable metadata client and sender fence for direct backend generation."""

from __future__ import annotations

import asyncio
import random
import time
import traceback
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock
from typing import TypeVar

import aiohttp
import requests
from pydantic import ValidationError

from areal.utils import logging
from areal.v2.inference_service.router.backend import (
    LeaseResponse,
    PoolFailure,
    RoutingError,
)

logger = logging.getLogger("BackendRouter")

T = TypeVar("T")
current_backend_session: ContextVar[str | None] = ContextVar(
    "backend_session", default=None
)


@asynccontextmanager
async def backend_session(engine, session_id: str | None = None, *, close: bool = True):
    """Trusted trajectory identity, never taken from agent-provided metadata."""
    session_id = session_id or uuid.uuid4().hex
    token = current_backend_session.set(session_id)
    try:
        yield session_id
    finally:
        current_backend_session.reset(token)
        if close and isinstance(getattr(engine, "route_client", None), RouteClient):
            await engine.close_backend_session(session_id)


@dataclass
class Execution:
    session_id: str | None
    cancelled: bool = False


class GenerationRejectedError(Exception):
    """A backend adapter confirmed rejection before scheduling generation."""


class RouteClient:
    """One sender's fence; HTTP sessions are supplied by its execution loop.

    Control RPCs can arrive on other threads. The lock protects only local state,
    never a network call. Tasks retain response/release responsibility after their
    caller is cancelled. An ambiguous generation fails the pool, retaining N.
    """

    def __init__(
        self,
        router_addr: str,
        pool_id: str,
        run_id: str,
        admin_api_key: str,
        metadata_timeout: float = 30.0,
        control_timeout: float = 1800.0,
    ):
        self.router_addr = router_addr.rstrip("/")
        self.identity = {"pool_id": pool_id, "run_id": run_id}
        self.headers = {"Authorization": f"Bearer {admin_api_key}"}
        self.metadata_timeout = metadata_timeout
        self.control_timeout = control_timeout
        self._lock = Lock()
        self._paused = True
        self._control_seq = -1
        self._closed: set[str] = set()
        self._failed = False
        self._tasks: set[asyncio.Task] = set()

    def set_sender_state(self, paused: bool, control_seq: int) -> None:
        with self._lock:
            if control_seq < self._control_seq or (
                control_seq == self._control_seq and paused != self._paused
            ):
                raise RoutingError("STALE_CONTROL")
            if self._failed and not paused:
                raise RoutingError("FAILED")
            self._paused = paused
            self._control_seq = control_seq

    async def _post(
        self, session: aiohttp.ClientSession, path: str, body: dict
    ) -> dict:
        deadline = time.monotonic() + self.metadata_timeout
        attempts = 0
        while True:
            attempts += 1
            try:
                async with session.post(
                    self.router_addr + path,
                    json=body,
                    headers=self.headers,
                    timeout=aiohttp.ClientTimeout(
                        total=min(5.0, self.metadata_timeout)
                    ),
                ) as response:
                    data = await response.json()
                    if response.status == 200:
                        return data
                    detail = data.get("detail", {})
                    if isinstance(detail, dict) and "code" in detail:
                        raise RoutingError(detail["code"])
                    response.raise_for_status()
                    raise RoutingError("INVALID_RESPONSE")
            except (TimeoutError, aiohttp.ClientError, ValueError, RuntimeError) as exc:
                if time.monotonic() >= deadline:
                    # Exception text can contain request URLs or credentials.
                    logger.warning(
                        "Router metadata request exhausted retries: "
                        "operation=%s attempts=%d error_type=%s session_closed=%s",
                        path,
                        attempts,
                        type(exc).__name__,
                        session.closed,
                    )
                    raise RoutingError(
                        "METADATA_UNCERTAIN", metadata_error=type(exc).__name__
                    ) from None
                await asyncio.sleep(0.1)

    async def release(
        self, session: aiohttp.ClientSession, lease: LeaseResponse, outcome: str
    ) -> None:
        body = {
            **self.identity,
            "lease_id": lease.lease_id,
            "outcome": outcome,
        }
        try:
            await self._post(session, "/routing/release", body)
        except RoutingError as exc:
            if exc.code != "METADATA_UNCERTAIN":
                raise
            # Release is idempotent for the same lease, including when its first
            # response was lost. A broken generation connector must not prevent
            # confirming a terminal request. Never retry generation here; if this
            # bounded independent attempt also fails, _execute still fails closed.
            logger.warning("Retrying router release on an independent HTTP session")
            async with aiohttp.ClientSession() as metadata_session:
                await self._post(metadata_session, "/routing/release", body)

    def close_local_session(self, session_id: str) -> None:
        with self._lock:
            self._closed.add(session_id)

    async def close_session(
        self, session: aiohttp.ClientSession, session_id: str
    ) -> None:
        self.close_local_session(session_id)
        await self._post(
            session,
            "/routing/close_session",
            {
                **self.identity,
                "session_id": session_id,
            },
        )

    async def fail_pool(
        self,
        session: aiohttp.ClientSession,
        *,
        phase: str | None = None,
        error: BaseException | None = None,
        lease: LeaseResponse | None = None,
    ) -> None:
        with self._lock:
            self._failed = True
            self._paused = True
        failure = None
        if phase is not None and error is not None:
            try:
                failure = PoolFailure(
                    phase=phase,
                    error_type=type(error).__name__,
                    routing_code=error.code
                    if isinstance(error, RoutingError)
                    else None,
                    metadata_error=error.metadata_error
                    if isinstance(error, RoutingError)
                    else None,
                    http_status=error.status
                    if isinstance(error, aiohttp.ClientResponseError)
                    else None,
                    backend_id=lease.backend_id if lease else None,
                    lease_id=lease.lease_id if lease else None,
                ).model_dump(exclude_none=True)
            except ValidationError:
                logger.warning(
                    "Discarding invalid diagnostic fields while failing Router pool"
                )
        # The data loop/connector may be the reason we are failing. Publish on
        # an independent blocking transport in a thread so that a broken aiohttp
        # session cannot leave the Controller observing a healthy pool.
        # Read/compare/retry also handles races with Controller pause commands.
        deadline = time.monotonic() + self.metadata_timeout
        url = f"{self.router_addr}/routing/pools/{self.identity['pool_id']}/state"
        with requests.Session() as control:
            control.trust_env = False
            while time.monotonic() < deadline:
                try:
                    response = await asyncio.to_thread(
                        control.get,
                        url,
                        params={"run_id": self.identity["run_id"]},
                        headers=self.headers,
                        timeout=min(5.0, deadline - time.monotonic()),
                    )
                    response.raise_for_status()
                    state = response.json()
                    if state["state"] in ("FAILED", "CLOSED"):
                        return
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    response = await asyncio.to_thread(
                        control.post,
                        url,
                        json={
                            "run_id": self.identity["run_id"],
                            "control_seq": state["control_seq"] + 1,
                            "state": "FAILED",
                            "weight_version": state["weight_version"],
                            "failure": failure,
                        },
                        headers=self.headers,
                        timeout=min(5.0, remaining),
                    )
                    response.raise_for_status()
                    return
                except (requests.RequestException, ValueError):
                    await asyncio.sleep(0.1)
        raise RoutingError("POOL_FAILURE_UNCONFIRMED")

    async def execute(
        self,
        session: aiohttp.ClientSession,
        session_id: str | None,
        generate: Callable[[LeaseResponse], Awaitable[tuple[T, str]]],
    ) -> tuple[T, int]:
        execution = Execution(session_id)
        task = asyncio.create_task(self._execute(session, execution, generate))
        with self._lock:
            self._tasks.add(task)

        def finalized(done: asyncio.Task) -> None:
            with self._lock:
                self._tasks.discard(done)
            if not done.cancelled():
                done.exception()  # Retrieve even when the original caller left.

        task.add_done_callback(finalized)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            with self._lock:
                execution.cancelled = True
            raise

    async def _execute(
        self,
        session: aiohttp.ClientSession,
        execution: Execution,
        generate: Callable[[LeaseResponse], Awaitable[tuple[T, str]]],
    ) -> tuple[T, int]:
        unavailable: tuple[int, float] | None = None
        while True:
            with self._lock:
                closed = execution.session_id in self._closed
                cancelled = execution.cancelled
                paused, seq, failed = self._paused, self._control_seq, self._failed
            if closed or cancelled:
                raise RoutingError("SESSION_CLOSED" if closed else "CANCELLED")
            if failed:
                raise RoutingError("FAILED")
            if paused:
                # Intentional training pauses do not consume the health budget.
                unavailable = None
                await asyncio.sleep(0.05)
                continue
            # The ID is reused by _post's HTTP retries, never by a second generate.
            request = {
                **self.identity,
                "target": "backend",
                "request_id": uuid.uuid4().hex,
                "session_id": execution.session_id,
            }
            try:
                lease = LeaseResponse.model_validate(
                    await self._post(session, "/route", request)
                )
            except RoutingError as exc:
                if exc.code == "PAUSED":
                    unavailable = None
                    await asyncio.sleep(0.05)
                    continue
                if exc.code == "CAPACITY_EXHAUSTED":
                    # The router did not hand out a lease. Retry without a
                    # health-failure deadline, keeping the session on its backend.
                    unavailable = None
                    await asyncio.sleep(random.uniform(0.10, 0.25))
                    continue
                if exc.code == "UNAVAILABLE":
                    with self._lock:
                        interrupted = (
                            self._paused
                            or self._failed
                            or execution.cancelled
                            or execution.session_id in self._closed
                            or seq != self._control_seq
                        )
                    if interrupted:
                        unavailable = None
                        continue
                    # No lease was allocated. Allow health to recover without
                    # migrating a bound session. Bound continuous unavailability
                    # per control epoch; pause/resume starts a fresh budget.
                    now = time.monotonic()
                    if unavailable is None or unavailable[0] != seq:
                        unavailable = (seq, now + self.control_timeout)
                    elif now >= unavailable[1]:
                        await self.fail_pool(session, phase="unavailable", error=exc)
                        raise RoutingError("CONTROL_TIMEOUT") from exc
                    await asyncio.sleep(0.25)
                    continue
                if exc.code not in ("SESSION_CLOSED", "STALE_RUN", "CLOSED"):
                    await self.fail_pool(session, phase="acquire", error=exc)
                raise
            unavailable = None
            with self._lock:
                # Registration and pause/close are mutually exclusive. Once
                # registered, the task owns terminal response + release, even
                # during cancellation. Pool draining also waits for this lease.
                send = not (
                    self._paused
                    or self._failed
                    or execution.cancelled
                    or execution.session_id in self._closed
                    or seq != self._control_seq
                )
                generation = asyncio.create_task(generate(lease)) if send else None
            phase = "release_not_sent"
            try:
                if generation is None:
                    await self.release(session, lease, "not_sent")
                    continue
                phase = "generate"
                try:
                    result, outcome = await generation
                except GenerationRejectedError:
                    # The adapter established that nothing was scheduled. A
                    # release failure still follows the fail-closed path below.
                    phase = "release_rejected"
                    await self.release(session, lease, "failed")
                    raise
                phase = "release_terminal"
                await self.release(session, lease, outcome)
                return result, lease.weight_version
            except GenerationRejectedError:
                raise
            except BaseException as exc:
                # A timeout/disconnect/5xx or an unparseable response cannot
                # establish that SGLang has stopped. Do not decrement its lease.
                frames = [
                    f"{frame.filename.rsplit('/', 1)[-1]}:{frame.lineno}:{frame.name}"
                    for frame in traceback.extract_tb(exc.__traceback__)
                ]
                logger.error(
                    "ROUTED_EXECUTION_UNCERTAIN phase=%s error_type=%s "
                    "http_status=%s backend=%s lease=%s version=%d frames=%s",
                    phase,
                    type(exc).__name__,
                    exc.status
                    if isinstance(exc, aiohttp.ClientResponseError)
                    else None,
                    lease.backend_id,
                    lease.lease_id,
                    lease.weight_version,
                    frames,
                )
                await self.fail_pool(session, phase=phase, error=exc, lease=lease)
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise RoutingError("EXECUTION_UNCERTAIN") from exc
