# SPDX-License-Identifier: Apache-2.0

"""Reusable metadata client and sender fence for direct backend generation."""

from __future__ import annotations

import asyncio
import random
import time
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
    POOL_RETRY_KEY,
    LeaseResponse,
    RoutingError,
)

logger = logging.getLogger("BackendRouter")

_ROUTE_PROBE_INTERVAL = 1.0
_METADATA_ATTEMPT_TIMEOUT = 5.0
_METADATA_RETRY_DELAY = 0.1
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


class GenerationConnectionError(GenerationRejectedError):
    """A routed generation could not connect to the selected backend."""

    code = "generation_connection_failed"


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
        self._probe_at: dict[str, float] = {}
        self._unavailable_until: dict[str, float] = {}

    def set_sender_state(self, paused: bool, control_seq: int) -> None:
        with self._lock:
            if control_seq < self._control_seq or (
                control_seq == self._control_seq and paused != self._paused
            ):
                raise RoutingError("STALE_CONTROL")
            if self._failed and not paused:
                raise RoutingError("FAILED")
            if control_seq != self._control_seq:
                self._probe_at.clear()
                self._unavailable_until.clear()
            self._paused = paused
            self._control_seq = control_seq

    def _claim_route_probe(
        self, retry_key: str | None
    ) -> tuple[float, dict[str, float]]:
        keys = (POOL_RETRY_KEY,)
        if retry_key is not None and retry_key != POOL_RETRY_KEY:
            keys += (retry_key,)
        with self._lock:
            now = time.monotonic()
            active = [key for key in keys if key in self._probe_at]
            if not active:
                return 0.0, {}
            wait = max(self._probe_at[key] - now for key in active)
            if wait > 0:
                return wait, {}
            due = now + _ROUTE_PROBE_INTERVAL + random.uniform(0, 0.25)
            claimed = dict.fromkeys(active, due)
            self._probe_at.update(claimed)
            return 0.0, claimed

    def _record_route_probe(
        self,
        seq: int,
        claimed: dict[str, float],
        *,
        retry_key: str | None = None,
        backend_id: str | None = None,
    ) -> bool:
        opened = []
        timed_out = False
        with self._lock:
            if seq != self._control_seq or self._paused or self._failed:
                return False
            for key, due in claimed.items():
                # A backend-scoped response proves the pool is serving others.
                if key != retry_key and self._probe_at.get(key) == due:
                    opened.append(key)
            # A fresh caller can acquire a recovered backend without probing it.
            if backend_id is not None:
                key = f"backend:{backend_id}"
                if key not in claimed and key in self._probe_at:
                    opened.append(key)
            for key in opened:
                self._probe_at.pop(key)
                self._unavailable_until.pop(key, None)
            deferred = retry_key is not None and retry_key not in self._probe_at
            if retry_key is not None:
                now = time.monotonic()
                deadline = self._unavailable_until.setdefault(
                    retry_key, now + self.control_timeout
                )
                timed_out = now >= deadline
                if deferred:
                    self._probe_at[retry_key] = min(
                        now + _ROUTE_PROBE_INTERVAL, deadline
                    )
                elif not timed_out:
                    self._probe_at[retry_key] = min(self._probe_at[retry_key], deadline)
        for key in opened:
            logger.info("Router admission probe reopened scope=%s", key)
        if deferred:
            logger.info("Router admission probe deferred scope=%s", retry_key)
        return timed_out

    async def _post(
        self, session: aiohttp.ClientSession, path: str, body: dict
    ) -> dict:
        deadline = time.monotonic() + self.metadata_timeout
        attempts = 0
        error_type = "TimeoutError"
        while (remaining := deadline - time.monotonic()) > 0:
            attempts += 1
            attempt_timeout = min(_METADATA_ATTEMPT_TIMEOUT, remaining)
            try:
                async with (
                    asyncio.timeout(attempt_timeout),
                    session.post(
                        self.router_addr + path,
                        json=body,
                        headers=self.headers,
                        timeout=aiohttp.ClientTimeout(total=attempt_timeout),
                    ) as response,
                ):
                    data = await response.json()
                    if not isinstance(data, dict):
                        raise ValueError(
                            "Router metadata response is not a JSON object"
                        )
                    if response.status == 200:
                        if path != "/route" and data.get("status") != "ok":
                            raise ValueError(
                                "Router metadata update was not acknowledged"
                            )
                        return data
                    detail = data.get("detail", {})
                    code = detail.get("code") if isinstance(detail, dict) else None
                    if isinstance(code, str) and code:
                        key = detail.get("retry_key")
                        raise RoutingError(
                            code,
                            retry_key=key if isinstance(key, str) else None,
                        )
                    response.raise_for_status()
                    raise RoutingError("INVALID_RESPONSE")
            except (TimeoutError, aiohttp.ClientError, ValueError, RuntimeError) as exc:
                error_type = type(exc).__name__
                if deadline - time.monotonic() <= _METADATA_RETRY_DELAY:
                    break
                await asyncio.sleep(_METADATA_RETRY_DELAY)
        # Exception text can contain request URLs or credentials.
        logger.warning(
            "Router metadata request exhausted retries: "
            "operation=%s attempts=%d error_type=%s session_closed=%s",
            path,
            attempts,
            error_type,
            session.closed,
        )
        raise RoutingError("METADATA_UNCERTAIN")

    async def _cancel_uncertain_acquire(
        self, session: aiohttp.ClientSession, request: dict
    ) -> None:
        try:
            # A separate connector can reconcile a lost response from the data
            # connector. No backend generation was scheduled for this ID.
            async with aiohttp.ClientSession() as metadata_session:
                await self._post(metadata_session, "/routing/cancel_acquire", request)
        except RoutingError as exc:
            if exc.code != "STALE_RUN":
                await self.fail_pool(session)
            raise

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

    async def fail_pool(self, session: aiohttp.ClientSession) -> None:
        with self._lock:
            self._failed = True
            self._paused = True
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
        retry_key: str | None = None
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
                retry_key = None
                await asyncio.sleep(0.05)
                continue
            delay, claimed = self._claim_route_probe(retry_key)
            if delay > 0:
                await asyncio.sleep(delay)
                continue
            # The ID is reused by _post's HTTP retries, never by a second generate.
            request = {
                **self.identity,
                "target": "backend",
                "request_id": uuid.uuid4().hex,
                "session_id": execution.session_id,
            }
            try:
                try:
                    lease = LeaseResponse.model_validate(
                        await self._post(session, "/route", request)
                    )
                except ValidationError as exc:
                    raise RoutingError("METADATA_UNCERTAIN") from exc
            except RoutingError as exc:
                if exc.code == "PAUSED":
                    retry_key = None
                    await asyncio.sleep(0.05)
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
                        retry_key = None
                        continue
                    # A shared scope budget survives probe rotation between tasks.
                    retry_key = exc.retry_key or POOL_RETRY_KEY
                    if self._record_route_probe(seq, claimed, retry_key=retry_key):
                        if retry_key == POOL_RETRY_KEY:
                            await self.fail_pool(session)
                        raise RoutingError(
                            "CONTROL_TIMEOUT", retry_key=retry_key
                        ) from exc
                    continue
                if exc.code == "METADATA_UNCERTAIN":
                    await self._cancel_uncertain_acquire(session, request)
                    raise RoutingError("ACQUIRE_CANCELLED") from exc
                if exc.code not in ("SESSION_CLOSED", "STALE_RUN", "CLOSED"):
                    await self.fail_pool(session)
                raise
            self._record_route_probe(seq, claimed, backend_id=lease.backend_id)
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
            try:
                if generation is None:
                    await self.release(session, lease, "not_sent")
                    continue
                try:
                    result, outcome = await generation
                except GenerationRejectedError:
                    # The adapter established that nothing was scheduled. A
                    # release failure still follows the fail-closed path below.
                    await self.release(session, lease, "failed")
                    raise
                await self.release(session, lease, outcome)
                return result, lease.weight_version
            except GenerationRejectedError:
                raise
            except BaseException as exc:
                # A timeout/disconnect/5xx or an unparseable response cannot
                # establish that SGLang has stopped. Do not decrement its lease.
                await self.fail_pool(session)
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise RoutingError("EXECUTION_UNCERTAIN") from exc
