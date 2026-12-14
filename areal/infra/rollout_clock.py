# SPDX-License-Identifier: Apache-2.0
"""Arena rollout-active-v1 owner and trusted inline launch context."""

from __future__ import annotations

import hashlib
import os
import secrets
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field

import httpx

POLICY = "rollout-active-v1"
_RENEW_INTERVAL_SECONDS = 30


@dataclass(frozen=True)
class LaunchClock:
    """Worker capability scoped to binding new tasks in one Arena domain."""

    base_url: str
    domain_id: str
    sender: str
    binding_token: str = field(repr=False)
    max_pause_ms: int

    def launch(self, base_url: str) -> dict[str, str]:
        if base_url.rstrip("/") != self.base_url:
            raise ValueError("Arena launch must use its rollout clock's OpenAPI base")
        return {
            "domain_id": self.domain_id,
            "sender": self.sender,
            "binding_token": self.binding_token,
            "launch_id": uuid.uuid4().hex,
        }

    def verify_launch(self, status: int, payload: object) -> None:
        from areal.infra.workflow_executor import WorkflowContractError

        if (
            status != 202
            or not isinstance(payload, dict)
            or not payload.get("task_id")
            or not payload.get("job_id")
            or payload.get("clock_policy") != POLICY
            or payload.get("max_pause_ms") != self.max_pause_ms
        ):
            raise WorkflowContractError(
                "Arena did not acknowledge the requested rollout clock"
            )


current_launch_clock: ContextVar[LaunchClock | None] = ContextVar(
    "current_launch_clock", default=None
)


@contextmanager
def inline_clock(clock: LaunchClock | None):
    token = current_launch_clock.set(clock)
    try:
        yield
    finally:
        current_launch_clock.reset(token)


def wall_timeout(timeout: float | None, max_pause_ms: int) -> float | None:
    return None if timeout is None else timeout + max_pause_ms / 1000


class ClockOwner:
    """Single writer. The controller creates both secrets after workers start."""

    def __init__(
        self,
        base_url: str,
        bearer: str,
        senders: list[str],
        max_pause_ms: int,
        lifetime_ms: int,
        *,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.domain = uuid.uuid4().hex
        self.max_pause_ms = max_pause_ms
        self._token = secrets.token_urlsafe(32)
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._failed = False
        self._health_check: Callable[[], None] | None = None
        self._fail_dispatchers: Callable[[Exception], None] | None = None
        self.closed = False
        self._client = httpx.Client(
            headers={
                "Authorization": f"Bearer {bearer}",
                "X-Rollout-Owner": secrets.token_urlsafe(32),
            },
            timeout=5,
            transport=transport,
            follow_redirects=False,
        )
        self.ready = dict.fromkeys(senders, True)
        self.revision = 1
        try:
            status = self._request(
                "PUT",
                "",
                {
                    "run_id": self.domain,
                    "pool_id": "rollout",
                    "senders": senders,
                    "max_pause_ms": max_pause_ms,
                    "lifetime_ms": lifetime_ms,
                    "bind_sha256": hashlib.sha256(self._token.encode()).hexdigest(),
                },
            )
            self._verify(status, self.ready, 1, False)
        except BaseException:
            self._client.close()
            raise
        self._thread = threading.Thread(
            target=self._renew, name="arena-clock-lease", daemon=True
        )
        self._thread.start()

    def _request(self, method: str, suffix: str, body: dict | None = None) -> dict:
        url = f"{self.base_url}/openapi/v1/rollout-clocks/{self.domain}{suffix}"
        for attempt in range(3):
            try:
                response = self._client.request(method, url, json=body)
            except httpx.TransportError:
                if attempt == 2:
                    raise RuntimeError("Arena rollout clock transport failed") from None
            else:
                if response.is_success:
                    return response.json()
                if (
                    response.status_code not in (408, 429, 500, 502, 503, 504)
                    or attempt == 2
                ):
                    raise RuntimeError(
                        f"Arena rollout clock returned HTTP {response.status_code}"
                    )
            time.sleep(0.1 * (attempt + 1))
        raise AssertionError("unreachable")

    def _verify(self, status: dict, ready: dict, revision: int, closed: bool) -> None:
        if (
            status.get("policy") != POLICY
            or status.get("revision") != revision
            or status.get("max_pause_ms") != self.max_pause_ms
            or status.get("ready") != ready
            or status.get("closed") is not closed
            or not isinstance(status.get("lease_until_ms"), int)
        ):
            raise RuntimeError("Inconsistent Arena rollout clock acknowledgment")

    def binding(self, sender: str) -> LaunchClock:
        if sender not in self.ready:
            raise ValueError("Unknown Arena rollout sender")
        return LaunchClock(
            self.base_url, self.domain, sender, self._token, self.max_pause_ms
        )

    def watch(
        self,
        health_check: Callable[[], None],
        fail_dispatchers: Callable[[Exception], None],
    ) -> None:
        with self._lock:
            self._health_check = health_check
            self._fail_dispatchers = fail_dispatchers

    def check(self) -> None:
        with self._lock:
            if self._failed or self._stopped.is_set():
                raise RuntimeError("Arena rollout clock is unavailable")
            self._verify(self._request("GET", ""), self.ready, self.revision, False)

    def _renew_once(self) -> None:
        with self._lock:
            if self._stopped.is_set():
                return
            if self._health_check:
                self._health_check()
            self._verify(
                self._request("POST", "/renew", {}), self.ready, self.revision, False
            )

    def _renew(self) -> None:
        while not self._stopped.wait(_RENEW_INTERVAL_SECONDS):
            try:
                self._renew_once()
            except Exception:
                self._stopped.set()
                try:
                    self.set(close=True)
                except Exception:
                    # The owner lease will expire if the gateway cannot confirm close.
                    pass
                finally:
                    if self._fail_dispatchers:
                        self._fail_dispatchers(
                            RuntimeError(
                                "Arena rollout clock lease or pool health failed"
                            )
                        )
                return

    def set(self, sender: str | None = None, *, close: bool = False) -> None:
        with self._lock:
            if self.closed and close:
                return
            if self.closed or ((self._failed or self._stopped.is_set()) and not close):
                raise RuntimeError("Arena rollout clock is unavailable")
            ready = {name: name == sender for name in self.ready}
            try:
                if self.ready == ready and not close:
                    self._verify(self._request("GET", ""), ready, self.revision, False)
                    return
                body = {
                    "command_id": uuid.uuid4().hex,
                    "expected_revision": self.revision,
                    "ready": ready,
                    "close": close,
                }
                self._verify(
                    self._request("POST", "/state", body),
                    ready,
                    self.revision + 1,
                    close,
                )
                self.revision += 1
                self.ready = ready
                self.closed = close
            except BaseException:
                self._failed = True
                self._stopped.set()
                raise

    def close(self) -> None:
        if self._client.is_closed:
            if not self.closed:
                raise RuntimeError("Arena rollout clock close was not acknowledged")
            return
        self._stopped.set()
        try:
            self.set(close=True)
        finally:
            self._thread.join()
            self._client.close()


class RolloutClockPool:
    """Serialize real pool transitions. An incomplete handoff is terminal."""

    def __init__(self, owner: ClockOwner):
        self.owner = owner
        self._lock = threading.RLock()
        self._failed = False
        self.generating = True
        self.offloaded: set[str] = set()

    @contextmanager
    def transition(self, stop_on_failure: Callable[[], None] | None = None):
        with self._lock:
            if self._failed or self.owner.closed:
                raise RuntimeError("Arena rollout clock pool is unavailable")
            try:
                yield
            except BaseException:
                self._failed = True
                with suppress(Exception):
                    self.owner.close()
                if stop_on_failure is not None:
                    # A partial resume needs a physical stop even if Arena is offline.
                    with suppress(Exception):
                        stop_on_failure()
                raise

    def pause(self, stop: Callable[[], None]) -> None:
        with self.transition():
            shutting_senders = any(self.owner.ready.values())
            self.owner.set()
            if shutting_senders:
                stop()

    def resume(
        self, sender: str, start: Callable[[], None], stop: Callable[[], None]
    ) -> None:
        with self.transition(stop_on_failure=stop):
            if not self.generating or self.offloaded:
                raise RuntimeError(
                    "Cannot admit sender while the inference pool is unavailable"
                )
            if any(
                ready and name != sender for name, ready in self.owner.ready.items()
            ):
                raise RuntimeError("Pause the previous rollout sender before switching")
            self.owner.check()
            start()
            self.owner.set(sender)

    def close(self) -> None:
        with self._lock:
            self.owner.close()


def configured_pause_ms() -> int:
    value = os.environ.get("AREAL_ARENA_MAX_PAUSE_MS")
    if value is None:
        return 0
    pause_ms = int(value)
    if not 0 < pause_ms <= 86_400_000:
        raise ValueError("AREAL_ARENA_MAX_PAUSE_MS must be between 1 and 86400000")
    return pause_ms
