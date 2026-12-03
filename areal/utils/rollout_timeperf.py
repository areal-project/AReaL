# SPDX-License-Identifier: Apache-2.0

"""Controller-side v1 session timing collection and additive rollout attribution."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import httpx

from areal.experimental.openai.proxy.session_trace import (
    RL_SESSION_TRACE_EVENTS_PATHNAME,
)

ROLLOUT_TRACE_COLLECT_INTERVAL_SECONDS = 60.0

step_phase_recorder: ContextVar[Callable[[str, float, float], None] | None] = (
    ContextVar("step_phase_recorder", default=None)
)


@contextmanager
def track_step_phase(phase: str) -> Iterator[None]:
    recorder = step_phase_recorder.get()
    if recorder is None:
        yield
        return
    started_at = time.time()
    try:
        yield
    finally:
        recorder(phase, started_at, time.time())


@dataclass
class SessionTiming:
    session_id: str
    session_uuid: str | None = None
    started_at: float | None = None
    ended_at: float | None = None
    generate_started_at: float | None = None
    generate_intervals: list[tuple[float, float]] = field(default_factory=list)
    phase_intervals: dict[tuple[str, str | None, float], float | None] = field(
        default_factory=dict
    )

    def apply(self, event: dict[str, Any]) -> None:
        kind = event["kind"]
        at = float(event["at"])
        if kind == "session_start":
            self.started_at = at
            self.session_uuid = event.get("session_uuid")
        elif kind == "session_end":
            self.ended_at = at
            if self.generate_started_at is not None:
                self.generate_intervals.append((self.generate_started_at, at))
                self.generate_started_at = None
        elif kind == "generate_start":
            if self.generate_started_at is None:
                self.generate_started_at = at
        elif kind == "generate_end":
            if self.generate_started_at is not None:
                self.generate_intervals.append((self.generate_started_at, at))
                self.generate_started_at = None
        elif kind == "phase_interval":
            phase = str(event["phase"])
            start = float(event["started_at"])
            end_value = event.get("ended_at")
            source_id = event.get("source_id")
            self.phase_intervals[(phase, source_id, start)] = (
                float(end_value) if end_value is not None else None
            )

    def boundaries(
        self, *, server_generate: bool = False
    ) -> list[tuple[float, str, int]]:
        if self.started_at is None:
            return []
        boundaries = [(self.started_at, "session", 1)]
        if self.ended_at is not None:
            boundaries.append((self.ended_at, "session", -1))
        if not server_generate:
            for start, end in self.generate_intervals:
                boundaries.extend(((start, "generate", 1), (end, "generate", -1)))
        if self.generate_started_at is not None:
            phase = "generate_pending" if server_generate else "generate"
            boundaries.append((self.generate_started_at, phase, 1))
        for (phase, _, start), end in self.phase_intervals.items():
            if phase == "server_generate":
                if not server_generate or end is None:
                    continue
                phase = "generate"
            boundaries.append((start, phase, 1))
            if end is not None:
                boundaries.append((end, phase, -1))
        return boundaries

    @staticmethod
    def category(
        values: dict[str, int], *, prefer_server_generate: bool = False
    ) -> str | None:
        if values.get("session", 0) <= 0:
            return None
        if prefer_server_generate and values.get("generate", 0) > 0:
            return "generate"
        for phase in (
            "pre_process",
            "post_process",
            "schedule_requests",
            "data_collect",
            "generate",
            "generate_pending",
        ):
            if values.get(phase, 0) > 0:
                return phase
        return "other"


class RolloutTraceObserver:
    """Poll proxy events and attribute step rollout wall time by phase."""

    PHASES = (
        "schedule_requests",
        "pre_process",
        "generate",
        "generate_pending",
        "post_process",
        "data_collect",
        "other",
    )

    def __init__(
        self,
        proxy_addrs: list[str],
        admin_api_key: str,
        logger: Any,
        use_sglang_server_timing: bool = False,
    ) -> None:
        self.proxy_addrs = list(proxy_addrs)
        self.admin_api_key = admin_api_key
        self.logger = logger
        self.use_sglang_server_timing = use_sglang_server_timing
        self._cursors = dict.fromkeys(self.proxy_addrs, 0)
        self._sessions: dict[tuple[str, str], SessionTiming] = {}
        self._controller_intervals: list[tuple[str, float, float]] = []
        self._lock = threading.Lock()
        self._poll_lock = threading.Lock()
        self._poll_condition = threading.Condition()
        self._stopped = False
        self._poll_requested = False
        self._started_generation = 0
        self._completed_generation = 0
        self._last_poll_succeeded = False
        self._thread: threading.Thread | None = None
        self._unreliable = False

    @contextmanager
    def active_step(self):
        token = step_phase_recorder.set(self.record_controller_interval)
        try:
            yield
        finally:
            step_phase_recorder.reset(token)

    def record_controller_interval(
        self, phase: str, started_at: float, ended_at: float
    ) -> None:
        if phase not in {"schedule_requests", "data_collect"}:
            raise ValueError(f"Unsupported controller rollout phase: {phase}")
        if ended_at <= started_at:
            return
        with self._lock:
            self._controller_intervals.append((phase, started_at, ended_at))

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="rollout-trace-observer", daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        with self._poll_condition:
            self._stopped = True
            self._poll_condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None

    def request_poll(self) -> int:
        """Wake the collector and target a cycle starting after this request."""
        with self._poll_condition:
            self._poll_requested = True
            self._poll_condition.notify_all()
            return self._started_generation + 1

    def wait_for_poll(self, target_generation: int, timeout: float = 0.5) -> bool:
        """Return whether a fresh, successful cycle finished within the budget."""
        with self._poll_condition:
            if self._thread is None:
                return False
            self._poll_condition.wait_for(
                lambda: self._completed_generation >= target_generation
                or self._stopped,
                timeout=timeout,
            )
            return (
                self._completed_generation >= target_generation
                and self._last_poll_succeeded
            )

    def _run(self) -> None:
        while True:
            with self._poll_condition:
                if self._stopped:
                    return
                self._started_generation += 1
                self._poll_requested = False
            succeeded = False
            try:
                succeeded = self.poll_once()
            except Exception:
                self.logger.exception("Rollout trace observer failed; will retry")
            with self._poll_condition:
                self._last_poll_succeeded = succeeded
                self._completed_generation = self._started_generation
                self._poll_condition.notify_all()
                self._poll_condition.wait_for(
                    lambda: self._poll_requested or self._stopped,
                    timeout=ROLLOUT_TRACE_COLLECT_INTERVAL_SECONDS,
                )

    def poll_once(self) -> bool:
        if not self.proxy_addrs:
            return True
        with (
            self._poll_lock,
            ThreadPoolExecutor(max_workers=min(16, len(self.proxy_addrs))) as pool,
        ):
            return all(list(pool.map(self._poll_proxy, self.proxy_addrs)))

    def _poll_proxy(self, addr: str) -> bool:
        with httpx.Client(timeout=5.0) as client:
            for _ in range(32):
                try:
                    response = client.get(
                        f"{addr.rstrip('/')}/{RL_SESSION_TRACE_EVENTS_PATHNAME}",
                        params={"after": self._cursors[addr]},
                        headers={"Authorization": f"Bearer {self.admin_api_key}"},
                    )
                    response.raise_for_status()
                    batch = response.json()
                    events = batch["events"]
                    next_cursor = int(batch["next_cursor"])
                    latest_seq = int(batch["latest_seq"])
                except (httpx.HTTPError, ValueError, KeyError, TypeError):
                    self.logger.warning(
                        "Rollout trace collection failed for proxy %s", addr
                    )
                    return False
                if batch.get("lost"):
                    self.logger.warning(
                        "Rollout trace event buffer overflowed on proxy %s; "
                        "step attribution will remain in other",
                        addr,
                    )
                with self._lock:
                    if batch.get("lost"):
                        self._unreliable = True
                    for event in events:
                        session_id = str(event["session_id"])
                        session_uuid = event.get("session_uuid")
                        key = (
                            addr,
                            session_uuid
                            if isinstance(session_uuid, str) and session_uuid
                            else session_id,
                        )
                        session = self._sessions.get(key)
                        if session is None or (
                            event["kind"] == "session_start"
                            and session.ended_at is not None
                        ):
                            session = SessionTiming(session_id=session_id)
                            self._sessions[key] = session
                        session.apply(event)
                self._cursors[addr] = next_cursor
                if next_cursor >= latest_seq:
                    return True
        self.logger.warning("Rollout trace did not catch up with proxy %s", addr)
        return False

    def attribute_step(
        self, started_at: float, ended_at: float, parent_seconds: float
    ) -> dict[str, float]:
        """Divide each wall-clock slice equally among active session phases."""
        with self._lock:
            if ended_at <= started_at or self._unreliable:
                return {
                    name: parent_seconds if name == "other" else 0.0
                    for name in self.PHASES
                }
            boundaries = [
                (at, key, phase, delta)
                for key, session in self._sessions.items()
                for at, phase, delta in session.boundaries(
                    server_generate=self.use_sglang_server_timing
                )
                if at <= ended_at
            ]
            for index, (phase, start, end) in enumerate(self._controller_intervals):
                if start >= ended_at or end <= started_at:
                    continue
                key = ("__rollout_controller__", str(index))
                boundaries.extend(
                    (
                        (start, key, "session", 1),
                        (start, key, phase, 1),
                        (end, key, phase, -1),
                        (end, key, "session", -1),
                    )
                )
        boundaries.sort(key=lambda item: item[0])
        state: dict[tuple[str, str], dict[str, int]] = {}
        counts = dict.fromkeys(self.PHASES, 0)
        attributed = dict.fromkeys(self.PHASES, 0.0)
        previous = started_at

        for at, key, phase, delta in boundaries + [(ended_at, ("", ""), "", 0)]:
            if at > started_at:
                duration = max(0.0, min(at, ended_at) - previous)
                active_count = sum(counts.values())
                if active_count:
                    for name, count in counts.items():
                        attributed[name] += duration * count / active_count
                else:
                    attributed["other"] += duration
                previous = min(at, ended_at)
            if not phase:
                break
            values = state.setdefault(key, {})
            before = SessionTiming.category(
                values, prefer_server_generate=self.use_sglang_server_timing
            )
            values[phase] = values.get(phase, 0) + delta
            after = SessionTiming.category(
                values, prefer_server_generate=self.use_sglang_server_timing
            )
            if before is not None:
                counts[before] -= 1
            if after is not None:
                counts[after] += 1

        wall_seconds = ended_at - started_at
        result = {
            name: max(0.0, seconds * parent_seconds / wall_seconds)
            for name, seconds in attributed.items()
        }
        known = sum(value for name, value in result.items() if name != "other")
        if known > parent_seconds:
            scale = parent_seconds / known
            for name in result:
                if name != "other":
                    result[name] *= scale
            known = parent_seconds
        result["other"] = parent_seconds - known
        return result

    def prune_completed(self, before: float) -> None:
        """Drop sessions that cannot affect a future rollout window."""
        with self._lock:
            self._controller_intervals = [
                interval
                for interval in self._controller_intervals
                if interval[2] > before
            ]
            for key, session in tuple(self._sessions.items()):
                if session.ended_at is not None and session.ended_at <= before:
                    del self._sessions[key]
