# SPDX-License-Identifier: Apache-2.0

"""Bounded, opt-in event stream for v1 proxy session timing."""

from __future__ import annotations

import time
import uuid
from collections import deque
from threading import Lock
from typing import Any

RL_SESSION_TRACE_EVENTS_PATHNAME = "rl/session_trace/events"


class ProxySessionTrace:
    """Record timestamped session transitions without logging every request.

    The controller reads events by cursor. A bounded buffer prevents tracing
    from growing without limit if the controller stops collecting. A lost
    cursor is reported explicitly so missing time remains unattributed.
    """

    def __init__(self, max_events: int = 250_000) -> None:
        self._lock = Lock()
        self._events: deque[dict[str, Any]] = deque(maxlen=max_events)
        self._next_seq = 1
        self._generating: dict[str, int] = {}
        self._active_sessions: dict[str, str] = {}
        self._server_generates: dict[tuple[str, str | None, float], float] = {}

    def _append(
        self,
        session_uuid: str,
        kind: str,
        *,
        at: float | None = None,
        **details: Any,
    ) -> None:
        event = {
            **details,
            "seq": self._next_seq,
            "session_id": self._active_sessions[session_uuid],
            "session_uuid": session_uuid,
            "kind": kind,
            "at": time.time() if at is None else at,
        }
        self._events.append(event)
        self._next_seq += 1

    def start_session(
        self,
        session_id: str,
        *,
        session_uuid: str | None = None,
    ) -> str:
        with self._lock:
            session_uuid = session_uuid or uuid.uuid4().hex
            self._active_sessions[session_uuid] = session_id
            self._append(session_uuid, "session_start")
            return session_uuid

    def end_session(self, session_uuid: str) -> None:
        with self._lock:
            if session_uuid not in self._active_sessions:
                return
            at = time.time()
            if self._generating.pop(session_uuid, 0):
                self._append(session_uuid, "generate_end", at=at)
            self._append(session_uuid, "session_end", at=at)
            del self._active_sessions[session_uuid]
            for key in tuple(self._server_generates):
                if key[0] == session_uuid:
                    del self._server_generates[key]

    def begin_generate(self, session_uuid: str) -> None:
        with self._lock:
            if session_uuid not in self._active_sessions:
                return
            count = self._generating.get(session_uuid, 0)
            self._generating[session_uuid] = count + 1
            if count == 0:
                self._append(session_uuid, "generate_start")

    def end_generate(self, session_uuid: str) -> None:
        with self._lock:
            if session_uuid not in self._active_sessions:
                return
            count = self._generating.get(session_uuid, 0)
            if count <= 0:
                return
            if count == 1:
                del self._generating[session_uuid]
                self._append(session_uuid, "generate_end")
            else:
                self._generating[session_uuid] = count - 1

    def record_server_generate(
        self,
        session_uuid: str,
        started_at: float,
        ended_at: float,
        *,
        source_id: str | None = None,
        **metadata: int | str | None,
    ) -> bool:
        """Record an SGLang server generation interval."""
        with self._lock:
            if session_uuid not in self._active_sessions:
                return False
            key = (session_uuid, source_id, started_at)
            if self._server_generates.get(key) == ended_at:
                return True
            self._server_generates[key] = ended_at
            self._append(
                session_uuid,
                "server_generate",
                at=ended_at,
                started_at=started_at,
                ended_at=ended_at,
                source_id=source_id,
                **{k: v for k, v in metadata.items() if v is not None},
            )
            return True

    def events_after(self, cursor: int, limit: int = 10_000) -> dict[str, Any]:
        with self._lock:
            oldest = self._events[0]["seq"] if self._events else self._next_seq
            lost = cursor < oldest - 1
            events = [event for event in self._events if event["seq"] > cursor][:limit]
            next_cursor = events[-1]["seq"] if events else max(cursor, oldest - 1)
            return {
                "events": events,
                "next_cursor": next_cursor,
                "lost": lost,
                "latest_seq": self._next_seq - 1,
            }
