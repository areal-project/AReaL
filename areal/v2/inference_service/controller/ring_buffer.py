# SPDX-License-Identifier: Apache-2.0

"""Bounded freshness trajectory ring buffer and single-instance Rollout replica record."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass
class ReplicaRecord:
    """Single-instance Rollout lifecycle record managed by RolloutControllerV2."""

    instance_id: int
    backend_addr: str
    tp: int
    pp: int
    gpu_slots: tuple[int, ...]
    forked_owners: list[tuple[str, str, int]]
    state: str = "ACTIVE"  # "WARMING" | "ACTIVE" | "DRAINING" | "RELEASING"
    version: int = 0
    health_ready: bool = True


class TrajectoryRingBuffer:
    """Non-blocking bounded trajectory ring buffer with version freshness eviction.

    Capacity C_buf = (max_staleness + 1) * batch_size. Enqueueing never blocks
    foreground serving; overflow or version expiration (v_curr - v_r > max_staleness)
    evicts the oldest sample and logs a ``stale_dropped`` event.
    """

    def __init__(
        self,
        batch_size: int,
        max_staleness: int,
        event_writer: Any | None = None,
    ) -> None:
        self.batch_size = max(1, int(batch_size))
        self.max_staleness = max(0, int(max_staleness))
        self.capacity = (self.max_staleness + 1) * self.batch_size
        self._queue: deque[dict[str, Any]] = deque()
        self.evicted_count: int = 0
        self._event_writer = event_writer

    def _record_eviction(self, item: dict[str, Any], reason: str) -> None:
        self.evicted_count += 1
        if self._event_writer is not None:
            try:
                self._event_writer.write(
                    "stale_dropped",
                    request_id=item.get("session_id"),
                    session_id=item.get("session_id"),
                    trajectory_id=item.get("trajectory_id"),
                    version=item.get("version"),
                    reason=reason,
                    at=time.time(),
                )
            except Exception:
                pass

    def push(self, item: dict[str, Any], current_version: int) -> None:
        self.evict_stale(current_version)
        while len(self._queue) >= self.capacity:
            old = self._queue.popleft()
            self._record_eviction(old, "ring_buffer_overflow")
        self._queue.append(item)

    def evict_stale(self, current_version: int) -> int:
        dropped = 0
        while self._queue:
            ver = self._queue[0].get("version")
            if ver is not None and current_version - int(ver) > self.max_staleness:
                old = self._queue.popleft()
                self._record_eviction(old, "version_staleness")
                dropped += 1
            else:
                break
        return dropped

    def pop_valid(self, current_version: int) -> dict[str, Any] | None:
        self.evict_stale(current_version)
        return self._queue.popleft() if self._queue else None

    def snapshot(self) -> list[dict[str, Any]]:
        return list(self._queue)

    def __len__(self) -> int:
        return len(self._queue)

    def clear(self) -> None:
        self._queue.clear()
