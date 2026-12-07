# SPDX-License-Identifier: Apache-2.0

"""Version-filtered trajectory queue and single-instance Rollout replica record."""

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
    peer_copy_pending: bool = False
    peer_loader_dir: str | None = None


class TrajectoryRingBuffer:
    """FIFO of completed trajectories, retained while their policy version is usable."""

    def __init__(
        self,
        batch_size: int,
        max_staleness: int,
        event_writer: Any | None = None,
    ) -> None:
        self.batch_size = max(1, int(batch_size))
        self.max_staleness = max(0, int(max_staleness))
        self.capacity = None
        self._pruned_at_version: int | None = None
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
        if self._expired(item, current_version):
            self._record_eviction(item, "version_staleness")
        else:
            self._queue.append(item)

    def _expired(self, item: dict[str, Any], current_version: int) -> bool:
        version = item.get("version")
        return (
            version is not None and current_version - int(version) > self.max_staleness
        )

    def evict_stale(self, current_version: int) -> int:
        if self._pruned_at_version == current_version:
            return 0
        self._pruned_at_version = current_version
        before = self.evicted_count
        valid = deque()
        for item in self._queue:
            if self._expired(item, current_version):
                self._record_eviction(item, "version_staleness")
            else:
                valid.append(item)
        self._queue = valid
        return self.evicted_count - before

    def pop_valid(self, current_version: int) -> dict[str, Any] | None:
        self.evict_stale(current_version)
        return self._queue.popleft() if self._queue else None

    def snapshot(self) -> list[dict[str, Any]]:
        return list(self._queue)

    def __len__(self) -> int:
        return len(self._queue)

    def clear(self) -> None:
        self._queue.clear()
