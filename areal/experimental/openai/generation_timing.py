# SPDX-License-Identifier: Apache-2.0

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


class GenerationTiming:
    """Engine time for all requests belonging to one proxy session."""

    def __init__(self, *, capture_spans: bool):
        self._lock = threading.Lock()
        self._active_generations = 0
        self._busy_since = 0.0
        self._busy_seconds = 0.0
        self._generation_spans: list[tuple[float, float]] | None = (
            [] if capture_spans else None
        )

    @contextmanager
    def time_generation(self) -> Iterator[None]:
        """Count overlapping engine calls once within this proxy session."""
        with self._lock:
            started = time.monotonic()
            start_ts = time.time() if self._generation_spans is not None else None
            if self._active_generations == 0:
                self._busy_since = started
            self._active_generations += 1
        try:
            yield
        finally:
            with self._lock:
                ended = time.monotonic()
                self._active_generations -= 1
                if self._active_generations == 0:
                    self._busy_seconds += ended - self._busy_since
                if self._generation_spans is not None and start_ts is not None:
                    self._generation_spans.append(
                        (start_ts, start_ts + (ended - started))
                    )

    def snapshot(self) -> dict[str, Any]:
        """Snapshot the busy-time union and completed spans at session close."""
        with self._lock:
            result: dict[str, Any] = {}
            if self._active_generations == 0:
                result["inference_wall_s"] = self._busy_seconds
            if self._generation_spans is not None:
                result["generation_spans"] = sorted(self._generation_spans)
            return result
