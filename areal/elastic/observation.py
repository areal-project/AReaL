# SPDX-License-Identifier: Apache-2.0

"""Live workload observations from shared run event streams."""

from __future__ import annotations

import json
import time
from pathlib import Path
from threading import Lock
from uuid import uuid4

from areal.elastic.primitives import ArrivalEvent, CompletionEvent, TrajectoryArrival


class EventWriter:
    """Each producer or DataProxy owns one append-only stream per run."""

    def __init__(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()
        self.path = directory / f"events-{uuid4().hex}.jsonl"

    def write(self, kind, **fields):
        with self.lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"kind": kind, **fields}, allow_nan=False) + "\n")


class LiveObservation:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.offsets = {}
        self.arrivals = {}
        self.trajectories = {}
        self.calls = {}
        self.origin = None

    def _read(self):
        for path in sorted(self.directory.glob("events-*.jsonl")):
            with path.open("rb") as stream:
                stream.seek(self.offsets.get(path, 0))
                while line := stream.readline():
                    if not line.endswith(b"\n"):
                        break
                    row = json.loads(line)
                    key = row.get("request_id") or row.get("session_id")
                    kind = row["kind"]
                    if kind == "call_arrival":
                        self.arrivals[key] = (
                            float(row["at"]),
                            int(row["input_tokens"]),
                        )
                    elif kind == "call":
                        self.calls[key] = row
                        self.arrivals.setdefault(
                            key, (float(row["ready_at"]), int(row["input_tokens"]))
                        )
                    elif kind == "trajectory_arrival":
                        tid = (row["session_id"], row["trajectory_id"])
                        at = float(row["at"])
                        if (
                            tid not in self.trajectories
                            or at < self.trajectories[tid][0]
                        ):
                            self.trajectories[tid] = (
                                at,
                                tuple(tuple(pair) for pair in row["turn_lengths"]),
                            )
                    self.offsets[path] = stream.tell()

    def recent_trajectories(
        self, now: float, lookback_s: float = 120.0
    ) -> tuple[TrajectoryArrival, ...]:
        return tuple(
            TrajectoryArrival(at - self.origin, turns)
            for at, turns in sorted(self.trajectories.values())
            if now - lookback_s <= at - self.origin <= now
        )

    def recent_events(
        self,
        *,
        at: float | None = None,
        arrival_lookback_s: float = 60.0,
        completion_lookback_s: float = 120.0,
    ) -> tuple[float, tuple[ArrivalEvent, ...], tuple[CompletionEvent, ...]]:
        """Return relative clock ``now`` plus recent ``ArrivalEvent`` and ``CompletionEvent`` streams."""
        at = time.time() if at is None else float(at)
        self._read()
        if self.origin is None:
            self.origin = min((v[0] for v in self.arrivals.values()), default=at)
        now = max(0.0, at - self.origin)
        arrivals = [
            ArrivalEvent(str(key), offered - self.origin, tokens)
            for key, (offered, tokens) in self.arrivals.items()
            if at - arrival_lookback_s <= offered <= at
        ]
        completions = []
        for rid, c in self.calls.items():
            comp = c.get("completed_at")
            if comp is not None and at - completion_lookback_s <= comp <= at:
                completions.append(
                    CompletionEvent(
                        str(rid),
                        c["ready_at"] - self.origin,
                        comp - self.origin,
                        c["input_tokens"],
                        c["output_tokens"],
                        float(c.get("ttft_seconds") or 0),
                        float(c.get("tpot_seconds") or 0),
                    )
                )
        cutoff = at - max(arrival_lookback_s, completion_lookback_s) - 60
        self.arrivals = {k: v for k, v in self.arrivals.items() if v[0] >= cutoff}
        self.calls = {
            k: v for k, v in self.calls.items() if v["completed_at"] >= cutoff
        }
        self.trajectories = {
            k: v for k, v in self.trajectories.items() if v[0] >= cutoff
        }
        arrivals.sort(key=lambda e: e.offered_at)
        completions.sort(key=lambda e: e.completed_at)
        return now, tuple(arrivals), tuple(completions)
