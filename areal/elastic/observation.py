# SPDX-License-Identifier: Apache-2.0

"""Live workload observations from shared run event streams."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from threading import Lock
from uuid import uuid4

from areal.elastic.primitives import ArrivalEvent, CompletionEvent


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
        self.sessions = {}
        self.calls = defaultdict(dict)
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
                    if kind == "offered" and key is not None:
                        self.arrivals.setdefault(
                            key,
                            (
                                float(row["at"]),
                                int(row.get("input_tokens") or 0),
                            ),
                        )
                    elif kind == "session" and key is not None:
                        self.sessions[key] = (row["session_id"], row["at"])
                    elif kind == "call" and key is not None:
                        self.calls[row["session_id"]][key] = row
                    self.offsets[path] = stream.tell()

    def _prune_expired(self, retention_s: float) -> None:
        if len(self.arrivals) <= 4096 and len(self.calls) <= 4096:
            return
        latest_ts = max(
            (v[0] for v in self.arrivals.values()),
            default=0.0,
        )
        for cmap in self.calls.values():
            for c in cmap.values():
                if c.get("completed_at") is not None:
                    latest_ts = max(latest_ts, float(c["completed_at"]))
        cutoff_ts = latest_ts - retention_s
        expired_sids = [
            sid
            for sid, cmap in self.calls.items()
            if cmap
            and all(
                c.get("completed_at") is not None
                and float(c["completed_at"]) < cutoff_ts
                for c in cmap.values()
            )
        ]
        for sid in expired_sids:
            self.calls.pop(sid, None)
        sid_set = set(expired_sids)
        expired_keys = [
            key
            for key, (offered_ts, _) in self.arrivals.items()
            if offered_ts < cutoff_ts
            and (
                key not in self.sessions
                or self.sessions[key][0] in sid_set
                or self.sessions[key][0] not in self.calls
            )
        ]
        for key in expired_keys:
            self.arrivals.pop(key, None)
            self.sessions.pop(key, None)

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
            if self.arrivals:
                self.origin = min(v[0] for v in self.arrivals.values())
            elif self.calls:
                all_ready = [
                    float(c["ready_at"])
                    for m in self.calls.values()
                    for c in m.values()
                    if "ready_at" in c
                ]
                self.origin = min(all_ready) if all_ready else at
            else:
                self.origin = at
        now = max(0.0, at - self.origin)

        sid_to_key = {sid: key for key, (sid, _) in self.sessions.items()}
        first_input_by_key: dict[str, int] = {}
        for sid, cmap in self.calls.items():
            k = sid_to_key.get(sid)
            if k and cmap:
                first_call = min(cmap.values(), key=lambda c: c.get("ready_at", 0.0))
                input_tokens = int(first_call.get("input_tokens") or 0)
                if input_tokens > 0:
                    first_input_by_key[k] = input_tokens

        arrivals: list[ArrivalEvent] = []
        for key, (offered_ts, default_in) in self.arrivals.items():
            rel_t = max(0.0, offered_ts - self.origin)
            if now - arrival_lookback_s <= rel_t <= now + 1e-6:
                arrivals.append(
                    ArrivalEvent(
                        episode_id=str(key),
                        offered_at=rel_t,
                        input_tokens=first_input_by_key.get(key, default_in),
                    )
                )

        # Fallback: synthesize arrival events from call ready_at when no explicit offered stream is emitted
        if not arrivals and self.calls:
            for sid, cmap in self.calls.items():
                for rid, c in cmap.items():
                    rel_t = max(0.0, float(c.get("ready_at", at)) - self.origin)
                    if now - arrival_lookback_s <= rel_t <= now + 1e-6:
                        arrivals.append(
                            ArrivalEvent(
                                episode_id=str(rid),
                                offered_at=rel_t,
                                input_tokens=int(c.get("input_tokens") or 0),
                            )
                        )

        completions: list[CompletionEvent] = []
        for sid, cmap in self.calls.items():
            for rid, c in cmap.items():
                comp_ts = c.get("completed_at")
                if comp_ts is None:
                    continue
                rel_comp = max(0.0, float(comp_ts) - self.origin)
                if now - completion_lookback_s <= rel_comp <= now + 1e-6:
                    rel_off = max(0.0, float(c.get("ready_at", comp_ts)) - self.origin)
                    ttft = c.get("ttft_seconds")
                    tpot = c.get("tpot_seconds")
                    completions.append(
                        CompletionEvent(
                            episode_id=str(rid),
                            offered_at=rel_off,
                            completed_at=rel_comp,
                            input_tokens=int(c.get("input_tokens") or 0),
                            output_tokens=int(c.get("output_tokens") or 0),
                            ttft_seconds=float(ttft) if ttft is not None else 0.0,
                            tpot_seconds=float(tpot) if tpot is not None else 0.0,
                        )
                    )

        self._prune_expired(max(arrival_lookback_s, completion_lookback_s) + 60.0)
        arrivals.sort(key=lambda e: e.offered_at)
        completions.sort(key=lambda e: e.completed_at)
        return now, tuple(arrivals), tuple(completions)
