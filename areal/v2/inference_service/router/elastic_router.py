# SPDX-License-Identifier: Apache-2.0

"""Single-instance Elastic Rollout routing table backed by ``router_policy``.

Maintained inside the InferenceRouter FastAPI process so per-segment dispatch
executes locally in <1 ms with zero RPC back to Trainer, supporting:
  - Per-instance lifecycle transitions (WARMING -> ACTIVE -> DRAINING -> removed)
  - Live in-flight request & reserved KV token tracking (s_t^inf)
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from areal.elastic.policy import router_policy
from areal.elastic.primitives import (
    InferenceState,
    InstanceRoutingView,
    ReplicaState,
    RequestRoutingQuery,
)


class UpsertInstanceRequest(BaseModel):
    instance_id: int = Field(ge=0)
    backend_addr: str = Field(min_length=1)
    state: ReplicaState = "ACTIVE"
    tp: int = Field(default=1, ge=1)
    pp: int = Field(default=1, ge=1)
    slots: list[int] = Field(default_factory=list)
    max_batch_sequences: int = Field(default=256, ge=1)
    kv_capacity_tokens: int = Field(default=524288, ge=1)
    version: int = Field(default=0, ge=0)
    paused: bool = False


class UpdateInstanceStateRequest(BaseModel):
    state: ReplicaState | None = None
    version: int | None = None
    paused: bool | None = None


class AcquireSegmentRequest(BaseModel):
    request_id: str = Field(min_length=1)
    session_id: str | None = None
    input_tokens: int = Field(ge=1)
    remaining_output_tokens: int = Field(ge=1)
    generated_prefix_tokens: int = Field(default=0, ge=0)
    age_seconds: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    is_resumed_prefix: bool = False


class AcquireSegmentResponse(BaseModel):
    lease_id: str
    instance_id: int
    backend_addr: str
    version: int


class ReleaseSegmentRequest(BaseModel):
    lease_id: str


class ReleaseSessionRequest(BaseModel):
    session_ids: list[str]


@dataclass
class _LeaseEntry:
    request_id: str
    input_tokens: int
    remaining_output_tokens: int
    reserved_tokens: int
    first_seen: float
    session_id: str | None = None
    generated_prefix_tokens: int = 0
    is_resumed_prefix: bool = False


@dataclass
class _InstanceEntry:
    instance_id: int
    backend_addr: str
    state: ReplicaState
    tp: int
    pp: int
    slots: tuple[int, ...]
    max_batch_sequences: int
    kv_capacity_tokens: int
    version: int
    paused: bool = False
    active_leases: dict[str, _LeaseEntry] = field(default_factory=dict)
    dispatched_segments: int = 0
    completed_segments: int = 0


class ElasticInstanceRouter:
    """Thread-safe local routing table backing ``Router`` (pi_theta^router)."""

    _WAITING_TTL_S = 3.0
    _SESSION_TTL_S = 3600.0

    def __init__(self, max_concurrent_sessions: int | None = None) -> None:
        self.max_concurrent_sessions = max_concurrent_sessions
        self._lock = asyncio.Lock()
        self._instances: dict[int, _InstanceEntry] = {}
        self._leases: dict[str, int] = {}  # lease_id -> instance_id
        self._active_sessions: dict[str, float] = {}
        self._waiting_requests: dict[str, tuple[float, _LeaseEntry]] = {}
        self._seq: int = 0

    def _prune_waiting_unlocked(self, now: float) -> None:
        cutoff = now - self._WAITING_TTL_S
        stale = [rid for rid, (ts, _) in self._waiting_requests.items() if ts < cutoff]
        for rid in stale:
            self._waiting_requests.pop(rid, None)
        if self._active_sessions:
            leased = {
                le.session_id or le.request_id
                for inst in self._instances.values()
                for le in inst.active_leases.values()
            }
            for sid, ts in list(self._active_sessions.items()):
                if now - ts > self._SESSION_TTL_S and sid not in leased:
                    self._active_sessions.pop(sid, None)

    async def upsert_instance(self, req: UpsertInstanceRequest) -> None:
        addr = req.backend_addr.rstrip("/")
        async with self._lock:
            existing = self._instances.get(req.instance_id)
            leases = existing.active_leases if existing is not None else {}
            dispatched = existing.dispatched_segments if existing is not None else 0
            completed = existing.completed_segments if existing is not None else 0
            self._instances[req.instance_id] = _InstanceEntry(
                instance_id=req.instance_id,
                backend_addr=addr,
                state=req.state,
                tp=req.tp,
                pp=req.pp,
                slots=tuple(req.slots),
                max_batch_sequences=req.max_batch_sequences,
                kv_capacity_tokens=req.kv_capacity_tokens,
                version=req.version,
                paused=req.paused,
                active_leases=leases,
                dispatched_segments=dispatched,
                completed_segments=completed,
            )

    async def update_instance(
        self, instance_id: int, req: UpdateInstanceStateRequest
    ) -> bool:
        async with self._lock:
            inst = self._instances.get(instance_id)
            if inst is None:
                return False
            if req.state is not None:
                inst.state = req.state
            if req.version is not None:
                inst.version = req.version
            if req.paused is not None:
                inst.paused = req.paused
            return True

    async def remove_instance(self, instance_id: int) -> bool:
        async with self._lock:
            inst = self._instances.pop(instance_id, None)
            if inst is None:
                return False
            for lid, entry in inst.active_leases.items():
                self._leases.pop(lid, None)
                if entry.session_id is None:
                    self._active_sessions.pop(entry.request_id, None)
            return True

    def _build_inference_state_unlocked(self) -> InferenceState:
        views = tuple(
            InstanceRoutingView(
                instance_id=inst.instance_id,
                state=inst.state,
                tp=inst.tp,
                pp=inst.pp,
                slots=inst.slots,
                active_requests=len(inst.active_leases),
                max_batch_sequences=inst.max_batch_sequences,
                reserved_kv_tokens=sum(
                    le.reserved_tokens for le in inst.active_leases.values()
                ),
                kv_capacity_tokens=inst.kv_capacity_tokens,
                paused=inst.paused,
            )
            for _, inst in sorted(self._instances.items())
        )
        return InferenceState(now=time.monotonic(), instances=views)

    async def acquire_segment(
        self, req: AcquireSegmentRequest
    ) -> AcquireSegmentResponse | None:
        query = RequestRoutingQuery(
            request_id=req.request_id,
            input_tokens=req.input_tokens,
            remaining_output_tokens=req.remaining_output_tokens,
            is_resumed_prefix=req.is_resumed_prefix,
        )
        async with self._lock:
            now = time.monotonic()
            self._prune_waiting_unlocked(now)
            waiting = self._waiting_requests.get(req.request_id)
            entry = _LeaseEntry(
                request_id=req.request_id,
                session_id=req.session_id,
                input_tokens=req.input_tokens,
                remaining_output_tokens=req.remaining_output_tokens,
                reserved_tokens=req.input_tokens + req.remaining_output_tokens - 1,
                generated_prefix_tokens=req.generated_prefix_tokens,
                first_seen=waiting[1].first_seen if waiting else now - req.age_seconds,
                is_resumed_prefix=req.is_resumed_prefix,
            )
            session_key = req.session_id or req.request_id
            if (
                self.max_concurrent_sessions is not None
                and session_key not in self._active_sessions
                and len(self._active_sessions) >= self.max_concurrent_sessions
            ):
                self._waiting_requests[req.request_id] = (now, entry)
                return None
            s_inf = self._build_inference_state_unlocked()
            chosen_id = router_policy.route(query, s_inf)
            chosen = self._instances.get(chosen_id)
            if chosen is None or chosen.state != "ACTIVE" or chosen.paused:
                self._waiting_requests[req.request_id] = (now, entry)
                return None

            self._waiting_requests.pop(req.request_id, None)
            self._active_sessions[session_key] = now
            self._seq += 1
            lease_id = f"seg-{self._seq}"
            chosen.active_leases[lease_id] = entry
            chosen.dispatched_segments += 1
            self._leases[lease_id] = chosen.instance_id
            return AcquireSegmentResponse(
                lease_id=lease_id,
                instance_id=chosen.instance_id,
                backend_addr=chosen.backend_addr,
                version=chosen.version,
            )

    async def release_segment(self, lease_id: str) -> None:
        async with self._lock:
            iid = self._leases.pop(lease_id, None)
            if iid is not None and iid in self._instances:
                entry = self._instances[iid].active_leases.pop(lease_id, None)
                if entry is not None:
                    self._instances[iid].completed_segments += 1
                    if entry.session_id is None:
                        self._active_sessions.pop(entry.request_id, None)
                    elif entry.session_id in self._active_sessions:
                        self._active_sessions[entry.session_id] = time.monotonic()

    async def release_sessions(self, session_ids: list[str]) -> None:
        async with self._lock:
            for sid in session_ids:
                self._active_sessions.pop(sid, None)

    async def snapshot(self) -> dict:
        async with self._lock:
            now = time.monotonic()
            self._prune_waiting_unlocked(now)
            s_inf = self._build_inference_state_unlocked()
            requests: list[tuple[int | None, str | None, _LeaseEntry]] = [
                (inst.instance_id, lease_id, lease)
                for _, inst in sorted(self._instances.items())
                for lease_id, lease in inst.active_leases.items()
            ]
            requests.extend(
                (None, None, req) for _, req in self._waiting_requests.values()
            )
            inflight_requests = [
                {
                    "request_id": req.request_id,
                    "instance_id": iid,
                    "input_tokens": req.input_tokens - req.generated_prefix_tokens,
                    "lease_id": lease_id,
                    "generated_tokens": req.generated_prefix_tokens,
                    "remaining_output_tokens": req.remaining_output_tokens,
                    "is_resumed_prefix": req.is_resumed_prefix,
                    "age_seconds": now - req.first_seen,
                }
                for iid, lease_id, req in requests
            ]
            return {
                "active_sessions": len(self._active_sessions),
                "waiting_count": len(self._waiting_requests),
                "inflight_requests": inflight_requests,
                "instances": [
                    {
                        "instance_id": v.instance_id,
                        "backend_addr": self._instances[v.instance_id].backend_addr,
                        "state": v.state,
                        "tp": v.tp,
                        "pp": v.pp,
                        "slots": list(v.slots),
                        "active_requests": v.active_requests,
                        "max_batch_sequences": v.max_batch_sequences,
                        "reserved_kv_tokens": v.reserved_kv_tokens,
                        "kv_capacity_tokens": v.kv_capacity_tokens,
                        "version": self._instances[v.instance_id].version,
                        "paused": v.paused,
                        "dispatched_segments": self._instances[
                            v.instance_id
                        ].dispatched_segments,
                        "completed_segments": self._instances[
                            v.instance_id
                        ].completed_segments,
                    }
                    for v in s_inf.instances
                ],
            }
