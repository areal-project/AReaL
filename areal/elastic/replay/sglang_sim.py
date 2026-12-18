# SPDX-License-Identifier: Apache-2.0

"""Shared SGLang batch scheduling, decode-span fast-forwarding, and step kernel."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from itertools import islice
from typing import ClassVar

from areal.elastic.modeling.contracts import RolloutConfig, ServiceSlice

from .inputs import Request


@dataclass(frozen=True)
class SGLangScheduler:
    """Decode-first/full-reservation SGLang batch scheduler."""

    version: ClassVar[str] = "decode_first_full_reservation_v1"

    def choose_replica(self, config: RolloutConfig, request, replicas):
        need = request.request.input_tokens + request.request.output_tokens - 1
        candidates = [
            rid
            for rid, group in replicas.items()
            if len(group.rows) < config.max_batch_sequences
            and group.reserved_tokens + need <= config.kv_capacity_tokens
        ]
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda rid: (replicas[rid].kv_tokens, len(replicas[rid].rows), rid),
        )

    def batch(
        self, config: RolloutConfig, rows
    ) -> tuple[tuple[ServiceSlice, ...], tuple[tuple[str, str], ...]]:
        budget = config.max_batch_tokens
        prefill_budget = (
            min(budget, config.prefill_chunk_tokens)
            if config.prefill_chunk_tokens is not None
            else None
        )
        separate = config.pp > 1
        decode_only = separate and all(r.generated for r in rows)
        slices, keys = [], []
        for req in sorted(
            rows,
            key=lambda r: (
                not bool(r.generated),
                separate and not bool(r.prefilled),
                r.order,
            ),
        ):
            if separate and bool(req.generated) != decode_only:
                continue
            if prefill_budget is None and not budget:
                break
            identity = f"{req.group_id}/{req.request.name}"
            if req.generated:
                item = ServiceSlice(identity, req.kv_tokens, 1, "decode", True)
            else:
                rem = req.request.input_tokens - req.kv_tokens
                avail = prefill_budget if prefill_budget is not None else budget
                query = min(avail, rem)
                if not query:
                    continue
                req.prefill_started = True
                item = ServiceSlice(
                    identity, req.kv_tokens, query, "prefill", query == rem
                )
            slices.append(item)
            keys.append((req.group_id, req.request.name))
            if prefill_budget is None:
                budget -= item.query_tokens
            elif not req.generated:
                prefill_budget -= item.query_tokens
        return tuple(slices), tuple(keys)


SGLANG_SCHEDULER = SGLangScheduler()


@dataclass
class SimCall:
    group_id: str
    index: int
    order: int
    ready_at: float
    request: Request
    prefilled: int = 0
    generated: int = 0
    retained: int = 0
    first: float | None = None
    slot: int | None = None
    version_tokens: dict[int, int] = field(default_factory=dict)
    # A hit occupies KV but has not consumed a prefill chunk on this attempt.
    cached_tokens: int = 0
    kv_version: int | None = None
    prefill_started: bool = False

    def add_version_tokens(self, version: int, count: int) -> None:
        if count > 0:
            self.version_tokens[version] = self.version_tokens.get(version, 0) + count

    @property
    def kv_tokens(self) -> int:
        return self.cached_tokens + self.prefilled + max(0, self.generated - 1)

    def resume(self) -> int:
        wasted = self.prefilled + self.generated
        self.retained += self.generated
        self.request = replace(
            self.request,
            input_tokens=self.request.input_tokens + self.generated,
            output_tokens=self.request.output_tokens - self.generated,
        )
        self.prefilled = 0
        self.cached_tokens = 0
        self.kv_version = None
        self.prefill_started = False
        self.generated = 0
        self.slot = None
        return wasted


@dataclass
class DecodeSpan:
    first_end: float
    first_seconds: float
    increment: float
    limit: int
    resident_count: int = 0

    def end(self, steps: int) -> float:
        return (
            self.first_end
            + (steps - 1) * self.first_seconds
            + self.increment * steps * (steps - 1) / 2
        )

    def steps_before(self, boundary: float) -> int:
        low, high = 0, self.limit - 1
        while low < high:
            mid = (low + high + 1) // 2
            if self.end(mid) < boundary - 1e-9:
                low = mid
            else:
                high = mid - 1
        return low


@dataclass
class PipelineBatch:
    items: tuple
    seconds: float


@dataclass
class PipelineState:
    flights: list[PipelineBatch | None]
    cursor: int = 0
    slot_capacity: int = 0
    pending_fresh: int | None = None
    pending_chunks: int = 0

    def launch(self, replica, config, scheduler, model):
        slot = self.cursor
        resident = [r for r in replica.rows.values() if r.slot == slot]
        room = max(1, config.max_batch_sequences // config.pp) - len(resident)
        pending = [r for r in replica.rows.values() if r.slot is None]
        chunks = [r for r in pending if r.prefilled]
        fresh = (r for r in pending if not r.prefilled)
        candidates = (
            resident + chunks[:1] + list(islice(fresh, max(0, room - len(chunks[:1]))))
        )
        if candidates:
            slices, keys = scheduler.batch(config, candidates)
            if not slices:
                raise ValueError("PP microbatch cannot schedule pending tokens")
            items = tuple(zip(keys, slices))
            for (key, _), _ in items:
                row = replica.rows[key]
                if row.slot is None and self.pending_fresh is not None:
                    if row.prefilled:
                        self.pending_chunks -= 1
                    else:
                        self.pending_fresh -= 1
                row.slot = slot
            seconds = model.step_seconds(config, replica.kv_tokens, slices)
            self.flights[slot] = PipelineBatch(items, seconds / config.pp)
        self.cursor = (slot + 1) % len(self.flights)
        return max(f.seconds for f in self.flights if f is not None)

    def finish_tick(self):
        flight = self.flights[self.cursor]
        self.flights[self.cursor] = None
        return flight.items if flight is not None else ()


@dataclass
class ReplicaSimState:
    rows: dict[str, SimCall] = field(default_factory=dict)
    busy: bool = False
    decode_span: DecodeSpan | None = None
    pipeline: PipelineState | None = None
    tracked_kv: int = 0
    tracked_reserved: int = 0

    @classmethod
    def for_config(cls, rc: RolloutConfig) -> ReplicaSimState:
        return cls(
            pipeline=(
                PipelineState(
                    [None] * rc.pp,
                    slot_capacity=max(1, rc.max_batch_sequences // rc.pp),
                    pending_fresh=0,
                )
                if rc.pp > 1
                else None
            )
        )

    @property
    def kv_tokens(self) -> int:
        return self.tracked_kv

    @property
    def reserved_tokens(self) -> int:
        return self.tracked_reserved


def schedule_replica_step(
    replica: ReplicaSimState,
    rc: RolloutConfig,
    rollout_model,
    scheduler: SGLangScheduler,
    now: float,
    *,
    strict_batch: bool = False,
) -> tuple[str, float, tuple | None] | None:
    if not replica.rows or replica.busy:
        return None
    if replica.pipeline is not None:
        tick = replica.pipeline.launch(replica, rc, scheduler, rollout_model)
        replica.busy = True
        return ("pp_tick", now + tick, None)

    slices, keys = scheduler.batch(rc, list(replica.rows.values()))
    if not slices:
        if strict_batch:
            raise ValueError("Serving profile cannot schedule pending tokens")
        return None
    replica.decode_span = None
    if all(s.kind == "decode" for s in slices):
        rem = min(
            replica.rows[k].request.output_tokens - replica.rows[k].generated
            for k, _ in keys
        )
        duration, slope, steps = rollout_model.decode_interval(
            rc, replica.kv_tokens, slices, rem
        )
        if steps > 1 and math.isfinite(slope) and duration + (steps - 1) * slope > 0:
            replica.decode_span = DecodeSpan(
                now + duration, duration, slope, steps, resident_count=len(replica.rows)
            )
    else:
        duration = rollout_model.step_seconds(rc, replica.kv_tokens, tuple(slices))
    replica.busy = True
    return ("tokens", now + duration, tuple(zip(keys, slices)))
