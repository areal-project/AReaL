# SPDX-License-Identifier: Apache-2.0

"""Joint Actor and Rollout event replay for a fixed candidate layout.

Derived from the joint evaluator at 6d06a2f7 and its shared SGLang replay path
in simulation/source. Report SLO once per offered episode.
"""

from collections import deque
from dataclasses import dataclass, replace
from functools import cache
from heapq import heapify, heappop, heappush
from itertools import count
from math import isfinite
from typing import Literal, NamedTuple

from . import rollout
from .workload import Request, Turn


class InflightCall(NamedTuple):
    episode_id: str
    turn: int
    ready_at: float  # Original offer time for the first call.
    first_token_at: float | None = None
    prefilled: int = 0
    generated: int = 0
    retained: int = 0
    replica: int | None = None


@dataclass(frozen=True)
class Backlog:
    """Work already in the job at the start of the forecast.

    Queued times are original offers. Tool entries identify the next call and its
    expected ready time. Ready episodes have finished rollout and await training.
    """

    shapes: dict[str, tuple[Turn, ...]]
    queued: tuple[tuple[str, float], ...] = ()
    running: tuple[InflightCall, ...] = ()
    tools: tuple[tuple[str, int, float], ...] = ()
    ready: tuple[str, ...] = ()
    actor_event: tuple[Literal["actor", "published"], float] | None = None


@dataclass
class _Call:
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

    @property
    def kv_tokens(self):
        return self.prefilled + max(0, self.generated - 1)

    def resume(self):
        """Re-prefill acknowledged output as context on a fresh backend."""
        self.retained += self.generated
        self.request = replace(
            self.request,
            input_tokens=self.request.input_tokens + self.generated,
            output_tokens=self.request.output_tokens - self.generated,
        )
        self.prefilled = self.generated = 0
        self.slot = None


@dataclass
class FirstTokenRecovery:
    """Overdue first-token counts and start of the final backlog-free interval."""

    initial_waiting: int = 0
    final_waiting: int = 0
    caught_up_seconds: float | None = None


def simulate(
    view,
    forecast,
    backlog,
    actor,
    rollout_config,
    cut,
    publication,
    *,
    batch_size,
    concurrency,
    actor_model,
    rollout_model,
    slo,
    staleness,
    reserve,
    recovery: FirstTokenRecovery | None = None,
):
    """Advance one candidate across the supplied forecast window."""
    end, start = forecast.input_closes_at, view.now
    rc = rollout_config
    size = batch_size
    scheduler = rollout._SGLANG
    shapes = {e.episode_id: e.turns for e in forecast.episodes}
    first_calls = set(shapes)

    @cache
    def actor_time(batch):
        estimate = actor_model.estimate_batch(actor, batch)
        peak, cap = estimate.peak_gib, actor_model.hardware.memory_gb * 1e9 / 2**30
        if peak > cap * (1 - reserve):
            raise ValueError(
                f"Batch exceeds Actor memory allowance (peak={peak:.2f} GiB, "
                f"allowance={cap * (1 - reserve):.2f} GiB, oom=False)"
            )
        duration = estimate.duration_seconds()
        if not isfinite(duration) or duration <= 0:
            raise ValueError("Unknown Actor duration")
        return duration

    ready = deque()
    arrivals, waiting = deque(), {}

    def new_replica():
        pipeline = None
        if rc.pp > 1:
            pipeline = rollout._Pipeline(
                [None] * rc.pp,
                slot_capacity=max(1, rc.max_batch_sequences // rc.pp),
                pending_fresh=0,
            )
        return rollout._Replica(pipeline=pipeline, tracked_kv=0, tracked_reserved=0)

    def admit_to_replica(key, rid):
        replica = replicas[rid]
        call = waiting.pop(key)
        replica.rows[key] = call
        replica.tracked_kv += call.kv_tokens
        replica.tracked_reserved += (
            call.request.input_tokens + call.request.output_tokens - 1
        )
        if replica.pipeline is not None:
            if call.prefilled:
                replica.pipeline.pending_chunks += 1
            else:
                replica.pipeline.pending_fresh += 1

    replicas = {i: new_replica() for i in range(rc.replicas)}
    events, serial = [], count()
    active = set()
    accepted = 0
    passed = completed = updates = 0
    actor_busy = False
    paused = cut.seconds > 0
    generation = 0
    now = start
    # Full-output reservations stay fixed until admission, completion or pause.
    routing_dirty = True

    def push(at, kind, payload=None):
        heappush(events, (at, next(serial), kind, payload))

    def add_call(key, i, at):
        nonlocal routing_dirty
        routing_dirty = True
        t = shapes[key][i]
        req = Request(f"turn-{i}", t.input_tokens, t.output_tokens)
        call = _Call(key, i, next(serial), at, req)
        waiting[key] = call
        return call

    # Only the next arrival bounds an interval. Preserve the original event
    # serials for equal timestamps even when input is supplied out of order.
    offers = iter(
        sorted(
            (
                e.available_at,
                next(serial),
                "arrival",
                (e.episode_id, e.available_at),
            )
            for e in forecast.episodes
        )
    )

    def enqueue_offer():
        event = next(offers, None)
        if event is not None:
            heappush(events, event)

    if backlog is not None:
        shapes.update(backlog.shapes)
        arrivals.extend(backlog.queued)
        ready.extend(backlog.ready)
        accepted = len(ready)
        first_calls.update(key for key, _ in backlog.queued)
        for progress in backlog.running:
            key = progress.episode_id
            if progress.turn == 0:
                first_calls.add(key)
            call = add_call(key, progress.turn, progress.ready_at)
            call.first = progress.first_token_at
            call.prefilled, call.generated = progress.prefilled, progress.generated
            call.retained = progress.retained
            call.request = replace(
                call.request,
                input_tokens=call.request.input_tokens + call.retained,
                output_tokens=call.request.output_tokens - call.retained,
            )
            active.add(key)
            if cut.seconds:
                call.resume()
            elif progress.replica is not None:
                admit_to_replica(key, progress.replica)
        for key, turn, at in backlog.tools:
            active.add(key)
            push(at, "tool", (key, turn))
        if backlog.actor_event is not None:
            kind, remaining = backlog.actor_event
            accepted += size
            actor_busy = True
            paused = paused or kind == "published"
            push(start + cut.seconds + remaining, kind)

    if recovery is not None:
        first_token_offers = dict(arrivals)
        if backlog:
            first_token_offers.update(
                (row.episode_id, row.ready_at)
                for row in backlog.running
                if row.turn == 0 and row.first_token_at is None
            )
        recovery.initial_waiting = sum(
            start - issued > slo.ttft_seconds for issued in first_token_offers.values()
        )
        # A late first-token receipt ends one task's overdue interval. The last
        # such receipt starts the clear suffix if no task is overdue at the end.
        clear_since = cut.seconds

    enqueue_offer()
    if paused:
        push(start + cut.seconds, "resume")
    push(end, "end")

    def simulate_step():
        nonlocal routing_dirty
        launched_tick = False
        while (
            arrivals
            and len(active) < concurrency
            and accepted + len(active) < (updates + 1 + staleness) * size
        ):
            key, at = arrivals.popleft()
            active.add(key)
            add_call(key, 0, at)
        if routing_dirty:
            for key, call in tuple(waiting.items()):
                rid = scheduler.choose_replica(rc, call, replicas)
                if rid is not None:
                    admit_to_replica(key, rid)
            routing_dirty = False
        for rid, replica in replicas.items():
            if replica.rows and not replica.busy:
                if replica.pipeline is not None:
                    tick = replica.pipeline.launch(
                        replica, rc, scheduler, rollout_model
                    )
                    replica.busy = True
                    launched_tick = True
                    push(now + tick, "pp_tick", (generation, rid, ()))
                    continue
                slices, keys = scheduler.batch(rc, list(replica.rows.values()))
                if not slices:
                    raise ValueError(
                        "Serving profile cannot schedule the pending tokens"
                    )
                replica.decode_span = None
                if all(s.kind == "decode" for s in slices):
                    remaining = min(
                        replica.rows[key].request.output_tokens
                        - replica.rows[key].generated
                        for key, _ in keys
                    )
                    duration, slope, steps = rollout_model.decode_interval(
                        rc, replica.kv_tokens, slices, remaining
                    )
                    if (
                        steps > 1
                        and isfinite(slope)
                        and duration + (steps - 1) * slope > 0
                    ):
                        replica.decode_span = rollout._DecodeSpan(
                            now + duration,
                            duration,
                            slope,
                            steps,
                            resident_count=len(replica.rows),
                        )
                else:
                    duration = rollout_model.step_seconds(rc, replica.kv_tokens, slices)
                if not isfinite(duration) or duration <= 0:
                    raise ValueError("Unknown inference duration")
                replica.busy = True
                push(
                    now + duration,
                    "tokens",
                    (generation, rid, tuple(zip(keys, slices))),
                )

        return launched_tick

    def advance_decode():
        # Stop at the earliest event that could change routing, batch membership,
        # policy version, or the cost model's segment on any replica.
        boundary = end
        spans = []
        for index, (when, _, kind, payload) in enumerate(events):
            if kind == "tokens":
                gen, rid, items = payload
                replica = replicas.get(rid)
                span = replica.decode_span if gen == generation and replica else None
                if span is not None and span.resident_count == len(replica.rows):
                    spans.append((index, rid, span, items))
                    boundary = min(boundary, span.end(span.limit))
                    continue
            boundary = min(boundary, when)

        moved = []
        for index, rid, span, items in spans:
            steps = span.steps_before(boundary)
            if steps:
                replicas[rid].tracked_kv += steps * len(items)
                for (key, _), _ in items:
                    replicas[rid].rows[key].generated += steps
                moved.append((span.end(steps), rid, index))
                span.first_end = span.end(steps + 1)
                span.first_seconds += steps * span.increment
                span.limit -= steps
        if moved:
            # The next token would have been scheduled after the last skipped
            # completion. Replica order breaks ties as in simulate_step().
            for _, rid, index in sorted(moved):
                payload = events[index][3]
                events[index] = (
                    replicas[rid].decode_span.first_end,
                    next(serial),
                    "tokens",
                    payload,
                )
            heapify(events)

    while True:
        # Process all events at now, including newly scheduled zero-length tools.
        while events and events[0][0] <= now:
            _, _, kind, payload = heappop(events)
            if kind == "arrival":
                if recovery is not None:
                    key, issued = payload
                    first_token_offers[key] = issued
                arrivals.append(payload)
                enqueue_offer()
            elif kind == "tool":
                add_call(*payload, now)
            elif kind == "actor":
                routing_dirty = True
                paused = True
                generation += 1
                for replica in replicas.values():
                    for key, call in replica.rows.items():
                        call.resume()
                        waiting[key] = call
                    replica.rows.clear()
                    replica.busy = False
                replicas = {i: new_replica() for i in replicas}
                push(now + publication, "published")
            elif kind == "published":
                paused = actor_busy = False
                updates += 1
            elif kind == "resume":
                paused = any(event[2] == "published" for event in events)
            elif kind in ("tokens", "pp_tick"):
                gen, rid, items = payload
                if gen != generation:
                    continue
                replica = replicas[rid]
                replica.busy = False
                if kind == "pp_tick":
                    items = replica.pipeline.finish_tick()
                for (key, _), item in items:
                    call = replica.rows[key]
                    replica.tracked_kv += item.query_tokens
                    if item.kind == "prefill":
                        call.prefilled += item.query_tokens
                        if not item.emit_token:
                            call.slot = None
                            if replica.pipeline is not None:
                                replica.pipeline.pending_chunks += 1
                    if not item.emit_token:
                        continue
                    if call.generated + call.retained == 0:
                        if (
                            recovery is not None
                            and call.index == 0
                            and call.first is None
                        ):
                            issued = first_token_offers.pop(key)
                            if now - issued > slo.ttft_seconds:
                                clear_since = now - start
                        call.first = now
                    call.generated += 1
                    if call.generated != call.request.output_tokens:
                        continue
                    replica.tracked_reserved -= (
                        call.request.input_tokens + call.request.output_tokens - 1
                    )
                    replica.tracked_kv -= call.kv_tokens
                    del replica.rows[key]
                    routing_dirty = True
                    if call.index == 0 and call.first is not None:
                        total = call.generated + call.retained
                        passed += call.first - call.ready_at <= slo.ttft_seconds and (
                            total == 1
                            or (now - call.first) / (total - 1) <= slo.tpot_seconds
                        )
                    t = shapes[key][call.index]
                    if t.tool_seconds is None:
                        completed += 1
                        ready.append(key)
                        active.remove(key)
                        accepted += 1
                    else:
                        push(now + t.tool_seconds, "tool", (key, call.index + 1))
        if now >= end:
            break
        if not paused:
            if len(ready) >= size and not actor_busy:
                ids = tuple(ready.popleft() for _ in range(size))
                duration = actor_time(tuple(shapes[key] for key in ids))
                push(now + duration, "actor")
                actor_busy = True
            launched_tick = simulate_step()
            if launched_tick and rc.replicas == 1:
                # A rotation may span only ticks of the active generation.
                boundary = min(t for t, _, kind, _ in events if kind != "pp_tick")
                pipe = replicas[0].pipeline
                moved = pipe.skip_rotations(replicas[0], boundary - now)
                if moved:
                    for i, (_, order, kind, payload) in enumerate(events):
                        if kind == "pp_tick" and payload[0] == generation:
                            tick = max(f.seconds for f in pipe.flights if f)
                            events[i] = (now + moved + tick, order, kind, payload)
                            break
                    heapify(events)
            elif replicas[0].pipeline is None:
                advance_decode()
        now = events[0][0]

    if recovery is not None:
        recovery.final_waiting = sum(
            end - issued > slo.ttft_seconds for issued in first_token_offers.values()
        )
        recovery.caught_up_seconds = (
            clear_since if recovery.final_waiting == 0 else None
        )
    return passed, len(first_calls), completed, updates, len(active) + len(arrivals)
