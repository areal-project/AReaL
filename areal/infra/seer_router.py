# SPDX-License-Identifier: Apache-2.0

"""SEER: online length-aware scheduling plugin for rollout inference engines.

The router sits between ``RemoteInfEngine._agenerate`` and the inference
workers. When enabled (``InferenceEngineConfig.seer_router.enable``), it
provides:

* a Probe-then-LPT admission queue for first-turn requests, gated by a global
  concurrency cap derived from the inference server's ``max_running_requests``
  / ``max_num_seqs`` times the number of workers;
* cross-DP spread for samples of the same prompt, session stickiness for
  multi-turn continuations, KV-cache high-watermark avoidance and
  least-remaining-token worker selection;
* online completion-length estimation from real ``completion_tokens`` and
  in-flight probe lower bounds raised by live ``running_output_tokens``;
* a background snapshot poller with a short timeout that silently falls back
  to online EMA estimates when snapshots are unavailable.

The admission queue only changes ordering and worker selection: every request
is eventually dispatched, never dropped, deferred past rollout completion or
truncated.
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from areal.api.cli_args import (
    DEFAULT_SEER_MAX_RUNNING_PER_WORKER,
    SeerRouterConfig,
)
from areal.utils import logging

logger = logging.getLogger("SeerRouter")

SNAPSHOT_STALE_MULTIPLIER = 4.0
MIN_SNAPSHOT_STALE_SECONDS = 2.0
SESSION_BINDING_CAPACITY = 65536
PROMPT_STATE_CAPACITY = 65536


@dataclass
class SeerRequestMeta:
    """Scheduling metadata extracted from a ``ModelRequest``."""

    prompt_id: str
    sample_idx: int = 0
    turn_index: int = 0
    rid: str = ""
    prompt_len: int = 0


@dataclass
class SeerTicket:
    """In-flight bookkeeping for one admitted generation call."""

    dispatch_id: int
    meta: SeerRequestMeta
    estimated_tokens: float = 0.0
    is_probe: bool = False
    gated: bool = True
    gate_granted: bool = False
    worker: str | None = None
    generated_tokens: int = 0
    enqueued_at: float = 0.0
    admitted_at: float = 0.0
    released: bool = False


@dataclass
class WorkerSnapshot:
    """Latest scheduler-load snapshot of one worker."""

    address: str
    running_output_tokens: int = 0
    kv_cache_usage: float = 0.0
    running_requests: int = 0
    updated_at: float = 0.0
    ok: bool = False


@dataclass
class _Waiter:
    seq: int
    ticket: SeerTicket
    future: asyncio.Future
    enqueued_at: float


@dataclass
class _PromptState:
    ema_tokens: float = 0.0
    observed_samples: int = 0
    worker_counts: Counter = field(default_factory=Counter)


@dataclass
class _Stats:
    queued_waits: int = 0
    lpt_dispatches: int = 0
    probe_dispatches: int = 0
    bypass_dispatches: int = 0
    fallback_routes: int = 0
    snapshot_polls: int = 0
    snapshot_errors: int = 0
    sticky_hits: int = 0
    kv_skipped: int = 0
    kv_overload_fallbacks: int = 0
    observed_samples: int = 0
    total_observed_tokens: int = 0
    worker_tokens: dict[str, int] = field(default_factory=dict)
    worker_requests: dict[str, int] = field(default_factory=dict)


SnapshotFetcher = Callable[[str], Awaitable[dict[str, Any]]]


class SeerRouter:
    """Length-aware admission and worker routing for rollout generation.

    All state transitions happen on the event loop that drives the workflow
    executor; methods are intentionally synchronous (no locks) except for
    ``acquire`` which may wait for an admission slot.
    """

    def __init__(
        self,
        config: SeerRouterConfig,
        addresses: list[str],
        snapshot_fetcher: SnapshotFetcher | None = None,
    ):
        if not addresses:
            raise ValueError("SeerRouter requires at least one worker address")
        self.config = config
        self.addresses = list(addresses)
        self.max_running_per_worker = config.effective_max_running_per_worker
        self.global_concurrency = self.max_running_per_worker * len(self.addresses)
        self._snapshot_fetcher = snapshot_fetcher

        self._snapshots: dict[str, WorkerSnapshot] = {
            addr: WorkerSnapshot(address=addr) for addr in self.addresses
        }
        self._prompt_states: OrderedDict[str, _PromptState] = OrderedDict()
        self._session_worker: OrderedDict[tuple[str, int], str] = OrderedDict()
        self._inflight: dict[int, SeerTicket] = {}
        self._inflight_on_worker: dict[str, set[int]] = defaultdict(set)
        self._inflight_by_prompt: dict[str, set[int]] = defaultdict(set)
        self._waiters: dict[int, _Waiter] = {}
        self._gate_inflight = 0
        self._next_seq = 0
        self._next_dispatch_id = 0
        self._rr_counter = 0
        self._tie_rank = {addr: idx for idx, addr in enumerate(self.addresses)}

        self._global_ema_tokens = 0.0
        self._global_ema_count = 0
        self._worker_ema_tokens: dict[str, float] = {}
        self._stats = _Stats(
            worker_tokens={addr: 0 for addr in self.addresses},
            worker_requests={addr: 0 for addr in self.addresses},
        )

        self._loop: asyncio.AbstractEventLoop | None = None
        self._bg_tasks: list[asyncio.Task] = []
        self._started = False

    # ------------------------------------------------------------------
    # Admission queue (Probe-then-LPT)
    # ------------------------------------------------------------------
    def estimate_length(self, prompt_id: str, now: float | None = None) -> float:
        """Return the current length estimate for a prompt."""
        static = self._static_estimate(prompt_id)
        inflight_lb = self._inflight_progress(prompt_id, now)
        return max(static, inflight_lb)

    def _static_estimate(self, prompt_id: str) -> float:
        state = self._prompt_states.get(prompt_id)
        if state is not None and state.observed_samples > 0:
            return state.ema_tokens
        if self._global_ema_count > 0:
            return self._global_ema_tokens
        return float(self.config.default_estimate_tokens)

    def _tracked_tickets_on_worker(self, worker: str) -> list[SeerTicket]:
        dispatch_ids = self._inflight_on_worker.get(worker)
        if not dispatch_ids:
            return []
        return [self._inflight[i] for i in dispatch_ids if i in self._inflight]

    def _inflight_progress(self, prompt_id: str, now: float | None = None) -> float:
        """Lower bound on generated tokens of in-flight requests for a prompt.

        A worker snapshot reports aggregate ``running_output_tokens`` over every
        request running there. We attribute that aggregate to tracked tickets on
        the worker proportionally to their estimates, scaled down by the fraction
        of untracked requests reported by ``running_requests``, and add each
        ticket's already-completed segments.
        """
        now = time.monotonic() if now is None else now
        prompt_ids = self._inflight_by_prompt.get(prompt_id)
        if not prompt_ids:
            return 0.0
        by_worker: dict[str, list[SeerTicket]] = defaultdict(list)
        for dispatch_id in list(prompt_ids):
            ticket = self._inflight.get(dispatch_id)
            if ticket is not None and ticket.worker is not None:
                by_worker[ticket.worker].append(ticket)
        if not by_worker:
            return 0.0
        best = 0.0
        for worker, tickets in by_worker.items():
            snapshot = self._snapshots.get(worker)
            if not self._snapshot_fresh(snapshot, now):
                continue
            tracked = self._tracked_tickets_on_worker(worker)
            total_est = sum(max(t.estimated_tokens, 1.0) for t in tracked)
            if total_est <= 0:
                continue
            running = float(snapshot.running_output_tokens)
            if snapshot.running_requests > len(tracked):
                # Untracked requests share the worker aggregate; only credit our
                # tracked tickets with their proportional share.
                running *= len(tracked) / max(1, snapshot.running_requests)
            for ticket in tickets:
                share = running * (max(ticket.estimated_tokens, 1.0) / total_est)
                progress = ticket.generated_tokens + share
                if progress > best:
                    best = progress
        return best

    def _dynamic_estimate(
        self,
        ticket: SeerTicket,
        now: float | None = None,
        inflight_cache: dict[str, float] | None = None,
    ) -> float:
        prompt_id = ticket.meta.prompt_id
        static = self._static_estimate(prompt_id)
        if inflight_cache is not None and prompt_id in inflight_cache:
            lower_bound = inflight_cache[prompt_id]
        else:
            lower_bound = self._inflight_progress(prompt_id, now)
            if inflight_cache is not None:
                inflight_cache[prompt_id] = lower_bound
        return max(static, ticket.estimated_tokens, lower_bound)

    async def acquire(self, meta: SeerRequestMeta) -> SeerTicket:
        """Admit a request through the Probe-then-LPT gate.

        Multi-turn continuations (``turn_index >= 1``) bypass the queue so a
        session can never wait on a slot held by itself.
        """
        self.ensure_background_tasks()
        ticket = SeerTicket(
            dispatch_id=self._next_dispatch_id,
            meta=meta,
            is_probe=(meta.turn_index == 0 and meta.sample_idx < self.config.probe_k),
            gated=(meta.turn_index == 0),
            enqueued_at=time.monotonic(),
        )
        self._next_dispatch_id += 1
        ticket.estimated_tokens = self._static_estimate(meta.prompt_id)

        if not ticket.gated:
            ticket.gate_granted = False
            self._stats.bypass_dispatches += 1
            ticket.admitted_at = time.monotonic()
            return ticket

        if self._gate_inflight < self.global_concurrency:
            ticket.gate_granted = True
            ticket.estimated_tokens = max(
                ticket.estimated_tokens, self.estimate_length(meta.prompt_id)
            )
            self._gate_inflight += 1
            self._record_admission(ticket)
            ticket.admitted_at = time.monotonic()
            return ticket

        self._stats.queued_waits += 1
        loop = asyncio.get_running_loop()
        waiter = _Waiter(
            seq=self._next_seq,
            ticket=ticket,
            future=loop.create_future(),
            enqueued_at=time.monotonic(),
        )
        self._next_seq += 1
        self._waiters[waiter.seq] = waiter
        try:
            await waiter.future
        except BaseException:
            self._waiters.pop(waiter.seq, None)
            # A slot may have been granted right before cancellation.
            if ticket.gate_granted:
                ticket.gate_granted = False
                self._gate_inflight = max(0, self._gate_inflight - 1)
                self._try_admit()
            raise
        ticket.admitted_at = time.monotonic()
        return ticket

    def _record_admission(self, ticket: SeerTicket) -> None:
        if ticket.is_probe:
            self._stats.probe_dispatches += 1
        else:
            self._stats.lpt_dispatches += 1

    def _pick_waiter(
        self,
        now: float | None = None,
        inflight_cache: dict[str, float] | None = None,
    ) -> _Waiter | None:
        candidates = [
            waiter
            for waiter in self._waiters.values()
            if not waiter.future.done()
        ]
        if not candidates:
            return None
        probes = [w for w in candidates if w.ticket.is_probe]
        if probes:
            return min(probes, key=lambda w: w.seq)
        return max(
            candidates,
            key=lambda w: (
                self._dynamic_estimate(w.ticket, now, inflight_cache),
                -w.seq,
            ),
        )

    def _try_admit(self) -> None:
        now = time.monotonic()
        inflight_cache: dict[str, float] = {}
        while self._gate_inflight < self.global_concurrency:
            waiter = self._pick_waiter(now, inflight_cache)
            if waiter is None:
                return
            self._waiters.pop(waiter.seq, None)
            ticket = waiter.ticket
            ticket.gate_granted = True
            ticket.estimated_tokens = self._dynamic_estimate(
                ticket, now, inflight_cache
            )
            self._gate_inflight += 1
            self._record_admission(ticket)
            if not waiter.future.done():
                waiter.future.set_result(None)

    # ------------------------------------------------------------------
    # Worker selection
    # ------------------------------------------------------------------
    def select_worker(self, ticket: SeerTicket) -> str:
        """Choose and bind the target worker for an admitted request."""
        meta = ticket.meta
        ticket.estimated_tokens = max(
            ticket.estimated_tokens, self.estimate_length(meta.prompt_id)
        )
        key = (meta.prompt_id, meta.sample_idx)
        bound = self._session_worker.get(key)
        if bound is not None and bound in self._snapshots:
            chosen = bound
            self._touch_session(key, chosen)
            if meta.turn_index >= 1:
                self._stats.sticky_hits += 1
        else:
            chosen = self._choose_worker(ticket)
            self._bind(key, chosen, meta.prompt_id)
        self._register_inflight(ticket, chosen)
        return chosen

    def _touch_session(self, key: tuple[str, int], worker: str) -> None:
        self._session_worker[key] = worker
        self._session_worker.move_to_end(key)
        while len(self._session_worker) > SESSION_BINDING_CAPACITY:
            self._session_worker.popitem(last=False)

    def _bind(self, key: tuple[str, int], worker: str, prompt_id: str) -> None:
        self._touch_session(key, worker)
        state = self._prompt_states.get(prompt_id)
        if state is None:
            state = _PromptState()
            self._prompt_states[prompt_id] = state
            while len(self._prompt_states) > PROMPT_STATE_CAPACITY:
                self._prompt_states.popitem(last=False)
        else:
            self._prompt_states.move_to_end(prompt_id)
        state.worker_counts[worker] += 1

    def _choose_worker(self, ticket: SeerTicket) -> str:
        now = time.monotonic()
        fresh_any = any(
            self._snapshot_fresh(self._snapshots.get(addr), now)
            for addr in self.addresses
        )
        if not fresh_any:
            self._stats.fallback_routes += 1

        # Avoid workers at/above the KV high watermark when a healthy option
        # exists; never strand a request when every worker is above it.
        safe: list[str] = []
        for addr in self.addresses:
            snapshot = self._snapshots.get(addr)
            if (
                self._snapshot_fresh(snapshot, now)
                and snapshot.kv_cache_usage >= self.config.kv_high_watermark
            ):
                continue
            safe.append(addr)
        skipped = len(self.addresses) - len(safe)
        if skipped:
            self._stats.kv_skipped += skipped
        if not safe:
            self._stats.kv_overload_fallbacks += 1
            safe = list(self.addresses)

        state = self._prompt_states.get(ticket.meta.prompt_id)
        counts = state.worker_counts if state is not None else None
        n = len(self.addresses)

        def score(addr: str) -> tuple[int, float, int, int]:
            same_prompt = counts.get(addr, 0) if counts is not None else 0
            remaining = self._worker_remaining_tokens(addr, now)
            inflight = len(self._inflight_on_worker.get(addr, ()))
            tie = (self._tie_rank[addr] - self._rr_counter) % n
            return (same_prompt, remaining, inflight, tie)

        chosen = min(safe, key=score)
        self._rr_counter += 1
        return chosen

    def _snapshot_fresh(
        self, snapshot: WorkerSnapshot | None, now: float | None = None
    ) -> bool:
        if snapshot is None or not snapshot.ok:
            return False
        now = time.monotonic() if now is None else now
        stale_after = max(
            self.config.snapshot_interval * SNAPSHOT_STALE_MULTIPLIER,
            MIN_SNAPSHOT_STALE_SECONDS,
        )
        return (now - snapshot.updated_at) <= stale_after

    def _worker_ema(self, worker: str) -> float:
        value = self._worker_ema_tokens.get(worker)
        if value is not None:
            return value
        if self._global_ema_count > 0:
            return self._global_ema_tokens
        return float(self.config.default_estimate_tokens)

    def _ticket_estimate(self, ticket: SeerTicket) -> float:
        return max(
            ticket.estimated_tokens,
            self._static_estimate(ticket.meta.prompt_id),
        )

    def _worker_remaining_tokens(self, worker: str, now: float) -> float:
        tickets = self._tracked_tickets_on_worker(worker)
        tracked_est = sum(self._ticket_estimate(ticket) for ticket in tickets)
        snapshot = self._snapshots.get(worker)
        if self._snapshot_fresh(snapshot, now):
            if tickets:
                # Total output estimate of requests on this worker minus tokens
                # already generated (reported by the live scheduler snapshot).
                untracked = max(0, snapshot.running_requests - len(tickets))
                total_est = tracked_est + untracked * self._worker_ema(worker)
                return max(0.0, total_est - float(snapshot.running_output_tokens))
            if snapshot.running_requests > 0:
                total_est = snapshot.running_requests * self._worker_ema(worker)
                return max(
                    0.0, total_est - float(snapshot.running_output_tokens)
                )
            # Residual running tokens with an unknown request count.
            return float(snapshot.running_output_tokens)
        return tracked_est

    def _register_inflight(self, ticket: SeerTicket, worker: str) -> None:
        ticket.worker = worker
        self._inflight[ticket.dispatch_id] = ticket
        self._inflight_on_worker[worker].add(ticket.dispatch_id)
        self._inflight_by_prompt[ticket.meta.prompt_id].add(ticket.dispatch_id)

    def note_ticket_progress(self, ticket: SeerTicket, generated_tokens: int) -> None:
        """Publish tokens generated so far by a multi-segment request."""
        ticket.generated_tokens = max(0, int(generated_tokens))

    # ------------------------------------------------------------------
    # Completion
    # ------------------------------------------------------------------
    def release(
        self, ticket: SeerTicket, output_tokens: int = 0, success: bool = True
    ) -> None:
        """Release admission/worker bookkeeping and update online estimates."""
        if ticket.released:
            return
        ticket.released = True
        output_tokens = max(0, int(output_tokens))

        if ticket.gate_granted:
            ticket.gate_granted = False
            self._gate_inflight = max(0, self._gate_inflight - 1)

        self._inflight.pop(ticket.dispatch_id, None)
        prompt_set = self._inflight_by_prompt.get(ticket.meta.prompt_id)
        if prompt_set is not None:
            prompt_set.discard(ticket.dispatch_id)
            if not prompt_set:
                self._inflight_by_prompt.pop(ticket.meta.prompt_id, None)
        worker = ticket.worker
        if worker is not None:
            worker_set = self._inflight_on_worker.get(worker)
            if worker_set is not None:
                worker_set.discard(ticket.dispatch_id)
                if not worker_set:
                    self._inflight_on_worker.pop(worker, None)

            self._stats.worker_tokens[worker] = (
                self._stats.worker_tokens.get(worker, 0) + output_tokens
            )
            if success:
                self._stats.worker_requests[worker] = (
                    self._stats.worker_requests.get(worker, 0) + 1
                )
                if output_tokens > 0:
                    alpha = self.config.ema_alpha
                    state = self._prompt_states.get(ticket.meta.prompt_id)
                    if state is None:
                        state = _PromptState()
                        self._prompt_states[ticket.meta.prompt_id] = state
                    else:
                        self._prompt_states.move_to_end(ticket.meta.prompt_id)
                    if state.observed_samples == 0:
                        state.ema_tokens = float(output_tokens)
                    else:
                        state.ema_tokens = (
                            alpha * output_tokens + (1.0 - alpha) * state.ema_tokens
                        )
                    state.observed_samples += 1

                    if self._global_ema_count == 0:
                        self._global_ema_tokens = float(output_tokens)
                    else:
                        self._global_ema_tokens = (
                            alpha * output_tokens
                            + (1.0 - alpha) * self._global_ema_tokens
                        )
                    self._global_ema_count += 1

                    prev = self._worker_ema_tokens.get(worker)
                    if prev is None:
                        self._worker_ema_tokens[worker] = float(output_tokens)
                    else:
                        self._worker_ema_tokens[worker] = (
                            alpha * output_tokens + (1.0 - alpha) * prev
                        )
                    self._stats.observed_samples += 1
                    self._stats.total_observed_tokens += output_tokens

        self._try_admit()

    # ------------------------------------------------------------------
    # Background snapshot polling & statistics
    # ------------------------------------------------------------------
    def ensure_background_tasks(self) -> None:
        """Start snapshot/stats tasks on the current event loop if needed."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if (
            self._started
            and self._loop is loop
            and any(not task.done() for task in self._bg_tasks)
        ):
            return
        if self._loop is not loop:
            self._bg_tasks = []
        self._loop = loop
        self._started = True
        self._bg_tasks = [loop.create_task(self._stats_loop())]
        if self._snapshot_fetcher is not None:
            self._bg_tasks.append(loop.create_task(self._snapshot_loop()))

    def close(self) -> None:
        """Stop background tasks; safe to call from a synchronous context."""
        loop = self._loop
        for task in self._bg_tasks:
            if not task.done():
                if loop is not None and loop.is_running():
                    try:
                        loop.call_soon_threadsafe(task.cancel)
                    except RuntimeError:
                        pass
                else:
                    task.cancel()
        self._bg_tasks = []
        self._started = False

    async def _snapshot_loop(self) -> None:
        while True:
            await self.refresh_snapshots()
            await asyncio.sleep(self.config.snapshot_interval)

    async def _stats_loop(self) -> None:
        while True:
            await asyncio.sleep(self.config.stats_log_interval)
            self.log_stats()

    async def refresh_snapshots(self) -> None:
        """Poll every worker once; errors/timeouts mark the snapshot stale."""
        fetcher = self._snapshot_fetcher
        if fetcher is None:
            return
        timeout = self.config.snapshot_timeout

        async def fetch(addr: str) -> tuple[str, dict[str, Any] | None, BaseException | None]:
            try:
                payload = await asyncio.wait_for(fetcher(addr), timeout=timeout)
                return addr, payload, None
            except asyncio.CancelledError:
                raise
            except BaseException as exc:  # noqa: BLE001 - silent fallback
                return addr, None, exc

        results = await asyncio.gather(*(fetch(addr) for addr in self.addresses))
        now = time.monotonic()
        for addr, payload, exc in results:
            self._stats.snapshot_polls += 1
            snapshot = self._snapshots[addr]
            if exc is not None or not isinstance(payload, dict) or payload.get(
                "error"
            ) is not None:
                self._stats.snapshot_errors += 1
                snapshot.ok = False
                continue
            try:
                snapshot.running_output_tokens = max(
                    0, int(payload.get("running_output_tokens", 0) or 0)
                )
                snapshot.kv_cache_usage = min(
                    1.0,
                    max(0.0, float(payload.get("kv_cache_usage", 0.0) or 0.0)),
                )
                snapshot.running_requests = max(
                    0, int(payload.get("running_requests", 0) or 0)
                )
            except (TypeError, ValueError):
                self._stats.snapshot_errors += 1
                snapshot.ok = False
                continue
            snapshot.updated_at = now
            snapshot.ok = True

    def stats_snapshot(self) -> dict[str, Any]:
        """Return a structured snapshot of SEER scheduling counters."""
        worker_tokens = {
            addr: int(self._stats.worker_tokens.get(addr, 0)) for addr in self.addresses
        }
        values = list(worker_tokens.values())
        mean = sum(values) / len(values) if values else 0.0
        tok_skew = (max(values) / mean) if mean > 0 else 1.0
        return {
            "inflight": len(self._inflight),
            "queued": len(self._waiters),
            "worker_tokens": worker_tokens,
            "tok_skew": round(tok_skew, 4),
            "queued_waits": self._stats.queued_waits,
            "lpt_dispatches": self._stats.lpt_dispatches,
            "probe_dispatches": self._stats.probe_dispatches,
            "bypass_dispatches": self._stats.bypass_dispatches,
            "fallback_routes": self._stats.fallback_routes,
            "snapshot_polls": self._stats.snapshot_polls,
            "snapshot_errors": self._stats.snapshot_errors,
            "sticky_hits": self._stats.sticky_hits,
            "kv_skipped": self._stats.kv_skipped,
            "kv_overload_fallbacks": self._stats.kv_overload_fallbacks,
            "observed_samples": self._stats.observed_samples,
            "total_observed_tokens": self._stats.total_observed_tokens,
        }

    def log_stats(self) -> dict[str, Any]:
        """Log one periodic SEER statistics line and return its payload."""
        stats = self.stats_snapshot()
        logger.info(
            "SEER stats | inflight=%d queued=%d worker_tokens=%s tok_skew=%.3f "
            "queued_waits=%d lpt_dispatches=%d probe_dispatches=%d "
            "bypass_dispatches=%d fallback_routes=%d snapshot_errors=%d "
            "sticky_hits=%d kv_skipped=%d kv_overload_fallbacks=%d "
            "observed_samples=%d",
            stats["inflight"],
            stats["queued"],
            stats["worker_tokens"],
            stats["tok_skew"],
            stats["queued_waits"],
            stats["lpt_dispatches"],
            stats["probe_dispatches"],
            stats["bypass_dispatches"],
            stats["fallback_routes"],
            stats["snapshot_errors"],
            stats["sticky_hits"],
            stats["kv_skipped"],
            stats["kv_overload_fallbacks"],
            stats["observed_samples"],
        )
        return stats


__all__ = [
    "DEFAULT_SEER_MAX_RUNNING_PER_WORKER",
    "SeerRequestMeta",
    "SeerRouter",
    "SeerTicket",
    "WorkerSnapshot",
]
