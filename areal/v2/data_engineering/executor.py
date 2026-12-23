# SPDX-License-Identifier: Apache-2.0
"""Bounded, ordered request execution with per-completion checkpoints."""

from __future__ import annotations

import copy
import heapq
import multiprocessing
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from dataclasses import dataclass, replace
from itertools import islice
from typing import Any, Literal, Protocol

from .config import ExecutorConfig
from .contracts import ExecutionStats, JsonObject, canonical_json_bytes, identity
from .store import RequestCache


class TransientInfraError(Exception):
    """The request can be retried without changing the algorithm."""


class BusinessFailure(Exception):
    """A terminal rejection by the application."""


@dataclass(frozen=True)
class ItemOutcome:
    status: Literal["ok", "business", "infra"]
    value: Any = None
    error: str | None = None
    cached: bool = False
    retries: int = 0

    def count(self, stats: ExecutionStats) -> None:
        stats.cache_hits += self.cached
        stats.retries += self.retries
        stats.business_failures += self.status == "business"
        stats.infra_failures += self.status == "infra"


class Executor(Protocol):
    def execute(
        self, fn: Callable[..., Any], requests: Iterable[JsonObject], *, namespace: str
    ) -> Iterator[ItemOutcome]: ...


class _TokenBucket:
    """Shared by all steps and retries in the coordinator."""

    def __init__(self, config: ExecutorConfig):
        self.rate = config.requests_per_second
        self.capacity = config.burst
        self.tokens = float(self.capacity)
        self.updated = time.monotonic()

    def acquire(self) -> None:
        if self.rate is None:
            return
        while True:
            now = time.monotonic()
            self.tokens = min(
                self.capacity, self.tokens + (now - self.updated) * self.rate
            )
            self.updated = now
            if self.tokens >= 1:
                self.tokens -= 1
                return
            time.sleep((1 - self.tokens) / self.rate)


class LocalExecutor:
    """Persist terminal outcomes as they complete, emit them in input order."""

    def __init__(self, config: ExecutorConfig, cache: RequestCache):
        self.config = config
        self.cache = cache
        self.bucket = _TokenBucket(config)

    def execute(
        self, fn: Callable[..., Any], requests: Iterable[JsonObject], *, namespace: str
    ) -> Iterator[ItemOutcome]:
        source = iter(requests)
        cfg = self.config
        pool = (
            ProcessPoolExecutor(
                cfg.max_workers, mp_context=multiprocessing.get_context("spawn")
            )
            if cfg.backend == "process"
            else ThreadPoolExecutor(cfg.max_workers)
        )
        with pool:
            while batch := list(islice(source, cfg.batch_size)):
                keys = [identity([namespace, req]) for req in batch]
                results = {}
                queue = []
                scheduled = set()
                for key, req in zip(keys, batch, strict=True):
                    if key in scheduled:
                        continue
                    scheduled.add(key)
                    cached = self.cache.get(key)
                    if cached is None:
                        queue.append((0.0, len(queue), key, req, 0))
                    else:
                        results[key] = ItemOutcome(**cached, cached=True)

                pending = {}
                failure = None
                while queue or pending:
                    while queue and len(pending) < cfg.max_workers:
                        if queue[0][0] > time.monotonic():
                            break
                        _, index, key, req, attempt = heapq.heappop(queue)
                        self.bucket.acquire()
                        # Detach nested arguments even in thread mode and on retries.
                        pending[pool.submit(fn, **copy.deepcopy(req))] = (
                            index,
                            key,
                            req,
                            attempt,
                        )
                    timeout = None
                    if queue and len(pending) < cfg.max_workers:
                        timeout = max(0.0, queue[0][0] - time.monotonic())
                    if not pending:
                        time.sleep(timeout or 0)
                        continue
                    done, _ = wait(
                        pending, timeout=timeout, return_when=FIRST_COMPLETED
                    )
                    for future in done:
                        index, key, req, attempt = pending.pop(future)
                        try:
                            value = future.result()
                            canonical_json_bytes(value)
                            result = ItemOutcome("ok", value)
                        except BusinessFailure as exc:
                            result = ItemOutcome("business", error=str(exc))
                        except TransientInfraError as exc:
                            if attempt < cfg.max_retries and failure is None:
                                delay = min(cfg.retry_delay * 2 ** min(attempt, 16), 60)
                                heapq.heappush(
                                    queue,
                                    (
                                        time.monotonic() + delay,
                                        index,
                                        key,
                                        req,
                                        attempt + 1,
                                    ),
                                )
                                continue
                            result = ItemOutcome("infra", error=str(exc))
                        except Exception as exc:
                            # Stop admission. Drain already submitted work so its
                            # successful results remain reusable on restart.
                            queue.clear()
                            failure = failure or exc
                            continue
                        if result.status != "ok":
                            self.cache.metadata.audit(
                                {
                                    "request": key,
                                    "status": result.status,
                                    "error": result.error,
                                    "retries": attempt,
                                }
                            )
                        if result.status != "infra":
                            self.cache.put(
                                key,
                                {
                                    "status": result.status,
                                    "value": result.value,
                                    "error": result.error,
                                },
                            )
                        results[key] = replace(result, retries=attempt)
                if failure is not None:
                    raise failure
                for key in keys:
                    yield results[key]
                    if results[key].status != "infra":
                        results[key] = replace(results[key], cached=True, retries=0)
