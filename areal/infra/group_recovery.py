# SPDX-License-Identifier: Apache-2.0
"""Optional workflow policy for replaying a logical rollout group."""

import asyncio
import errno
import json
import logging
import random
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager, ExitStack
from pathlib import Path
from typing import Any, TypeVar

from areal.utils.dynamic_import import import_from_string


class RecoveryClockError(RuntimeError):
    """Controller cannot safely decide whether the pending task timed out."""


class ScopedRolloutWorkflow(ABC):
    """Opt-in trainer-owned resources for v1 Ray workflow constructors."""

    @staticmethod
    @abstractmethod
    def training_kwargs(
        fileroot: str, kwargs: dict[str, Any]
    ) -> AbstractContextManager[dict[str, Any]]: ...


def enter_workflow_scope(
    stack: ExitStack, workflow: object, fileroot: str, kwargs: dict | None
) -> dict | None:
    if isinstance(workflow, str):
        try:
            workflow = import_from_string(workflow)
        except (ImportError, ValueError, AttributeError):
            # Worker-only modules are still resolved by the worker.
            return kwargs
    if isinstance(workflow, type) and issubclass(workflow, ScopedRolloutWorkflow):
        return stack.enter_context(workflow.training_kwargs(fileroot, kwargs or {}))
    return kwargs


class GroupRecoveryPolicy(ABC):
    @abstractmethod
    async def run_group(
        self, data: dict, run_attempt: Callable[[str], Awaitable[Any]]
    ) -> Any: ...

    @abstractmethod
    async def run_slot(self, data: dict, episode: Awaitable[Any]) -> Any: ...

    @abstractmethod
    async def handle_slot_failure(
        self, error: Exception | None, data: dict
    ) -> None: ...


def group_recovery_for(workflow: object) -> GroupRecoveryPolicy | None:
    policy = getattr(workflow, "group_recovery", None)
    return policy if isinstance(policy, GroupRecoveryPolicy) else None


# Controller-only workflow kwarg. The worker receives its normal constructor kwargs.
CALLBACK_CLOCK = "_areal_callback_clock"

T = TypeVar("T")


def retry_stale_recovery_io(operation: Callable[[], T]) -> T:
    """Reopen an atomically replaced file after a transient shared-FS ESTALE."""
    # Each call reopens the path. Keep retrying beyond a short metadata
    # cache window without synchronizing all rollout workers on the same file.
    delay = 0.02
    for attempt in range(20):
        try:
            return operation()
        except OSError as exc:
            if exc.errno != errno.ESTALE:
                raise
            if attempt == 3:
                logging.getLogger(__name__).warning(
                    "Recovery file still stale after four attempts, retrying"
                )
            time.sleep(random.SystemRandom().uniform(0.75, 1.0) * delay)
            delay = min(delay * 2, 1.0)
    return operation()


def replay_progress_path(clock: str, task_id: int, is_eval: bool) -> Path:
    return Path(clock).with_name(f"replay-{'eval' if is_eval else 'train'}-{task_id}")


def recovery_clock(path: str, progress_path: Path) -> tuple[int, bool, int]:
    """Read the atomically published generation and outage flag."""
    try:
        state = json.loads(retry_stale_recovery_io(Path(path).read_text))
        try:
            progress = retry_stale_recovery_io(progress_path.stat).st_mtime_ns
        except FileNotFoundError:
            progress = 0
        return state["generation"], state["paused"], progress
    except FileNotFoundError:
        return 0, False, 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RecoveryClockError("Could not read workflow recovery clock") from exc


async def wait_for_completion(
    future: asyncio.Future,
    timeout: float | None,
    path: str | None,
    task_id: int,
    is_eval: bool,
    initial: tuple[int, bool, int],
) -> None:
    if not path or timeout is None:
        await asyncio.wait_for(future, timeout)
        return
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    generation, was_paused, last_progress = initial
    progress_path = replay_progress_path(path, task_id, is_eval)
    while not future.done():
        remaining = max(0, deadline - loop.time())
        await asyncio.wait(
            [future], timeout=min(1, remaining) if was_paused else remaining
        )
        if future.done():
            break
        current, paused, progress = await asyncio.to_thread(
            recovery_clock, path, progress_path
        )
        if (
            paused
            or was_paused
            or current != generation
            or (progress and progress != last_progress)
        ):
            deadline = loop.time() + timeout
            generation = current
        elif loop.time() >= deadline:
            raise TimeoutError
        was_paused = paused
        last_progress = progress
    await future
