# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations  # noqa

import asyncio
import json
import os
import random
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Generic, TypeVar, Protocol
from collections.abc import Generator
from collections import deque
import torch
import requests
import torch.distributed as dist

import aiofiles
import aiofiles.os
from torchdata.stateful_dataloader import StatefulDataLoader

from areal.api.cli_args import InferenceEngineConfig
from areal.api import RolloutWorkflow
from areal.infra.rpc.rtensor import RTensor
from .async_task_runner import (
    AsyncTaskRunner,
    TaskQueueFullError,
    TimedResult,
)
from .staleness_manager import StalenessManager
from areal.utils.rollout_metrics import (
    ConsumedMetrics,
    Metrics,
    capture_metrics,
    get_arena_stream_name,
)
from areal.infra import workflow_context
from .workflow_context import WorkflowContext
from areal.v2.inference_service.router.client import backend_session
from areal.v2.inference_service.router.backend import RoutingError
from areal.experimental.openai.types import (
    InteractionWithTokenLogpReward,
    concat_string_interactions,
    concat_tensor_interactions,
)
from areal.utils import logging, perf_tracer, stats_tracker
from areal.infra.utils.concurrent import get_executor
from areal.utils.data import RolloutGroup, cycle_dataloader
from areal.utils.perf_tracer import trace_perf, trace_session_event
from logging import Logger

if TYPE_CHECKING:
    from .remote_inf_engine import RemoteInfEngine


_REJECTED_TRAJECTORY_CLEAR_TIMEOUT_SECONDS = 5.0


def check_trajectory_format(
    data: dict[str, Any] | None | dict[str, InteractionWithTokenLogpReward],
    batch_size: int | None = None,
    expected_keys: set | None = None,
    logger: Any = None,
) -> bool:
    """Check the format of trajectory data returned by workflow.arun_episode.

    This function validates trajectory data to ensure it conforms to one of three
    expected formats:

    1. **None**: Indicates a rejected trajectory that will not be used for
       training
    2. **Dict[str, InteractionWithTokenLogpReward]**: Completion/Response results from
       the workflow
    3. **Dict[str, torch.Tensor]**: Tensor format with specific shape and
       key requirements

    For tensor format validation, the function ensures:

    - Required keys ``input_ids`` and ``attention_mask`` are present
    - All tensors have consistent batch size and sequence length dimensions
    - Tensor shapes follow the pattern ``[batch_size, max_seqlen]``
    - Keys are consistent across different episodes when ``expected_keys`` is
      provided

    Special handling is provided for:

    - **multi_modal_input**: Expected to be a non-empty list of dictionaries
      containing ``pixel_values`` or ``pixel_values_videos``
    - **Non-tensor data**: Logged for informational purposes

    Parameters
    ----------
    data : Dict[str, Any] | None | Dict[str, InteractionWithTokenLogpReward]
        The trajectory data to validate. Can be:

        - ``None`` for rejected trajectories
        - Dictionary mapping strings to ``InteractionWithTokenLogpReward`` objects
        - Dictionary mapping strings to PyTorch tensors or other data types

    batch_size : int | None, optional
        Expected batch size for tensor validation. If ``None``, batch size is inferred
        from the first dimension of ``input_ids``. Default is ``None``.

    expected_keys : set | None, optional
        Set of expected keys for consistency checking across multiple episodes.
        If provided, validates that the current trajectory contains all expected keys.
        Default is ``None``.

    logger : Any, optional
        Logger instance for warning and info messages. If ``None``, creates a default
        logger named "Workflow API". Default is ``None``.

    Returns
    -------
    bool
        ``True`` if the trajectory format is valid, ``False`` otherwise.

    Raises
    ------
    ValueError
        If the trajectory format is invalid. Error messages provide detailed information
        about the specific validation failure, including:

        - Missing required keys
        - Incorrect tensor dimensions
        - Inconsistent batch sizes or sequence lengths
        - Invalid multi-modal input format
        - Key inconsistencies across episodes

    Examples
    --------
    Basic usage with tensor data:

    >>> import torch
    >>> data = {
    ...     'input_ids': torch.randint(0, 1000, (2, 10)),
    ...     'attention_mask': torch.ones(2, 10)
    ... }
    >>> check_trajectory_format(data, batch_size=2)
    True

    Validation with expected keys:

    >>> expected = {'input_ids', 'attention_mask', 'labels'}
    >>> data_with_labels = {
    ...     'input_ids': torch.randint(0, 1000, (2, 10)),
    ...     'attention_mask': torch.ones(2, 10),
    ...     'labels': torch.randint(0, 1000, (2, 10))
    ... }
    >>> check_trajectory_format(data_with_labels, expected_keys=expected)
    True

    Rejected trajectory:

    >>> check_trajectory_format(None)
    True

    See Also
    --------
    RolloutWorkflow.arun_episode : Method that returns trajectory data
    WorkflowExecutor : Class that uses this function when
        ``check_trajectory_format`` is enabled
    """
    if logger is None:
        logger = logging.getLogger("WorkflowExecutor")
    if data is None:
        return True

    if not isinstance(data, dict):
        raise ValueError(f"Expected data to be None or dict, got {type(data)}")

    if len(data) == 0:
        raise ValueError("Data dict cannot be empty")

    # Check if all values are InteractionWithTokenLogpReward
    if all(isinstance(v, InteractionWithTokenLogpReward) for v in data.values()):
        return True

    # Check required keys
    # At least require `input_ids` and `attention_mask`
    required_keys = {"input_ids", "attention_mask"}
    missing_keys = required_keys - set(data.keys())
    if missing_keys:
        raise ValueError(f"Missing required keys in tensor data: {missing_keys}")

    # Check tensor shapes
    input_ids = data["input_ids"]
    if input_ids.dim() != 2:
        raise ValueError(
            f"Expected 2D tensors with shape [batch_size, max_seqlen], "
            f"got {input_ids.dim()}D"
        )

    inferred_batch_size, max_seqlen = input_ids.shape

    if batch_size is not None and inferred_batch_size != batch_size:
        raise ValueError(f"Expected batch size {batch_size}, got {inferred_batch_size}")

    # Check all tensors have consistent shape
    for key, value in data.items():
        if torch.is_tensor(value):
            if value.shape[0] != inferred_batch_size:
                logger.warning(
                    f"The first dim of tensor `{key}` is {value.shape[0]}, "
                    f"rather than the batch size of input_ids ({inferred_batch_size})."
                )
            if value.ndim >= 2 and value.shape[1] != max_seqlen:
                logger.warning(
                    f"The second dim of tensor `{key}` is {value.shape[1]}, "
                    f"rather than the max seqlen of input_ids ({max_seqlen})."
                )
        elif key == "multi_modal_input":
            if (
                not isinstance(value, list)
                or len(value) == 0
                or any(not isinstance(v, dict) for v in value)
            ):
                raise ValueError(
                    "multi_modal_input should be a non-empty list of dicts"
                )
            if not all(
                "pixel_values" in v or "pixel_values_videos" in v for v in value
            ):
                raise ValueError(
                    "multi_modal_input should at least contain the "
                    "`pixel_values` or `pixel_values_videos` field."
                )
        else:
            logger.info(f"Encounter non-tensor data with key `{key}`: {value}")

    # Check key consistency if expected_keys is provided
    if expected_keys is not None:
        missing_keys = expected_keys - set(data.keys())
        if missing_keys:
            raise ValueError(
                f"Inconsistent keys compared to expected: "
                f"expected {expected_keys}, but {missing_keys} are missing."
            )

    return True


@dataclass
class _RolloutTaskInput:
    """Internal wrapper for rollout-specific task input."""

    task_id: int
    data: dict[str, Any]
    workflow: RolloutWorkflow
    should_accept_fn: Callable[[dict[str, Any]], bool] | None = None
    is_eval: bool = False


@dataclass(frozen=True)
class _RolloutResult:
    task_id: int
    trajectory: dict[str, Any] | None
    metrics: Metrics | None = None


class WorkflowContractError(ValueError):
    """Raised when a workflow violates a non-retryable output contract."""


def validate_rollout_group_sizes(group_size: int, min_usable_group_size: int) -> None:
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if not 1 <= min_usable_group_size <= group_size:
        raise ValueError(
            "min_usable_group_size must be between 1 and group_size "
            f"({group_size}), got {min_usable_group_size}"
        )


@dataclass(frozen=True)
class WorkflowContractFailure:
    message: str


WorkflowTaskResult = _RolloutResult | WorkflowContractFailure


def get_workflow_result_error(
    result: WorkflowTaskResult,
) -> WorkflowContractError | None:
    if isinstance(result, WorkflowContractFailure):
        return WorkflowContractError(result.message)
    return None


def unwrap_workflow_result(
    result: WorkflowTaskResult | None,
) -> _RolloutResult | None:
    if result is None:
        return None
    error = get_workflow_result_error(result)
    if error is not None:
        raise error
    return result


# Batch size for fetching from the async task runner
_MAX_FETCH_BATCH_SIZE = 100
# Timeout for shutting down threads
_SHUTDOWN_TIMEOUT_SECONDS = 2.0
# Timeout for "wait" and "wait_for_task" if timeout parameter is None
_DEFAULT_WAIT_TIMEOUT_SECONDS = float(7 * 24 * 3600)

# Dynamic collection is declared stalled only when BOTH hold: this many
# consecutive rounds added zero trainable groups, and the streak lasted at
# least this long. Requiring both keeps fast legitimate all-reject bursts
# (e.g. a staleness flush after a weight update) from aborting the run.
MAX_CONSECUTIVE_EMPTY_ROLLOUT_ROUNDS = 8
ROLLOUT_COLLECTION_STALL_TIMEOUT_SECONDS = 1800.0


class WithTaskID(Protocol):
    task_id: int


TInput = TypeVar("TInput", bound=WithTaskID)
TResult = TypeVar("TResult")


def _select_results(
    drained: list,
    count: int,
    deterministic: bool,
) -> tuple[list, list]:
    """Order drained results, then split them into (selected, pending).

    Normally results are taken oldest-first and the returned batch is
    shuffled to avoid systematic ordering bias. Under deterministic sampling,
    completed results are ordered by task ID and are not shuffled.
    """
    if deterministic:
        drained.sort(key=lambda x: x.task_id)
    else:
        drained.sort(key=lambda x: x.create_time)
    selected, pending = drained[:count], drained[count:]
    if not deterministic:
        random.shuffle(selected)
    return selected, pending


class BatchTaskDispatcher(Generic[TInput, TResult]):
    """Generic dispatcher for asynchronous task execution with staleness control.

    Manages background threads for task submission and result collection.
    Uses producer-consumer pattern with AsyncTaskRunner for async execution.

    Architecture:
    - Producer thread: Submits tasks from _pending_inputs to AsyncTaskRunner
      based on staleness capacity
    - Consumer thread: Collects results from AsyncTaskRunner to _pending_results
    - Main thread: submit_task_input() enqueues, wait_results() polls results
    """

    def __init__(
        self,
        max_queue_size: int,
        task_factory: Callable[[TInput], Callable[[], Awaitable[TResult | None]]],
        staleness_manager: StalenessManager,
        enable_tracing: bool = False,
        terminal_error_fn: Callable[[TResult], Exception | None] | None = None,
        deterministic_order: bool = False,
        consume_result: Callable[[TResult | None], TResult | None] | None = None,
        health_check: Callable[[], None] | None = None,
    ):
        self.runner = AsyncTaskRunner(
            max_queue_size=max_queue_size,
            enable_tracing=enable_tracing,
        )
        self.consume_result = consume_result or (lambda result: result)
        self.task_factory = task_factory
        self.staleness_manager = staleness_manager
        self.enable_tracing = enable_tracing
        self.terminal_error_fn = terminal_error_fn
        self.deterministic_order = deterministic_order
        self.health_check = health_check
        self.logger: Logger

        # Unbounded deques for producer/consumer pattern
        self._pending_inputs: deque[TInput] = deque()
        self._pending_results: dict[int, TimedResult[TResult]] = {}
        self._active_task_ids: set[int] = set()
        # Tasks that have a cancellation request in flight (guarded by
        # _result_cv). Removed once the cancelled result has been cleaned up.
        self._cancelled_task_ids: set[int] = set()

        # Condition variables for coordination
        self._input_lock = threading.Lock()
        self._input_cv = threading.Condition(self._input_lock)
        self._result_lock = threading.Lock()
        self._result_cv = threading.Condition(self._result_lock)

        # Background thread infrastructure
        self._shutdown_event = threading.Event()
        self._commit_thread: threading.Thread | None = None
        self._fetch_thread: threading.Thread | None = None

        # Exception propagation for fail-fast behavior
        self._thread_exception: Exception | None = None
        self._thread_exception_lock = threading.Lock()

        # Callback support: task_id -> callback_addr
        self._task_callbacks: dict[int, str] = {}

    def _set_thread_exception(self, exc: Exception):
        """Store exception from background thread for fail-fast behavior."""
        with self._thread_exception_lock:
            if self._thread_exception is None:
                self._thread_exception = exc

    def fail(self, exc: Exception) -> None:
        """Wake producers and consumers with the first infrastructure failure."""
        self._set_thread_exception(exc)
        with self._input_cv:
            self._input_cv.notify_all()
        with self._result_cv:
            self._result_cv.notify_all()

    def _check_thread_exception(self):
        """Check if any background thread has failed and raise if so."""
        with self._thread_exception_lock:
            if self._thread_exception is not None:
                raise RuntimeError(
                    f"Background thread failed: {self._thread_exception}"
                ) from self._thread_exception

    def _has_runner_capacity(self) -> bool:
        return (
            not self.runner.paused.is_set()
            and self.staleness_manager.get_capacity() > 0
            and self.runner.get_input_queue_size() < self.runner.max_queue_size
        )

    def register_callback(self, task_id: int, callback_addr: str):
        """Register a callback address for a task."""
        with self._result_cv:
            self._task_callbacks[task_id] = callback_addr

    def cancel_callback(self, task_id: int):
        """Remove a registered callback for a task (e.g., on timeout)."""
        with self._result_cv:
            self._task_callbacks.pop(task_id, None)

    def _send_callback(self, addr: str, task_id: int, result: TResult):
        """Send task result to callback address (fire-and-forget)."""

        def post():
            try:
                resp = requests.post(
                    addr,
                    json={"task_id": task_id},
                    timeout=30,
                )
                resp.raise_for_status()
            except requests.RequestException as e:
                self.logger.error(f"Callback to {addr} failed: {e}")

        get_executor().submit(post)

    def _commit_loop(self) -> None:
        """Producer thread - continuously submits tasks based on capacity."""
        while not self._shutdown_event.is_set():
            try:
                # Check for errors from other threads (fail-fast)
                self._check_thread_exception()

                task_input = self._get_next_task_for_submission()
                if task_input is None:
                    continue

                # cancel_task() may have observed this task as active after it
                # was popped from _pending_inputs but before runner.submit()
                # recorded it on the runner; release it here without starting
                # the workflow.
                if self._consume_cancelled_before_submit(task_input.task_id):
                    continue

                task_fn = self.task_factory(task_input)
                try:
                    self.runner.submit(task_fn, task_id=task_input.task_id)
                    self.staleness_manager.on_rollout_submitted()
                    # Close the race where cancellation arrived between the
                    # pre-submit check and runner.submit(): the runner request
                    # was missed then, so forward it now.
                    self._cancel_if_requested(task_input.task_id)
                    if self.enable_tracing:
                        self.logger.info(f"Submit rollout. {self._rollout_stats()}")
                except TaskQueueFullError:
                    with self._input_cv:
                        self._pending_inputs.appendleft(task_input)
                        self._input_cv.wait_for(
                            lambda: (
                                self._shutdown_event.is_set()
                                or self._has_runner_capacity()
                            )
                        )
                    # Allow other threads to make progress before retrying
                    continue

            except Exception as e:
                self.logger.error("Producer thread failed", exc_info=True)
                self._set_thread_exception(e)
                with self._result_cv:
                    self._result_cv.notify_all()
                break

    def _fetch_loop(self) -> None:
        """Consumer thread - continuously collects results from runner."""
        while not self._shutdown_event.is_set():
            try:
                # Check for errors from other threads (fail-fast)
                self._check_thread_exception()

                # Poll runner for available results (non-blocking)
                output_queue_size = self.runner.get_output_queue_size()
                count = max(1, min(output_queue_size, _MAX_FETCH_BATCH_SIZE))

                try:
                    # Use short timeout for responsiveness (latency-optimized)
                    results = self.runner.wait(
                        count=count, timeout=0.05, with_timing=True
                    )
                except TimeoutError:
                    continue

                with self._result_cv:
                    for result in results:
                        if result.task_id in self._cancelled_task_ids:
                            self._discard_cancelled_result_locked(result)
                            continue
                        self._pending_results[result.task_id] = result
                        # Trigger callback if registered
                        cb_addr = self._task_callbacks.get(result.task_id)
                        if cb_addr:
                            self._send_callback(cb_addr, result.task_id, result.data)
                    self._result_cv.notify_all()

                # Newly available capacity after result processing should wake producers
                with self._input_cv:
                    self._input_cv.notify()

            except Exception as e:
                self.logger.error("Consumer thread failed", exc_info=True)
                self._set_thread_exception(e)
                with self._result_cv:
                    self._result_cv.notify_all()
                with self._input_cv:
                    self._input_cv.notify()
                break

    def _consume_cancelled_before_submit(self, task_id: int) -> bool:
        """Release a task cancelled after pop but before runner submission."""
        with self._result_cv:
            if task_id not in self._cancelled_task_ids:
                return False
            self._cancelled_task_ids.discard(task_id)
            if task_id in self._active_task_ids:
                self._active_task_ids.discard(task_id)
                self._task_callbacks.pop(task_id, None)
                self.staleness_manager.on_rollout_cancelled(enqueued=True)
            self._result_cv.notify_all()
            return True

    def _cancel_if_requested(self, task_id: int) -> None:
        with self._result_cv:
            requested = task_id in self._cancelled_task_ids
        if requested:
            self.runner.request_cancel(task_id)

    def _get_next_task_for_submission(self) -> TInput | None:
        with self._input_cv:
            while not self._shutdown_event.is_set():
                self._check_thread_exception()
                # There is capacity and pending inputs
                if (
                    not self.runner.paused.is_set()
                    and self.staleness_manager.get_capacity() > 0
                    and self._pending_inputs
                ):
                    return self._pending_inputs.popleft()
                self._input_cv.wait()

        return None

    def initialize(self, logger: Logger):
        self.logger = logger
        self.runner.initialize(logger=logger)

        self._shutdown_event.clear()

        self._commit_thread = threading.Thread(target=self._commit_loop, daemon=True)
        self._commit_thread.start()

        self._fetch_thread = threading.Thread(target=self._fetch_loop, daemon=True)
        self._fetch_thread.start()

    def destroy(self):
        self._shutdown_event.set()
        with self._input_cv:
            self._input_cv.notify()
        with self._result_cv:
            self._result_cv.notify_all()

        if self._commit_thread and self._commit_thread.is_alive():
            self._commit_thread.join(timeout=_SHUTDOWN_TIMEOUT_SECONDS)
            if self._commit_thread.is_alive() and self.logger:
                self.logger.warning(
                    "Producer thread did not exit cleanly within timeout"
                )

        if self._fetch_thread and self._fetch_thread.is_alive():
            self._fetch_thread.join(timeout=_SHUTDOWN_TIMEOUT_SECONDS)
            if self._fetch_thread.is_alive() and self.logger:
                self.logger.warning(
                    "Consumer thread did not exit cleanly within timeout"
                )

        # Clear pending callbacks to prevent memory leak
        self._task_callbacks.clear()
        with self._result_cv:
            self._cancelled_task_ids.clear()

        # Shutdown the async task runner
        self.runner.destroy()

    def pause(self):
        """Pause request submission for async tasks.

        After calling pause(), no new tasks will be started from the
        input queue, but existing running tasks will continue to completion.
        """
        self.runner.pause()
        with self._input_cv:
            self._input_cv.notify()

    def resume(self):
        """Resume request submission for async tasks.

        Allows new tasks to be pulled from the input queue and started.
        """
        self.runner.resume()
        with self._input_cv:
            self._input_cv.notify()

    def is_paused(self) -> bool:
        """Check if the dispatcher is currently paused.

        Returns
        -------
        bool
            True if paused, False otherwise.
        """
        return self.runner.paused.is_set()

    def _rollout_stats(self) -> str:
        stats = self.staleness_manager.get_stats()
        return (
            f"enqueued: {stats.enqueued}, "
            f"running: {stats.running}, "
            f"accepted: {stats.accepted}, "
            f"rejected: {stats.rejected}."
        )

    def submit_task_input(
        self, task_input: TInput, *, callback_addr: str | None = None
    ) -> None:
        """Submit a task input for processing.

        Parameters
        ----------
        task_input : TInput
            Task input to be processed.
        """
        self._check_thread_exception()
        task_id = task_input.task_id
        with self._input_cv, self._result_cv:
            if task_id in self._active_task_ids:
                # A controller can retry a submit whose acknowledgement was lost.
                # Its task ID and callback identify the same outstanding request.
                if callback_addr and self._task_callbacks.get(task_id) == callback_addr:
                    return
                raise ValueError(f"Duplicate task_id: {task_id}")
            self._active_task_ids.add(task_id)
            if callback_addr:
                self._task_callbacks[task_id] = callback_addr
            self._pending_inputs.append(task_input)
            self.staleness_manager.on_rollout_enqueued()
            if self.enable_tracing:
                self.logger.info(f"Enqueue rollout. {self._rollout_stats()}")
            self._input_cv.notify()

    def _discard_cancelled_result_locked(self, result: TimedResult[TResult]) -> None:
        """Release quota and bookkeeping for a cancelled task result.

        Must be called with ``_result_cv`` held. The task function does not
        update staleness counters on the cancellation path, so the dispatcher
        releases the quota here. If the task had already completed and updated
        its quota before cancellation was processed, only an accepted result
        needs to be handed back.
        """
        task_id = result.task_id
        self._cancelled_task_ids.discard(task_id)
        self._active_task_ids.discard(task_id)
        self._task_callbacks.pop(task_id, None)
        if result.cancelled:
            self.staleness_manager.on_rollout_cancelled(enqueued=False)
            return
        data = result.data
        if getattr(data, "trajectory", None) is not None:
            self.staleness_manager.on_rollout_discarded_accepted()

    def cancel_task(self, task_id: int) -> bool:
        """Cancel a pending or running task.

        Thread-safe. Returns True if the task was active and the cancellation
        request was recorded. The cancellation is complete (quota released and
        result discarded) once :meth:`wait_quiesce` observes no in-flight
        cancellations.
        """
        removed_pending = False
        with self._input_cv:
            for index, task_input in enumerate(self._pending_inputs):
                if task_input.task_id == task_id:
                    del self._pending_inputs[index]
                    removed_pending = True
                    break
            if removed_pending:
                self._input_cv.notify_all()

        with self._result_cv:
            if removed_pending:
                if task_id in self._active_task_ids:
                    self._active_task_ids.discard(task_id)
                    self._task_callbacks.pop(task_id, None)
                    self.staleness_manager.on_rollout_cancelled(enqueued=True)
                    self._result_cv.notify_all()
                return True
            if task_id not in self._active_task_ids:
                return False
            # Completed and waiting to be consumed: discard immediately.
            if task_id in self._pending_results:
                completed = self._pending_results.pop(task_id)
                self._discard_cancelled_result_locked(completed)
                self._result_cv.notify_all()
                return True
            self._cancelled_task_ids.add(task_id)
            self._result_cv.notify_all()

        # Ask the runner to cancel the queued/running asyncio task. If the
        # task already finished in the runner, the fetch loop will discard its
        # result through the _cancelled_task_ids branch above.
        self.runner.request_cancel(task_id)
        return True

    def wait_quiesce(self, timeout: float = 30.0) -> bool:
        """Wait until every cancelled task has been cleaned up.

        Returns True when there are no in-flight cancellations, False on
        timeout. Raises ``RuntimeError`` when a failure was recorded with
        :meth:`fail` meanwhile: its cancelled tasks are never cleaned up, and
        the caller must see the failure instead of a timeout.
        """
        deadline = time.perf_counter() + max(0.0, timeout)
        with self._result_cv:
            while True:
                self._check_thread_exception()
                if not self._cancelled_task_ids:
                    return True
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return False
                self._result_cv.wait(timeout=min(remaining, 0.1))

    def wait_for_any_task(
        self,
        task_ids: list[int] | set[int],
        timeout: float | None = None,
        raise_timeout: bool = True,
    ) -> TimedResult[TResult] | None:
        """Wait for the first completed task among ``task_ids``.

        Returns the raw :class:`TimedResult` (``data`` may be ``None`` for a
        rejected rollout) or ``None`` on timeout when ``raise_timeout`` is
        False. Raises ``TimeoutError`` on timeout and terminal errors via
        ``terminal_error_fn`` as in :meth:`wait_for_task`.
        """
        start_time = time.perf_counter()
        if timeout is None:
            timeout = _DEFAULT_WAIT_TIMEOUT_SECONDS
        tracked = list(task_ids)
        if not tracked:
            return None
        with self._result_cv:
            for task_id in tracked:
                if task_id not in self._active_task_ids:
                    raise ValueError(f"Task {task_id} is never submitted.")
            while True:
                if self.health_check is not None:
                    self.health_check()
                self._check_thread_exception()
                for task_id in tracked:
                    if task_id not in self._pending_results:
                        continue
                    terminal_error = self._pop_terminal_error_locked(task_id)
                    if terminal_error is not None:
                        self._result_cv.notify_all()
                        raise terminal_error
                    found = self._pending_results.pop(task_id)
                    self._active_task_ids.discard(task_id)
                    self._task_callbacks.pop(task_id, None)
                    self._result_cv.notify_all()
                    break
                else:
                    elapsed = time.perf_counter() - start_time
                    remaining = timeout - elapsed
                    if remaining <= 0:
                        if raise_timeout:
                            raise TimeoutError(
                                f"Timed out waiting for any of tasks {tracked}."
                            )
                        return None
                    self._result_cv.wait(
                        timeout=min(remaining, 1.0) if self.health_check else remaining
                    )
                    continue
                break
        data = self.consume_result(found.data)
        return TimedResult(
            create_time=found.create_time,
            data=data,
            task_id=found.task_id,
            cancelled=found.cancelled,
        )

    def wait_results(
        self, count: int, timeout: float | None = None, raise_timeout: bool = True
    ) -> list[TResult | None]:
        """Wait for the completion of `count` tasks.

        Parameters
        ----------
        count : int
            Number of results to wait for.
        timeout : float | None
            Maximum time to wait in seconds.
        raise_timeout : bool
            Whether to raise TimeoutError on timeout.

        Returns
        -------
        list[TResult | None]
            List of task results, None for rejected tasks.

        """
        if count <= 0:
            raise ValueError(f"count must be positive, got {count}")

        start_time = time.perf_counter()
        if timeout is None:
            timeout = _DEFAULT_WAIT_TIMEOUT_SECONDS

        with self._result_cv:
            while True:
                terminal_error = self._pop_terminal_error_locked()
                if self.health_check is not None:
                    self.health_check()
                if terminal_error is not None:
                    raise terminal_error
                self._check_thread_exception()
                if len(self._pending_results) >= count:
                    break

                elapsed = time.perf_counter() - start_time
                remaining = timeout - elapsed
                if remaining <= 0:
                    if raise_timeout:
                        raise TimeoutError(
                            f"Timed out waiting for {count} results, "
                            f"only received {len(self._pending_results)}"
                        )
                    return []

                self._result_cv.wait(
                    timeout=min(remaining, 1.0) if self.health_check else remaining
                )

            drained: list[TimedResult[TResult]] = list(self._pending_results.values())
            self._pending_results.clear()
            # Draining, selecting and putting back happens under one lock: a
            # cancel_task() in between would find a drained result neither
            # pending nor consumed and wait for a cleanup that never happens.
            selected, pending = _select_results(
                drained,
                count,
                self.deterministic_order,
            )
            if pending:
                for result in pending:
                    self._pending_results[result.task_id] = result
                self._result_cv.notify_all()
            for r in selected:
                self._active_task_ids.discard(r.task_id)
                self._task_callbacks.pop(r.task_id, None)

        return [self.consume_result(r.data) for r in selected]

    def wait_for_task(
        self,
        task_id: int,
        timeout: float | None = None,
        raise_timeout: bool = True,
        raise_terminal_error: bool = True,
        *,
        consume: bool = True,
    ) -> TResult | None:
        """Wait for a specific task result by task_id."""
        start_time = time.perf_counter()
        if timeout is None:
            timeout = _DEFAULT_WAIT_TIMEOUT_SECONDS

        with self._result_cv:
            if task_id not in self._active_task_ids:
                raise ValueError(f"Task {task_id} is never submitted.")

            while True:
                if raise_terminal_error:
                    terminal_error = self._pop_terminal_error_locked(task_id)
                    if terminal_error is not None:
                        raise terminal_error
                if self.health_check is not None:
                    self.health_check()
                self._check_thread_exception()
                if task_id in self._pending_results:
                    break

                elapsed = time.perf_counter() - start_time
                remaining = timeout - elapsed
                if remaining <= 0:
                    if raise_timeout:
                        raise TimeoutError(f"Timed out waiting for task {task_id}.")
                    return None

                self._result_cv.wait(
                    timeout=min(remaining, 1.0) if self.health_check else remaining
                )

            found_result = self._pending_results.pop(task_id)
            self._active_task_ids.remove(task_id)
            self._task_callbacks.pop(task_id, None)
            self._result_cv.notify_all()
            result = found_result.data
        return self.consume_result(result) if consume else result

    def _pop_terminal_error_locked(
        self, task_id: int | None = None
    ) -> Exception | None:
        if self.terminal_error_fn is None:
            return None
        task_ids = (
            [task_id] if task_id is not None else list(self._pending_results.keys())
        )
        for pending_task_id in task_ids:
            result = self._pending_results.get(pending_task_id)
            if result is None or result.data is None:
                continue
            error = self.terminal_error_fn(result.data)
            if error is None:
                continue
            self._pending_results.pop(pending_task_id)
            self._active_task_ids.discard(pending_task_id)
            self._task_callbacks.pop(pending_task_id, None)
            self._result_cv.notify_all()
            return error
        return None

    def active_submit_and_wait(
        self,
        input_generator: Generator[TInput, None, None],
        batch_size: int,
        dynamic_bs: bool = False,
    ) -> list[TResult]:
        """Continuously submit tasks and wait until a full batch of results is ready.

        This method maintains overlap between submission and result collection
        to maximize throughput.

        Parameters
        ----------
        input_generator : Generator[TInput, None, None]
            An **infinite** generator that yields task inputs. The generator
            must not be exhausted before the batch is complete. Use
            :func:`~areal.utils.data.cycle_dataloader` to wrap finite data sources.
        batch_size : int
            Number of results to collect before returning.
        dynamic_bs : bool, optional
            If True, enables dynamic batch sizing. The method will stop collecting
            when (accepted + rejected) >= batch_size, returning only accepted results.
            This results in variable-sized batches of valid data. Default is False.

        Returns
        -------
        list[TResult]
            A list of task results. When ``dynamic_bs=False``, returns exactly
            ``batch_size`` results. When ``dynamic_bs=True``, returns up to
            ``batch_size`` accepted results (variable-sized).

        Raises
        ------
        RuntimeError
            If the input generator is exhausted before the batch is complete.
        """
        accepted_cnt = 0
        total_attempts = 0
        results = []

        while True:
            # Submit tasks to maintain overlap
            with self._input_cv:
                pending_inputs = len(self._pending_inputs)
            cap_staleness = self.staleness_manager.get_pending_limit() - pending_inputs
            if self.runner.max_queue_size < batch_size:
                raise ValueError(
                    f"Inference engine config's queue size is too small: {self.runner.max_queue_size} < batch size {batch_size}."
                )
            cap_queue = self.runner.max_queue_size - (
                self.runner.get_input_queue_size() + batch_size
            )
            capacity = min(cap_staleness, cap_queue)
            if capacity > 0:
                if self.enable_tracing:
                    perf_tracer.instant(
                        "batch_task_dispatcher.continously_submit",
                        category="scheduler",
                        args={"data": capacity},
                    )
                for _ in range(min(batch_size, capacity)):
                    try:
                        self.submit_task_input(next(input_generator))
                    except StopIteration:
                        raise RuntimeError(
                            "Input generator exhausted before batch completion. "
                            "Use cycle_dataloader() or provide an infinite generator."
                        ) from None
            try:
                arrived = self.wait_results(count=batch_size - accepted_cnt, timeout=1)
            except TimeoutError:
                arrived = []

            for res in arrived:
                is_accepted = res is not None

                if not is_accepted:
                    if dynamic_bs:
                        total_attempts += 1
                        if total_attempts >= batch_size:
                            break
                    continue

                # Accepted sample
                accepted_cnt += 1
                total_attempts += 1
                results.append(res)

                if dynamic_bs:
                    if total_attempts >= batch_size:
                        break
                elif accepted_cnt >= batch_size:
                    break
            else:
                continue
            break

        return results


class TaskIdGenerator:
    def __init__(self):
        self._task_cnt = 0
        self._lock = threading.Lock()

    def next(self):
        with self._lock:
            task_id = self._task_cnt
            self._task_cnt += 1
        return task_id


class WorkflowExecutor:
    """Executor for asynchronous workflow-based rollout generation.

    Orchestrates workflow execution with AReaL-specific features including
    staleness management, trajectory validation, and result filtering.
    Delegates task dispatching to BatchTaskDispatcher.
    """

    def __init__(
        self,
        config: InferenceEngineConfig,
        inference_engine: RemoteInfEngine,
        staleness_manager: StalenessManager | None = None,
    ):
        self.max_concurrent_rollouts = (
            config.max_concurrent_rollouts or config.consumer_batch_size
        )
        self.consumer_batch_size = config.consumer_batch_size
        self.max_staleness = config.max_head_offpolicyness

        self.config = config
        self.inference_engine = inference_engine
        # Use provided staleness manager or create a default one
        # The manager will be properly initialized in initialize()
        self._staleness_manager = staleness_manager

        # For trajectory format checking
        self._expected_trajectory_keys: set | None = None

        # Dispatcher will be initialized in initialize() after staleness_manager is ready
        self._dispatcher: (
            BatchTaskDispatcher[_RolloutTaskInput, WorkflowTaskResult] | None
        ) = None

        self._task_id_generator = TaskIdGenerator()

        # Lazy-loaded tokenizer for trajectory dumping
        self._tokenizer = None
        self._tokenizer_lock = threading.Lock()

    def _resolve_dp_world_size(self):
        if not dist.is_initialized():
            return 1

        try:
            from megatron.core import parallel_state as mpu

            if mpu.is_initialized():
                return mpu.get_data_parallel_world_size()
            return dist.get_world_size()
        except ImportError:
            return dist.get_world_size()

    def _get_tokenizer(self):
        """Lazy-load tokenizer for trajectory text decoding."""
        if self._tokenizer is not None:
            return self._tokenizer

        tokenizer_path = self.config.tokenizer_path
        if not tokenizer_path:
            return None

        with self._tokenizer_lock:
            if self._tokenizer is not None:
                return self._tokenizer

            from areal.utils.hf_utils import load_hf_tokenizer

            self._tokenizer = load_hf_tokenizer(tokenizer_path)
            return self._tokenizer

    def _get_dump_dir(self, is_eval: bool) -> str | None:
        """Get the dump directory based on config and is_eval flag."""
        config = self.config
        if not config.fileroot or not config.experiment_name or not config.trial_name:
            return None

        log_path = logging.get_experiment_log_path(
            experiment_name=self.config.experiment_name,
            trial_name=self.config.trial_name,
            fileroot=self.config.fileroot,
        )
        subdir = "eval-rollout" if is_eval else "rollout"
        return os.path.join(log_path, subdir)

    @staticmethod
    def _compute_output_versions(
        sample_versions: list[int], mask: list[int]
    ) -> tuple[int, int, list[list[int]]]:
        """Filter versions by loss_mask and compute head, tail, and RLE."""
        output_versions = [v for v, m in zip(sample_versions, mask) if m == 1]
        head = min(output_versions) if output_versions else -1
        tail = max(output_versions) if output_versions else -1
        rle: list[list[int]] = []
        for v in output_versions:
            if rle and rle[-1][0] == v:
                rle[-1][1] += 1
            else:
                rle.append([v, 1])
        return head, tail, rle

    @staticmethod
    def _split_trajectory_for_dump(
        ids: list[int], mask: list[int], tokenizer
    ) -> dict[str, Any]:
        if len(ids) != len(mask):
            raise ValueError(f"ids length {len(ids)} != mask length {len(mask)}")
        prompt_end = mask.index(1) if 1 in mask else len(ids)
        prompt_text = tokenizer.decode(ids[:prompt_end], skip_special_tokens=False)
        completion_text = tokenizer.decode(ids[prompt_end:], skip_special_tokens=False)

        # Count generation runs without decoding to avoid unnecessary work
        # in the common single-turn case.
        n = len(mask)
        gen_count = 0
        idx = 0
        while idx < n:
            j = idx + 1
            while j < n and mask[j] == mask[idx]:
                j += 1
            if mask[idx] == 1:
                gen_count += 1
            idx = j

        # Only decode segments for multi-turn trajectories so single-turn
        # keeps the same 2-decode cost as before.
        segments: list[dict[str, Any]] | None = None
        if gen_count > 1:
            raw_segments: list[dict[str, Any]] = []
            idx = 0
            seen_prompt = False
            while idx < n:
                j = idx + 1
                while j < n and mask[j] == mask[idx]:
                    j += 1
                if mask[idx] == 1:
                    role = "gen"
                elif not seen_prompt:
                    role = "prompt"
                    seen_prompt = True
                else:
                    role = "context"
                raw_segments.append(
                    {
                        "role": role,
                        "len": j - idx,
                        "text": tokenizer.decode(ids[idx:j], skip_special_tokens=False),
                    }
                )
                idx = j
            segments = raw_segments

        return {
            "prompt_end": prompt_end,
            "prompt_text": prompt_text,
            "completion_text": completion_text,
            "segments": segments,
        }

    async def _dump_trajectory(
        self,
        traj: dict[str, Any] | None,
        task_id: int,
        is_eval: bool,
        sample_metadata: list[dict[str, Any]] | None = None,
    ) -> tuple[bool, str]:
        if traj is None:
            return False, "trajectory is None"

        try:
            dump_dir = self._get_dump_dir(is_eval)
            if dump_dir is None:
                return False, "dump dir is empty"

            tokenizer = self._get_tokenizer()
            if tokenizer is None:
                return False, "tokenizer not configured"

            # Dump only consumed fields, never vision payloads. localize mutates
            # RTensor.data, so copy the wrappers as well as the container: the
            # original training trajectory must remain reference-only for RPC.
            dump_fields = (
                "input_ids",
                "rewards",
                "loss_mask",
                "attention_mask",
                "versions",
                "original_rewards",
            )
            dump_input = {}
            for key in dump_fields:
                if key in traj:
                    value = traj[key]
                    dump_input[key] = (
                        RTensor(shard=value.shard, data=value.data)
                        if isinstance(value, RTensor)
                        else value
                    )
            traj = RTensor.localize(dump_input)

            # Extract tensors
            input_ids = traj.get("input_ids")
            rewards = traj.get("rewards")
            loss_mask = traj.get("loss_mask")
            attention_mask = traj.get("attention_mask")

            if (
                input_ids is None
                or rewards is None
                or loss_mask is None
                or attention_mask is None
            ):
                return (
                    False,
                    "missing required tensor fields: input_ids, rewards, attention_mask, or loss_mask",
                )

            if "versions" not in traj:
                self.logger.warning(
                    "Trajectory missing 'versions' field, defaulting to current inference engine version."
                )
                all_versions = None
                default_version = self.inference_engine.get_version()
            else:
                all_versions = traj["versions"]

            global_tail = (
                all_versions.max().item()
                if all_versions is not None
                else default_version
            )
            # Directory is named by batch-global max version (global_tail).
            # Individual records may have tail_version <= global_tail.
            version_dir = os.path.join(dump_dir, str(global_tail))
            await aiofiles.os.makedirs(version_dir, exist_ok=True)

            # Handle batched trajectories
            batch_size = input_ids.shape[0]
            if sample_metadata is not None and len(sample_metadata) != batch_size:
                return (
                    False,
                    "sample metadata count does not match trajectory batch size: "
                    f"{len(sample_metadata)} != {batch_size}",
                )

            file_path = os.path.join(version_dir, f"{task_id}.jsonl")
            async with aiofiles.open(file_path, "a") as f:
                for i in range(batch_size):
                    seqlen = attention_mask[i].sum().item()
                    if seqlen == 0:
                        continue
                    ids = input_ids[i, :seqlen].tolist()
                    mask = loss_mask[i, :seqlen].tolist()
                    # Skip samples with empty completions
                    if mask[-1] != 1:
                        continue

                    if all_versions is not None:
                        sample_versions = all_versions[i, :seqlen].tolist()
                        head_version, tail_version, version_rle = (
                            self._compute_output_versions(sample_versions, mask)
                        )
                    else:
                        head_version = tail_version = default_version
                        version_rle = [[default_version, sum(mask)]]

                    split = self._split_trajectory_for_dump(ids, mask, tokenizer)

                    reward = rewards[i].item()

                    record = {
                        "task_id": task_id,
                        "sample_idx": i,
                        "seqlen": seqlen,
                        "prompt_len": split["prompt_end"],
                        "head_version": head_version,
                        "tail_version": tail_version,
                        "version_rle": version_rle,
                        "reward": reward,
                        "prompt": split["prompt_text"],
                        "completion": split["completion_text"],
                    }
                    if split["segments"] is not None:
                        record["segments"] = split["segments"]
                    if sample_metadata is not None and sample_metadata[i]:
                        metadata = sample_metadata[i]
                        record["metadata"] = metadata
                        # Promote stable Arena join fields so rollout and
                        # arena_results shards can be joined directly without
                        # parsing nested metadata or relying on row order.
                        for key in (
                            "session_id",
                            "arena_task_id",
                            "arena_status",
                            "harness_outcome_code",
                        ):
                            if key in metadata:
                                record[key] = metadata[key]

                    original_rewards = traj.get("original_rewards")
                    if original_rewards is not None:
                        record["original_reward"] = original_rewards[i].item()

                    await f.write(json.dumps(record) + "\n")
            return True, ""
        except Exception as e:
            return False, f"dump failed: {e}"

    def initialize(self, logger=None, train_data_parallel_size: int | None = None):
        """Initialize the workflow executor and start background threads.

        Creates and initializes BatchTaskDispatcher with StalenessManager.
        The dispatcher starts producer and consumer threads for async execution.

        Parameters
        ----------
        logger : logging.Logger, optional
            Logger instance for debugging and tracing. If None, creates a
            default logger.
        train_data_parallel_size : int | None, optional
            Data parallel world size for capacity scaling. If None, will be inferred
            from distributed state.
        """
        if logger is None:
            dist_ready = dist.is_initialized()
            name = (
                f"WorkflowExecutor Rank {dist.get_rank()}"
                if dist_ready
                else "WorkflowExecutor"
            )
            logger = logging.getLogger(name)
        self.logger = logger

        # Initialize staleness manager if not provided
        if self._staleness_manager is None:
            if train_data_parallel_size is not None:
                dp_world_size = train_data_parallel_size
            else:
                dp_world_size = self._resolve_dp_world_size()

            # Apply data parallel scaling
            max_concurrent_rollouts = max(
                1, self.max_concurrent_rollouts // dp_world_size
            )
            consumer_batch_size = max(1, self.consumer_batch_size // dp_world_size)

            self._staleness_manager = StalenessManager(
                version_provider=self.inference_engine,
                max_concurrent_rollouts=max_concurrent_rollouts,
                consumer_batch_size=consumer_batch_size,
                max_staleness=self.config.max_head_offpolicyness,
            )

        # Create and initialize the dispatcher
        qsize = self.config.queue_size or self.max_concurrent_rollouts * 16
        self.consumed_metrics = ConsumedMetrics()
        self._dispatcher = BatchTaskDispatcher[_RolloutTaskInput, WorkflowTaskResult](
            max_queue_size=qsize,
            task_factory=self._create_workflow_task,
            consume_result=lambda result: (
                result
                if isinstance(result, WorkflowContractFailure)
                else self.consumed_metrics.consume(result)
            ),
            staleness_manager=self._staleness_manager,
            enable_tracing=self.config.enable_rollout_tracing,
            terminal_error_fn=get_workflow_result_error,
            deterministic_order=getattr(self.config, "deterministic_sampling", False),
        )

        # Initialize the dispatcher's async task runner
        self._dispatcher.initialize(logger=logger)

    def destroy(self):
        """Shutdown the workflow executor and clean up resources.

        Destroys the dispatcher (which stops background threads and AsyncTaskRunner),
        then flushes the performance tracer.
        """
        # Stop background threads and shutdown the async task runner
        if self._dispatcher is not None:
            self._dispatcher.destroy()

        # Flush performance tracer
        tracer = perf_tracer.get_session_tracer()
        if tracer is not None:
            tracer.flush(force=True)

    def get_capacity(self):
        """Get current available capacity for new rollouts.

        Returns
        -------
        int
            Number of new rollout slots available based on staleness constraints.
        """
        return self.staleness_manager.get_capacity()

    def _rollout_stats(self) -> str:
        stats = self.staleness_manager.get_stats()
        return (
            f"enqueued: {stats.enqueued}, "
            f"running: {stats.running}, "
            f"accepted: {stats.accepted}, "
            f"rejected: {stats.rejected}."
        )

    async def _clear_rejected_trajectory(self, traj: dict[str, Any] | None) -> None:
        """Best-effort cleanup for remote shards that will not reach training."""
        shards_by_node = RTensor.collect_shards(traj)
        if not shards_by_node:
            return

        async def _clear_node(node_addr: str, shard_ids: list[Any]) -> None:
            await asyncio.wait_for(
                RTensor.clear_node(node_addr, shard_ids),
                timeout=_REJECTED_TRAJECTORY_CLEAR_TIMEOUT_SECONDS,
            )

        results = await asyncio.gather(
            *(
                _clear_node(node_addr, shard_ids)
                for node_addr, shard_ids in shards_by_node.items()
            ),
            return_exceptions=True,
        )
        for node_addr, result in zip(shards_by_node, results):
            if isinstance(result, TimeoutError):
                self.logger.warning(
                    "Timed out after %.1fs clearing rejected trajectory shards on %s",
                    _REJECTED_TRAJECTORY_CLEAR_TIMEOUT_SECONDS,
                    node_addr,
                )
            elif isinstance(result, BaseException):
                self.logger.warning(
                    "Failed to clear rejected trajectory shards on %s: %s",
                    node_addr,
                    result,
                )

    async def _clear_rejected_trajectory_best_effort(
        self, traj: dict[str, Any] | None
    ) -> None:
        """Clear what a finished rollout produced without changing its outcome.

        Called once the task is already accounted for: either its staleness
        quota was released above, or the dispatcher releases it for a task
        whose coroutine ends with ``CancelledError``. A cancellation that
        arrives while the shards are cleared must not leave this method, and
        neither may a failing cleanup: the task then completes as the rollout
        it was already counted as, instead of being rejected a second time or
        keeping its quota for good.
        """
        try:
            await self._clear_rejected_trajectory(traj)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            if self.logger is not None:
                self.logger.warning(
                    "Failed to clear the shards of a finished rollout: %s", exc
                )

    def _create_workflow_task(
        self, pending_task: _RolloutTaskInput
    ) -> Callable[[], Awaitable[WorkflowTaskResult | None]]:
        """Wrapper to create an async function that will be executed by AsyncTaskRunner.

        This is a synchronous function that returns an async function, which allows
        us to capture the pending_task context.

        Parameters
        ----------
        pending_task : _RolloutTaskInput
            The rollout task input containing workflow, data, and filter callback.

        Returns
        -------
        Callable
            An async function that executes the workflow and applies
            filtering/validation.
        """

        arena_stream_name = get_arena_stream_name(pending_task.data)

        def record_arena_stream_disposition(
            accepted: bool, *, filter_rejected: bool = False
        ) -> None:
            """Record global and per-Arena-stream acceptance and filtering."""
            metrics = dict(
                accepted=int(accepted),
                rejected=int(not accepted),
                filter_rejected=int(filter_rejected),
            )
            if arena_stream_name:
                metrics.update(
                    {
                        f"stream/{arena_stream_name}/{key}": value
                        for key, value in metrics.items()
                    }
                )
            stats_tracker.get(workflow_context.stat_scope()).scalar(**metrics)

        async def _execute_workflow() -> WorkflowTaskResult | None:
            """Execute workflow.arun_episode and apply AReaL-specific logic."""
            task_id = pending_task.task_id

            # Set task_id in ContextVar before entering arun_episode
            perf_tracer.set_task_id(task_id)

            # Set workflow execution context
            workflow_context.set(
                WorkflowContext(is_eval=pending_task.is_eval, task_id=task_id)
            )

            manager = self.staleness_manager
            traj: dict[str, Any] | None = None
            trajectory_metadata: list[dict[str, Any]] | None = None
            should_accept_fn = pending_task.should_accept_fn
            should_accept: bool | None = None
            reason: str | None = None

            try:
                workflow_data = pending_task.data
                if workflow_data is not None:
                    async with backend_session(self.inference_engine):
                        traj = await pending_task.workflow.arun_episode(
                            self.inference_engine, workflow_data
                        )

                # Trajectory format checking
                if self.config.check_trajectory_format and traj is not None:
                    format_data = (
                        {
                            k: v
                            for k, v in traj.items()
                            if k not in {"rollout_reward", "rollout_group"}
                        }
                        if "input_ids" in traj
                        else traj
                    )
                    check_trajectory_format(
                        format_data,
                        expected_keys=self._expected_trajectory_keys,
                        logger=self.logger,
                    )
                    # Track expected keys for consistency checking
                    if isinstance(traj, dict) and "input_ids" in traj:
                        if self._expected_trajectory_keys is None:
                            self._expected_trajectory_keys = set(format_data.keys())
                            self.logger.info(
                                "Trajectory format check: tracking keys %s",
                                self._expected_trajectory_keys,
                            )

                # Convert InteractionWithTokenLogpReward to tensor dict if needed.
                # External-API interactions have no tensor data; fall back to
                # concat_string_interactions which produces a plain dict of
                # request/response strings instead of padded tensors.
                if isinstance(traj, dict) and all(
                    isinstance(v, InteractionWithTokenLogpReward) for v in traj.values()
                ):
                    if self.config.dump_to_file:
                        # rollout_post hooks currently only augment the tensor
                        # dict. They must preserve batch row order so this
                        # side-channel stays aligned with concatenated branches.
                        trajectory_metadata = [
                            dict(v.metadata or {}) for v in traj.values()
                        ]
                    if all(v.has_tensor_data for v in traj.values()):
                        try:
                            traj = concat_tensor_interactions(traj)
                        except (TypeError, ValueError) as exc:
                            raise WorkflowContractError(str(exc)) from exc
                    else:
                        traj = concat_string_interactions(traj)

                assert traj is None or isinstance(traj, dict), traj
                if traj is not None and "input_ids" in traj:
                    try:
                        rows = traj["input_ids"].shape[0]
                        group = traj.get("rollout_group")
                        if group is None:
                            group = RolloutGroup((rows,), (traj.get("rollout_reward"),))
                        if not isinstance(group, RolloutGroup):
                            raise ValueError("rollout_group must be a RolloutGroup")
                        group = group.validate_rows(rows)
                        if arena_stream_name:
                            group = replace(group, arena_stream_name=arena_stream_name)
                        traj = {k: v for k, v in traj.items() if k != "rollout_reward"}
                        traj["rollout_group"] = group
                    except (TypeError, ValueError) as exc:
                        raise WorkflowContractError(str(exc)) from exc

                if traj is None:
                    should_accept_traj = False
                    reason = "returned_none"
                else:
                    if should_accept_fn is None:
                        should_accept = True
                    else:
                        should_accept = bool(should_accept_fn(traj))
                    should_accept_traj = bool(should_accept)
                    if not should_accept_traj and should_accept_fn is not None:
                        reason = "rejected"

                # Dump trajectory to file
                if self.config.dump_to_file:
                    dump_success, dump_reason = await self._dump_trajectory(
                        traj,
                        task_id,
                        pending_task.is_eval,
                        sample_metadata=trajectory_metadata,
                    )
                    if not dump_success:
                        self.logger.warning(
                            f"Failed to dump trajectory for task {task_id}: {dump_reason}"
                        )

                if should_accept_traj:
                    manager.on_rollout_accepted()
                    record_arena_stream_disposition(True)
                    trace_session_event(
                        "mark_finalized",
                        task_id=task_id,
                        status="accepted",
                    )
                    if self.config.enable_rollout_tracing:
                        self.logger.info(
                            f"Finish and accept rollout. {self._rollout_stats()}",
                        )
                    assert traj is not None
                    return _RolloutResult(task_id=task_id, trajectory=traj)

                manager.on_rollout_rejected()
                record_arena_stream_disposition(
                    False, filter_rejected=reason == "rejected"
                )
                trace_session_event(
                    "mark_finalized",
                    task_id=task_id,
                    status="rejected",
                    reason=reason,
                )
                if self.config.enable_rollout_tracing:
                    self.logger.info(
                        f"Finish but reject rollout. {self._rollout_stats()}",
                    )
                await self._clear_rejected_trajectory_best_effort(traj)
                return None

            except asyncio.CancelledError:
                # RollPacker/engine cancellation: the dispatcher releases the
                # staleness quota for cancelled tasks (see
                # BatchTaskDispatcher._discard_cancelled_result_locked). The
                # quota of this task is still held, so the cancellation is
                # re-raised once what the workflow produced is cleared.
                await self._clear_rejected_trajectory_best_effort(traj)
                raise
            except (WorkflowContractError, RoutingError) as exc:
                manager.on_rollout_rejected()
                record_arena_stream_disposition(False)
                if isinstance(exc, RoutingError) and (
                    exc.code == "ACQUIRE_CANCELLED"
                    or (
                        exc.code == "CONTROL_TIMEOUT"
                        and exc.retry_key is not None
                        and exc.retry_key.startswith("backend:")
                    )
                ):
                    trace_session_event(
                        "mark_finalized",
                        task_id=task_id,
                        status="rejected",
                        reason=exc.code.lower(),
                    )
                    await self._clear_rejected_trajectory_best_effort(traj)
                    return None
                trace_session_event(
                    "mark_finalized",
                    task_id=task_id,
                    status="failed",
                    reason="workflow_contract_error",
                )
                if self.logger is not None:
                    self.logger.error(
                        "Workflow contract violation: %s", exc, exc_info=True
                    )
                return WorkflowContractFailure(message=str(exc))
            except Exception as exc:  # pragma: no cover - workflow execution errors
                manager.on_rollout_rejected()
                record_arena_stream_disposition(False)
                trace_session_event(
                    "mark_finalized",
                    task_id=task_id,
                    status="failed",
                    reason="workflow_exception",
                )
                if self.logger is not None:
                    self.logger.error(
                        "Workflow execution failed: %s", exc, exc_info=True
                    )
                await self._clear_rejected_trajectory_best_effort(traj)
                return None

        async def _execute_with_metrics() -> WorkflowTaskResult:
            with capture_metrics() as metrics:
                result = await _execute_workflow()
            if result is None:
                return _RolloutResult(pending_task.task_id, None, metrics)
            if isinstance(result, WorkflowContractFailure):
                return result
            return replace(result, metrics=metrics)

        return _execute_workflow if pending_task.is_eval else _execute_with_metrics

    def submit(
        self,
        data: dict[str, Any],
        workflow: RolloutWorkflow,
        should_accept_fn: Callable[[dict[str, Any]], bool] = None,
        task_id: int | None = None,
        is_eval: bool = False,
        callback_addr: str | None = None,
    ) -> int:
        """Submit a rollout request to the workflow executor.

        Enqueues the request to _pending_inputs. The background producer thread
        will submit it to AsyncTaskRunner when staleness capacity allows. Non-blocking.

        See :meth:`~areal.api.engine_api.InferenceEngine.submit` for parameters.
        """
        if task_id is None:
            task_id = self._task_id_generator.next()
        perf_tracer.register_task(task_id)
        task_input = _RolloutTaskInput(
            data=data,
            workflow=workflow,
            should_accept_fn=should_accept_fn,
            task_id=task_id,
            is_eval=is_eval,
        )

        # Delegate to dispatcher
        self.dispatcher.submit_task_input(task_input, callback_addr=callback_addr)
        return task_id

    def wait(
        self, count: int, timeout: float | None = None, raise_timeout: bool = True
    ) -> list[dict[str, Any] | None]:
        """Wait for the completion of `count` workflows.

        Returns a list of trajectory dictionaries (or None for rejected rollouts).
        Results are sorted by creation time and shuffled for diversity.

        See :meth:`~areal.api.engine_api.InferenceEngine.wait` for parameters.
        """
        # Delegate to dispatcher and extract trajectories
        results = [
            unwrap_workflow_result(result)
            for result in self.dispatcher.wait_results(count, timeout, raise_timeout)
        ]
        # Log and trace
        if self.config.enable_rollout_tracing:
            self.logger.info("Rollout results are ready!")
        return [r.trajectory if r is not None else None for r in results]

    def wait_for_task(
        self, task_id: int, timeout: float | None = None, raise_timeout: bool = True
    ) -> dict[str, Any] | None:
        """
        Wait for a specific workflow task to complete.
        Parameters
        ----------
        task_id : int
            The ID of the workflow task to wait for.
        timeout : float or None, optional
            Maximum time to wait for the task to complete, in seconds. If None, wait indefinitely.
        raise_timeout : bool, optional
            If True, raise TimeoutError if the task does not complete within the timeout.
        Returns
        -------
        dict[str, Any] or None
            The trajectory dictionary for the completed task, or None if the rollout was rejected.
        Raises
        ------
        ValueError
            If the task_id is invalid.
        TimeoutError
            If the task does not complete within the specified timeout and raise_timeout is True.
        See Also
        --------
        :meth:`~areal.api.engine_api.InferenceEngine.wait_for_task`
        """
        result = unwrap_workflow_result(
            self.dispatcher.wait_for_task(task_id, timeout, raise_timeout)
        )

        if result is not None and self.config.enable_rollout_tracing:
            self.logger.info(f"Task {task_id} completed successfully")
        return result.trajectory if result is not None else None

    def cancel_task(self, task_id: int) -> bool:
        """Cancel a pending or running rollout task.

        See :meth:`BatchTaskDispatcher.cancel_task`.
        """
        return self.dispatcher.cancel_task(task_id)

    def wait_quiesce(self, timeout: float = 30.0) -> bool:
        """Wait until all cancelled rollout tasks have been cleaned up."""
        return self.dispatcher.wait_quiesce(timeout)

    def wait_for_any_task(
        self,
        task_ids: list[int] | set[int],
        timeout: float | None = None,
        raise_timeout: bool = False,
    ) -> tuple[int, dict[str, Any] | None] | None:
        """Wait for the first completed task among ``task_ids``.

        Returns ``(task_id, trajectory)`` (trajectory may be None for rejected
        rollouts) or None on timeout when ``raise_timeout`` is False.
        """
        found = self.dispatcher.wait_for_any_task(
            task_ids, timeout=timeout, raise_timeout=raise_timeout
        )
        if found is None:
            return None
        result = unwrap_workflow_result(found.data)
        trajectory = result.trajectory if result is not None else None
        return found.task_id, trajectory

    def _wait_for_task_result(
        self, task_id: int, timeout: float | None = None, raise_timeout: bool = True
    ) -> WorkflowTaskResult | None:
        """Return the raw task result for controller-to-worker transport."""
        return self.dispatcher.wait_for_task(
            task_id,
            timeout,
            raise_timeout,
            raise_terminal_error=False,
        )

    @trace_perf("workflow_executor.rollout_batch", category="scheduler")
    def rollout_batch(
        self,
        data: list[dict[str, Any]],
        workflow: RolloutWorkflow,
    ) -> list[dict[str, Any]]:
        """Submit a batch of requests and wait for results.

        This method does not support asynchronous rollout and should be used for offline
        data collection or debugging, not in production experiments.

        See :meth:`~areal.api.engine_api.InferenceEngine.rollout_batch` for
        detailed documentation.

        Returns
        -------
        list[dict[str, Any]]
            A list of trajectory dictionaries, one per accepted rollout result.
            Each trajectory is a dict of tensors with shape [batch_size, seqlen, ...],
            where batch_size can vary per trajectory depending on the workflow output.
        """
        perf_tracer.instant(
            "workflow_executor.rollout_batch",
            category="scheduler",
            args={"data": len(data)},
        )
        for item in data:
            self.submit(
                data=item,
                workflow=workflow,
            )
        results = self.wait(count=len(data))
        # Return list of trajectory dicts (filter out None)
        return [r for r in results if r is not None]

    @trace_perf("workflow_executor.prepare_batch", category="scheduler")
    def prepare_batch(
        self,
        dataloader: StatefulDataLoader,
        workflow: RolloutWorkflow,
        should_accept_fn: Callable[[dict[str, Any]], bool] = None,
        dynamic_bs: bool = False,
    ) -> list[dict[str, Any]]:
        """Prepare a batch with controlled staleness.

        Continuously submits from dataloader and waits for results, ensuring at least
        two batches are pending to maximize overlap.

        .. warning::

            This method caches an internal data generator on the first call.
            The ``dataloader``, ``workflow``, and ``should_accept_fn`` parameters
            are captured at the first invocation and reused in all subsequent calls.
            Passing different arguments in later calls will **not** take effect.

            If you need to switch configurations mid-training, consider:

            - Using a separate :class:`WorkflowExecutor` (or engine) instance
            - Using the :meth:`submit` / :meth:`wait` pattern for finer control

        See :meth:`~areal.api.engine_api.InferenceEngine.prepare_batch` for parameters.

        Returns
        -------
        list[dict[str, Any]]
            A list of trajectory dictionaries, one per accepted rollout result.
            Each trajectory is a dict of tensors with shape [batch_size, seqlen, ...],
            where batch_size can vary per trajectory depending on the workflow output.
        """

        def task_input_generator():
            for data in cycle_dataloader(dataloader):
                for item in data:
                    # Workflow is already resolved by RemoteInfEngine
                    task_id = self._task_id_generator.next()
                    perf_tracer.register_task(task_id)
                    yield _RolloutTaskInput(
                        data=item,
                        workflow=workflow,
                        should_accept_fn=should_accept_fn,
                        task_id=task_id,
                    )

        if not hasattr(self, "data_generator"):
            self.data_generator = task_input_generator()

        # Delegate to dispatcher
        assert dataloader.batch_size is not None
        results = [
            unwrap_workflow_result(result)
            for result in self.dispatcher.active_submit_and_wait(
                self.data_generator,
                batch_size=dataloader.batch_size,
                dynamic_bs=dynamic_bs,
            )
        ]

        # Return list of trajectory dicts (filter out None)
        return [r.trajectory for r in results if r is not None]

    def pause(self):
        """Pause request submission for async rollout.

        See :meth:`~areal.api.engine_api.InferenceEngine.pause` for detailed
        documentation.
        """
        self.dispatcher.pause()

    def resume(self):
        """Resume request submission for async rollout.

        See :meth:`~areal.api.engine_api.InferenceEngine.resume` for detailed
        documentation.
        """
        self.dispatcher.resume()

    def is_paused(self):
        return self.dispatcher.is_paused()

    @property
    def staleness_manager(self) -> StalenessManager:
        manager = self._staleness_manager
        if manager is None:
            raise RuntimeError(
                "WorkflowExecutor.initialize() must be called before scheduling rollouts."
            )
        return manager

    @property
    def dispatcher(
        self,
    ) -> BatchTaskDispatcher[_RolloutTaskInput, WorkflowTaskResult]:
        """Get the task dispatcher, ensuring initialization has been called."""
        if self._dispatcher is None:
            raise RuntimeError(
                "WorkflowExecutor.initialize() must be called before scheduling rollouts."
            )
        return self._dispatcher

    @property
    def runner(self):
        """For backward compatibility. The runner is now owned by the dispatcher."""
        return self.dispatcher.runner
