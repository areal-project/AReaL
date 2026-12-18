# SPDX-License-Identifier: Apache-2.0
"""Offline tests for cancellation races in runner and dispatcher."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import types

import pytest

from tests.rollpacker._bootstrap import bootstrap

bootstrap()

from areal.infra import workflow_executor  # noqa: E402
from areal.infra.async_task_runner import AsyncTaskRunner  # noqa: E402
from areal.infra.staleness_manager import StalenessManager  # noqa: E402
from areal.infra.workflow_executor import (  # noqa: E402
    BatchTaskDispatcher,
    WorkflowExecutor,
    _RolloutTaskInput,
)
from areal.v2.inference_service.router.backend import RoutingError  # noqa: E402


class _VersionProvider:
    def get_version(self) -> int:
        return 0


def test_async_task_runner_cancel_running_task_and_cleanup():
    """Test that request_cancel cancels a running task without leaking state."""
    runner = AsyncTaskRunner(
        max_queue_size=10, poll_wait_time=0.01, poll_sleep_time=0.01
    )
    runner.initialize(logger=logging.getLogger("TestRunner"))
    try:
        started = threading.Event()

        async def slow() -> int:
            started.set()
            await asyncio.sleep(10)
            return 1

        runner.submit(slow, task_id=1)
        assert started.wait(timeout=5.0)
        assert runner.request_cancel(1) is True
        results = runner.wait(count=1, timeout=5.0, with_timing=True)
        assert results[0].cancelled is True
        assert results[0].data is None
        assert runner.request_cancel(1) is False
        with runner._cancel_lock:
            assert runner._cancel_requests == set()
            assert runner._cancel_delivered == {}
    finally:
        runner.destroy(timeout=5.0)


def test_async_task_runner_cancel_lets_async_cleanup_finish():
    """Test that a cancelled task's async cleanup is not interrupted."""
    # Arrange
    runner = AsyncTaskRunner(
        max_queue_size=10, poll_wait_time=0.01, poll_sleep_time=0.01
    )
    runner.initialize(logger=logging.getLogger("TestRunner"))
    try:
        started = threading.Event()
        cleaned = threading.Event()

        async def aborts_on_cancel() -> int:
            started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                # Async cleanup (e.g. aborting in-flight requests) that spans
                # many runner poll iterations.
                await asyncio.sleep(0.3)
                cleaned.set()
                raise

        # Act
        runner.submit(aborts_on_cancel, task_id=3)
        # Cancel a running task (a queued one is discarded without running).
        assert started.wait(timeout=5.0)
        assert runner.request_cancel(3) is True
        # A repeated request must not cut the running cleanup short either.
        assert runner.request_cancel(3) is True
        results = runner.wait(count=1, timeout=5.0, with_timing=True)

        # Assert
        assert cleaned.is_set()
        assert results[0].cancelled is True
        assert results[0].data is None
        with runner._cancel_lock:
            assert runner._cancel_requests == set()
            assert runner._cancel_delivered == {}
    finally:
        runner.destroy(timeout=5.0)


def test_async_task_runner_cancel_is_redelivered_after_grace():
    """Test that a task swallowing cancellation is cancelled again later."""
    # Arrange
    runner = AsyncTaskRunner(
        max_queue_size=10,
        poll_wait_time=0.01,
        poll_sleep_time=0.01,
        cancel_grace_time=0.1,
    )
    runner.initialize(logger=logging.getLogger("TestRunner"))
    try:
        started = threading.Event()
        swallowed = threading.Event()

        async def swallows_first_cancel() -> int:
            started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                swallowed.set()
                # Swallow the cancellation and keep running.
                await asyncio.sleep(10)
            return 7

        # Act
        runner.submit(swallows_first_cancel, task_id=4)
        assert started.wait(timeout=5.0)
        assert runner.request_cancel(4) is True
        results = runner.wait(count=1, timeout=5.0, with_timing=True)

        # Assert
        assert swallowed.is_set()
        assert results[0].cancelled is True
        with runner._cancel_lock:
            assert runner._cancel_requests == set()
            assert runner._cancel_delivered == {}
    finally:
        runner.destroy(timeout=5.0)


def test_async_task_runner_cancel_unknown_returns_false():
    """Test that request_cancel returns False for unknown task ids."""
    runner = AsyncTaskRunner(
        max_queue_size=10, poll_wait_time=0.01, poll_sleep_time=0.01
    )
    runner.initialize(logger=logging.getLogger("TestRunner"))
    try:
        assert runner.request_cancel(42) is False
        with runner._cancel_lock:
            assert runner._cancel_requests == set()
    finally:
        runner.destroy(timeout=5.0)


def _make_dispatcher(task_factory, *, max_concurrent=4):
    manager = StalenessManager(
        version_provider=_VersionProvider(),
        max_concurrent_rollouts=max_concurrent,
        consumer_batch_size=4,
        max_staleness=1,
    )
    return BatchTaskDispatcher(
        max_queue_size=16,
        task_factory=task_factory,
        staleness_manager=manager,
    )


def _task_input(task_id: int) -> _RolloutTaskInput:
    return _RolloutTaskInput(
        task_id=task_id,
        data={"id": task_id},
        workflow=None,  # task_factory in these tests ignores the workflow
    )


def test_dispatcher_cancel_pending_task_releases_enqueued_quota():
    """Test that cancelling a queued task releases quota and returns True."""
    dispatcher = _make_dispatcher(lambda task_input: lambda: asyncio.sleep(0))
    dispatcher.initialize(logger=logging.getLogger("TestDispatcher"))
    try:
        dispatcher.pause()
        dispatcher.submit_task_input(_task_input(1))
        assert dispatcher.cancel_task(1) is True
        assert dispatcher.wait_quiesce(timeout=2.0) is True
        assert dispatcher.cancel_task(1) is False
        stats = dispatcher.staleness_manager.get_stats()
        assert stats.running == 0
    finally:
        dispatcher.destroy()


def test_dispatcher_cancel_before_runner_submit_is_forwarded():
    """Test cancellation arriving between pop and runner.submit is not missed."""
    dispatcher_holder: dict[str, BatchTaskDispatcher] = {}

    def factory(task_input):
        # Simulate a concurrent cancel_task() after the commit loop popped
        # this task but before runner.submit() registered it.
        dispatcher_holder["dispatcher"].cancel_task(task_input.task_id)

        async def slow():
            await asyncio.sleep(10)
            return {"task_id": task_input.task_id}

        return slow

    dispatcher = _make_dispatcher(factory)
    dispatcher_holder["dispatcher"] = dispatcher
    dispatcher.initialize(logger=logging.getLogger("TestDispatcher"))
    try:
        dispatcher.submit_task_input(_task_input(7))
        assert dispatcher.wait_quiesce(timeout=3.0) is True
        stats = dispatcher.staleness_manager.get_stats()
        assert stats.running == 0
    finally:
        dispatcher.destroy()


def test_dispatcher_wait_quiesce_raises_the_recorded_failure():
    """Test that the quiesce wait reports a recorded failure instead of waiting."""
    dispatcher = _make_dispatcher(lambda task_input: lambda: asyncio.sleep(10))
    dispatcher.initialize(logger=logging.getLogger("TestDispatcher"))
    try:
        # Arrange: a task is cancelled while it runs, and the infrastructure
        # then records a failure, e.g. the loss of the worker running it.
        dispatcher.submit_task_input(_task_input(4))
        deadline = time.perf_counter() + 5.0
        while dispatcher.staleness_manager.get_stats().running != 1:
            assert time.perf_counter() < deadline, "task never started"
            time.sleep(0.01)
        assert dispatcher.cancel_task(4) is True
        loss = ConnectionError("worker exited")
        dispatcher.fail(loss)

        # Act: the cancelled task never finishes its cleanup.
        started = time.perf_counter()
        with pytest.raises(RuntimeError, match="Background thread failed") as raised:
            dispatcher.wait_quiesce(timeout=5.0)
        elapsed = time.perf_counter() - started

        # Assert: the failure is raised at once with its cause, instead of a
        # False that the caller could only report as a cleanup timeout.
        assert raised.value.__cause__ is loss
        assert elapsed < 2.0

        # Also when nothing is cancelled: the failure is not swept under a
        # quiescent result.
        with pytest.raises(RuntimeError, match="Background thread failed"):
            dispatcher.wait_quiesce(timeout=0.0)
    finally:
        dispatcher.destroy()


def test_dispatcher_wait_for_any_task_rejects_unknown_id():
    """Test that wait_for_any_task validates task ids like wait_for_task."""
    dispatcher = _make_dispatcher(lambda task_input: lambda: asyncio.sleep(0))
    dispatcher.initialize(logger=logging.getLogger("TestDispatcher"))
    try:
        with pytest.raises(ValueError, match="never submitted"):
            dispatcher.wait_for_any_task([999], timeout=0.1, raise_timeout=False)
    finally:
        dispatcher.destroy()


class _Episode:
    """Workflow that returns one trajectory; its acceptance is scripted."""

    def __init__(self, accept_fn):
        self._accept_fn = accept_fn

    async def arun_episode(self, engine, data):
        return {"rewards": [1.0]}


def _reject(traj):
    return False


def _routing_error(traj):
    raise RoutingError("CONTROL_TIMEOUT", retry_key="backend:1")


def _raise(traj):
    raise RuntimeError("reward function failed")


def _executor_with_cleanup(cleanup) -> WorkflowExecutor:
    """A workflow executor whose rejected-trajectory cleanup is ``cleanup``."""
    config = types.SimpleNamespace(
        max_concurrent_rollouts=4,
        consumer_batch_size=4,
        max_head_offpolicyness=1,
        queue_size=16,
        enable_rollout_tracing=False,
        deterministic_sampling=False,
        check_trajectory_format=False,
        dump_to_file=False,
    )
    executor = WorkflowExecutor(
        config=config,
        inference_engine=None,
        staleness_manager=StalenessManager(
            version_provider=_VersionProvider(),
            max_concurrent_rollouts=4,
            consumer_batch_size=4,
            max_staleness=1,
        ),
    )
    executor._clear_rejected_trajectory = cleanup
    return executor


def _executor_with_slow_cleanup(cleanup_started: threading.Event) -> WorkflowExecutor:
    """A workflow executor whose rejected-trajectory cleanup awaits RPCs."""

    async def slow_cleanup(traj):
        # Clearing the remote shards of a rejected trajectory awaits RPCs.
        cleanup_started.set()
        await asyncio.sleep(10)

    return _executor_with_cleanup(slow_cleanup)


async def _failing_cleanup(traj):
    # E.g. the shards of a trajectory whose containers were mutated.
    raise ValueError("malformed trajectory shards")


def _assert_quota_released_once(executor: WorkflowExecutor) -> None:
    stats = executor.staleness_manager.get_stats()
    assert (stats.enqueued, stats.running, stats.accepted, stats.rejected) == (
        0,
        0,
        0,
        1,
    )
    assert executor.get_capacity() == 4


@pytest.mark.parametrize(
    "accept_fn",
    [_reject, _routing_error, _raise],
    ids=["filter-rejected", "routing-error", "workflow-exception"],
)
def test_executor_cancel_during_rejected_cleanup_releases_quota_once(accept_fn):
    """Test that a cancel during rejected-trajectory cleanup is not released twice."""
    # Arrange
    cleanup_started = threading.Event()
    executor = _executor_with_slow_cleanup(cleanup_started)
    executor.initialize(logger=logging.getLogger("TestExecutor"))
    try:
        task_id = executor.submit(
            {"id": 1}, _Episode(accept_fn), should_accept_fn=accept_fn
        )
        assert cleanup_started.wait(timeout=5.0)

        # Act: the round ends while the rejected trajectory is being cleared
        assert executor.cancel_task(task_id) is True
        assert executor.wait_quiesce(timeout=5.0) is True

        # Assert: the task was counted as rejected once, not as cancelled again
        _assert_quota_released_once(executor)
        with pytest.raises(ValueError, match="never submitted"):
            executor.wait_for_any_task([task_id], timeout=0.1, raise_timeout=False)
    finally:
        executor.destroy()


def _wait_pending_results(dispatcher: BatchTaskDispatcher, count: int) -> None:
    """Wait until ``count`` finished rollouts wait to be collected."""
    deadline = time.perf_counter() + 5.0
    while time.perf_counter() < deadline:
        with dispatcher._result_cv:
            if len(dispatcher._pending_results) >= count:
                return
        time.sleep(0.01)
    raise AssertionError(f"{count} finished rollouts were not produced")


def test_executor_cancel_racing_wait_results_does_not_strand_a_result(monkeypatch):
    """Test that a cancel during the selection of wait_results is not stranded."""
    # Arrange: two finished rollouts wait to be collected. One is collected and
    # the other put back; a cancel for the put-back one arrives right then.
    executor = _executor_with_cleanup(lambda traj: asyncio.sleep(0))
    executor.initialize(logger=logging.getLogger("TestExecutor"))
    try:
        for task_id in (1, 2):
            executor.submit({"id": task_id}, _Episode(None))
        dispatcher = executor.dispatcher
        _wait_pending_results(dispatcher, 2)
        real_select = workflow_executor._select_results
        cancel_done = threading.Event()
        outcomes: list[bool] = []

        def select_then_cancel(drained, count, deterministic):
            selected, pending = real_select(drained, count, deterministic)

            def cancel():
                outcomes.append(executor.cancel_task(pending[0].task_id))
                cancel_done.set()

            threading.Thread(target=cancel, daemon=True).start()
            # The result is put back under the same lock as the selection, so
            # the cancel can only run once wait_results() is done. Waiting here
            # gives it the chance to slip in between, as it could otherwise.
            cancel_done.wait(timeout=0.5)
            return selected, pending

        monkeypatch.setattr(workflow_executor, "_select_results", select_then_cancel)

        # Act
        assert len(dispatcher.wait_results(1, timeout=5.0)) == 1

        # Assert: the cancelled rollout is discarded instead of being kept as
        # a finished result nobody collects, which would never quiesce.
        assert cancel_done.wait(timeout=5.0)
        assert outcomes == [True]
        assert executor.wait_quiesce(timeout=2.0) is True
        assert dispatcher.wait_results(1, timeout=0.1, raise_timeout=False) == []
        stats = executor.staleness_manager.get_stats()
        assert (stats.enqueued, stats.running) == (0, 0)
        assert executor.get_capacity() == 4
    finally:
        executor.destroy()


class _SlowEpisode:
    """Workflow that keeps running until it is cancelled."""

    def __init__(self, started: threading.Event):
        self._started = started

    async def arun_episode(self, engine, data):
        self._started.set()
        await asyncio.sleep(10)
        return {"rewards": [1.0]}


def test_executor_failing_cleanup_does_not_reject_a_rollout_twice():
    """Test that a failing shard cleanup leaves a rejected rollout counted once."""
    # Arrange
    executor = _executor_with_cleanup(_failing_cleanup)
    executor.initialize(logger=logging.getLogger("TestExecutor"))
    try:
        task_id = executor.submit(
            {"id": 1}, _Episode(_reject), should_accept_fn=_reject
        )

        # Act: the cleanup of the rejected trajectory fails
        result = executor.wait_for_any_task([task_id], timeout=5.0)

        # Assert: the rollout is handed back as rejected, releasing quota once
        assert result == (task_id, None)
        _assert_quota_released_once(executor)
    finally:
        executor.destroy()


def test_executor_failing_cleanup_releases_the_quota_of_a_cancelled_task():
    """Test that a cancelled task releases its quota although its cleanup fails."""
    # Arrange
    started = threading.Event()
    executor = _executor_with_cleanup(_failing_cleanup)
    executor.initialize(logger=logging.getLogger("TestExecutor"))
    try:
        task_id = executor.submit({"id": 1}, _SlowEpisode(started))
        assert started.wait(timeout=5.0)

        # Act: the round ends while the rollout is running
        assert executor.cancel_task(task_id) is True
        assert executor.wait_quiesce(timeout=5.0) is True

        # Assert: the task ends cancelled and its quota is released
        _assert_quota_released_once(executor)
        with pytest.raises(ValueError, match="never submitted"):
            executor.wait_for_any_task([task_id], timeout=0.1, raise_timeout=False)
    finally:
        executor.destroy()
