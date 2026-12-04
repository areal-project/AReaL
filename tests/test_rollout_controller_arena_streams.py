# SPDX-License-Identifier: Apache-2.0

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.test_arena_stream_dataloader import make_arena_stream_loader

from areal.api.cli_args import InferenceEngineConfig
from areal.infra.controller.rollout_controller import (
    RolloutController,
    _RemoteRolloutTaskInput,
    logger,
)
from areal.infra.staleness_manager import StalenessManager
from areal.infra.workflow_executor import (
    BatchTaskDispatcher,
    WorkflowContractFailure,
    get_workflow_result_error,
)


def make_arena_stream_controller(
    *, batch_size=2, max_concurrent_rollouts=4, max_staleness=1
):
    controller = RolloutController(
        inf_engine=Mock,
        config=InferenceEngineConfig(
            backend="sglang:d1",
            consumer_batch_size=batch_size,
            max_concurrent_rollouts=max_concurrent_rollouts,
            max_head_offpolicyness=max_staleness,
            request_timeout=5,
        ),
        scheduler=Mock(),
    )
    controller._worker_role = "rollout"
    controller._callback_host = "127.0.0.1"
    controller._callback_port = 12345
    controller.workers = [SimpleNamespace(id="worker")]
    controller._staleness_manager = StalenessManager(
        controller,
        max_concurrent_rollouts=max_concurrent_rollouts,
        consumer_batch_size=batch_size,
        max_staleness=max_staleness,
    )
    return controller


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome",
    ["accepted", "rejected", "empty", "timeout", "error", "contract", "cancelled"],
)
async def test_arena_completion_feedback_covers_terminal_paths(outcome):
    controller = make_arena_stream_controller()
    loader = make_arena_stream_loader()
    loader.next_arena_rollout(0)
    loader.complete_arena_rollout(0, accepted=False)
    data = loader.next_arena_rollout(1)

    async def call_engine(worker_id, method, **kwargs):
        if method == "submit":
            if outcome == "timeout":
                raise TimeoutError()
            if outcome == "error":
                raise RuntimeError("test worker failure")
            if outcome == "cancelled":
                raise asyncio.CancelledError()
            controller._pending_futures[kwargs["task_id"]].set_result(None)
            return kwargs["task_id"]
        if outcome == "empty":
            return None
        if outcome == "contract":
            return WorkflowContractFailure(message="test contract violation")
        return {"trajectory": data if outcome == "accepted" else None, "metrics": None}

    controller.scheduler.async_call_engine = call_engine
    callback = controller._create_submit_callback(
        _RemoteRolloutTaskInput(
            task_id=1,
            data=data,
            workflow=None,
            workflow_kwargs={},
            should_accept_fn=None,
            arena_stream_dataloader=loader,
        )
    )
    controller.staleness_manager.on_rollout_enqueued()
    controller.staleness_manager.on_rollout_submitted()
    if outcome == "cancelled":
        with pytest.raises(asyncio.CancelledError):
            await callback()
    else:
        await callback()

    assert controller._stream_active[0] == 0
    assert loader.state_dict()["debt"]["a"] == int(outcome != "accepted")
    assert loader.next_arena_rollout(2)["stream"] == (
        "b" if outcome == "accepted" else "a"
    )


@pytest.mark.asyncio
async def test_arena_worker_selection_failure_releases_source_reservation():
    """Selection errors still report rejection without inventing a GPU lease."""
    controller = make_arena_stream_controller()
    controller.workers = []
    loader = make_arena_stream_loader()
    task = _RemoteRolloutTaskInput(
        task_id=0,
        data=loader.next_arena_rollout(0),
        workflow=None,
        workflow_kwargs={},
        should_accept_fn=None,
        arena_stream_dataloader=loader,
    )
    controller.staleness_manager.on_rollout_enqueued()
    controller.staleness_manager.on_rollout_submitted()

    assert await controller._create_submit_callback(task)() is None

    controller.scheduler.async_call_engine.assert_not_called()
    assert controller.staleness_manager.get_stats().rejected == 1
    assert controller.staleness_manager.get_stats().running == 0
    assert not controller._stream_active
    assert loader.state_dict()["debt"]["a"] == 1
    assert loader.next_arena_rollout(1)["stream"] == "a"


@pytest.mark.parametrize("dynamic_bs", [False, True])
def test_arena_fast_stream_results_are_consumed_without_waiting_for_slow_stream(
    dynamic_bs,
):
    controller = make_arena_stream_controller()
    loader = make_arena_stream_loader(batch_size=2)
    release_slow = threading.Event()
    stopped = threading.Event()
    inputs = {}

    def health_check():
        if stopped.is_set():
            raise RuntimeError("Test dispatcher stopped")

    async def call_engine(worker_id, method, **kwargs):
        task_id = kwargs["task_id"]
        if method == "submit":
            inputs[task_id] = kwargs["data"]
            controller._pending_futures[task_id].set_result(None)
            return task_id
        data = inputs[task_id]
        if data["stream"] == "a":
            while not release_slow.is_set():
                await asyncio.sleep(0.01)
        return {"trajectory": data, "metrics": {"rollout/accepted": [1.0]}}

    controller.scheduler.async_call_engine = call_engine
    controller._dispatcher = BatchTaskDispatcher(
        max_queue_size=32,
        task_factory=controller._create_submit_callback,
        staleness_manager=controller.staleness_manager,
        consume_result=controller.consumed_metrics.consume,
        terminal_error_fn=get_workflow_result_error,
        health_check=health_check,
    )
    controller.dispatcher.initialize(logger=logger)
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        future = pool.submit(
            controller.prepare_batch,
            loader,
            workflow="tests.utils.TestWorkflow",
            dynamic_bs=dynamic_bs,
        )
        results = future.result(timeout=10)
        # Both fast B groups reach training while the A groups remain in flight.
        assert [result["stream"] for result in results] == ["b", "b"]
        assert not release_slow.is_set()
        assert controller.consumed_metrics.export()["rollout/group_attempt_count"] == 2
    finally:
        release_slow.set()
        stopped.set()
        pool.shutdown(wait=True)
        controller.dispatcher.destroy()


@pytest.mark.parametrize(
    "should_accept_fn,should_accept_kwargs",
    [
        (None, None),
        ("examples.swe.filter_function.filter_by_accuracy", {"min_accuracy": 0.25}),
    ],
)
def test_arena_prepare_batch_replenishes_filtered_stream_and_preserves_rejection_metrics(
    should_accept_fn, should_accept_kwargs
):
    controller = make_arena_stream_controller(batch_size=4)
    loader = make_arena_stream_loader(batch_size=4)
    # Give the test enough room for replacements while the main thread waits.
    inputs = {}
    submitted_filters = {}
    rejected = False
    stopped = threading.Event()

    def health_check():
        if stopped.is_set():
            raise RuntimeError("Test dispatcher stopped")

    async def call_engine(worker_id, method, **kwargs):
        nonlocal rejected
        task_id = kwargs["task_id"]
        if method == "submit":
            inputs[task_id] = kwargs["data"]
            submitted_filters[task_id] = (
                kwargs["should_accept_fn"],
                kwargs["should_accept_kwargs"],
            )
            controller._pending_futures[task_id].set_result(None)
            return task_id
        while len(inputs) < 4:
            await asyncio.sleep(0.01)
        data = inputs[task_id]
        accepted = not (data["stream"] == "a" and not rejected)
        rejected |= not accepted
        return {
            "trajectory": data if accepted else None,
            "metrics": {"rollout/accepted": [float(accepted)]},
        }

    controller.scheduler.async_call_engine = call_engine
    controller._dispatcher = BatchTaskDispatcher(
        max_queue_size=32,
        task_factory=controller._create_submit_callback,
        staleness_manager=controller.staleness_manager,
        consume_result=controller.consumed_metrics.consume,
        health_check=health_check,
    )
    controller.dispatcher.initialize(logger=logger)
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        result = pool.submit(
            controller.prepare_batch,
            loader,
            workflow="tests.utils.TestWorkflow",
            should_accept_fn=should_accept_fn,
            should_accept_kwargs=should_accept_kwargs,
        ).result(timeout=10)
        assert len(result) == 4
        assert inputs[4]["stream"] == "a"
        # The same filter options reach both base tasks and the replacement.
        assert all(
            submitted_filters[task_id] == (should_accept_fn, should_accept_kwargs)
            for task_id in range(5)
        )
        # Consuming rejection metrics must not be bypassed by stream feedback.
        assert controller.consumed_metrics.export()["rollout/group_attempt_count"] == 5
    finally:
        stopped.set()
        controller.dispatcher.destroy()
        pool.shutdown(wait=True)


def test_arena_permanently_filtered_stream_does_not_starve_healthy_stream():
    controller = make_arena_stream_controller(
        batch_size=1, max_concurrent_rollouts=1, max_staleness=0
    )
    loader = make_arena_stream_loader(batch_size=1)
    inputs = {}
    stopped = threading.Event()

    def health_check():
        if stopped.is_set():
            raise RuntimeError("Test dispatcher stopped")

    async def call_engine(worker_id, method, **kwargs):
        task_id = kwargs["task_id"]
        if method == "submit":
            inputs[task_id] = kwargs["data"]
            controller._pending_futures[task_id].set_result(None)
            return task_id
        data = inputs[task_id]
        return {
            "trajectory": data if data["stream"] == "b" else None,
            "metrics": None,
        }

    controller.scheduler.async_call_engine = call_engine
    controller._dispatcher = BatchTaskDispatcher(
        max_queue_size=32,
        task_factory=controller._create_submit_callback,
        staleness_manager=controller.staleness_manager,
        consume_result=controller.consumed_metrics.consume,
        health_check=health_check,
    )
    controller.dispatcher.initialize(logger=logger)
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        result = pool.submit(
            controller.prepare_batch,
            loader,
            workflow="tests.utils.TestWorkflow",
        ).result(timeout=10)
        assert [row["stream"] for row in result] == ["b"]
        assert [row["stream"] for row in inputs.values()] == ["a", "a", "b"]
        assert loader.state_dict()["debt"] == {"a": 1, "b": 0}
    finally:
        stopped.set()
        controller.dispatcher.destroy()
        pool.shutdown(wait=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["complete", "timeout", "stop"])
async def test_recovery_preserves_reserved_prompt_across_deadline(tmp_path, outcome):
    from examples.swe.arena_recovery import ArenaRecovery

    from areal.infra.group_recovery import CALLBACK_CLOCK

    controller = make_arena_stream_controller()
    controller.config.request_timeout = 0.035
    loader = make_arena_stream_loader()
    data = loader.next_arena_rollout(1)
    clock = ArenaRecovery(tmp_path, Mock())
    clock.publish(1, 1)
    calls = []
    submitted = asyncio.Event()

    async def call_engine(worker_id, method, **kwargs):
        calls.append((method, kwargs["task_id"]))
        if method == "submit":
            submitted.set()
            return 1
        return {"trajectory": data, "metrics": None}

    controller.scheduler.async_call_engine = call_engine
    callback = controller._create_submit_callback(
        _RemoteRolloutTaskInput(
            task_id=1,
            data=data,
            workflow=None,
            workflow_kwargs={CALLBACK_CLOCK: str(tmp_path / "state")},
            should_accept_fn=None,
            arena_stream_dataloader=loader,
        )
    )
    controller.staleness_manager.on_rollout_enqueued()
    controller.staleness_manager.on_rollout_submitted()
    work = asyncio.create_task(callback())
    await submitted.wait()
    await asyncio.sleep(0.11)
    assert not work.done() and 1 in controller._pending_futures
    if outcome == "stop":
        work.cancel()
        with pytest.raises(asyncio.CancelledError):
            await work
    else:
        if outcome == "complete":
            from areal.infra import workflow_context
            from areal.infra.workflow_context import WorkflowContext

            workflow_context.set(WorkflowContext(task_id=1))

            async def replay(attempt):
                # Successful result reads renew only this replay's callback.
                for _ in range(7):
                    await asyncio.sleep(0.016)
                    await clock.client.on_result_read()
                return True

            clock.interval = 0.005
            worker = asyncio.create_task(clock.run_group({"stream_id": "s"}, replay))
            await asyncio.sleep(0.01)
            clock.publish(1, 0)
            assert await worker
            assert not work.done()

            controller._pending_futures.pop(1).set_result(None)
            assert (await work).trajectory is data
        else:
            clock.publish(1, 0)
            assert await asyncio.wait_for(work, 1) is None
    assert 1 not in controller._pending_futures
    assert calls == (
        [("submit", 1), ("get_rollout_result", 1)]
        if outcome == "complete"
        else [("submit", 1)]
    )
