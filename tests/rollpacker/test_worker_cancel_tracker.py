# SPDX-License-Identifier: Apache-2.0
"""Offline tests for tracking worker-side cleanup of cancelled rollout tasks."""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import logging
import sys
import time
import types
from pathlib import Path

import pytest

from tests.rollpacker._bootstrap import bootstrap

bootstrap()


def _bypass_controller_package() -> None:
    """Expose ``areal.infra.controller`` without running its ``__init__``.

    The package initializer imports the full single-controller stack (Ray,
    POSIX-only modules). The tracker submodule itself is standard-library
    only, so register the package as a bare namespace and import from it.
    """

    name = "areal.infra.controller"
    if name in sys.modules:
        return
    spec = importlib.util.find_spec(name)
    assert spec is not None and spec.submodule_search_locations is not None
    package = types.ModuleType(name)
    package.__path__ = list(spec.submodule_search_locations)
    sys.modules[name] = package


_bypass_controller_package()

from areal.infra.controller import worker_cancel_tracker  # noqa: E402
from areal.infra.controller.worker_cancel_tracker import (  # noqa: E402
    SUBMIT_CANCEL_WARN_SECONDS,
    WorkerCancelTarget,
    WorkerCancelTracker,
    cancel_after_submit,
)


class FakeWorker:
    """Records RPCs; ``wait_quiesce`` answers from a scripted list."""

    def __init__(self, quiesce_results=(), unreachable_calls=0):
        self.quiesce_results = list(quiesce_results)
        self.unreachable_calls = unreachable_calls
        self.cancel_rpcs: list[tuple] = []
        self.wait_rpcs: list[dict] = []

    def call_engine(self, worker_id, method, engine_name=None, **kwargs):
        if self.unreachable_calls > 0:
            self.unreachable_calls -= 1
            raise ConnectionError("worker busy")
        if method == "cancel_task":
            self.cancel_rpcs.append((worker_id, engine_name, kwargs["task_id"]))
            return True
        assert method == "wait_quiesce", method
        assert worker_id == engine_name == "rollout/0"
        # Non-blocking on the worker: its engine thread is never held.
        assert kwargs["timeout"] == 0.0
        self.wait_rpcs.append(kwargs)
        if self.quiesce_results:
            return self.quiesce_results.pop(0)
        return True


def _tracker(worker, **kwargs) -> WorkerCancelTracker:
    return WorkerCancelTracker(worker.call_engine, poll_interval=0.01, **kwargs)


def test_wait_ends_with_the_failure_recorded_while_it_polls():
    """Test that a failure recorded during the wait is raised, not timed out."""
    # Arrange: the controller's own wait passes first and raises on its next
    # run, as the dispatcher's wait does once a lost worker has been recorded,
    # while the worker keeps reporting that it is still cleaning up.
    worker = FakeWorker(quiesce_results=[False] * 100)
    tracker = _tracker(worker)
    tracker.record(7, "rollout/0", "rollout/0").cancel_acknowledged = True
    local_waits = []

    def before(timeout):
        local_waits.append(timeout)
        if len(local_waits) > 1:
            raise RuntimeError("Background thread failed: worker exited")
        return True

    # Act
    started = time.perf_counter()
    with pytest.raises(RuntimeError, match="Background thread failed"):
        tracker.wait(timeout=5.0, before=before)
    elapsed = time.perf_counter() - started

    # Assert: the failure ends the wait after a single poll round, long
    # before the timeout, and the target stays tracked.
    assert len(local_waits) == 2
    assert len(worker.wait_rpcs) == 1
    assert worker.cancel_rpcs == []
    assert elapsed < 2.0
    assert len(tracker) == 1


def test_wait_polls_worker_until_cancelled_task_is_quiescent():
    """Test that quiescence covers the worker cleanup after the cancel RPC."""
    # Arrange
    worker = FakeWorker(quiesce_results=[False, False, True])
    tracker = _tracker(worker)
    tracker.record(7, "rollout/0", "rollout/0").cancel_acknowledged = True

    # Act
    quiescent = tracker.wait(timeout=5.0, before=lambda timeout: True)

    # Assert
    assert quiescent is True
    assert len(tracker) == 0
    assert worker.cancel_rpcs == []
    assert len(worker.wait_rpcs) == 3


def test_wait_times_out_while_worker_still_cleaning_up():
    """Test that a worker still cleaning up makes the wait report failure."""
    # Arrange
    worker = FakeWorker(quiesce_results=[False] * 100)
    tracker = _tracker(worker)
    tracker.record(7, "rollout/0", "rollout/0").cancel_acknowledged = True

    # Act
    quiescent = tracker.wait(timeout=0.2, before=lambda timeout: True)

    # Assert
    assert quiescent is False
    assert len(tracker) == 1
    assert len(worker.wait_rpcs) > 1


def test_unacknowledged_cancel_is_resent_before_polling():
    """Test that a cancel the worker never acknowledged is sent again."""
    # Arrange
    worker = FakeWorker()
    tracker = _tracker(worker)
    tracker.record(9, "rollout/0", "rollout/0")

    # Act
    quiescent = tracker.wait(timeout=5.0)

    # Assert
    assert quiescent is True
    assert worker.cancel_rpcs == [("rollout/0", "rollout/0", 9)]
    assert len(tracker) == 0


def test_controller_quiescence_failure_skips_worker_polls():
    """Test that the controller's own cancellations are waited for first."""
    # Arrange
    worker = FakeWorker()
    tracker = _tracker(worker)
    tracker.record(7, "rollout/0", "rollout/0").cancel_acknowledged = True

    # Act
    quiescent = tracker.wait(timeout=5.0, before=lambda timeout: False)

    # Assert
    assert quiescent is False
    assert worker.wait_rpcs == []
    assert len(tracker) == 1


def test_unreachable_worker_is_retried_until_quiescent():
    """Test that transport failures of a poll do not end the wait early."""
    # Arrange
    worker = FakeWorker(unreachable_calls=3)
    tracker = _tracker(worker)
    tracker.record(7, "rollout/0", "rollout/0").cancel_acknowledged = True

    # Act
    quiescent = tracker.wait(timeout=5.0)

    # Assert
    assert quiescent is True
    assert len(tracker) == 0


def test_submit_in_flight_defers_the_cancel_rpc():
    """Test that no RPC is sent while the cancelled task's submit is in flight."""
    # Arrange
    worker = FakeWorker()
    tracker = _tracker(worker)
    tracker.record(5, "rollout/0", "rollout/0", submit_settled=False)

    # Act
    quiet = tracker.poll()
    rpcs_before_settling = (list(worker.cancel_rpcs), list(worker.wait_rpcs))
    # Recording the same task again returns the tracked target.
    target = tracker.record(5, "rollout/0", "rollout/0", submit_settled=False)
    target.submit_settled = True
    quiescent = tracker.wait(timeout=5.0)

    # Assert
    assert quiet is False
    assert rpcs_before_settling == ([], [])
    assert quiescent is True
    assert worker.cancel_rpcs == [("rollout/0", "rollout/0", 5)]
    assert len(tracker) == 0


def _controller_function(class_name, function_name, nested=None):
    """Return a function of ``rollout_controller.py`` as an AST node.

    The controller module needs Ray and a POSIX cluster, so its cancellation
    contract is checked on the syntax tree.
    """
    package_dir = Path(sys.modules["areal.infra.controller"].__path__[0])
    source = package_dir / "rollout_controller.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    for node in tree.body:
        if not (isinstance(node, ast.ClassDef) and node.name == class_name):
            continue
        for item in node.body:
            if not (
                isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                and item.name == function_name
            ):
                continue
            if nested is None:
                return item
            for inner in ast.walk(item):
                if (
                    isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and inner.name == nested
                ):
                    return inner
    raise AssertionError(f"{class_name}.{function_name} not found")


def test_controller_cancels_on_the_worker_only_after_the_submit_settled():
    """Test that the controller forwards a cancelled submit to cancel_after_submit."""
    # Arrange: the module needs Ray and a POSIX cluster, so its cancellation
    # contract is checked on the syntax tree.
    submit = _controller_function(
        "RolloutController", "_create_submit_callback", nested="_submit_then_wait"
    )
    handlers = [
        node
        for node in ast.walk(submit)
        if isinstance(node, ast.ExceptHandler)
        and ast.unparse(node.type) == "asyncio.CancelledError"
        and any(
            isinstance(call, ast.Call)
            and ast.unparse(call.func) == "self._worker_cancels.record"
            for call in ast.walk(node)
        )
    ]
    assert len(handlers) == 1
    calls = [node for node in ast.walk(handlers[0]) if isinstance(node, ast.Call)]
    records = [
        node
        for node in calls
        if ast.unparse(node.func) == "self._worker_cancels.record"
    ]
    forwards = [
        node
        for node in calls
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "asyncio.shield"
    ]
    # The target is tracked as unsettled while the RPC is in flight.
    assert len(records) == 1
    settled_flags = [
        keyword.value
        for keyword in records[0].keywords
        if keyword.arg == "submit_settled"
    ]
    assert [ast.unparse(flag) for flag in settled_flags] == [
        "submit_task is None or submit_task.done()"
    ]

    # Assert: the tracked target and the submit RPC go to cancel_after_submit,
    # which sends the cancel once the RPC has settled.
    assert len(forwards) == 1
    forwarded = forwards[0].args[0]
    assert isinstance(forwarded, ast.Call)
    assert ast.unparse(forwarded.func) == "cancel_after_submit"
    assert [ast.unparse(arg) for arg in forwarded.args[:2]] == ["submit_task", "target"]
    assert records[0].lineno < forwards[0].lineno
    # Shielded inside a handler that lets a repeated cancellation pass: the
    # forwarding itself must outlive the coroutine that started it.
    guards = [
        node
        for node in ast.walk(handlers[0])
        if isinstance(node, ast.Try)
        and any(call is forwards[0] for call in ast.walk(node))
    ]
    assert len(guards) == 1
    guard = guards[0]
    assert [
        (ast.unparse(item.type), [type(step).__name__ for step in item.body])
        for item in guard.handlers
    ] == [("asyncio.CancelledError", ["Pass"])]
    # The cancelling coroutine is re-raised afterwards.
    assert isinstance(handlers[0].body[-1], ast.Raise)
    # A submit RPC that fails reports its failure the way an uncancelled
    # submit does, so that a lost worker is not masked as a quiesce timeout.
    reported = [
        ast.unparse(keyword.value)
        for keyword in forwarded.keywords
        if keyword.arg == "on_submit_failure"
    ]
    assert reported == ["self._report_cancelled_submit_failure"]
    report = _controller_function(
        "RolloutController", "_report_cancelled_submit_failure"
    )
    fails = [
        node
        for node in ast.walk(report)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "self.dispatcher.fail"
    ]
    assert len(fails) == 1
    guards = [node for node in ast.walk(report) if isinstance(node, ast.If)]
    assert [ast.unparse(guard.test) for guard in guards] == [
        "isinstance(exc, (WorkerFailedError, LauncherFailedError))"
    ]
    assert isinstance(guards[0].body[0], ast.Expr) and guards[0].orelse == []


class _Collect(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


class _RecordingSubmit(asyncio.Future):
    """Submit RPC future that counts whether its exception was retrieved."""

    retrieved = 0

    def exception(self):
        type(self).retrieved += 1
        return super().exception()


def _target() -> WorkerCancelTarget:
    return WorkerCancelTarget("rollout/0", "rollout/0", submit_settled=False)


def test_cancel_after_submit_waits_for_the_submit_rpc():
    """Test that the worker-side cancel is sent only once the submit RPC settled."""

    # Arrange
    async def scenario():
        target = _target()
        submit = asyncio.get_running_loop().create_future()
        sent = []

        async def cancel():
            sent.append("cancel")

        # Act
        finishing = asyncio.ensure_future(
            cancel_after_submit(submit, target, cancel, 5)
        )
        await asyncio.sleep(0.01)
        while_in_flight = (list(sent), target.submit_settled)
        submit.set_result(5)
        await finishing
        return while_in_flight, sent, target.submit_settled

    while_in_flight, sent, settled = asyncio.run(scenario())

    # Assert
    assert while_in_flight == ([], False)
    assert sent == ["cancel"]
    assert settled is True


def test_cancel_after_failed_submit_is_consumed_and_still_sent():
    """Test that a failed submit RPC does not stop the cancel on the worker."""

    # Arrange: the counter is shared by the tests of this module.
    _RecordingSubmit.retrieved = 0

    async def scenario():
        # A submit RPC that failed on the way to or from the worker.
        submit = _RecordingSubmit()
        submit.set_exception(ConnectionError("worker restarted"))
        target = _target()
        sent = []

        async def cancel():
            sent.append("cancel")

        # Act
        await cancel_after_submit(submit, target, cancel, 9)
        return sent, target.submit_settled, _RecordingSubmit.retrieved

    sent, settled, retrieved = asyncio.run(scenario())

    # Assert: the cancel is sent and the failure is not left unretrieved
    assert sent == ["cancel"]
    assert settled is True
    assert retrieved == 1


def test_cancel_after_submit_reports_a_failed_submit():
    """Test that a failed submit RPC is handed to the caller and still cancelled."""

    # Arrange: the counter is shared by the tests of this module.
    _RecordingSubmit.retrieved = 0

    async def scenario():
        submit = _RecordingSubmit()
        submit.set_exception(ConnectionError("worker restarted"))
        target = _target()
        reported = []
        sent = []

        async def cancel():
            sent.append("cancel")

        # Act
        await cancel_after_submit(
            submit, target, cancel, 9, on_submit_failure=reported.append
        )
        return reported, sent, target.submit_settled, _RecordingSubmit.retrieved

    reported, sent, settled, retrieved = asyncio.run(scenario())

    # Assert: the failure is handed over once, its exception is consumed, and
    # the cancel is still sent: the worker may have registered the task.
    assert [str(exc) for exc in reported] == ["worker restarted"]
    assert sent == ["cancel"]
    assert settled is True
    assert retrieved == 1


def test_cancel_is_still_sent_when_reporting_the_failed_submit_raises():
    """Test that a failing report of a failed submit does not skip the cancel."""

    # Arrange
    async def scenario(collector):
        submit = _RecordingSubmit()
        submit.set_exception(ConnectionError("worker restarted"))
        target = _target()
        sent = []

        async def cancel():
            sent.append("cancel")

        def report(exc):
            raise RuntimeError("dispatcher already shut down")

        # Act
        await cancel_after_submit(submit, target, cancel, 6, on_submit_failure=report)
        return sent, target.submit_settled, list(collector.messages)

    logger = worker_cancel_tracker.logger
    collector = _Collect()
    previous_level = logger.level
    logger.addHandler(collector)
    logger.setLevel(logging.WARNING)
    try:
        sent, settled, messages = asyncio.run(scenario(collector))
    finally:
        logger.removeHandler(collector)
        logger.setLevel(previous_level)

    # Assert
    assert sent == ["cancel"]
    assert settled is True
    assert any("task 6" in message for message in messages)


def test_slow_submit_is_reported_and_still_waited_for():
    """Test that an unsettled submit RPC is reported without ending the wait."""

    # Arrange: AReaL's getLogger() replaces the logger registry on every call,
    # so records are captured on the module's own logger.
    async def scenario(collector):
        target = _target()
        submit = asyncio.get_running_loop().create_future()
        sent = []

        async def cancel():
            sent.append("cancel")

        # Act
        finishing = asyncio.ensure_future(
            cancel_after_submit(submit, target, cancel, 4, warn_after=0.01)
        )
        # The warning is waited for instead of sleeping for a fixed time, so
        # that a busy machine cannot delay it past the wait.
        for _ in range(1000):
            reported = [
                message for message in collector.messages if "task 4" in message
            ]
            if reported:
                break
            await asyncio.sleep(0.01)
        still_waiting = list(sent)
        submit.set_result(4)
        await finishing
        return reported, still_waiting, sent, target.submit_settled

    logger = worker_cancel_tracker.logger
    collector = _Collect()
    previous_level = logger.level
    logger.addHandler(collector)
    logger.setLevel(logging.WARNING)
    try:
        reported, still_waiting, sent, settled = asyncio.run(scenario(collector))
    finally:
        logger.removeHandler(collector)
        logger.setLevel(previous_level)

    # Assert
    assert len(reported) == 1
    assert "still in flight" in reported[0]
    assert still_waiting == []
    assert sent == ["cancel"]
    assert settled is True
    assert SUBMIT_CANCEL_WARN_SECONDS > 0.05


def test_cancel_without_a_submit_rpc_is_sent_at_once():
    """Test that a task cancelled before its submit was sent is cancelled at once."""

    # Arrange
    async def scenario():
        target = _target()
        sent = []

        async def cancel():
            sent.append("cancel")

        # Act
        await cancel_after_submit(None, target, cancel, 2)
        return sent, target.submit_settled

    sent, settled = asyncio.run(scenario())

    # Assert
    assert sent == ["cancel"]
    assert settled is True


def test_cancel_after_submit_survives_a_repeated_cancellation():
    """Test that a repeated cancellation neither skips the cancel nor overtakes the submit."""

    # Arrange: this is how the controller runs the forwarding.
    async def scenario():
        target = _target()
        submit = asyncio.get_running_loop().create_future()
        sent = []

        async def cancel():
            sent.append("cancel")

        # Act
        forwarding = asyncio.ensure_future(
            cancel_after_submit(submit, target, cancel, 3)
        )
        cancelled_again = asyncio.ensure_future(asyncio.shield(forwarding))
        await asyncio.sleep(0.01)
        cancelled_again.cancel()
        try:
            await cancelled_again
        except asyncio.CancelledError:
            pass
        after_repeated_cancel = (forwarding.done(), list(sent), target.submit_settled)
        submit.set_result(3)
        await forwarding
        return after_repeated_cancel, sent, target.submit_settled

    after_repeated_cancel, sent, settled = asyncio.run(scenario())

    # Assert: the forwarding is still waiting for the submit and no cancel was
    # sent early; the cancel reaches the worker once the submit settled.
    assert after_repeated_cancel == (False, [], False)
    assert sent == ["cancel"]
    assert settled is True
