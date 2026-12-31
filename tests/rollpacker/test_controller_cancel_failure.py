# SPDX-License-Identifier: Apache-2.0
"""Offline tests of a cancelled rollout whose submit RPC loses its worker.

The real ``RolloutController`` submit path, ``BatchTaskDispatcher``,
``AsyncTaskRunner``, ``WorkerCancelTracker`` and ``sample_packed_round`` run
together against a fake scheduler, so the worker RPCs are the only fakes.
The module is skipped on hosts without the dependencies of the v1
controller (Flask, Werkzeug, torchdata, ...), like the Ascend images.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import sys
import threading
import time
import types

import pytest

from tests.rollpacker._bootstrap import bootstrap

bootstrap()


def _expose_version_module() -> None:
    """Expose ``areal.version`` without depending on a working git subprocess.

    The module fills its metadata by running git when it is first imported.
    That raises on Windows under a non-interactive test runner (invalid
    standard handles), an error the module does not catch. Version metadata
    plays no role here, so a static module replaces it only where the real one
    cannot be imported; where it can, the real one is kept.
    """
    if "areal.version" in sys.modules:
        return
    try:
        importlib.import_module("areal.version")
    except Exception:  # noqa: BLE001
        version_module = types.ModuleType("areal.version")
        version_module.version_info = types.SimpleNamespace(
            version="0.0.0.dev",
            branch="",
            commit="",
            is_dirty=False,
            full_version="0.0.0.dev",
            full_version_with_dirty_description="0.0.0.dev",
        )
        version_module.__version__ = "0.0.0.dev"
        version_module.__branch__ = ""
        version_module.__commit__ = ""
        version_module.__is_dirty__ = False
        sys.modules["areal.version"] = version_module


def _stub_posix_lock_module() -> None:
    """Provide ``fcntl`` where the platform has none (Windows).

    Only a no-op ``flock`` is needed to import the controller stack; no test
    here takes a file lock.
    """
    if importlib.util.find_spec("fcntl") is not None:
        return
    fcntl = types.ModuleType("fcntl")
    fcntl.LOCK_SH = 1
    fcntl.LOCK_EX = 2
    fcntl.LOCK_NB = 4
    fcntl.LOCK_UN = 8
    fcntl.flock = lambda *_args, **_kwargs: None
    sys.modules["fcntl"] = fcntl


def _bypass_rpc_packages() -> None:
    """Expose the controller and scheduler packages without running their
    initializers, which import the full single-controller stack (Ray,
    POSIX-only modules). The modules used here need none of it.
    """
    for name in ("areal.infra.controller", "areal.infra.scheduler"):
        if name in sys.modules:
            continue
        spec = importlib.util.find_spec(name)
        assert spec is not None and spec.submodule_search_locations is not None, name
        package = types.ModuleType(name)
        package.__path__ = list(spec.submodule_search_locations)
        sys.modules[name] = package


_expose_version_module()
_stub_posix_lock_module()
_bypass_rpc_packages()

try:
    from areal.infra.controller.rollout_controller import (  # noqa: E402
        RolloutController,
    )
    from areal.infra.controller.worker_cancel_tracker import (  # noqa: E402
        WorkerCancelTracker,
    )
    from areal.infra.scheduler.exceptions import (  # noqa: E402
        LauncherFailedError,
        WorkerFailedError,
    )
    from areal.infra.staleness_manager import StalenessManager  # noqa: E402
    from areal.infra.workflow_executor import (  # noqa: E402
        BatchTaskDispatcher,
        TaskIdGenerator,
    )
    from areal.rollpacker.prompt_stream import PromptStream  # noqa: E402
    from areal.rollpacker.sampler import sample_packed_round  # noqa: E402
except ImportError as error:
    missing = error.name or ""
    if missing.startswith("areal"):
        raise  # a module of the package itself: an import bug, not a missing dependency
    pytest.skip(
        f"the v1 RolloutController needs the full AReaL runtime: "
        f"{missing or 'a dependency'} is not installed",
        allow_module_level=True,
    )


class _WorkerLossScheduler:
    """Fake scheduler: good prompts complete once the slow submit RPC is in
    flight, the slow one waits for ``fail_now`` and then fails its submit RPC
    like a worker that died."""

    def __init__(self, *, good_prompts=()):
        self.controller = None
        self.good_prompts = set(good_prompts)
        self.fail_now = threading.Event()
        self.submit_started = threading.Event()
        self.slow_submit_started = threading.Event()
        self.async_cancel_calls: list[int] = []
        self.poll_calls: list[str] = []

    async def async_call_engine(self, worker_id, method, **kwargs):
        if method == "submit":
            task_id = kwargs.get("task_id")
            data = kwargs.get("data")
            prompt = data.get("prompt") if isinstance(data, dict) else data
            self.submit_started.set()
            if prompt in self.good_prompts:
                # The worker accepts the task and reports it complete, but
                # only once the slow submit RPC is in flight: a winner that
                # completed earlier would let the round cancel a loser which
                # is still queued, and a queued loser never reaches the
                # worker.
                await asyncio.to_thread(self.slow_submit_started.wait, 10.0)
                self.controller._resolve_task_future(task_id)
                return task_id
            self.slow_submit_started.set()
            await asyncio.to_thread(self.fail_now.wait, 10.0)
            raise WorkerFailedError("rollout/0", 137, "worker exited")
        if method == "get_rollout_result":
            return {"trajectory": {"prompt": None}, "metrics": {}}
        if method == "cancel_task":
            self.async_cancel_calls.append(kwargs.get("task_id"))
            raise WorkerFailedError("rollout/0", 137, "worker exited")
        raise AssertionError(f"unexpected async RPC {method}")

    def call_engine(self, worker_id, method, engine_name=None, **kwargs):
        # The dead worker cannot answer a poll.
        self.poll_calls.append(method)
        raise WorkerFailedError("rollout/0", 137, "worker exited")


class _HealthyScheduler:
    """Fake scheduler: submit settles when released; cancel and polls succeed."""

    def __init__(self):
        self.submit_started = threading.Event()
        self.submit_release = threading.Event()
        self.events: list[tuple] = []

    async def async_call_engine(self, worker_id, method, **kwargs):
        if method == "submit":
            task_id = kwargs.get("task_id")
            self.submit_started.set()
            await asyncio.to_thread(self.submit_release.wait, 10.0)
            self.events.append(("submit_returned", task_id))
            return task_id
        if method == "cancel_task":
            self.events.append(("async_cancel_task", kwargs.get("task_id")))
            return True
        raise AssertionError(f"unexpected async RPC {method}")

    def call_engine(self, worker_id, method, engine_name=None, **kwargs):
        if method in ("cancel_task", "wait_quiesce"):
            self.events.append((method, kwargs.get("task_id")))
            return True
        raise AssertionError(f"unexpected sync RPC {method}")


def _controller(scheduler) -> RolloutController:
    """A controller wired like ``__init__`` does, without a cluster."""
    controller = RolloutController.__new__(RolloutController)
    controller.config = types.SimpleNamespace(
        request_timeout=5.0,
        enable_rollout_tracing=False,
        max_head_offpolicyness=1e12,
        deterministic_sampling=False,
    )
    controller.scheduler = scheduler
    controller.workers = [types.SimpleNamespace(id="rollout/0")]
    controller._worker_role = "rollout"
    controller._current_worker_idx = 0
    controller._task_id_generator = TaskIdGenerator()
    controller._mopd_routing_enabled = False
    controller._version_lock = threading.Lock()
    controller._version = 0
    controller._pending_futures = {}
    controller._futures_lock = threading.Lock()
    controller._proxy_started = False
    controller._callback_host = "127.0.0.1"
    controller._callback_port = 12345
    controller._worker_cancels = WorkerCancelTracker(
        controller.scheduler.call_engine, poll_interval=0.01, http_timeout=0.5
    )
    controller._stop_worker_monitor = None
    controller._confirmed_worker_failure = None
    controller._worker_failure_waiters = set()
    manager = StalenessManager(
        version_provider=types.SimpleNamespace(get_version=lambda: 0),
        max_concurrent_rollouts=8,
        consumer_batch_size=1,
        max_staleness=1,
    )
    controller._staleness_manager = manager
    controller._dispatcher = BatchTaskDispatcher(
        max_queue_size=16,
        task_factory=controller._create_submit_callback,
        staleness_manager=manager,
    )
    controller._dispatcher.initialize(logger=logging.getLogger("TestController"))
    return controller


def _wait_until(predicate, timeout=5.0) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def _recorded_failure(controller) -> BaseException | None:
    with controller.dispatcher._thread_exception_lock:
        return controller.dispatcher._thread_exception


def test_cancelled_submit_that_loses_its_worker_fails_the_dispatcher():
    """Test that a cancelled task reports its submit failure like an uncancelled one."""
    scheduler = _WorkerLossScheduler()
    controller = _controller(scheduler)
    try:
        # Arrange: the task is cancelled while its submit RPC is in flight.
        task_id = controller.submit(
            data="slow", workflow="probe.Workflow", group_size=1
        )
        assert scheduler.submit_started.wait(timeout=5.0)
        assert controller.cancel_task(task_id) is True
        assert _wait_until(lambda: len(controller._worker_cancels) == 1)

        # Act: the worker dies before the submit RPC returns.
        scheduler.fail_now.set()

        # Assert: the failure is recorded for every later wait, exactly as
        # the submit of an uncancelled task records it, instead of being
        # reduced to a warning while the polls of the dead worker time out.
        assert _wait_until(lambda: _recorded_failure(controller) is not None), (
            "the worker loss of the cancelled task was never recorded"
        )
        failure = _recorded_failure(controller)
        assert isinstance(failure, WorkerFailedError)
        with pytest.raises(RuntimeError, match="Background thread failed") as raised:
            controller.dispatcher.wait_quiesce(timeout=0.0)
        assert raised.value.__cause__ is failure
    finally:
        controller.dispatcher.destroy()


def test_worker_loss_of_a_cancelled_loser_fails_the_round_with_that_failure():
    """Test that the round reports the lost worker, not a cleanup timeout."""
    # Arrange: prompt "a" completes at once; the loser "b" is cancelled while
    # its submit RPC is in flight, and the worker dies only once the
    # cancellation is tracked (the failure must go through the cancelled
    # path, not the regular submit error path).
    scheduler = _WorkerLossScheduler(good_prompts={"a"})
    controller = _controller(scheduler)
    scheduler.controller = controller
    stream = PromptStream(["a", "b"], batch_size=1, extra_prompts=1, extra_samples=0)
    outcome: dict[str, object] = {}

    def run_round() -> None:
        try:
            outcome["batch"] = stream.rollback_on_error(
                lambda: sample_packed_round(
                    controller,
                    stream,
                    "probe.Workflow",
                    commit=False,
                    quiesce_timeout=0.5,
                    wait_timeout=10.0,
                    poll_interval=0.01,
                )
            )
        except BaseException as exc:  # noqa: BLE001 - reported to the test
            outcome["error"] = exc

    started = time.perf_counter()
    round_thread = threading.Thread(target=run_round, daemon=True)
    round_thread.start()
    try:
        assert _wait_until(lambda: len(controller._worker_cancels) == 1), (
            f"the loser was not cancelled while its submit RPC was in flight: {outcome}"
        )
        scheduler.fail_now.set()
        round_thread.join(timeout=20.0)
        elapsed = time.perf_counter() - started
    finally:
        scheduler.fail_now.set()
        round_thread.join(timeout=20.0)
        controller.dispatcher.destroy()

    # Assert: the round fails with the worker loss, well before the two
    # bounded quiesce waits of the round would have timed out, and the
    # trainer's rollback leaves the stream as it was.
    error = outcome.get("error")
    assert isinstance(error, RuntimeError), outcome
    assert isinstance(error.__cause__, WorkerFailedError)
    assert scheduler.async_cancel_calls, "the loser was never cancelled"
    assert elapsed < 2 * 0.5 + 5.0
    assert not stream.has_pending
    assert stream.deferred_count == 0
    assert stream.completed_steps == 0


def test_only_a_lost_worker_or_launcher_fails_the_dispatcher():
    """Test that other submit errors of a cancelled task leave the dispatcher alone."""
    controller = _controller(_HealthyScheduler())
    recorded = []
    dispatcher = controller._dispatcher
    controller._dispatcher = types.SimpleNamespace(fail=recorded.append)
    try:
        # Act
        controller._report_cancelled_submit_failure(
            WorkerFailedError("rollout/0", 1, "exit")
        )
        controller._report_cancelled_submit_failure(
            LauncherFailedError("launcher died")
        )
        controller._report_cancelled_submit_failure(ConnectionError("reset"))

        # Assert: a transport failure may still have registered the task on
        # the worker; it is not an infrastructure failure.
        assert [type(exc) for exc in recorded] == [
            WorkerFailedError,
            LauncherFailedError,
        ]
    finally:
        dispatcher.destroy()


def test_healthy_cancel_during_submit_waits_for_submit_before_cancelling():
    """Test that the cancel of a healthy worker is sent once its submit settled."""
    scheduler = _HealthyScheduler()
    controller = _controller(scheduler)
    try:
        # Arrange
        task_id = controller.submit(data="b", workflow="probe.Workflow", group_size=1)
        assert scheduler.submit_started.wait(timeout=5.0)
        assert controller.cancel_task(task_id) is True
        assert _wait_until(lambda: len(controller._worker_cancels) == 1)
        time.sleep(0.05)

        # Act
        while_in_flight = list(scheduler.events)
        scheduler.submit_release.set()
        quiescent = controller.wait_quiesce(timeout=5.0)

        # Assert: no RPC reached the worker before its submit returned, and
        # the quiescence wait ends with the acknowledged cancel.
        assert while_in_flight == []
        assert quiescent is True
        assert scheduler.events[0] == ("submit_returned", task_id)
        assert ("async_cancel_task", task_id) in scheduler.events
        assert len(controller._worker_cancels) == 0
        assert _recorded_failure(controller) is None
    finally:
        scheduler.submit_release.set()
        controller.dispatcher.destroy()
