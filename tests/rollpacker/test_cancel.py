# SPDX-License-Identifier: Apache-2.0
"""Offline tests for RollPacker cancellation/quiescence fences."""

from __future__ import annotations

import asyncio

import pytest

from tests.rollpacker._bootstrap import bootstrap

bootstrap()

from areal.rollpacker.cancel import (  # noqa: E402
    RequestCancelFence,
    SessionClosedError,
    SessionFence,
    abort_with_retry,
    confirm_quiescent,
    current_session_fence,
    ensure_session_open,
    reset_current_session_fence,
    set_current_session_fence,
)


def test_session_fence_rejects_requests_after_close():
    """Test that a closed SessionFence rejects late inference requests."""
    fence = SessionFence("candidate-0")
    fence.check_open()  # open fence accepts
    fence.close()
    assert fence.closed is True
    with pytest.raises(SessionClosedError):
        fence.check_open()
    fence.close()  # idempotent
    assert fence.closed is True


def test_session_fence_contextvar_scope():
    """Test that current_session_fence / ensure_session_open follow contextvars."""
    assert current_session_fence() is None
    ensure_session_open()  # no fence => no-op

    fence = SessionFence("s")
    token = set_current_session_fence(fence)
    try:
        assert current_session_fence() is fence
        ensure_session_open()
        fence.close()
        with pytest.raises(SessionClosedError):
            ensure_session_open()
    finally:
        reset_current_session_fence(token)
    assert current_session_fence() is None


def test_abort_with_retry_retries_until_success():
    """Test that abort_with_retry retries transient failures and succeeds."""
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ConnectionError("temporary")
        return True

    ok = asyncio.run(abort_with_retry(flaky, max_retries=3, retry_delay=0.001))
    assert ok is True
    assert attempts["n"] == 3


def test_abort_with_retry_returns_false_after_exhaustion():
    """Test that abort_with_retry gives up and returns False."""

    def always_fail():
        raise RuntimeError("boom")

    ok = asyncio.run(abort_with_retry(always_fail, max_retries=2, retry_delay=0.001))
    assert ok is False


def test_abort_with_retry_accepts_async_functions():
    """Test that abort_with_retry awaits coroutine abort functions."""
    calls = {"n": 0}

    async def abort_async():
        calls["n"] += 1
        return True

    ok = asyncio.run(abort_with_retry(abort_async, max_retries=1))
    assert ok is True and calls["n"] == 1


def test_confirm_quiescent_polls_until_quiet():
    """Test that confirm_quiescent waits for the check to become true."""
    state = {"checks": 0}

    def check():
        state["checks"] += 1
        return state["checks"] >= 3

    assert asyncio.run(confirm_quiescent(check, timeout=1.0, interval=0.001)) is True
    assert state["checks"] == 3


def test_confirm_quiescent_times_out():
    """Test that confirm_quiescent returns False on timeout."""
    assert (
        asyncio.run(confirm_quiescent(lambda: False, timeout=0.01, interval=0.002))
        is False
    )


def test_request_cancel_fence_cancels_tasks_and_aborts():
    """Test that RequestCancelFence cancels tracked tasks and calls abort fns."""
    aborted = []

    async def scenario():
        fence = RequestCancelFence("group")
        started = asyncio.Event()

        async def slow():
            started.set()
            await asyncio.sleep(10)

        task = asyncio.create_task(slow())
        await started.wait()
        fence.register("rid-1", task=task, abort_fn=lambda: aborted.append("rid-1"))
        assert fence.in_flight == 1

        ok = await fence.cancel("rid-1", abort_retries=1)
        await asyncio.sleep(0)
        assert ok is True
        assert task.cancelled()
        assert aborted == ["rid-1"]
        assert fence.in_flight == 0
        quiescent = await fence.quiesce(timeout=1.0)
        assert quiescent is True

    asyncio.run(scenario())


def test_request_cancel_fence_cancel_all():
    """Test that cancel_all cancels every tracked request."""
    aborted = []

    async def scenario():
        fence = RequestCancelFence("group")
        tasks = [asyncio.create_task(asyncio.sleep(10)) for _ in range(2)]
        for i, t in enumerate(tasks):
            fence.register(f"rid-{i}", task=t, abort_fn=lambda i=i: aborted.append(i))
        await fence.cancel_all(abort_retries=1)
        await asyncio.sleep(0)
        assert all(t.cancelled() for t in tasks)
        assert sorted(aborted) == [0, 1]
        assert await fence.quiesce(timeout=1.0)

    asyncio.run(scenario())


def test_abort_with_retry_retries_on_false_acknowledgement():
    """Test that a False abort result is retried rather than treated as success."""
    calls = {"n": 0}

    async def abort_async():
        calls["n"] += 1
        return calls["n"] >= 2

    ok = asyncio.run(abort_with_retry(abort_async, max_retries=3, retry_delay=0.001))
    assert ok is True
    assert calls["n"] == 2


def test_request_cancel_fence_quiesce_waits_for_cancelled_cleanup():
    """Test that quiesce waits until a cancelled task finishes cleanup."""

    async def scenario():
        fence = RequestCancelFence("group")
        started = asyncio.Event()
        cleaned = asyncio.Event()

        async def slow():
            started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                await asyncio.sleep(0.05)
                cleaned.set()
                raise

        task = asyncio.create_task(slow())
        await started.wait()
        fence.register("rid-cleanup", task=task, abort_fn=lambda: True)
        await fence.cancel("rid-cleanup", abort_retries=1)
        assert not cleaned.is_set()
        assert await fence.quiesce(timeout=1.0) is True
        assert cleaned.is_set()
        assert fence.in_flight == 0

    asyncio.run(scenario())
