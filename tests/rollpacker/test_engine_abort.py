# SPDX-License-Identifier: Apache-2.0
"""Offline tests for per-request abort of fenced sessions in the engine."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import aiohttp
import pytest

from tests.rollpacker._bootstrap import bootstrap

bootstrap()

from areal.api import ModelRequest  # noqa: E402
from areal.api.cli_args import (  # noqa: E402
    GenerationHyperparameters,
    InferenceEngineConfig,
)
from areal.api.io_struct import HttpRequest  # noqa: E402
from areal.infra import (  # noqa: E402
    remote_inf_engine,
    workflow_context,
)
from areal.infra.remote_inf_engine import RemoteInfEngine  # noqa: E402
from areal.rollpacker.cancel import (  # noqa: E402
    SessionFence,
    set_current_session_fence,
)
from areal.rollpacker.workflows import FencedEngine  # noqa: E402

GENERATE = "http://127.0.0.1:30000/generate"
ABORT = "http://127.0.0.1:30000/abort_request"


class _FakeBackend:
    """Duck-typed SGLang-like backend: client rids travel in ``rid``."""

    request_id_field = "rid"

    def build_generation_request(self, req, with_lora=False, version=0):
        return HttpRequest(
            endpoint="/generate",
            payload={"input_ids": list(req.input_ids)},
            method="POST",
        )

    def parse_generation_response(self, result):
        return SimpleNamespace(
            stop_reason="stop",
            output_tokens=[7, 8],
            output_logprobs=[-0.1, -0.2],
            routed_experts=None,
            spec_accept_rate=None,
            spec_accept_length=None,
            sampler_head_ids=None,
            sampler_head_logprobs=None,
        )

    def get_abort_request(self, request_id):
        return HttpRequest(
            endpoint="/abort_request",
            payload={"rid": request_id, "abort_all": False},
            method="POST",
        )


class _NoAbortBackend(_FakeBackend):
    """Duck-typed vLLM-like backend: no endpoint aborts a single request."""

    request_id_field = None
    supports_request_abort = False

    def get_abort_request(self, request_id):
        raise AssertionError("this backend cannot abort a single request")


class _RidOnlyBackend(_NoAbortBackend):
    """A backend without request abort that tags its requests with a rid."""

    request_id_field = "rid"


class _FakeResponse:
    status = 200
    content_type = "application/json"

    def __init__(self, payload):
        self._payload = payload

    async def json(self):
        return self._payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False


class _FakeSession:
    """Records every POST; ``/generate`` requests block until released.

    ``fence`` is the session fence of the test and ``fence_at_abort`` holds
    its ``closed`` state at the moment each abort was sent.
    ``abort_failures`` is the number of aborts that fail with a transport
    error before the backend accepts one again.
    """

    def __init__(self):
        self.generate_payloads: list[dict] = []
        self.abort_payloads: list[dict] = []
        self.abort_attempts = 0
        self.abort_failures = 0
        self.fence: SessionFence | None = None
        self.fence_at_abort: list[bool] = []
        self._release: asyncio.Future | None = None

    def release(self):
        if self._release is not None and not self._release.done():
            self._release.set_result(None)

    def post(self, url, json=None, timeout=None):
        if url.endswith("/generate"):
            self.generate_payloads.append(json)
            future = asyncio.get_running_loop().create_future()
            self._release = future

            async def _wait():
                return await future

            return _Pending(_wait, json)

        assert url.endswith("/abort_request"), url
        self.abort_attempts += 1
        if self.abort_failures > 0:
            self.abort_failures -= 1
            raise aiohttp.ClientConnectionError("Connection reset by peer")
        self.abort_payloads.append(json)
        self.fence_at_abort.append(self.fence is not None and self.fence.closed)
        return _FakeResponse({})


class _Collect(logging.Handler):
    """Handler keeping the messages of the warnings a logger emits."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


class _Pending:
    """Awaitable context manager that resolves once the session releases it."""

    def __init__(self, wait, payload):
        self._wait = wait
        self._payload = payload

    def __await__(self):
        return self._wait().__await__()

    async def __aenter__(self):
        await self._wait()
        # Like SGLang, the response echoes the request id it received.
        meta = {
            "finish_reason": {"type": "stop"},
            "id": self._payload.get("rid"),
            "e2e_latency": 0.01,
        }
        return _FakeResponse({"meta_info": meta})

    async def __aexit__(self, *exc_info):
        return False


def _make_engine(backend=None) -> RemoteInfEngine:
    engine = RemoteInfEngine(InferenceEngineConfig(), backend or _FakeBackend())
    engine.addresses = ["127.0.0.1:30000"]
    engine._workflow_executor = SimpleNamespace(is_paused=lambda: False)
    return engine


def _make_request(rid: str = "client-rid-1") -> ModelRequest:
    return ModelRequest(
        rid=rid,
        input_ids=[1, 2, 3, 4],
        gconfig=GenerationHyperparameters(max_new_tokens=8),
    )


def _abort_rids(session: _FakeSession) -> list[str]:
    return [payload["rid"] for payload in session.abort_payloads]


async def _wait_until(predicate, timeout: float = 5.0) -> None:
    """Let the event loop run until ``predicate()`` holds (bounded wait)."""
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise TimeoutError("condition was not reached in time")
        await asyncio.sleep(0.01)


async def _cancel_in_flight(engine, request: ModelRequest, session: _FakeSession):
    """Run ``engine.agenerate(request)`` in a fenced session and cancel it.

    Returns once the cancelled call has finished, after its own cleanup.
    """
    set_current_session_fence(session.fence or SessionFence("candidate"))
    try:
        task = asyncio.create_task(engine.agenerate(request))
        await _wait_until(lambda: session.generate_payloads)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        set_current_session_fence(None)


@pytest.fixture
def session(monkeypatch):
    fake = _FakeSession()

    async def get_aiohttp_session():
        return fake

    monkeypatch.setattr(workflow_context, "get_aiohttp_session", get_aiohttp_session)
    return fake


@pytest.fixture
def engine_warnings():
    """Collect the warnings of the engine's logger.

    AReaL's getLogger() replaces the root logger and the logger registry on
    every call, so pytest's root-logger capture may not see the record.
    Capture on the module's logger itself instead.
    """
    collector = _Collect()
    logger = remote_inf_engine.logger
    previous_level = logger.level
    logger.addHandler(collector)
    logger.setLevel(logging.WARNING)
    try:
        yield collector
    finally:
        logger.removeHandler(collector)
        logger.setLevel(previous_level)


def test_fenced_session_sends_wire_rid_and_retires_it(session):
    """Test that a fenced request carries a backend rid that is then retired."""
    # Arrange
    engine = _make_engine()
    request = _make_request()

    async def run():
        set_current_session_fence(SessionFence("candidate"))
        try:
            task = asyncio.create_task(engine.agenerate(request))
            await _wait_until(lambda: session.generate_payloads)
            in_flight = {
                rid: dict(issued) for rid, issued in engine._fenced_wire_rids.items()
            }
            session.release()
            return await task, in_flight
        finally:
            set_current_session_fence(None)

    # Act
    response, in_flight = asyncio.run(run())

    # Assert
    assert response.stop_reason == "stop"
    payload = session.generate_payloads[0]
    assert payload["rid"]
    assert payload["rid"] != request.rid
    assert in_flight == {request.rid: {payload["rid"]: "127.0.0.1:30000"}}
    # A finished request is no longer in flight, so nothing is left to abort.
    assert engine._fenced_wire_rids == {}


def test_unfenced_session_request_is_unchanged(session):
    """Test that the native (non-RollPacker) request carries no minted rid."""
    # Arrange
    engine = _make_engine()
    request = _make_request()

    async def run():
        task = asyncio.create_task(engine.agenerate(request))
        await asyncio.sleep(0.05)
        session.release()
        return await task

    # Act
    response = asyncio.run(run())

    # Assert
    assert response.stop_reason == "stop"
    assert "rid" not in session.generate_payloads[0]
    assert engine._fenced_wire_rids == {}


def test_cancel_aborts_fenced_request_by_wire_rid(session):
    """Test that cancelling a fenced request aborts its backend request id."""
    # Arrange
    engine = _make_engine()
    request = _make_request()
    session.fence = SessionFence("candidate")

    # Act
    asyncio.run(_cancel_in_flight(engine, request, session))

    # Assert: the backend receives the rid it was sent, once and only after
    # the session was closed, so that no replacement request can follow. The
    # client rid is unknown to the backend and is never sent.
    wire_rid = session.generate_payloads[0]["rid"]
    assert session.abort_payloads == [{"rid": wire_rid, "abort_all": False}]
    assert request.rid not in _abort_rids(session)
    assert session.fence.closed is True
    assert session.fence_at_abort == [True]
    assert engine._fenced_wire_rids == {}


def test_abort_fenced_request_aborts_only_the_minted_wire_rid(session):
    """Test that abort_fenced_request sends the backend rid, never the client rid."""
    # Arrange
    engine = _make_engine()
    request = _make_request()

    async def run():
        set_current_session_fence(SessionFence("candidate"))
        try:
            task = asyncio.create_task(engine.agenerate(request))
            await _wait_until(lambda: session.generate_payloads)
            acknowledged = await engine.abort_fenced_request(request.rid)
            unknown = await engine.abort_fenced_request("never-issued")
            session.release()
            return await task, acknowledged, unknown
        finally:
            set_current_session_fence(None)

    # Act
    response, acknowledged, unknown = asyncio.run(run())

    # Assert: one abort, for the minted id of the request. The client rid is
    # unknown to the backend and an unknown client rid has nothing to abort.
    wire_rid = session.generate_payloads[0]["rid"]
    assert response.stop_reason == "stop"
    assert (acknowledged, unknown) == (True, True)
    assert _abort_rids(session) == [wire_rid]
    assert wire_rid != request.rid
    assert engine._fenced_wire_rids == {}


def test_abort_request_sends_the_backend_request_id_as_is(session):
    """Test that abort_request sends the request id the backend knows."""
    # Arrange
    engine = _make_engine()

    # Act
    acknowledged = asyncio.run(engine.abort_request("backend-rid-9"))

    # Assert: no client rid is resolved, the id reaches the backend as is.
    assert acknowledged is True
    assert session.abort_payloads == [{"rid": "backend-rid-9", "abort_all": False}]


def test_unacknowledged_abort_stays_registered_for_a_later_retry(
    session, engine_warnings
):
    """Test that a request whose abort failed is aborted again by a later call."""
    # Arrange: the backend fails the first two aborts, one more than the two
    # attempts a cancelled request makes on its own.
    engine = _make_engine()
    request = _make_request()
    session.abort_failures = 2

    async def run():
        await _cancel_in_flight(engine, request, session)
        unacknowledged = {
            rid: dict(issued) for rid, issued in engine._fenced_wire_rids.items()
        }
        acknowledged = await engine.abort_fenced_request(request.rid)
        return unacknowledged, acknowledged

    # Act
    unacknowledged, acknowledged = asyncio.run(run())

    # Assert: the failed aborts are reported, the rid stays registered until
    # one is acknowledged and only that one is ever counted as delivered.
    wire_rid = session.generate_payloads[0]["rid"]
    assert any("abort attempt" in message for message in engine_warnings.messages)
    assert unacknowledged == {request.rid: {wire_rid: "127.0.0.1:30000"}}
    assert acknowledged is True
    assert session.abort_attempts == 3
    assert session.abort_payloads == [{"rid": wire_rid, "abort_all": False}]
    assert engine._fenced_wire_rids == {}


def test_fenced_engine_cancel_aborts_once_after_closing_the_fence(session):
    """Test that the engine proxy and the engine abort a cancelled request once."""
    # Arrange: the proxy the packed workflows wrap around the real engine.
    engine = _make_engine()
    request = _make_request()
    session.fence = SessionFence("candidate")

    # Act
    asyncio.run(
        _cancel_in_flight(FencedEngine(engine, session.fence), request, session)
    )

    # Assert: the engine aborts the request when its own call is cancelled
    # and the abort of the proxy finds nothing left, so the backend sees one
    # abort, sent only after the session was closed.
    assert session.fence.closed is True
    assert _abort_rids(session) == [session.generate_payloads[0]["rid"]]
    assert request.rid not in _abort_rids(session)
    assert session.fence_at_abort == [True]
    assert engine._fenced_wire_rids == {}


@pytest.mark.parametrize("backend_cls", [_NoAbortBackend, _RidOnlyBackend])
def test_cancel_sends_no_abort_to_a_backend_without_request_abort(
    session, engine_warnings, backend_cls
):
    """Test that nothing is sent or retried when the backend cannot abort."""
    # Arrange: dropping the client request is the abort protocol of such a
    # backend (vLLM), whether or not it tags its requests with a rid.
    engine = _make_engine(backend_cls())
    request = _make_request()

    async def run():
        await _cancel_in_flight(engine, request, session)
        return (
            await engine.abort_fenced_request(request.rid),
            await engine.abort_request("some-backend-rid"),
        )

    # Act
    fenced, backend_rid = asyncio.run(run())

    # Assert: both aborts have nothing to wait for, nothing is sent and no
    # failed attempt is logged.
    assert (fenced, backend_rid) == (True, False)
    assert session.abort_attempts == 0
    assert engine._fenced_wire_rids == {}
    assert not [
        message for message in engine_warnings.messages if "abort" in message.lower()
    ]


def test_cancel_before_the_request_was_sent_sends_no_abort(monkeypatch):
    """Test that a request cancelled before it was sent is not aborted."""
    # Arrange: obtaining the HTTP session blocks, so no request is sent yet.
    session = _FakeSession()
    obtaining = asyncio.Event()

    async def blocked_session():
        obtaining.set()
        await asyncio.sleep(10)
        return session

    monkeypatch.setattr(workflow_context, "get_aiohttp_session", blocked_session)
    engine = _make_engine()
    request = _make_request()

    async def run():
        set_current_session_fence(SessionFence("candidate"))
        try:
            task = asyncio.create_task(engine.agenerate(request))
            await obtaining.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            set_current_session_fence(None)

    # Act
    asyncio.run(run())

    # Assert
    assert session.generate_payloads == []
    assert session.abort_attempts == 0
    assert engine._fenced_wire_rids == {}
