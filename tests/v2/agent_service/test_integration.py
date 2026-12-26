"""Integration tests for the Agent Service.

Tests the full HTTP microservice stack: Worker → DataProxy → Router,
plus utility functions from the Bridge and Gateway health endpoints.
"""

from __future__ import annotations

import asyncio
import json
import types
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from areal.v2.agent_service.auth import DEFAULT_ADMIN_API_KEY, admin_headers
from areal.v2.agent_service.data_proxy import app as data_proxy_app_module
from areal.v2.agent_service.data_proxy.app import create_data_proxy_app
from areal.v2.agent_service.data_proxy.config import DataProxyConfig
from areal.v2.agent_service.gateway.app import create_gateway_app
from areal.v2.agent_service.gateway.bridge import (
    SESSION_KEY_HEADER,
    ChatCompletionsBridge,
    OpenResponsesBridge,
)
from areal.v2.agent_service.gateway.config import GatewayConfig
from areal.v2.agent_service.protocol import PASSTHROUGH_HEADER
from areal.v2.agent_service.router.app import create_router_app
from areal.v2.agent_service.router.config import RouterConfig
from areal.v2.agent_service.types import (
    AgentRequest,
    AgentResponse,
    EventEmitter,
    StreamResponse,
)
from areal.v2.agent_service.worker.app import create_worker_app

httpx = pytest.importorskip("httpx")

_AUTH = admin_headers(DEFAULT_ADMIN_API_KEY)


class _EchoAgent:
    async def run(
        self, request: AgentRequest, *, emitter: EventEmitter
    ) -> AgentResponse:
        history_summary = f"history={len(request.history)}"
        await emitter.emit_delta(f"echo: {request.message} ({history_summary})")
        return AgentResponse(summary=f"echo: {request.message}")


class _ToolAgent:
    async def run(
        self, request: AgentRequest, *, emitter: EventEmitter
    ) -> AgentResponse:
        await emitter.emit_tool_call("lookup", '{"id": "123"}')
        await emitter.emit_tool_result("lookup", '{"status": "ok"}')
        await emitter.emit_delta("Lookup complete")
        return AgentResponse(
            summary="Lookup complete",
            metadata={"tool_calls": [{"name": "lookup", "arguments": {"id": "123"}}]},
        )


class _StreamAgent:
    """Returns a :class:`StreamResponse` from ``run`` when the turn carries a
    ``chat_request`` (the raw-passthrough channel), echoing the request back as
    an SSE body so tests can assert the worker relays it verbatim.  Otherwise it
    falls back to a structured :class:`AgentResponse`."""

    async def run(
        self, request: AgentRequest, *, emitter: EventEmitter
    ) -> AgentResponse | StreamResponse:
        chat_request = (request.metadata or {}).get("chat_request")
        if chat_request is None:
            return AgentResponse(summary="structured")

        async def _body():
            yield f"data: msg={request.message}\n\n".encode()
            yield f"data: chat_request={json.dumps(chat_request)}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return StreamResponse(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            body=_body(),
        )


class _JsonPassthroughAgent:
    """Returns a non-streaming :class:`StreamResponse` whose body is
    ``application/json``.  Used to prove the DataProxy keys its relay-vs-parse
    decision on the passthrough marker, not on ``Content-Type``: without the
    marker this body would be mistaken for a structured turn and parsed."""

    async def run(
        self, request: AgentRequest, *, emitter: EventEmitter
    ) -> StreamResponse:
        async def _body():
            yield json.dumps({"verbatim": request.message, "events": []}).encode()

        return StreamResponse(
            status_code=200,
            headers={"content-type": "application/json"},
            body=_body(),
        )


def _make_worker_app(agent_cls):
    with patch(
        "areal.v2.agent_service.worker.app.import_from_string",
        return_value=agent_cls,
    ):
        return create_worker_app("mock.path")


def _worker_patches(worker_transport):
    """Route the DataProxy's worker calls through the worker ASGI app.

    The DataProxy opens the worker ``/run`` stream via ``client.send`` (so it
    can sniff the response ``Content-Type`` before reading) and closes worker
    sessions via ``client.post``; patch both to forward to ``worker_transport``.
    """
    original_post = httpx.AsyncClient.post
    original_send = httpx.AsyncClient.send

    async def _forward(path, body):
        # Use the unbound original ``send`` so the inner ASGI call does not
        # re-enter the patched ``post``/``send`` (which would recurse forever).
        async with httpx.AsyncClient(
            transport=worker_transport, base_url="http://worker"
        ) as wc:
            req = wc.build_request("POST", path, json=body)
            return await original_send(wc, req)

    async def patched_post(self, url, **kwargs):
        if "http://worker" in str(url):
            path = str(url).split("http://worker")[-1]
            return await _forward(path, kwargs.get("json"))
        return await original_post(self, url, **kwargs)

    async def patched_send(self, request, **kwargs):
        if "http://worker" in str(request.url):
            path = str(request.url).split("http://worker")[-1]
            body = json.loads(request.content) if request.content else None
            r = await _forward(path, body)
            headers = {
                "content-type": r.headers.get("content-type", "application/json")
            }
            # Preserve the passthrough marker so the DataProxy's relay-vs-parse
            # decision is exercised faithfully end-to-end.
            if PASSTHROUGH_HEADER in r.headers:
                headers[PASSTHROUGH_HEADER] = r.headers[PASSTHROUGH_HEADER]
            # Return the body as a stream (the real DataProxy opens the worker
            # with ``stream=True``); a bytes payload would refuse ``aiter_raw``.
            raw = r.content

            async def _stream():
                yield raw

            return httpx.Response(
                r.status_code,
                headers=headers,
                content=_stream(),
                request=request,
            )
        return await original_send(self, request, **kwargs)

    return patched_post, patched_send


class TestWorkerDataProxyIntegration:
    """Test DataProxy → Worker chain using ASGITransport for the Worker."""

    @pytest.mark.asyncio
    async def test_single_turn(self):
        worker_app = _make_worker_app(_EchoAgent)
        worker_transport = httpx.ASGITransport(app=worker_app)

        async with httpx.AsyncClient(
            transport=worker_transport, base_url="http://worker"
        ) as worker_client:
            # DataProxy forwards to worker — test worker directly first
            resp = await worker_client.post(
                "/run",
                json={
                    "message": "hello",
                    "session_key": "s1",
                    "run_id": "r1",
                    "history": [],
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert "echo: hello" in data["summary"]

    @pytest.mark.asyncio
    async def test_data_proxy_manages_history(self):
        worker_app = _make_worker_app(_EchoAgent)
        worker_transport = httpx.ASGITransport(app=worker_app)

        proxy_app = create_data_proxy_app(DataProxyConfig(worker_addr="http://worker"))
        patched_post, patched_send = _worker_patches(worker_transport)
        proxy_transport = httpx.ASGITransport(app=proxy_app)

        with (
            patch.object(httpx.AsyncClient, "post", patched_post),
            patch.object(httpx.AsyncClient, "send", patched_send),
        ):
            async with httpx.AsyncClient(
                transport=proxy_transport, base_url="http://proxy"
            ) as proxy_client:
                # Turn 1
                r1 = await proxy_client.post(
                    "/session/s1/turn",
                    json={"message": "hello", "run_id": "r1"},
                )
                assert r1.status_code == 200
                assert "echo: hello" in r1.json()["summary"]

                # Turn 2 — history should have turn 1
                r2 = await proxy_client.post(
                    "/session/s1/turn",
                    json={"message": "world", "run_id": "r2"},
                )
                assert r2.status_code == 200

                # Check history grew
                h = await proxy_client.get("/session/s1/history")
                history = h.json()["history"]
                assert len(history) >= 2  # at least user+assistant from turn 1

    @pytest.mark.asyncio
    async def test_close_session_clears_history(self):
        worker_app = _make_worker_app(_EchoAgent)
        worker_transport = httpx.ASGITransport(app=worker_app)
        proxy_app = create_data_proxy_app(DataProxyConfig(worker_addr="http://worker"))
        patched_post, patched_send = _worker_patches(worker_transport)
        proxy_transport = httpx.ASGITransport(app=proxy_app)

        with (
            patch.object(httpx.AsyncClient, "post", patched_post),
            patch.object(httpx.AsyncClient, "send", patched_send),
        ):
            async with httpx.AsyncClient(
                transport=proxy_transport, base_url="http://proxy"
            ) as proxy_client:
                await proxy_client.post(
                    "/session/s1/turn",
                    json={"message": "hi", "run_id": "r1"},
                )
                await proxy_client.post("/session/s1/close")
                h = await proxy_client.get("/session/s1/history")
                assert h.json()["history"] == []

    @pytest.mark.asyncio
    async def test_json_passthrough_relayed_verbatim_not_parsed(self):
        """A non-streaming passthrough body is itself ``application/json``; the
        DataProxy must relay it verbatim on the marker, never mistaking it for a
        structured turn (which would rebuild history and re-serialise)."""
        worker_app = _make_worker_app(_JsonPassthroughAgent)
        worker_transport = httpx.ASGITransport(app=worker_app)
        proxy_app = create_data_proxy_app(DataProxyConfig(worker_addr="http://worker"))
        patched_post, patched_send = _worker_patches(worker_transport)
        proxy_transport = httpx.ASGITransport(app=proxy_app)

        with (
            patch.object(httpx.AsyncClient, "post", patched_post),
            patch.object(httpx.AsyncClient, "send", patched_send),
        ):
            async with httpx.AsyncClient(
                transport=proxy_transport, base_url="http://proxy"
            ) as proxy_client:
                r = await proxy_client.post(
                    "/session/s1/turn",
                    json={"message": "hi", "run_id": "r1"},
                )
                assert r.status_code == 200
                # Body relayed byte-for-byte (the agent's exact JSON).
                assert r.json() == {"verbatim": "hi", "events": []}
                # No history was kept on the passthrough path.
                h = await proxy_client.get("/session/s1/history")
                assert h.json()["history"] == []


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now


class TestDataProxyIdleReaper:
    """The idle reaper awaits a worker close for each stale session; the
    session table can change while that close is in flight."""

    async def _reap_while(self, during_first_close):
        """Make two sessions (s1, s2), age both past ``session_timeout`` and run
        one reaper pass with a slow worker close.  ``during_first_close`` runs
        while the close of s1 is still pending.  Returns whether the reaper
        task is still alive after the pass, plus the history of s2 and /health."""
        worker_app = _make_worker_app(_EchoAgent)
        worker_transport = httpx.ASGITransport(app=worker_app)
        proxy_app = create_data_proxy_app(DataProxyConfig(worker_addr="http://worker"))
        patched_post, patched_send = _worker_patches(worker_transport)
        proxy_transport = httpx.ASGITransport(app=proxy_app)

        clock = _FakeClock()
        first_close_started = asyncio.Event()
        release_first_close = asyncio.Event()
        next_pass = asyncio.Event()
        worker_closes = []
        sleeps = 0

        async def slow_post(self, url, **kwargs):
            if str(url).startswith("http://worker") and str(url).endswith("/close"):
                worker_closes.append(str(url))
                if len(worker_closes) == 1:
                    first_close_started.set()
                    await release_first_close.wait()
            return await patched_post(self, url, **kwargs)

        async def fake_sleep(delay):
            # First call returns at once (one reaper pass); the next one
            # parks the reaper so the test can inspect it.
            nonlocal sleeps
            sleeps += 1
            if sleeps > 1:
                next_pass.set()
                await asyncio.Event().wait()

        fake_asyncio = types.SimpleNamespace(
            sleep=fake_sleep, create_task=asyncio.create_task
        )
        with (
            patch.object(httpx.AsyncClient, "post", slow_post),
            patch.object(httpx.AsyncClient, "send", patched_send),
            patch.object(data_proxy_app_module, "asyncio", fake_asyncio),
            patch.object(data_proxy_app_module, "time", clock),
        ):
            async with httpx.AsyncClient(
                transport=proxy_transport, base_url="http://proxy"
            ) as proxy_client:
                for key in ("s1", "s2"):
                    r = await proxy_client.post(
                        f"/session/{key}/turn",
                        json={"message": "hi", "run_id": "r1"},
                    )
                    assert r.status_code == 200

                clock.now = DataProxyConfig().session_timeout + 100
                for handler in proxy_app.router.on_startup:
                    await handler()
                reaper = proxy_app.state.reaper_task
                try:
                    await asyncio.wait_for(first_close_started.wait(), timeout=5)
                    await during_first_close(proxy_client)
                    release_first_close.set()

                    parked = asyncio.ensure_future(next_pass.wait())
                    await asyncio.wait(
                        {reaper, parked},
                        timeout=5,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    parked.cancel()
                    alive = not reaper.done()
                    history = (await proxy_client.get("/session/s2/history")).json()
                    health = (await proxy_client.get("/health")).json()
                finally:
                    reaper.cancel()
                    await asyncio.gather(reaper, return_exceptions=True)
        return alive, history["history"], health["active_sessions"]

    @pytest.mark.asyncio
    async def test_reaper_survives_session_closed_during_reap(self):
        async def close_s2(client):
            r = await client.post("/session/s2/close")
            assert r.status_code == 200

        alive, history, active = await self._reap_while(close_s2)
        assert alive, "reaper task died after a stale session was closed mid-pass"
        assert history == []
        assert active == 0

    @pytest.mark.asyncio
    async def test_reaper_keeps_session_reactivated_during_reap(self):
        async def new_turn_on_s2(client):
            r = await client.post(
                "/session/s2/turn", json={"message": "again", "run_id": "r2"}
            )
            assert r.status_code == 200

        alive, history, active = await self._reap_while(new_turn_on_s2)
        assert alive
        # s2 got a new turn before the reaper reached it, so it is no longer
        # idle and its history must survive.
        assert any(m.get("content") == "again" for m in history)
        assert active == 1


class TestRouterIntegration:
    @pytest.mark.asyncio
    async def test_register_and_route(self):
        router_app = create_router_app(
            RouterConfig(admin_api_key=DEFAULT_ADMIN_API_KEY)
        )
        transport = httpx.ASGITransport(app=router_app)

        async with httpx.AsyncClient(
            transport=transport, base_url="http://router"
        ) as client:
            await client.post(
                "/register",
                json={"addr": "http://proxy1:9100"},
                headers=_AUTH,
            )
            resp = await client.post(
                "/route", json={"session_key": "s1"}, headers=_AUTH
            )
            assert resp.json()["data_proxy_addr"] == "http://proxy1:9100"

            resp2 = await client.post(
                "/route", json={"session_key": "s1"}, headers=_AUTH
            )
            assert resp2.json()["data_proxy_addr"] == "http://proxy1:9100"


class TestToolCallFlow:
    @pytest.mark.asyncio
    async def test_distinct_replies_and_reused_reply_ids_across_turns_stay_separate(
        self,
    ):
        """Message grouping is per reply and scoped to one Worker invocation."""

        class Agent:
            async def run(self, request, *, emitter):
                for message_id in ("reply-1", "reply-2"):
                    call_id = f"{request.message}-{message_id}"
                    await emitter.emit_tool_call(
                        "search", "{}", call_id=call_id, message_id=message_id
                    )
                    await emitter.emit_tool_result("search", call_id, call_id=call_id)
                return AgentResponse()

        worker_transport = httpx.ASGITransport(app=_make_worker_app(Agent))
        proxy_app = create_data_proxy_app(DataProxyConfig(worker_addr="http://worker"))
        patched_post, patched_send = _worker_patches(worker_transport)
        with (
            patch.object(httpx.AsyncClient, "post", patched_post),
            patch.object(httpx.AsyncClient, "send", patched_send),
        ):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=proxy_app), base_url="http://proxy"
            ) as client:
                for message in ("first", "second"):
                    response = await client.post(
                        "/session/s1/turn",
                        json={"message": message, "run_id": "reused"},
                    )
                    assert response.status_code == 200
                history = (await client.get("/session/s1/history")).json()["history"]

        assert [message["role"] for message in history] == [
            "user",
            "assistant",
            "tool",
            "assistant",
            "tool",
        ] * 2
        calls = [
            message["tool_calls"] for message in history if "tool_calls" in message
        ]
        assert all(len(batch) == 1 for batch in calls)
        assert [batch[0]["id"] for batch in calls] == [
            "first-reply-1",
            "first-reply-2",
            "second-reply-1",
            "second-reply-2",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("grouped", [True, False])
    async def test_parallel_calls_preserve_ids_and_explicit_message_boundaries(
        self, grouped
    ):
        """Next-request history preserves IDs, grouping and result arrival order."""

        class Agent:
            async def run(self, request, *, emitter):
                if request.message == "inspect":
                    return AgentResponse(metadata={"history": request.history})
                for call_id in ("a", "b"):
                    await emitter.emit_tool_call(
                        "search",
                        json.dumps({"q": call_id}),
                        call_id=call_id,
                        message_id="reply-1" if grouped else None,
                    )
                for call_id in ("b", "a"):
                    await emitter.emit_tool_result(
                        "search", f"result-{call_id}", call_id=call_id
                    )
                return AgentResponse(summary="done")

        worker_transport = httpx.ASGITransport(app=_make_worker_app(Agent))
        proxy_app = create_data_proxy_app(DataProxyConfig(worker_addr="http://worker"))
        patched_post, patched_send = _worker_patches(worker_transport)
        with (
            patch.object(httpx.AsyncClient, "post", patched_post),
            patch.object(httpx.AsyncClient, "send", patched_send),
        ):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=proxy_app), base_url="http://proxy"
            ) as client:
                response = await client.post("/session/s1/turn", json={"message": "go"})
                assert response.status_code == 200
                events = response.json()["events"]
                assert [event["call_id"] for event in events] == ["a", "b", "b", "a"]
                stored = (await client.get("/session/s1/history")).json()["history"]
                response = await client.post(
                    "/session/s1/turn", json={"message": "inspect"}
                )
                assert response.status_code == 200
                assert response.json()["metadata"]["history"] == stored

        calls = [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "search", "arguments": json.dumps({"q": call_id})},
            }
            for call_id in ("a", "b")
        ]
        assistant_messages = [
            {"role": "assistant", "content": None, "tool_calls": batch}
            for batch in ([calls] if grouped else [[call] for call in calls])
        ]
        assert stored == [
            {"role": "user", "content": "go"},
            *assistant_messages,
            {"role": "tool", "tool_call_id": "b", "content": "result-b"},
            {"role": "tool", "tool_call_id": "a", "content": "result-a"},
            {"role": "assistant", "content": "done"},
        ]

    @pytest.mark.asyncio
    async def test_ambiguous_results_leave_history_unchanged_without_retry(self):
        """A bad structured turn cannot append even its user message or rerun tools."""
        runs = []

        class Agent:
            async def run(self, request, *, emitter):
                runs.append(request.message)
                if request.message == "invalid":
                    await emitter.emit_tool_call("search", '{"q":"a"}')
                    await emitter.emit_tool_call("search", '{"q":"b"}')
                    await emitter.emit_tool_result("search", "ambiguous")
                return AgentResponse(
                    summary="done", metadata={"history": request.history}
                )

        worker_transport = httpx.ASGITransport(app=_make_worker_app(Agent))
        proxy_app = create_data_proxy_app(DataProxyConfig(worker_addr="http://worker"))
        patched_post, patched_send = _worker_patches(worker_transport)
        with (
            patch.object(httpx.AsyncClient, "post", patched_post),
            patch.object(httpx.AsyncClient, "send", patched_send),
        ):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=proxy_app), base_url="http://proxy"
            ) as client:
                response = await client.post(
                    "/session/s1/turn", json={"message": "valid"}
                )
                assert response.status_code == 200
                before = (await client.get("/session/s1/history")).json()["history"]
                response = await client.post(
                    "/session/s1/turn", json={"message": "invalid"}
                )
                assert response.status_code == 500
                assert response.json()["error"]["type"] == "ValueError"
                after = (await client.get("/session/s1/history")).json()["history"]
                assert after == before
                response = await client.post(
                    "/session/s1/turn", json={"message": "next"}
                )
                assert response.status_code == 200
                assert response.json()["metadata"]["history"] == before
        assert runs == ["valid", "invalid", "next"]

    @pytest.mark.asyncio
    async def test_tool_events_through_proxy(self):
        worker_app = _make_worker_app(_ToolAgent)
        worker_transport = httpx.ASGITransport(app=worker_app)
        proxy_app = create_data_proxy_app(DataProxyConfig(worker_addr="http://worker"))
        patched_post, patched_send = _worker_patches(worker_transport)
        proxy_transport = httpx.ASGITransport(app=proxy_app)

        with (
            patch.object(httpx.AsyncClient, "post", patched_post),
            patch.object(httpx.AsyncClient, "send", patched_send),
        ):
            async with httpx.AsyncClient(
                transport=proxy_transport, base_url="http://proxy"
            ) as proxy_client:
                resp = await proxy_client.post(
                    "/session/s1/turn",
                    json={"message": "lookup 123", "run_id": "r1"},
                )
                data = resp.json()
                assert data["summary"] == "Lookup complete"
                events = data["events"]
                types = {e["type"] for e in events}
                assert "tool_call" in types
                assert "tool_result" in types

                # History should include tool call records
                h = await proxy_client.get("/session/s1/history")
                history = h.json()["history"]
                tool_msgs = [m for m in history if m.get("role") == "tool"]
                assert len(tool_msgs) > 0
                assert "tool_call_id" in tool_msgs[0]
                assert events[0]["call_id"] == events[1]["call_id"]
                assert history[1]["tool_calls"][0]["id"] == events[0]["call_id"]
                assert tool_msgs[0]["tool_call_id"] == events[0]["call_id"]


class TestArealInference:
    """Self-evolution (decoupled from the training side): the **caller** mints
    its own per-session ``sk-sess-*`` and passes it on the turn body as
    ``session_api_key``.  The DataProxy never contacts ``/rl/start_session`` —
    it caches the routing handle on the session and injects ``areal_inference``
    into the worker request metadata.  A multi-turn session may send the fields
    on the first turn and omit them afterwards.  Without the flag the worker
    metadata stays clean.
    """

    @staticmethod
    def _patched_send(worker_bodies, *, stream=False):
        original_send = httpx.AsyncClient.send

        async def patched_send(self, request, **kwargs):
            if str(request.url).endswith("/run"):
                worker_bodies.append(json.loads(request.content))
                if stream:

                    async def _s():
                        yield b"data: ok\n\n"

                    return httpx.Response(
                        200,
                        headers={
                            "content-type": "text/event-stream",
                            PASSTHROUGH_HEADER: "1",
                        },
                        content=_s(),
                        request=request,
                    )
                return httpx.Response(
                    200,
                    json={"summary": "ok", "events": [], "metadata": {}},
                    request=request,
                )
            return await original_send(self, request, **kwargs)

        return patched_send

    @pytest.mark.asyncio
    async def test_turn_caches_inference_routing_once(self):
        proxy_app = create_data_proxy_app(DataProxyConfig(worker_addr="http://worker"))
        worker_bodies: list[dict] = []
        proxy_transport = httpx.ASGITransport(app=proxy_app)

        with patch.object(httpx.AsyncClient, "send", self._patched_send(worker_bodies)):
            async with httpx.AsyncClient(
                transport=proxy_transport, base_url="http://proxy"
            ) as client:
                turn_body = {
                    "message": "hi",
                    "run_id": "r1",
                    "inf_base_url": "http://inf-gateway",
                    "session_api_key": "sk-sess-xyz",
                    "inf_model": "Qwen",
                }
                r1 = await client.post("/session/s1/turn", json=turn_body)
                assert r1.status_code == 200
                # The second turn omits the inference fields; the proxy reuses
                # the handle cached on the session.
                r2 = await client.post(
                    "/session/s1/turn", json={"message": "again", "run_id": "r2"}
                )
                assert r2.status_code == 200

        # The worker received the inference routing handle on both turns.
        assert len(worker_bodies) == 2
        for body in worker_bodies:
            inf = body["metadata"]["areal_inference"]
            assert inf["base_url"] == "http://inf-gateway"
            assert inf["api_key"] == "sk-sess-xyz"
            assert inf["model"] == "Qwen"

        # The Agent Service never surfaces a training-side session id back.
        assert "areal_inference" not in r2.json().get("metadata", {})

    @pytest.mark.asyncio
    async def test_turn_without_inference_fields_skips_inference(self):
        proxy_app = create_data_proxy_app(DataProxyConfig(worker_addr="http://worker"))
        worker_bodies: list[dict] = []
        proxy_transport = httpx.ASGITransport(app=proxy_app)

        with patch.object(httpx.AsyncClient, "send", self._patched_send(worker_bodies)):
            async with httpx.AsyncClient(
                transport=proxy_transport, base_url="http://proxy"
            ) as client:
                r = await client.post(
                    "/session/s2/turn", json={"message": "hi", "run_id": "r1"}
                )
                assert r.status_code == 200

        assert len(worker_bodies) == 1
        assert "areal_inference" not in worker_bodies[0]["metadata"]

    @pytest.mark.asyncio
    async def test_turn_requires_both_inference_fields(self):
        proxy_app = create_data_proxy_app(DataProxyConfig(worker_addr="http://worker"))
        worker_bodies: list[dict] = []
        proxy_transport = httpx.ASGITransport(app=proxy_app)

        with patch.object(httpx.AsyncClient, "send", self._patched_send(worker_bodies)):
            async with httpx.AsyncClient(
                transport=proxy_transport, base_url="http://proxy"
            ) as client:
                # inf_base_url present but session_api_key missing → 400 before
                # any worker call (the pair is required once either is sent).
                r = await client.post(
                    "/session/s3/turn",
                    json={"message": "hi", "inf_base_url": "http://inf-gateway"},
                )
                assert r.status_code == 400

        assert worker_bodies == []

    @pytest.mark.asyncio
    async def test_stream_turn_injects_inference(self):
        """The same routing injection applies to the raw-passthrough channel:
        when the worker returns a stream, the proxy still injects
        ``areal_inference`` into the worker request and relays the body."""
        proxy_app = create_data_proxy_app(DataProxyConfig(worker_addr="http://worker"))
        worker_bodies: list[dict] = []
        proxy_transport = httpx.ASGITransport(app=proxy_app)

        with patch.object(
            httpx.AsyncClient, "send", self._patched_send(worker_bodies, stream=True)
        ):
            async with httpx.AsyncClient(
                transport=proxy_transport, base_url="http://proxy"
            ) as client:
                r = await client.post(
                    "/session/s1/turn",
                    json={
                        "message": "hi",
                        "run_id": "r1",
                        "inf_base_url": "http://inf-gateway",
                        "session_api_key": "sk-sess-xyz",
                        "inf_model": "Qwen",
                    },
                )
                assert r.status_code == 200
                assert r.text == "data: ok\n\n"

        assert len(worker_bodies) == 1
        inf = worker_bodies[0]["metadata"]["areal_inference"]
        assert inf["base_url"] == "http://inf-gateway"
        assert inf["api_key"] == "sk-sess-xyz"
        assert inf["model"] == "Qwen"


class TestWorkerRunStream:
    """The single ``/run`` endpoint relays an agent's :class:`StreamResponse`
    verbatim (tagged with the passthrough marker header so the DataProxy relays
    rather than parses), and serialises an :class:`AgentResponse` to JSON
    otherwise."""

    @pytest.mark.asyncio
    async def test_run_relays_stream_verbatim_with_metadata(self):
        worker_app = _make_worker_app(_StreamAgent)
        worker_transport = httpx.ASGITransport(app=worker_app)

        async with httpx.AsyncClient(
            transport=worker_transport, base_url="http://worker"
        ) as client:
            async with client.stream(
                "POST",
                "/run",
                json={
                    "message": "hi",
                    "session_key": "s1",
                    "run_id": "r1",
                    "history": [],
                    "metadata": {"chat_request": {"model": "m", "stream": True}},
                },
            ) as resp:
                assert resp.status_code == 200
                assert resp.headers["content-type"].startswith("text/event-stream")
                # The worker tags raw-passthrough turns for the DataProxy.
                assert resp.headers.get(PASSTHROUGH_HEADER) == "1"
                body = b""
                async for chunk in resp.aiter_bytes():
                    body += chunk

        text = body.decode()
        assert "data: msg=hi\n\n" in text
        assert 'data: chat_request={"model": "m", "stream": true}\n\n' in text
        assert text.endswith("data: [DONE]\n\n")

    @pytest.mark.asyncio
    async def test_run_returns_json_for_structured_response(self):
        worker_app = _make_worker_app(_StreamAgent)
        worker_transport = httpx.ASGITransport(app=worker_app)

        async with httpx.AsyncClient(
            transport=worker_transport, base_url="http://worker"
        ) as client:
            resp = await client.post(
                "/run",
                json={"message": "hi", "session_key": "s1", "run_id": "r1"},
            )
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("application/json")
            # No marker on a structured turn → the DataProxy parses it.
            assert PASSTHROUGH_HEADER not in resp.headers
            assert resp.json()["summary"] == "structured"


class TestGatewayToolEvents:
    def test_websocket_forwards_tool_call_id(self):
        """The Gateway must pass event IDs into the WebSocket frame builder."""

        async def post(self, url, **kwargs):
            if str(url).endswith("/route"):
                data = {"data_proxy_addr": "http://proxy"}
            else:
                assert str(url).endswith("/turn")
                data = {
                    "summary": "done",
                    "events": [
                        {
                            "type": "tool_call",
                            "name": "search",
                            "args": "{}",
                            "call_id": "sdk-a",
                        }
                    ],
                }
            return httpx.Response(200, json=data, request=httpx.Request("POST", url))

        app = create_gateway_app(GatewayConfig(router_addr="http://router"))
        with patch.object(httpx.AsyncClient, "post", post), TestClient(app) as client:
            with client.websocket_connect(f"/ws?token={DEFAULT_ADMIN_API_KEY}") as ws:
                ws.send_json(
                    {
                        "type": "req",
                        "id": "r1",
                        "method": "agent",
                        "params": {"sessionKey": "s1", "message": "go"},
                    }
                )
                assert ws.receive_json()["payload"]["status"] == "accepted"
                event = ws.receive_json()
                assert event["payload"]["toolCall"] == {
                    "name": "search",
                    "args": "{}",
                    "callId": "sdk-a",
                }
                assert ws.receive_json()["payload"]["status"] == "complete"


class TestGatewayHealth:
    @pytest.mark.asyncio
    async def test_health(self):
        app = create_gateway_app(GatewayConfig(router_addr="http://fake-router"))
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://gw"
        ) as client:
            resp = await client.get("/health")
            assert resp.status_code == 200
            assert resp.json()["status"] == "ok"


class TestGatewayCloseSession:
    """The gateway's ``POST /sessions/close`` (session_key in the body) resolves
    the owning DataProxy via the Router and forwards the close, mirroring the
    internal ``/session/{key}/close`` endpoint shape."""

    @staticmethod
    def _patched_post(calls):
        original_post = httpx.AsyncClient.post

        async def patched_post(self, url, **kwargs):
            url = str(url)
            if url.endswith("/route"):
                return httpx.Response(
                    200,
                    json={"data_proxy_addr": "http://proxy1"},
                    request=httpx.Request("POST", url),
                )
            if url.startswith("http://proxy1") and url.endswith("/close"):
                calls.append(url)
                return httpx.Response(
                    200, json={"status": "ok"}, request=httpx.Request("POST", url)
                )
            return await original_post(self, url, **kwargs)

        return patched_post

    @pytest.mark.asyncio
    async def test_close_forwards_to_data_proxy(self):
        app = create_gateway_app(GatewayConfig(router_addr="http://fake-router"))
        transport = httpx.ASGITransport(app=app)
        calls: list[str] = []

        with patch.object(httpx.AsyncClient, "post", self._patched_post(calls)):
            async with httpx.AsyncClient(
                transport=transport, base_url="http://gw"
            ) as client:
                resp = await client.post(
                    "/sessions/close", json={"session_key": "s1"}, headers=_AUTH
                )
                assert resp.status_code == 200
                assert resp.json()["status"] == "ok"

        assert calls == ["http://proxy1/session/s1/close"]

    @pytest.mark.asyncio
    async def test_close_requires_session_key(self):
        app = create_gateway_app(GatewayConfig(router_addr="http://fake-router"))
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://gw"
        ) as client:
            resp = await client.post("/sessions/close", json={}, headers=_AUTH)
            assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_close_requires_admin_key(self):
        app = create_gateway_app(GatewayConfig(router_addr="http://fake-router"))
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://gw"
        ) as client:
            resp = await client.post("/sessions/close", json={"session_key": "s1"})
            assert resp.status_code in (401, 422)


class TestBridgeExtractMessage:
    def test_text_message(self):
        items = [
            {
                "type": "message",
                "content": [{"type": "input_text", "text": "Hello"}],
            }
        ]
        assert OpenResponsesBridge._extract_message(items, "") == "Hello"

    def test_string_content(self):
        items = [{"type": "message", "content": "Simple"}]
        assert OpenResponsesBridge._extract_message(items, "") == "Simple"

    def test_instructions_prepended(self):
        items = [{"type": "message", "content": "Hi"}]
        result = OpenResponsesBridge._extract_message(items, "Be helpful")
        assert result.startswith("Be helpful")
        assert "Hi" in result

    def test_function_call_output(self):
        items = [{"type": "function_call_output", "output": "42"}]
        result = OpenResponsesBridge._extract_message(items, "")
        assert "[tool result] 42" in result


class TestBridgeDeriveSessionKey:
    def test_with_user(self):
        key = OpenResponsesBridge._derive_session_key("user1", "model1")
        assert key == "agent:model1:user1"

    def test_without_user_is_unique(self):
        k1 = OpenResponsesBridge._derive_session_key("", "m")
        k2 = OpenResponsesBridge._derive_session_key("", "m")
        assert k1 != k2
        assert k1.startswith("agent:m:")

    def test_default_model(self):
        key = OpenResponsesBridge._derive_session_key("u1", "")
        assert key == "agent:default:u1"


class TestChatBridgeResolveSessionKey:
    """``ChatCompletionsBridge`` requires an explicit session key: the
    ``X-AReaL-Session-Key`` header wins, else it is derived from the OpenAI
    ``user`` field; with neither, the resolver returns ``None`` so the request
    is rejected with ``400`` instead of being minted a random key."""

    @staticmethod
    def _request(header: str | None):
        """Minimal stand-in for a Starlette ``Request`` exposing ``headers.get``."""

        class _Headers(dict):
            def get(self, key, default=None):
                return super().get(key, default)

        class _Req:
            def __init__(self, key):
                self.headers = _Headers({SESSION_KEY_HEADER: key} if key else {})

        return _Req(header)

    def test_explicit_header_wins(self):
        req = self._request("sess-1")
        key = ChatCompletionsBridge._resolve_session_key(
            req, {"user": "u1", "model": "m"}
        )
        assert key == "sess-1"

    def test_derived_from_user(self):
        req = self._request(None)
        key = ChatCompletionsBridge._resolve_session_key(
            req, {"user": "u1", "model": "m"}
        )
        assert key == "chat:m:u1"

    def test_user_default_model(self):
        req = self._request(None)
        key = ChatCompletionsBridge._resolve_session_key(req, {"user": "u1"})
        assert key == "chat:default:u1"

    def test_neither_returns_none(self):
        req = self._request(None)
        key = ChatCompletionsBridge._resolve_session_key(req, {"model": "m"})
        assert key is None


class TestBridgeBuildOutputItems:
    """The bridge translates a structured turn result into OpenAI Responses
    output items: a non-empty summary → assistant ``message``; each
    ``tool_call`` event → a ``function_call`` item."""

    def test_summary_becomes_message_item(self):
        items = OpenResponsesBridge._build_output_items({"summary": "hello"})
        assert items == [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hello"}],
            }
        ]

    def test_tool_call_events_become_function_calls(self):
        result = {
            "summary": "",
            "events": [
                {"type": "tool_call", "name": "lookup", "args": '{"id": "1"}'},
                {"type": "tool_result", "name": "lookup", "result": "ok"},
                {"type": "delta", "text": "ignored"},
            ],
        }
        items = OpenResponsesBridge._build_output_items(result)
        assert items == [
            {"type": "function_call", "name": "lookup", "arguments": '{"id": "1"}'}
        ]

    def test_empty_result_yields_no_items(self):
        assert OpenResponsesBridge._build_output_items({}) == []

    @pytest.mark.asyncio
    async def test_call_id_preserved_in_output_and_sse(self):
        """Both public response modes retain the normalized tool call ID."""
        items = OpenResponsesBridge._build_output_items(
            {
                "events": [
                    {
                        "type": "tool_call",
                        "name": "search",
                        "args": "{}",
                        "call_id": "sdk-a",
                    }
                ]
            }
        )
        assert items[0]["call_id"] == "sdk-a"
        raw = b"".join(
            [
                chunk
                async for chunk in OpenResponsesBridge._responses_sse(
                    "r", "model", items, {}
                )
            ]
        )
        assert _parse_sse(raw)[-1]["response"]["output"][0]["call_id"] == "sdk-a"


def _parse_sse(raw: bytes) -> list[dict]:
    events = []
    for block in raw.decode().split("\n\n"):
        block = block.strip()
        if block.startswith("data: "):
            events.append(json.loads(block[len("data: ") :]))
    return events


class TestBridgeResponsesSSE:
    """``/v1/responses`` streaming (A): the bridge re-encodes the collected
    structured output into an OpenAI Responses-format SSE event stream
    (``response.created`` → ``output_text`` deltas → ``response.completed``)."""

    @pytest.mark.asyncio
    async def test_sse_reencodes_collected_output(self):
        output_items = OpenResponsesBridge._build_output_items({"summary": "hi there"})
        raw = b""
        async for chunk in OpenResponsesBridge._responses_sse(
            "resp-1", "GLM-5", output_items, {"k": "v"}
        ):
            raw += chunk
        events = _parse_sse(raw)

        types = [e["type"] for e in events]
        assert types[0] == "response.created"
        assert "response.output_text.delta" in types
        assert "response.output_text.done" in types
        assert types[-1] == "response.completed"

        delta = next(e for e in events if e["type"] == "response.output_text.delta")
        assert delta["delta"] == "hi there"

        completed = events[-1]["response"]
        assert completed["status"] == "completed"
        assert completed["model"] == "GLM-5"
        assert completed["output"] == output_items
        assert completed["metadata"] == {"k": "v"}

    @pytest.mark.asyncio
    async def test_sse_without_message_still_completes(self):
        # Tool-call-only output (no assistant message) emits no text deltas but
        # still brackets the stream with created/completed.
        output_items = OpenResponsesBridge._build_output_items(
            {"events": [{"type": "tool_call", "name": "f", "args": "{}"}]}
        )
        raw = b""
        async for chunk in OpenResponsesBridge._responses_sse(
            "resp-2", "GLM-5", output_items, {}
        ):
            raw += chunk
        events = _parse_sse(raw)
        types = [e["type"] for e in events]
        assert types == ["response.created", "response.completed"]
        assert events[-1]["response"]["output"] == output_items


class TestBridgeStreamingEndToEnd:
    """``handle_request`` with ``stream=True`` runs a structured collect turn,
    then returns a ``text/event-stream`` re-encoding it (A), echoing the
    resolved session key on the response header."""

    @staticmethod
    def _patched_post(turn_result):
        original_post = httpx.AsyncClient.post

        async def patched_post(self, url, **kwargs):
            url = str(url)
            if url.endswith("/route"):
                return httpx.Response(
                    200,
                    json={"data_proxy_addr": "http://proxy1"},
                    request=httpx.Request("POST", url),
                )
            if url.endswith("/turn"):
                return httpx.Response(
                    200, json=turn_result, request=httpx.Request("POST", url)
                )
            return await original_post(self, url, **kwargs)

        return patched_post

    @pytest.mark.asyncio
    async def test_stream_response_is_sse(self):
        from fastapi import FastAPI

        from areal.v2.agent_service.gateway.bridge import (
            mount_bridge,
        )

        bridge = OpenResponsesBridge(router_addr="http://router")
        app = FastAPI()
        mount_bridge(app, bridge)
        turn_result = {"summary": "streamed reply", "events": [], "metadata": {}}

        with patch.object(httpx.AsyncClient, "post", self._patched_post(turn_result)):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://gw"
            ) as client:
                resp = await client.post(
                    "/v1/responses",
                    headers={**_AUTH, "X-AReaL-Session-Key": "sess-1"},
                    json={
                        "model": "GLM-5",
                        "stream": True,
                        "input": [{"type": "message", "content": "hi"}],
                    },
                )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert resp.headers.get("X-AReaL-Session-Key") == "sess-1"
        events = _parse_sse(resp.content)
        types = [e["type"] for e in events]
        assert types[0] == "response.created"
        assert types[-1] == "response.completed"
        delta = next(e for e in events if e["type"] == "response.output_text.delta")
        assert delta["delta"] == "streamed reply"

    @pytest.mark.asyncio
    async def test_non_stream_response_is_json(self):
        from fastapi import FastAPI

        from areal.v2.agent_service.gateway.bridge import (
            mount_bridge,
        )

        bridge = OpenResponsesBridge(router_addr="http://router")
        app = FastAPI()
        mount_bridge(app, bridge)
        turn_result = {"summary": "plain reply", "events": [], "metadata": {}}

        with patch.object(httpx.AsyncClient, "post", self._patched_post(turn_result)):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://gw"
            ) as client:
                resp = await client.post(
                    "/v1/responses",
                    headers={**_AUTH, "X-AReaL-Session-Key": "sess-2"},
                    json={
                        "model": "GLM-5",
                        "input": [{"type": "message", "content": "hi"}],
                    },
                )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/json")
        body = resp.json()
        assert body["object"] == "response"
        assert body["status"] == "completed"
        assert body["output"][0]["content"][0]["text"] == "plain reply"
