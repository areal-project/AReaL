from __future__ import annotations

import re
import subprocess
from types import SimpleNamespace
from unittest import mock

import pytest

from tests.test_remote_inf_engine_r3 import (
    _make_engine,
    _make_request,
    _make_sglang_response,
)

from areal.api.cli_args import InferenceEngineConfig
from areal.infra import remote_inf_engine
from areal.infra.remote_inf_engine import RemoteInfEngine
from areal.utils.session_request_ids import SessionRequestIds
from areal.v2.inference_service.router.backend import LeaseResponse


def test_wait_for_server_dead_process_raises_runtime_error_with_returncode():
    # Arrange
    config = InferenceEngineConfig(setup_timeout=5.0)
    engine = RemoteInfEngine(config, backend=mock.Mock())
    process = mock.Mock(spec=subprocess.Popen)
    process.pid = 4242
    process.poll.return_value = 7
    process.returncode = 7

    # Act / Assert
    with pytest.raises(RuntimeError, match="exited with code 7") as exc_info:
        engine._wait_for_server("localhost:30000", process=process)
    assert "pid=4242" in str(exc_info.value)


@pytest.mark.parametrize(
    ("backend", "server_args", "expected"),
    [
        ("vllm:d1", {"max_model_len": 64}, 64),
        ("sglang:d1", {"context_length": 128}, 128),
    ],
)
def test_local_server_context_limit(backend, server_args, expected, monkeypatch):
    engine = RemoteInfEngine(
        InferenceEngineConfig(backend=backend), backend=mock.Mock()
    )
    monkeypatch.setattr(remote_inf_engine, "gethostip", lambda: "127.0.0.1")
    monkeypatch.setattr(remote_inf_engine, "find_free_ports", lambda n: [30000])
    monkeypatch.setattr(engine, "_wait_for_server", mock.Mock())

    engine.launch_server(server_args)

    assert engine.config.effective_context_length == expected


@pytest.mark.parametrize(
    "failure", [TimeoutError("timed out"), RuntimeError("process died")]
)
def test_launch_server_shuts_down_the_server_on_any_launch_failure(failure):
    # Arrange
    config = InferenceEngineConfig(setup_timeout=5.0)
    backend = mock.Mock()
    backend.launch_server.return_value = mock.Mock(spec=subprocess.Popen)
    engine = RemoteInfEngine(config, backend=backend)

    # Act / Assert
    with (
        mock.patch.object(engine, "_wait_for_server", side_effect=failure),
        mock.patch.object(engine, "_shutdown_one_server") as shutdown,
        mock.patch(
            "areal.infra.remote_inf_engine.find_free_ports", return_value=[30000]
        ),
        mock.patch("areal.infra.remote_inf_engine.gethostip", return_value="127.0.0.1"),
        pytest.raises(type(failure)),
    ):
        engine.launch_server({})

    shutdown.assert_called_once()
    assert engine.local_server_processes == []


@pytest.mark.asyncio
@pytest.mark.parametrize("routed", [False, True])
async def test_agenerate_correlates_only_issued_physical_sends(monkeypatch, routed):
    """Check request correlation and routing headers across physical sends."""
    engine = _make_engine(return_routed_experts=False)
    ids = SessionRequestIds()
    callback = mock.Mock()
    ids.set_server_timing_callback(callback)
    dispatch_log = mock.Mock()
    monkeypatch.setattr(remote_inf_engine.logger, "debug", dispatch_log)
    sends = []

    def send(url, *, json, timeout, headers=None):
        rid = json["rid"]
        sends.append((rid, url, headers))
        if not routed and len(sends) == 1:
            raise TimeoutError()
        index = len(sends) if routed else len(sends) - 1
        result = _make_sglang_response([(-0.5, 10)], "stop" if index == 4 else "abort")
        # Neither a prefix, an extended RID, nor the old textual format is a match.
        result["meta_info"].update(
            id=[rid[:16], rid + "0", f"{ids.session_uuid}:1.3", rid][index - 1],
            e2e_latency=0.5,
        )
        response = mock.MagicMock(status=200, content_type="application/json")
        response.json = mock.AsyncMock(return_value=result)
        context = mock.MagicMock()
        context.__aenter__.return_value = response
        return context

    session = mock.Mock()
    session.post.side_effect = send
    session.request.side_effect = lambda method, *args, **kwargs: send(*args, **kwargs)
    monkeypatch.setattr(
        remote_inf_engine.workflow_context,
        "get_aiohttp_session",
        mock.AsyncMock(return_value=session),
    )

    async def execute(session, session_id, generate):
        attempt = len(sends) + 1
        result, _ = await generate(
            LeaseResponse(
                lease_id=f"{attempt:032x}",
                backend_id=f"backend-{attempt}",
                backend_addr=f"lease-{attempt}",
                weight_version=0,
            )
        )
        return result, 0

    if routed:
        engine.route_client = SimpleNamespace(execute=execute)
    with ids.activate():
        response = await engine.agenerate(_make_request())

    assert len(sends) == (4 if routed else 5)
    assert len({rid for rid, _, _ in sends}) == len(sends)
    for attempt, (rid, url, headers) in enumerate(sends, 1):
        assert re.fullmatch(r"[0-9a-f]{32}", rid)
        backend = f"lease-{attempt}" if routed else engine.addresses[0]
        assert url == f"http://{backend}/generate"
        expected_headers = (
            {"X-AReaL-Route-Lease": f"{attempt:032x}"} if routed else None
        )
        assert headers == expected_headers
        assert any(
            args[1:] == (rid, ids.session_uuid, 1, attempt, backend)
            for args, _ in dispatch_log.call_args_list
        )
    (timing,) = response.sglang_server_timings
    rid, latency, at, index, attempt, backend = timing
    assert (rid, latency, index, attempt, backend) == (
        sends[-1][0],
        0.5,
        1,
        len(sends),
        "lease-4" if routed else engine.addresses[0],
    )
    callback.assert_called_once_with(
        rid, latency, at, call_index=index, attempt=attempt, backend=backend
    )
