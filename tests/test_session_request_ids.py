# SPDX-License-Identifier: Apache-2.0

"""Request identity and server timing correlation without a running SGLang server."""

import re
from itertools import permutations
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from areal.api.io_struct import ModelRequest, ModelResponse
from areal.infra.controller.rollout_controller import RolloutController
from areal.infra.rpc.serialization import deserialize_value, serialize_value
from areal.utils.session_request_ids import SessionRequestIds


def test_session_request_ids_increment_and_restore_nested_context():
    """Nested sessions allocate logical call indices independently."""
    outer = SessionRequestIds("outer")
    inner = SessionRequestIds("inner")

    assert SessionRequestIds.current() is None
    with outer.activate():
        assert outer.next_call_index() == 1
        with inner.activate():
            assert SessionRequestIds.current() is inner
            assert inner.next_call_index() == 1
        assert SessionRequestIds.current() is outer
        assert outer.next_call_index() == 2
    assert SessionRequestIds.current() is None


def test_physical_request_ids_are_prefix_free():
    ids = SessionRequestIds()
    rids = [ids.request_rid(1, attempt) for attempt in range(1, 21)]
    rids.append(ids.request_rid(1, 1))
    assert all(re.fullmatch(r"[0-9a-f]{32}", rid) for rid in rids)
    assert all(not left.startswith(right) for left, right in permutations(rids, 2))


@pytest.mark.parametrize(("call_index", "attempt"), [(0, 1), (1, 0), (-1, 1), (1, -1)])
def test_physical_request_id_rejects_invalid_indices(call_index, attempt):
    with pytest.raises(ValueError, match="positive"):
        SessionRequestIds().request_rid(call_index, attempt)


def test_session_request_ids_passes_sglang_latency_to_callback():
    ids = SessionRequestIds("sample")
    callback = Mock()
    ids.set_server_timing_callback(callback)
    rid = ids.request_rid(ids.next_call_index(), 1)
    metadata = {"call_index": 1, "attempt": 1, "backend": "worker"}
    ids.record_server_timing(rid, 7.5, 12.0, **metadata)
    callback.assert_called_once_with(rid, 7.5, 12.0, **metadata)

    observed = []
    ids.set_server_timing_callback(
        lambda rid, duration, ended_at: observed.append((rid, duration, ended_at))
    )
    ids.record_server_timing(rid, 7.5, 12.0, **metadata)
    assert observed == [(rid, 7.5, 12.0)]


@pytest.mark.asyncio
async def test_proxy_controller_transfers_session_uuid_across_worker_rpc():
    """The selected worker receives the UUID without changing the caller request."""
    controller = RolloutController.__new__(RolloutController)
    controller._choose_worker = lambda: (SimpleNamespace(id="worker"), 0)
    controller._engine_name = lambda rank: f"rollout-{rank}"
    controller.scheduler = SimpleNamespace(async_call_engine=AsyncMock())
    request = ModelRequest()

    with SessionRequestIds("sample").activate():
        await controller.agenerate(request)

    sent = controller.scheduler.async_call_engine.await_args.kwargs["req"]
    assert sent.metadata["_areal_sglang_session_uuid"] == "sample"
    assert sent.metadata["_areal_sglang_call_index"] == 1
    assert "_areal_sglang_session_uuid" not in request.metadata


@pytest.mark.asyncio
@pytest.mark.parametrize("correlation", [(), (3, 2, "worker")])
async def test_proxy_controller_records_worker_server_latency_once(
    monkeypatch, correlation
):
    """The RPC response returns SGLang latency to the proxy session scope."""
    controller = RolloutController.__new__(RolloutController)
    controller._choose_worker = lambda: (SimpleNamespace(id="worker"), 0)
    controller._engine_name = lambda rank: f"rollout-{rank}"
    rid = SessionRequestIds().request_rid(3, 2)
    monkeypatch.setattr(
        "areal.infra.controller.rollout_controller.time.time", lambda: 111.0
    )
    response = ModelResponse(
        sglang_server_timings=[(rid, 7.0, 100.0, *correlation)],
        sglang_worker_finished_at=101.0,
    )
    controller.scheduler = SimpleNamespace(
        async_call_engine=AsyncMock(
            return_value=deserialize_value(serialize_value(response))
        )
    )
    callback = Mock()
    request_ids = SessionRequestIds("sample")
    request_ids.set_server_timing_callback(callback)

    with request_ids.activate():
        await controller.agenerate(ModelRequest())

    index, attempt, backend = correlation or (None, None, None)
    callback.assert_called_once_with(
        rid, 7.0, 110.0, call_index=index, attempt=attempt, backend=backend
    )
