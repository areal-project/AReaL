"""Exercise DPO v2 through the controller and each HTTP routing layer."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import urlsplit

import httpx
import pytest
import torch

from tests.v2.training_service.test_data_proxy_unit import (
    _CapturingSession,
    _make_dispatcher,
)

from areal.infra.rpc.rtensor import RTensor
from areal.trainer.dpo.dpo_engine import DPOControllerV2
from areal.v2.training_service.data_proxy.app import create_app as create_proxy_app
from areal.v2.training_service.data_proxy.config import TrainDataProxyConfig
from areal.v2.training_service.gateway import streaming
from areal.v2.training_service.gateway.app import create_app as create_gateway_app
from areal.v2.training_service.gateway.config import GatewayConfig
from areal.v2.training_service.worker import app as worker_app
from areal.v2.training_service.worker.config import TrainWorkerConfig


@pytest.mark.parametrize(
    ("method", "path", "lengths"),
    [
        ("train_dpo", "/dpo/train", (21, 8, 18, 4, 13, 6, 3, 9)),
        ("evaluate_dpo", "/dpo/evaluate", (21, 8)),
        ("compute_logp", "/dpo/compute_logp", (21, 8, 18, 4, 13, 6, 3, 9)),
    ],
)
def test_dpo_routes_keep_pairs_and_restore_result_order(
    monkeypatch, method, path, lengths
):
    """Run app handlers and real DP dispatch without sockets or GPU engines."""
    seen = []

    def engine_method(batch):
        row_ids = [item["input_ids"][0, 0].item() for item in batch]
        seen.append(row_ids)
        if method == "compute_logp":
            return [torch.tensor([float(row_id)]) for row_id in row_ids]
        return None

    engine = SimpleNamespace(
        context_and_model_parallel_group=None,
        data_parallel_world_size=1,
        **{method: engine_method},
    )
    monkeypatch.setattr(worker_app, "_engine", engine)
    monkeypatch.setattr(worker_app, "_node_addr", worker_app._node_addr)
    monkeypatch.setattr(worker_app, "_submit_to_engine_thread", lambda _, fn: fn())
    monkeypatch.setattr(
        worker_app, "current_platform", SimpleNamespace(current_device=lambda: "cpu")
    )
    # Avoid external shard storage; all handlers still serialize results.
    monkeypatch.setattr(RTensor, "remotize", lambda value, **_: value)
    worker = worker_app.create_app(
        TrainWorkerConfig(host="localhost", port=19001, admin_api_key="test-admin")
    ).test_client()

    def post_worker(url, body, _headers):
        response = worker.post(
            urlsplit(url).path, data=body, content_type="application/json"
        )
        assert response.status_code == 200, response.get_data(as_text=True)
        return response.data

    session = _CapturingSession(post_handler=post_worker)
    dispatcher = _make_dispatcher(
        dp_size=2, dp_heads=[0, 1], dp_ranks=[0, 1], session=session
    )
    proxy = create_proxy_app(
        TrainDataProxyConfig(
            host="localhost",
            port=18082,
            worker_addrs=[worker.addr for worker in dispatcher._topology.workers],
            admin_api_key="test-admin",
        )
    )
    proxy.state.dispatcher = dispatcher

    async def post_proxy(url, body, headers, _timeout, **_):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy)
        ) as client:
            return await client.post(url, content=body, headers=headers)

    gateway = create_gateway_app(
        GatewayConfig(
            host="localhost",
            port=18080,
            router_addr="http://router",
            admin_api_key="test-admin",
        )
    )
    gateway.state.router_client = None
    gateway.state.upstream_client = None
    monkeypatch.setattr(
        streaming, "query_router", AsyncMock(return_value="http://proxy")
    )
    monkeypatch.setattr(streaming, "forward_request", post_proxy)

    async def post_gateway(url, payload, headers):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway)
        ) as client:
            return await client.post(url, json=payload, headers=headers)

    def post_controller(url, *, json, headers, timeout):
        assert urlsplit(url).path == path
        return asyncio.run(post_gateway(url, json, headers))

    monkeypatch.setattr("requests.post", post_controller)
    controller = DPOControllerV2.__new__(DPOControllerV2)
    controller._init_future = None
    controller._gateway_addr = "http://gateway"
    controller.api_key = "test-session"
    controller.config = SimpleNamespace(request_timeout=5)
    batch = [
        {
            "input_ids": torch.full((1, length), i),
            "attention_mask": torch.ones((1, length), dtype=torch.bool),
        }
        for i, length in enumerate(lengths, 1)
    ]

    result = getattr(controller, method)(batch)

    assert len(seen) == 2
    assert all(not call["kwargs"] for call in session.captured_payloads)
    if method == "evaluate_dpo":
        assert sorted(seen) == [[0, 0], [1, 2]]
    else:
        pairs = []
        for shard in seen:
            assert len(shard) % 2 == 0
            pairs.extend(zip(shard[::2], shard[1::2]))
        assert sorted(pairs) == [(1, 2), (3, 4), (5, 6), (7, 8)]
    if method == "compute_logp":
        assert [value.item() for value in result] == list(range(1, len(batch) + 1))
    else:
        assert result is None
