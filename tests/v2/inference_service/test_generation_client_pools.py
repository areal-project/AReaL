# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections import Counter
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from areal.api.cli_args import AgentConfig
from areal.infra.utils.http import get_default_httpx_limits
from areal.v2.inference_service.controller.workflow import (
    InferenceServiceWorkflow,
    _generation_client_rings,
    _generation_clients_for_group,
)


@pytest.mark.parametrize("count", [1, 3, 8, 16])
def test_generation_clients_rotate_across_groups_and_close_with_loop(
    count, monkeypatch
):
    budgets = []
    transport = httpx.AsyncHTTPTransport

    def capture(**kwargs):
        budgets.append(kwargs["limits"])
        return transport(**kwargs)

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", capture)

    async def collect():
        clients = _generation_clients_for_group(
            1, count
        ) + _generation_clients_for_group(count - 1, count)
        assert len(set(clients)) == count
        assert _generation_clients_for_group(count * 2, count) == clients * 2
        with pytest.raises(ValueError, match="sharing an event loop"):
            _generation_clients_for_group(1, count + 1)
        return clients

    first = asyncio.run(collect())
    second = asyncio.run(collect())
    assert set(first).isdisjoint(second)
    assert all(client.is_closed for client in (*first, *second))
    limits = get_default_httpx_limits()
    assert len(budgets) == 2 * count
    for batch in (budgets[:count], budgets[count:]):
        assert sum(b.max_connections for b in batch) == limits.max_connections
        assert (
            sum(b.max_keepalive_connections for b in batch)
            == limits.max_keepalive_connections
        )


def test_generation_pool_config_default():
    assert AgentConfig(agent_cls_path="example.Agent").generation_http_pool_count == 8


def test_maximum_pool_count_preserves_keepalive_budget(monkeypatch):
    limits = get_default_httpx_limits()
    count = min(limits.max_connections, limits.max_keepalive_connections)
    factory = MagicMock(side_effect=lambda **kwargs: MagicMock(aclose=AsyncMock()))
    monkeypatch.setattr(
        "areal.v2.inference_service.controller.workflow.create_httpx_client", factory
    )

    async def check():
        assert len(set(_generation_clients_for_group(count, count))) == count

    asyncio.run(check())
    budgets = [call.kwargs["limits"] for call in factory.call_args_list]
    assert all(b.max_keepalive_connections >= 1 for b in budgets)
    assert sum(b.max_connections for b in budgets) == limits.max_connections
    assert (
        sum(b.max_keepalive_connections for b in budgets)
        == limits.max_keepalive_connections
    )


@pytest.mark.parametrize("invalid", [-1, 0, True, False, 1.5, "8", None, 1025, 4097])
def test_invalid_pool_count_does_not_poison_loop(invalid):
    """All entry points reject invalid counts before creating cached clients."""
    with pytest.raises(ValueError, match="generation_http_pool_count"):
        AgentConfig(agent_cls_path="example.Agent", generation_http_pool_count=invalid)
    with pytest.raises(ValueError, match="generation_http_pool_count"):
        InferenceServiceWorkflow(
            controller=MagicMock(), generation_http_pool_count=invalid
        )

    async def check():
        loop = asyncio.get_running_loop()
        with pytest.raises(ValueError, match="generation_http_pool_count"):
            _generation_clients_for_group(1, invalid)
        assert loop not in _generation_client_rings
        return _generation_clients_for_group(1, 1)[0]

    assert asyncio.run(check()).is_closed


def test_all_clients_are_closed_even_if_one_close_fails(monkeypatch):
    """A close failure must not leave other clients' cleanup pending."""
    clients = [MagicMock(aclose=AsyncMock()) for _ in range(3)]
    clients[0].aclose.side_effect = RuntimeError("close failed")
    factory = MagicMock(side_effect=clients)
    monkeypatch.setattr(
        "areal.v2.inference_service.controller.workflow.create_httpx_client", factory
    )

    async def check():
        _generation_clients_for_group(3, 3)

    asyncio.run(check())
    for client in clients:
        client.aclose.assert_awaited_once()


@pytest.mark.parametrize("serialize", [False, True])
@pytest.mark.parametrize("group_size", [4, 8])
def test_offline_groups_allocate_clients_at_member_start(serialize, group_size):
    """Concurrent first members of serialized groups must use all eight pools."""

    async def check():
        observed = []
        pool_count = 8
        wave_size = pool_count if serialize else pool_count * group_size
        barrier = asyncio.Barrier(wave_size)

        class Agent:
            async def run(self, data, *, http_client, api_key, base_url):
                observed.append((api_key, http_client))
                await asyncio.wait_for(barrier.wait(), timeout=3)
                return 1.0

        workflows = []
        for group in range(pool_count):
            wf = InferenceServiceWorkflow(
                controller=MagicMock(),
                agent=Agent(),
                group_size=group_size,
                serialize_group_samples=serialize,
                generation_http_pool_count=pool_count,
            )
            wf._start_session = AsyncMock(
                return_value=(
                    str(group),
                    [(f"{group}-{i}", f"key-{group}-{i}") for i in range(group_size)],
                )
            )
            wf._set_last_reward = AsyncMock(return_value=None)
            wf._export_interactions = AsyncMock(
                return_value={"trajectory": MagicMock()}
            )
            workflows.append(wf)
        with (
            patch("areal.v2.inference_service.controller.workflow.workflow_context"),
            patch("areal.v2.inference_service.controller.workflow.stats_tracker"),
        ):
            await asyncio.gather(
                *(wf._run_offline(MagicMock(), {}) for wf in workflows)
            )
        assert len(observed) == pool_count * group_size
        assert len({key for key, _ in observed}) == len(observed)
        for offset in range(0, len(observed), wave_size):
            counts = Counter(
                client for _, client in observed[offset : offset + wave_size]
            )
            assert len(counts) == pool_count
            assert set(counts.values()) == {wave_size // pool_count}

    asyncio.run(check())
