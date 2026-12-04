# SPDX-License-Identifier: Apache-2.0

import asyncio

import httpx
import pytest

from areal.api.cli_args import AgentConfig
from areal.infra.utils.http import get_default_httpx_limits
from areal.v2.inference_service.controller.workflow import _generation_clients_for_group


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


def test_generation_pool_config_bounds():
    assert AgentConfig(agent_cls_path="example.Agent").generation_http_pool_count == 8
    for invalid in (0, get_default_httpx_limits().max_connections + 1):
        with pytest.raises(ValueError, match="generation_http_pool_count"):
            AgentConfig(
                agent_cls_path="example.Agent", generation_http_pool_count=invalid
            )
