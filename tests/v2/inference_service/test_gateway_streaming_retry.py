"""Router calls in the gateway retry transient transport errors."""

from __future__ import annotations

import httpx
import pytest

from areal.v2.inference_service.gateway.streaming import (
    RouterUnreachableError,
    get_all_worker_addrs,
    query_router,
    resolve_worker_addr,
)

ROUTER = "http://router:8081"


def _flaky_client(response_json: dict, failures: int, calls: list[str]):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if len(calls) <= failures:
            raise httpx.ReadError("connection reset by peer", request=request)
        return httpx.Response(200, json=response_json)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_query_router_retries_transient_transport_error():
    calls: list[str] = []
    async with _flaky_client({"worker_addr": "http://w:1"}, 1, calls) as c:
        addr = await query_router(ROUTER, "key", "/v1/chat/completions", client=c)
    assert addr == "http://w:1"
    assert calls == ["/route", "/route"]


@pytest.mark.asyncio
async def test_get_all_worker_addrs_retries_transient_transport_error():
    calls: list[str] = []
    async with _flaky_client({"workers": [{"addr": "http://w:1"}]}, 2, calls) as c:
        addrs = await get_all_worker_addrs(ROUTER, "admin", 2.0, client=c)
    assert addrs == ["http://w:1"]
    assert len(calls) == 3


@pytest.mark.asyncio
async def test_resolve_worker_addr_retries_transient_transport_error():
    calls: list[str] = []
    async with _flaky_client({"worker_addr": "http://w:1"}, 1, calls) as c:
        addr = await resolve_worker_addr(ROUTER, "admin", "w0", 2.0, client=c)
    assert addr == "http://w:1"
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_query_router_gives_up_after_retries():
    calls: list[str] = []
    async with _flaky_client({"worker_addr": "http://w:1"}, 100, calls) as c:
        with pytest.raises(RouterUnreachableError):
            await query_router(ROUTER, "key", "/v1/chat/completions", client=c)
    assert len(calls) == 4
