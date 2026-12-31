# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import importlib.util

import pytest

import areal.infra.sandbox._client as client_module
from areal.infra.sandbox._client import DaytonaClientManager
from areal.infra.sandbox._sdk import DEFAULT_CONNECTION_POOL_MAXSIZE


class FakeDaytonaConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeAsyncDaytona:
    def __init__(self, config):
        self.config = config
        self.close_calls = 0

    async def close(self):
        self.close_calls += 1


@pytest.fixture(autouse=True)
def reset_daytona_client_manager(monkeypatch):
    DaytonaClientManager._client = None
    DaytonaClientManager._config_overrides = {}
    DaytonaClientManager._atexit_registered = False
    DaytonaClientManager._loop = None
    monkeypatch.setattr(client_module, "AsyncDaytona", FakeAsyncDaytona, raising=False)
    monkeypatch.setattr(
        client_module, "DaytonaConfig", FakeDaytonaConfig, raising=False
    )
    yield
    DaytonaClientManager._client = None
    DaytonaClientManager._config_overrides = {}
    DaytonaClientManager._atexit_registered = False
    DaytonaClientManager._loop = None


@pytest.mark.asyncio
async def test_get_client_returns_singleton():
    first_client = await DaytonaClientManager.get_client()
    second_client = await DaytonaClientManager.get_client()

    assert first_client is second_client
    assert isinstance(first_client, FakeAsyncDaytona)
    assert first_client.config.kwargs == {
        "connection_pool_maxsize": DEFAULT_CONNECTION_POOL_MAXSIZE
    }


def test_get_client_on_new_loop_drops_client_of_closed_loop(monkeypatch):
    async def close(self):
        # What the real client raises once its connections died with their loop.
        raise RuntimeError("Event loop is closed")

    monkeypatch.setattr(FakeAsyncDaytona, "close", close)

    first_client = asyncio.run(DaytonaClientManager.get_client())
    second_client = asyncio.run(DaytonaClientManager.get_client())
    asyncio.run(DaytonaClientManager.close())

    assert second_client is not first_client
    assert DaytonaClientManager._client is None


@pytest.mark.asyncio
async def test_configure_before_first_use_applies_overrides():
    DaytonaClientManager.configure(request_timeout=120, connection_pool_maxsize=64)

    client = await DaytonaClientManager.get_client()

    assert client.config.kwargs == {
        "connection_pool_maxsize": 64,
        "request_timeout": 120,
    }


@pytest.mark.skipif(
    importlib.util.find_spec("daytona") is None, reason="daytona package is required"
)
def test_client_config_kwargs_are_valid_daytona_config_fields():
    from daytona import DaytonaConfig

    DaytonaClientManager.configure(request_timeout=120)

    config = DaytonaConfig(**DaytonaClientManager.client_config_kwargs())

    assert config.connection_pool_maxsize == DEFAULT_CONNECTION_POOL_MAXSIZE
    assert config.request_timeout == 120


@pytest.mark.asyncio
async def test_configure_after_init_raises():
    await DaytonaClientManager.get_client()

    with pytest.raises(RuntimeError, match="already initialized"):
        DaytonaClientManager.configure(request_timeout=120)


@pytest.mark.asyncio
async def test_atexit_registered_on_first_get_client(monkeypatch):
    registrations: list[object] = []
    monkeypatch.setattr(client_module.atexit, "register", registrations.append)

    await DaytonaClientManager.get_client()
    await DaytonaClientManager.get_client()

    assert len(registrations) == 1


@pytest.mark.asyncio
async def test_close_is_idempotent():
    client = await DaytonaClientManager.get_client()

    await DaytonaClientManager.close()
    await DaytonaClientManager.close()

    assert client.close_calls == 1
    assert DaytonaClientManager._client is None
