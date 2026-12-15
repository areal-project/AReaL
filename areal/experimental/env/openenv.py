# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import importlib
import os
from collections.abc import Callable, Mapping
from contextlib import AsyncExitStack
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

from areal.utils.logging import getLogger

from .rollout import StepResult, StepSession, StepSessionFactory

if TYPE_CHECKING:
    from openenv.core.env_client import EnvClient


logger = getLogger("OpenEnvSession")

_OPENENV_PRESETS: dict[str, dict[str, str]] = {
    "browsergym": {
        "client": "browsergym_env:BrowserGymEnv",
        "action": "browsergym_env.models:BrowserGymAction",
        "action_field": "action_str",
    },
    "echo": {
        "client": "echo_env:EchoEnv",
        "action": "echo_env:CallToolAction",
        "tool_name": "echo_message",
        "action_field": "message",
    },
}


def _import_symbol(path: str) -> Any:
    if ":" in path:
        mod_path, attr_path = path.rsplit(":", 1)
    else:
        mod_path, attr_path = path.rsplit(".", 1)
    obj: Any = importlib.import_module(mod_path)
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    return obj


class OpenEnvSession:
    """Own the async lifecycle of one OpenEnv client."""

    def __init__(self, client: EnvClient):
        self._client = client
        self._stack = AsyncExitStack()

    async def __aenter__(self) -> Self:
        try:
            await self._stack.enter_async_context(self._client)
        except BaseException:
            # The client can start its provider before the handshake completes.
            close_task = asyncio.create_task(self._close_after_failed_entry())
            while True:
                try:
                    await asyncio.shield(close_task)
                    break
                except asyncio.CancelledError:
                    # Keep waiting if the rollout is cancelled again during cleanup.
                    if close_task.done():
                        break
            raise
        return self

    async def _close_after_failed_entry(self) -> None:
        try:
            await self._client.close()
        except Exception:
            logger.warning(
                "Failed to close OpenEnv client after session entry failed",
                exc_info=True,
            )

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self._stack.__aexit__(exc_type, exc, traceback)

    async def aclose(self) -> None:
        await self._stack.aclose()

    async def reset(self, seed: int | None = None, **kwargs: Any) -> Any:
        reset_kwargs = dict(kwargs)
        if seed is not None:
            reset_kwargs["seed"] = seed
        result = await self._client.reset(**reset_kwargs)
        if result.done:
            raise ValueError("OpenEnv reset returned a completed episode")
        return result.observation

    async def step(self, action: Any) -> StepResult:
        result = await self._client.step(action)
        metadata = getattr(result, "metadata", None)
        info = {} if metadata is None else dict(metadata)
        raw_truncated = getattr(result, "truncated", None)
        if raw_truncated is None:
            raw_truncated = info.get("truncated")
        if raw_truncated is not None and not isinstance(raw_truncated, bool):
            raise TypeError(
                f"OpenEnv truncated flag must be a bool, got {type(raw_truncated).__name__}"
            )
        truncated = bool(raw_truncated)
        terminated = bool(result.done) and not truncated
        stop_reason = getattr(result, "stop_reason", None)
        if stop_reason is None:
            stop_reason = info.get("stop_reason")
        return StepResult(
            observation=result.observation,
            reward=result.reward,
            terminated=terminated,
            truncated=truncated,
            stop_reason=stop_reason,
            info=info,
        )


class OpenEnvSessionFactory:
    """Create an OpenEnv client from each task using an application-supplied factory.

    The factory constructs a fresh, unconnected client. OpenEnv remains optional
    for callers using other session factories.
    """

    def __init__(self, client_factory: Callable[[Mapping[str, Any]], EnvClient]):
        self._client_factory = client_factory

    async def acquire(self, task_data: Mapping[str, Any]) -> OpenEnvSession:
        return OpenEnvSession(self._client_factory(task_data))


class _ConfiguredOpenEnvClientFactory:
    """Picklable client factory resolving an OpenEnv client class by import path."""

    def __init__(self, client_path: str, url: str) -> None:
        self.client_path = client_path
        self.url = url

    def __call__(self, _task: Mapping[str, Any]) -> Any:
        client_cls = _import_symbol(self.client_path)
        return client_cls(base_url=self.url)


class _AdaptedActionOpenEnvSession:
    """Wrap an ``OpenEnvSession`` to convert plain string actions into a model."""

    def __init__(
        self,
        inner: StepSession,
        *,
        action_path: str,
        action_field: str,
        tool_name: str | None = None,
    ) -> None:
        self._inner = inner
        self._action_path = action_path
        self._action_field = action_field
        self._tool_name = tool_name

    async def __aenter__(self) -> Self:
        await self._inner.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self._inner.__aexit__(exc_type, exc, traceback)

    async def aclose(self) -> None:
        await self._inner.aclose()

    async def reset(self, seed: int | None = None, **kwargs: Any) -> Any:
        return await self._inner.reset(seed=seed, **kwargs)

    async def step(self, action: Any) -> StepResult:
        if isinstance(action, str):
            action_cls = _import_symbol(self._action_path)
            if self._tool_name is not None:
                action = action_cls(
                    tool_name=self._tool_name,
                    arguments={self._action_field: action},
                )
            else:
                action = action_cls(**{self._action_field: action})
        return await self._inner.step(action)


class _AdaptedActionOpenEnvSessionFactory:
    """Picklable factory wrapping ``OpenEnvSessionFactory`` with action adaptation."""

    def __init__(
        self,
        inner: OpenEnvSessionFactory,
        *,
        action_path: str,
        action_field: str,
        tool_name: str | None = None,
    ) -> None:
        self._inner = inner
        self._action_path = action_path
        self._action_field = action_field
        self._tool_name = tool_name

    async def acquire(self, task_data: Mapping[str, Any]) -> StepSession:
        return _AdaptedActionOpenEnvSession(
            await self._inner.acquire(task_data),
            action_path=self._action_path,
            action_field=self._action_field,
            tool_name=self._tool_name,
        )


def create_openenv_session_factory(
    *,
    env: str | None = None,
    url: str | None = None,
    client: str | None = None,
    action: str | None = None,
    action_field: str = "action_str",
    tool_name: str | None = None,
) -> StepSessionFactory:
    """Build a picklable ``OpenEnvSessionFactory`` from short config parameters.

    Specify either a built-in OpenEnv ``env`` preset (e.g. ``"browsergym"``,
    ``"echo"``) or an explicit ``client`` import path (e.g. ``"pkg.mod:MyEnv"``).
    """
    resolved_url = os.environ.get("OPENENV_BASE_URL") if url is None else url
    if not resolved_url:
        raise ValueError(
            "OpenEnv server URL is required: set `url` in [env_backend] "
            "or export OPENENV_BASE_URL"
        )

    preset = _OPENENV_PRESETS.get(env.strip().lower()) if env else None
    if env and preset is None and client is None:
        supported = ", ".join(sorted(_OPENENV_PRESETS))
        raise ValueError(
            f"Unknown OpenEnv preset {env!r}. Built-in presets: {supported}; "
            "or pass `client = 'pkg.mod:ClientClass'` for a custom OpenEnv environment."
        )

    client_path = client or (preset["client"] if preset is not None else None)
    if not client_path:
        raise ValueError(
            "OpenEnv env_backend requires either `env` (e.g. 'browsergym') "
            "or `client` (e.g. 'pkg.mod:ClientClass')."
        )

    action_path = action or (preset["action"] if preset is not None else None)
    effective_action_field = (
        preset["action_field"]
        if (preset is not None and action is None)
        else action_field
    )
    effective_tool_name = (
        tool_name
        if tool_name is not None
        else (
            preset.get("tool_name") if (preset is not None and action is None) else None
        )
    )

    base_factory = OpenEnvSessionFactory(
        _ConfiguredOpenEnvClientFactory(client_path=client_path, url=resolved_url)
    )
    if action_path:
        return _AdaptedActionOpenEnvSessionFactory(
            base_factory,
            action_path=action_path,
            action_field=effective_action_field,
            tool_name=effective_tool_name,
        )
    return base_factory
