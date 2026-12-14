# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from contextlib import AsyncExitStack
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

from areal.utils.logging import getLogger

from .rollout import StepResult

if TYPE_CHECKING:
    from openenv.core.env_client import EnvClient


logger = getLogger("OpenEnvSession")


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

    async def reset(self, seed: int | None = None) -> Any:
        result = await self._client.reset(**({} if seed is None else {"seed": seed}))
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
