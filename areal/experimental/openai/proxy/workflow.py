# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import atexit
import inspect
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING, Any

import aiohttp

from areal.api import RolloutWorkflow
from areal.infra import workflow_context
from areal.utils import logging
from areal.utils.perf_tracer import session_context, trace_session
from areal.workflow.reward_metrics import log_reward_metrics

from .client_session import OpenAIProxyClient, post_json
from .server import (
    DEFAULT_ADMIN_API_KEY,
    GRANT_CAPACITY_PATHNAME,
    RL_END_PROCESSOR_CACHE_GROUP_PATHNAME,
    ProcessorCacheGroupRequest,
)
from .tensor_reference import SharedTensorResolver

if TYPE_CHECKING:
    from ..client import TRolloutEngine
    from ..types import InteractionWithTokenLogpReward
    from .proxy_gateway import CompletedSessionInfo

logger = logging.getLogger("OpenAIProxyWorkflow")


# Lazy-initialized process pool for running agent tasks
_executor: ProcessPoolExecutor | None = None
_executor_lock = threading.Lock()
_executor_max_workers: int | None = None


def _log_interaction_reward_metrics(
    interactions: dict[str, InteractionWithTokenLogpReward],
    task_data: dict[str, Any],
) -> None:
    if not interactions:
        return
    last_reward = next(reversed(interactions.values())).reward
    if last_reward is not None:
        log_reward_metrics(last_reward, task_data, n_seqs=len(interactions))


def _get_executor(max_workers: int = 4) -> ProcessPoolExecutor:
    """Get or create the shared process pool executor.

    Parameters
    ----------
    max_workers : int
        Maximum number of worker processes for the pool. Only used when
        creating a new executor. If an executor already exists, this
        parameter is ignored.
    """
    global _executor, _executor_max_workers
    if _executor is None:
        with _executor_lock:
            if _executor is None:
                _executor = ProcessPoolExecutor(max_workers=max_workers)
                _executor_max_workers = max_workers
                # Register cleanup on process exit
                atexit.register(_shutdown_executor)
    return _executor


def _shutdown_executor() -> None:
    """Shutdown the shared process pool executor if it exists."""
    global _executor
    if _executor is not None:
        _executor.shutdown(wait=False)
        _executor = None


def _wrap_run(agent: Any, data: dict[str, Any], extra_envs: dict[str, str]):
    """Run agent in subprocess with environment variables."""
    for key, value in extra_envs.items():
        os.environ[key] = value
    return asyncio.run(agent.run(data))


class OpenAIProxyWorkflow(RolloutWorkflow):
    """Run an agent through the v1 proxy.

    Group-scoped processor caching is supported in ``inline`` and ``subproc``
    modes. Online mode owns its sessions externally and does not receive the
    rollout group's cache identity.
    """

    def __init__(
        self,
        mode: str,
        agent: Any | None = None,
        proxy_addr: str = "",
        admin_api_key: str = DEFAULT_ADMIN_API_KEY,
        discount: float = 1.0,
        export_style: str = "individual",
        subproc_max_workers: int = 4,
        proxy_gateway_addr: str | None = None,
    ):
        if mode not in ("inline", "subproc", "online"):
            raise ValueError(
                f"Invalid mode: {mode}. Must be 'inline', 'subproc', or 'online'"
            )

        if mode == "online":
            if proxy_gateway_addr is None:
                raise ValueError("proxy_gateway_addr is required when mode='online'")
            from .online_agent import _OnlineAgent

            agent = _OnlineAgent(
                proxy_gateway_addr=proxy_gateway_addr,
                admin_api_key=admin_api_key,
            )
        else:
            if agent is None:
                raise ValueError("agent is required when mode is 'inline' or 'subproc'")
            # Validate that agent has an async 'run' method
            if not hasattr(agent, "run") or not callable(getattr(agent, "run")):
                raise TypeError(
                    f"Agent must have a callable 'run' method. "
                    f"Got agent of type {type(agent).__name__} without a callable 'run' attribute."
                )
            if not asyncio.iscoroutinefunction(agent.run):
                raise TypeError(
                    f"Agent's 'run' method must be an async function. "
                    f"Got {type(agent).__name__}.run which is not a coroutine function."
                )

        self.mode = mode
        self.agent = agent
        self.proxy_addr = proxy_addr
        self._admin_api_key = admin_api_key
        self.discount = discount
        self.export_style = export_style
        self.subproc_max_workers = subproc_max_workers
        self._shared_tensor_resolver = SharedTensorResolver()

    @trace_session("run_agent")
    async def _run_agent(self, session_api_key: str, data: dict):
        if self.mode == "inline":
            http_client = await workflow_context.get_httpx_client()
            extra_kwargs = {
                "base_url": self.proxy_addr,
                "http_client": http_client,
                "api_key": session_api_key,
            }
            return await self.agent.run(data, **extra_kwargs)
        if self.mode == "subproc":
            extra_envs = {
                "OPENAI_BASE_URL": self.proxy_addr,
                "OPENAI_API_KEY": session_api_key,
                "ANTHROPIC_BASE_URL": self.proxy_addr,
                "ANTHROPIC_API_KEY": session_api_key,
            }
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                _get_executor(max_workers=self.subproc_max_workers),
                _wrap_run,
                self.agent,
                data,
                extra_envs,
            )
        if self.mode == "online":
            http_client = await workflow_context.get_httpx_client()
            extra_kwargs = {
                "base_url": self.proxy_addr,
                "http_client": http_client,
                "api_key": self._admin_api_key,
            }
            return await self.agent.run(data, **extra_kwargs)
        raise ValueError(f"Unsupported mode: {self.mode}")

    async def _grant_capacity(self, session: aiohttp.ClientSession) -> None:
        """Grant capacity via HTTP."""
        url = f"{self.proxy_addr}/{GRANT_CAPACITY_PATHNAME}"
        headers = {"Authorization": f"Bearer {self._admin_api_key}"}
        async with session.post(url, headers=headers) as resp:
            resp.raise_for_status()

    async def _get_agent_session_metadata(self, data: dict[str, Any]) -> dict[str, Any]:
        """Collect optional session settings from the agent."""
        getter = getattr(self.agent, "get_session_metadata", None)
        if not callable(getter):
            return {}
        metadata = getter(data)
        if inspect.isawaitable(metadata):
            metadata = await metadata
        if not isinstance(metadata, dict) or not all(
            isinstance(key, str) for key in metadata
        ):
            raise TypeError("get_session_metadata must return a dict with string keys")
        return metadata

    def _processor_cache_group_id(
        self, context: workflow_context.WorkflowContext
    ) -> str | None:
        if self.mode == "online" or context.group_size <= 1 or context.task_id is None:
            return None
        scope = "eval" if context.is_eval else "train"
        return f"{scope}:{context.task_id}"

    async def _afinalize_processor_cache_group(
        self, context: workflow_context.WorkflowContext
    ) -> None:
        """Release processor and tensor-ref state after an inline/subproc group."""
        group_id = self._processor_cache_group_id(context)
        if group_id is None:
            return

        http_session = await workflow_context.get_aiohttp_session()
        try:
            await post_json(
                http_session,
                url=(f"{self.proxy_addr}/{RL_END_PROCESSOR_CACHE_GROUP_PATHNAME}"),
                payload=ProcessorCacheGroupRequest(group_id=group_id),
                headers={"Authorization": f"Bearer {self._admin_api_key}"},
            )
        finally:
            self._shared_tensor_resolver.discard(group_id)

    def _set_individual_rollout_reward(
        self, interactions: dict[str, InteractionWithTokenLogpReward]
    ) -> None:
        """Use the terminal reward as the individual export's default reference."""
        if self.export_style == "individual" and all(
            interaction.rollout_reward is None for interaction in interactions.values()
        ):
            last = interactions[next(reversed(interactions))]
            last.rollout_reward = last.reward

    @session_context()
    async def arun_episode(
        self, engine: TRolloutEngine, data: dict[str, Any]
    ) -> dict[str, InteractionWithTokenLogpReward] | None:
        context = workflow_context.get()
        task_id = context.task_id
        processor_cache_group_id = self._processor_cache_group_id(context)

        http_session = await workflow_context.get_aiohttp_session()

        # Grant capacity for clients, otherwise agent sessions are rejected.
        # Designed for online mode. Users' requests do not have any staleness
        # control, which may be detrimental to RL training. We use a hacky way
        # to control the staleness. The staleness is always explicitly controlled
        # by the rollout controller and staleness manager. If the code runs
        # to this point, it means that we are within the allowed staleness window,
        # so we can grant capacity to let the agent session proceed.
        await self._grant_capacity(http_session)

        if self.mode == "online":
            # Online mode: _OnlineAgent waits for external user session.
            # Returns CompletedSessionInfo with session credentials.
            session_info: CompletedSessionInfo = await self._run_agent(
                self._admin_api_key, data
            )

            # Create proxy client for export only (no start/end session).
            proxy_client = OpenAIProxyClient(
                session=http_session,
                base_url=self.proxy_addr,
                task_id=str(task_id),
                admin_api_key=self._admin_api_key,
            )
            proxy_client.session_id = session_info.session_id

            interactions = await proxy_client.export_interactions(
                discount=self.discount,
                style=self.export_style,
            )

            # Return None if no interactions (empty session — user never sent chat/completions)
            if not interactions:
                logger.warning(
                    f"Session {session_info.session_id} has no interactions, "
                    "trajectory will be rejected."
                )
                return None

            self._set_individual_rollout_reward(interactions)
            _log_interaction_reward_metrics(interactions, data)
            return interactions

        # ---- Normal mode (inline / subproc) ----

        proxy_client = OpenAIProxyClient(
            session=http_session,
            base_url=self.proxy_addr,
            task_id=str(task_id),
            admin_api_key=self._admin_api_key,
            processor_cache_group_id=processor_cache_group_id,
            processor_cache_group_size=context.group_size,
            shared_tensor_resolver=self._shared_tensor_resolver,
            metadata=await self._get_agent_session_metadata(data),
        )
        async with proxy_client:
            # Run the user code.
            try:
                rewards = await self._run_agent(proxy_client.session_api_key, data)
            except Exception as exc:
                logger.warning(
                    "Agent task failed (%s: %s). This trajectory will be rejected.",
                    type(exc).__name__,
                    exc,
                    exc_info=True,
                )
                raise

            # Assign rewards back according to user code output
            if isinstance(rewards, dict):
                for completion_id, reward in rewards.items():
                    await proxy_client.set_reward(completion_id, reward)
            elif isinstance(rewards, float):
                await proxy_client.set_last_reward(rewards, final_task_reward=True)
            else:
                raise ValueError(f"Invalid reward type: {type(rewards)}")

        # Apply turn-level discount and export interactions
        interactions = await proxy_client.export_interactions(
            discount=self.discount,
            style=self.export_style,
        )

        if not interactions:
            raise RuntimeError(
                f"Agent session for task {task_id} produced no complete interactions"
            )

        self._set_individual_rollout_reward(interactions)
        _log_interaction_reward_metrics(interactions, data)

        return interactions
