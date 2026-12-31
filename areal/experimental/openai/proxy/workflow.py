# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import atexit
import inspect
import json
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING, Any, Literal

import aiohttp
import torch

from areal.api import RolloutWorkflow
from areal.api.env_api import EpisodeOutcome, ProxyEndpoint
from areal.experimental.openai.finalization import EPISODE_TERMINAL_FILTERED
from areal.infra import workflow_context
from areal.infra.group_recovery import group_recovery_for
from areal.utils import logging, stats_tracker
from areal.utils.environ import envs
from areal.utils.perf_tracer import session_context, trace_session
from areal.utils.stats_tracker import DistributedStatsTracker, ReduceType

from .client_session import OpenAIProxyClient, post_json_with_retry
from .server import (
    DEFAULT_ADMIN_API_KEY,
    GRANT_CAPACITY_PATHNAME,
    RL_END_PROCESSOR_CACHE_GROUP_PATHNAME,
    ProcessorCacheGroupRequest,
    derive_session_gateway_api_key,
    derive_session_gateway_token,
)
from .tensor_reference import SharedTensorResolver

if TYPE_CHECKING:
    from ..client import TRolloutEngine
    from ..types import InteractionWithTokenLogpReward
    from .proxy_gateway import CompletedSessionInfo

from ..types import (
    UNSCORED_EPISODE_BRANCH,
    configure_r3_interactions,
    resolve_interaction_rollout_reward,
)

logger = logging.getLogger("OpenAIProxyWorkflow")


_GROUP_FINALIZE_TIMEOUT_SECONDS = 15
# Recovery requires a positive retirement acknowledgement. Allow all ten
# 30s POST attempts and their capped exponential backoff (32.5s in total).
_ATTEMPT_RETIRE_TIMEOUT_SECONDS = 360

HARNESS_OUTCOME_METRIC_CODES = frozenset(
    {
        "AGENT_MAX_TURNS_EXCEEDED",
        "AGENT_RUN_TIMEOUT",
        "AUTONOMOUS_INCOMPLETE_NO_SHIP",
        "GAMEAGENT_RUN_FAILED",
        "INVALID_TOOL_JSON",
        "LLM_CONTEXT_WINDOW_EXCEEDED",
        "LLM_RESPONSE_FAILED",
        "LLM_RESPONSE_TIMEOUT",
    }
)

AgentFailureDisposition = Literal[
    "model_failure_zero",
    "system_failure_reject",
    "unknown_failure_reject",
]


# Lazy-initialized process pool for running agent tasks
_executor: ProcessPoolExecutor | None = None
_executor_lock = threading.Lock()
_executor_max_workers: int | None = None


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
    """Run agent or EnvBackend in subprocess with environment variables."""
    for key, value in extra_envs.items():
        os.environ[key] = value
    if callable(getattr(agent, "run_episode", None)) and not callable(
        getattr(agent, "run", None)
    ):
        protocol = getattr(agent, "protocol", "openai")
        base_url = (
            extra_envs.get("ANTHROPIC_BASE_URL", "")
            if protocol == "anthropic"
            else extra_envs.get("OPENAI_BASE_URL", "")
        )
        api_key = (
            extra_envs.get("ANTHROPIC_API_KEY", "")
            if protocol == "anthropic"
            else extra_envs.get("OPENAI_API_KEY", "")
        )
        proxy = ProxyEndpoint(
            base_url=base_url,
            api_key=api_key,
            session_id=envs.AREAL_SESSION_ID.get(environ=extra_envs),
            protocol=protocol,
            export_style=envs.AREAL_EXPORT_STYLE.get(environ=extra_envs),
        )
        return asyncio.run(agent.run_episode(data, proxy))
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
        r3_num_moe_layers: int | None = None,
        r3_topk: int | None = None,
        drop_retry_orphans: bool = False,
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
            # Validate that agent has an async 'run' or 'run_episode' method
            run_fn = getattr(agent, "run", None)
            run_episode_fn = getattr(agent, "run_episode", None)
            has_run = callable(run_fn)
            has_run_episode = callable(run_episode_fn)
            if not has_run and not has_run_episode:
                raise TypeError(
                    "Agent must have a callable 'run' or 'run_episode' method. "
                    f"Got agent of type {type(agent).__name__} without either."
                )
            entry_name = "run" if has_run else "run_episode"
            entry_fn = run_fn if has_run else run_episode_fn
            if not asyncio.iscoroutinefunction(entry_fn):
                raise TypeError(
                    f"Agent's '{entry_name}' method must be an async function. "
                    f"Got {type(agent).__name__}.{entry_name} which is not a coroutine function."
                )

        self.mode = mode
        self.agent = agent
        self.group_recovery = group_recovery_for(agent)
        self.proxy_addr = proxy_addr
        self._admin_api_key = admin_api_key
        self.discount = discount
        self.export_style = export_style
        self.subproc_max_workers = subproc_max_workers
        self.drop_retry_orphans = drop_retry_orphans
        self._shared_tensor_resolver = SharedTensorResolver()
        self.r3_num_moe_layers = r3_num_moe_layers
        self.r3_topk = r3_topk

    @property
    def supports_group_pruning(self) -> bool:
        # Online sessions belong to external callers. A running process-pool
        # agent also outlives cancellation of its local waiter.
        return self.mode == "inline"

    def _configure_r3_interactions(
        self,
        interactions: dict[str, InteractionWithTokenLogpReward],
    ) -> dict[str, InteractionWithTokenLogpReward]:
        configure_r3_interactions(
            interactions,
            num_moe_layers=self.r3_num_moe_layers,
            topk=self.r3_topk,
        )
        return interactions

    @trace_session("run_agent")
    async def _run_agent(
        self,
        session_api_key: str,
        data: dict,
        *,
        session_id: str | None = None,
        worker_runtime: Any | None = None,
    ):
        if self.mode == "inline":
            http_client = await workflow_context.get_httpx_client()
            gateway_api_key = derive_session_gateway_api_key(self._admin_api_key)
            session_token = (
                derive_session_gateway_token(self._admin_api_key, session_id)
                if session_id is not None
                else None
            )
            if callable(getattr(self.agent, "run_episode", None)) and not callable(
                getattr(self.agent, "run", None)
            ):
                proxy = ProxyEndpoint(
                    base_url=self.proxy_addr,
                    api_key=session_api_key,
                    session_id=session_id or "default",
                    protocol=getattr(self.agent, "protocol", "openai"),
                    http_client=http_client,
                    export_style=self.export_style,
                )
                return await self.agent.run_episode(data, proxy)
            extra_kwargs = {
                "base_url": self.proxy_addr,
                "http_client": http_client,
                "api_key": session_api_key,
                # The public gateway receives only a generation-scoped key,
                # never the control-plane admin credential.
                "proxy_gateway_api_key": gateway_api_key,
            }
            if session_id is not None:
                extra_kwargs["session_id"] = session_id
                extra_kwargs["proxy_session_token"] = session_token
            if worker_runtime is not None:
                extra_kwargs["worker_runtime"] = worker_runtime
            return await self.agent.run(data, **extra_kwargs)
        if self.mode == "subproc":
            extra_envs = {
                "OPENAI_BASE_URL": self.proxy_addr,
                "OPENAI_API_KEY": session_api_key,
                "ANTHROPIC_BASE_URL": self.proxy_addr,
                "ANTHROPIC_API_KEY": session_api_key,
                envs.AREAL_SESSION_ID.name: session_id or "subproc",
                envs.AREAL_EXPORT_STYLE.name: self.export_style,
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

    def record_group_metrics(
        self,
        data: dict[str, Any],
        rewards: list[float | None],
        group_size: int,
    ) -> None:
        """Delegate optional group-level metric recording to the inline agent."""
        recorder = getattr(self.agent, "record_group_metrics", None)
        if callable(recorder):
            recorder(data, rewards, group_size)

    def record_episode_metrics(
        self,
        data: dict[str, Any],
        reward: float | None,
    ) -> None:
        """Delegate optional episode metrics after interactions are exported."""
        if reward is None:
            return
        recorder = getattr(self.agent, "record_episode_metrics", None)
        if callable(recorder):
            recorder(data, reward)

    async def _get_agent_episode_metadata(self) -> dict[str, Any]:
        """Collect bounded audit metadata from an optional agent hook."""

        getter = getattr(self.agent, "get_episode_metadata", None)
        if not callable(getter):
            return {}
        try:
            metadata = getter()
            if inspect.isawaitable(metadata):
                metadata = await metadata
            if not isinstance(metadata, dict):
                raise TypeError("get_episode_metadata must return a dict")
            if not all(isinstance(key, str) for key in metadata):
                raise TypeError("get_episode_metadata keys must be strings")
            json.dumps(metadata, allow_nan=False)
            return metadata
        except Exception:
            logger.warning(
                "Failed to collect optional agent episode metadata.",
                exc_info=True,
            )
            return {}

    @staticmethod
    def _stamp_interaction_metadata(
        interactions: dict[str, InteractionWithTokenLogpReward],
        metadata: dict[str, Any],
    ) -> None:
        """Attach episode identifiers to every exported trajectory branch."""

        for interaction in interactions.values():
            interaction.metadata = {
                **(interaction.metadata or {}),
                **metadata,
            }

    async def _call_agent_hook(self, name: str, *args: Any, **kwargs: Any) -> Any:
        """Call an optional agent lifecycle hook without blocking the event loop."""

        hook = getattr(self.agent, name, None)
        if not callable(hook):
            return
        result = hook(*args, **kwargs)
        if inspect.isawaitable(result):
            return await result
        return result

    def _classify_agent_failure(
        self,
        error: Exception,
        *,
        context_overflow: bool,
        interaction_count: int,
        system_error: bool = False,
        invalid_tool_json: bool = False,
        model_execution_timeout: bool = False,
    ) -> AgentFailureDisposition:
        """Classify whether an agent error is a trainable model failure.

        Existing agents retain the historical behavior: a typed proxy context
        overflow is recoverable as reward zero. Agents backed by authoritative
        external graders may provide ``classify_proxy_failure`` to reject system
        and unknown failures even when an earlier model request overflowed.
        """

        if system_error:
            return "system_failure_reject"

        classifier = getattr(self.agent, "classify_proxy_failure", None)
        if classifier is None:
            return (
                "model_failure_zero"
                if context_overflow or invalid_tool_json
                else "unknown_failure_reject"
            )
        classifier_kwargs = {
            "context_overflow": context_overflow,
            "interaction_count": interaction_count,
        }
        # Preserve the existing hook signature for agents that do not opt in.
        if (
            invalid_tool_json
            and "invalid_tool_json" in inspect.signature(classifier).parameters
        ):
            classifier_kwargs["invalid_tool_json"] = True
        if (
            model_execution_timeout
            and "model_execution_timeout" in inspect.signature(classifier).parameters
        ):
            classifier_kwargs["model_execution_timeout"] = True
        disposition = classifier(error, **classifier_kwargs)
        valid_dispositions = {
            "model_failure_zero",
            "system_failure_reject",
            "unknown_failure_reject",
        }
        if disposition not in valid_dispositions:
            raise ValueError(
                "classify_proxy_failure returned an invalid disposition: "
                f"{disposition!r}"
            )
        return disposition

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
        if self.mode == "online":
            return None
        scope = "eval" if context.is_eval else "train"
        if context.attempt_id and context.task_id is not None:
            return f"attempt:{scope}:{context.task_id}:{context.attempt_id}"
        if context.group_size <= 1:
            return None
        if context.group_execution_id is not None:
            return context.group_execution_id
        if context.task_id is None:
            return None
        return f"{scope}:{context.task_id}"

    async def _afinalize_processor_cache_group(
        self, context: workflow_context.WorkflowContext
    ) -> None:
        """Release processor and tensor-ref state after an inline/subproc group."""
        group_id = self._processor_cache_group_id(context)
        if group_id is None:
            return

        async def finalize() -> None:
            timeout = (
                _ATTEMPT_RETIRE_TIMEOUT_SECONDS
                if context.attempt_id is not None
                else _GROUP_FINALIZE_TIMEOUT_SECONDS
            )
            loop = asyncio.get_running_loop()
            started = loop.time()
            try:
                async with asyncio.timeout(timeout):
                    http_session = await workflow_context.get_aiohttp_session()
                    await post_json_with_retry(
                        http_session,
                        url=f"{self.proxy_addr}/{RL_END_PROCESSOR_CACHE_GROUP_PATHNAME}",
                        **(
                            {"total_timeout": 30}
                            if context.attempt_id is not None
                            else {}
                        ),
                        payload=ProcessorCacheGroupRequest(
                            group_id=group_id,
                            discard_sessions=context.group_execution_id is not None,
                            retire_sessions=context.attempt_id is not None,
                        ),
                        headers={"Authorization": f"Bearer {self._admin_api_key}"},
                    )
            finally:
                self._shared_tensor_resolver.discard(group_id)
                elapsed = loop.time() - started
                if elapsed >= _GROUP_FINALIZE_TIMEOUT_SECONDS:
                    logger.warning(
                        "Slow rollout cleanup for %s on %s: %.2fs (limit %ss)",
                        group_id,
                        self.proxy_addr,
                        elapsed,
                        timeout,
                    )

        cleanup = asyncio.create_task(finalize())
        interrupted = None
        while not cleanup.done():
            try:
                # Wait for completion without forwarding cancellation or raising
                # the cleanup error before we know the caller's disposition.
                await asyncio.wait({cleanup})
            except asyncio.CancelledError as exc:
                interrupted = exc

        if interrupted is not None:
            error = None if cleanup.cancelled() else cleanup.exception()
            if error is not None:
                logger.warning(
                    "Failed to finalize cancelled rollout group %s: %s", group_id, error
                )
            raise interrupted from error
        cleanup.result()

    def _set_individual_rollout_reward(
        self, interactions: dict[str, InteractionWithTokenLogpReward]
    ) -> None:
        """Use the terminal reward as the individual export's default reference."""
        if self.export_style == "individual" and all(
            interaction.rollout_reward is None for interaction in interactions.values()
        ):
            last = interactions[next(reversed(interactions))]
            last.rollout_reward = last.reward

    @staticmethod
    def _record_turn_distribution(
        tracker: DistributedStatsTracker,
        metric: str,
        num_turns: int,
        *,
        include: bool = True,
    ) -> None:
        """Record average, minimum, and maximum turns for one sample."""
        values = torch.tensor([float(num_turns)], dtype=torch.float32)
        denominator = f"{metric}_count"
        tracker.denominator(
            **{
                denominator: torch.full_like(
                    values,
                    include,
                    dtype=torch.bool,
                )
            }
        )
        tracker.stat(
            denominator,
            reduce_type=ReduceType.AVG_MIN_MAX,
            **{metric: values},
        )

    @staticmethod
    def _record_episode_outcome_metrics(
        episode_outcome: EpisodeOutcome | None,
    ) -> None:
        """Record numeric backend metrics from an EpisodeOutcome."""
        if episode_outcome is None or not episode_outcome.metrics:
            return
        numeric_metrics = {
            k: float(v)
            for k, v in episode_outcome.metrics.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        if numeric_metrics:
            stats_tracker.get(workflow_context.stat_scope()).scalar(**numeric_metrics)

    @staticmethod
    def _record_interaction_stats(
        interactions: dict[str, InteractionWithTokenLogpReward],
        *,
        score: float | None,
        is_harness_error: bool = False,
        harness_outcome_code: str | None = None,
    ) -> None:
        """Record the logical rollout score and turns in the last exported interaction.

        Concat exports contain cumulative turns; individual exports describe
        only their final sequence. Episodes without usable exports are absent.
        """
        if not interactions:
            return

        interaction = interactions[next(reversed(interactions))]
        tracker = stats_tracker.get(workflow_context.stat_scope())
        if score is not None:
            tracker.scalar(reward=score)
        if interaction.has_tensor_data:
            try:
                turn_ids = interaction.to_tensor_dict().get("turn_ids")
            except Exception:
                logger.warning("Could not read turn data for metrics.", exc_info=True)
                return
            if turn_ids is None:
                return
            valid_turn_ids = turn_ids[turn_ids >= 0]
            num_turns = int(torch.unique(valid_turn_ids).numel())
            OpenAIProxyWorkflow._record_turn_distribution(
                tracker, "num_turns", num_turns
            )
            OpenAIProxyWorkflow._record_turn_distribution(
                tracker,
                "num_turns_no_harness_err",
                num_turns,
                include=not is_harness_error,
            )
            if is_harness_error:
                outcome_code = (
                    harness_outcome_code
                    if isinstance(harness_outcome_code, str)
                    and harness_outcome_code in HARNESS_OUTCOME_METRIC_CODES
                    else "OTHER"
                )
                OpenAIProxyWorkflow._record_turn_distribution(
                    tracker,
                    "num_turns_harness_err",
                    num_turns,
                )
                OpenAIProxyWorkflow._record_turn_distribution(
                    tracker,
                    f"num_turns_harness_err/{outcome_code}",
                    num_turns,
                )

    @staticmethod
    async def _assign_rewards(proxy_client, rewards):
        if isinstance(rewards, dict):
            for completion_id, reward in rewards.items():
                await proxy_client.set_reward(completion_id, reward)
        elif isinstance(rewards, float):
            await proxy_client.set_last_reward(rewards, final_task_reward=True)
        else:
            raise ValueError(f"Invalid reward type: {type(rewards)}")

    @session_context()
    async def arun_episode(
        self, engine: TRolloutEngine, data: dict[str, Any]
    ) -> dict[str, InteractionWithTokenLogpReward] | None:
        context = workflow_context.get()
        task_id = context.task_id
        # Qualify the proxy session with the group sample index so each group
        # member owns a distinct, run-stable session namespace.
        sampling_seed_identity = (
            f"{task_id}:{context.sample_idx}"
            if context.sample_idx is not None
            else str(task_id)
        )
        # Retries need fresh session IDs but must replay the same sampling stream.
        proxy_task_id = sampling_seed_identity
        if context.attempt_id:
            proxy_task_id = f"{sampling_seed_identity}:{context.attempt_id}"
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
                task_id=proxy_task_id,
                admin_api_key=self._admin_api_key,
            )
            proxy_client.session_id = session_info.session_id

            interactions = await proxy_client.export_interactions(
                discount=self.discount,
                style=self.export_style,
                drop_retry_orphans=self.drop_retry_orphans,
                is_eval=workflow_context.get().is_eval,
            )
            self._configure_r3_interactions(interactions)

            # Return None if no interactions (empty session — user never sent chat/completions)
            if not interactions:
                logger.warning(
                    f"Session {session_info.session_id} has no interactions, "
                    "trajectory will be rejected."
                )
                return None

            self._set_individual_rollout_reward(interactions)
            episode_metadata = await self._get_agent_episode_metadata()
            episode_metadata["session_id"] = session_info.session_id
            self._stamp_interaction_metadata(interactions, episode_metadata)
            self._record_interaction_stats(
                interactions,
                score=resolve_interaction_rollout_reward(
                    list(interactions.values()), fallback_to_last=True
                ),
                is_harness_error=bool(episode_metadata.get("harness_failed"))
                or episode_metadata.get("arena_status") == "HARNESS_FAILED",
                harness_outcome_code=episode_metadata.get("harness_outcome_code"),
            )
            return interactions

        # ---- Normal mode (inline / subproc) ----

        proxy_client = OpenAIProxyClient(
            session=http_session,
            base_url=self.proxy_addr,
            task_id=proxy_task_id,
            admin_api_key=self._admin_api_key,
            processor_cache_group_id=processor_cache_group_id,
            processor_cache_group_size=context.group_size,
            shared_tensor_resolver=self._shared_tensor_resolver,
            metadata=await self._get_agent_session_metadata(data),
            sampling_seed_identity=sampling_seed_identity,
        )
        agent_error: Exception | None = None
        episode_outcome: EpisodeOutcome | None = None
        rewards: float | dict[str, float] | None = None
        task_reward_submitted = False
        async with proxy_client:
            # Run the user code.
            try:
                raw_result = await self._run_agent(
                    proxy_client.session_api_key,
                    data,
                    session_id=proxy_client.session_id,
                    worker_runtime=engine,
                )
            except Exception as exc:
                agent_error = exc
            else:
                if isinstance(raw_result, EpisodeOutcome):
                    episode_outcome = raw_result
                    if episode_outcome.status == "ok":
                        rewards = episode_outcome.reward
                else:
                    rewards = raw_result
                if self.group_recovery is None and (
                    episode_outcome is None or episode_outcome.status == "ok"
                ):
                    await self._assign_rewards(proxy_client, rewards)
                    task_reward_submitted = isinstance(rewards, float)

        invalid_tool_json = bool(getattr(proxy_client, "invalid_tool_json", False))
        model_execution_timeout = bool(
            getattr(proxy_client, "model_execution_timeout", False)
        )
        env_error = (
            episode_outcome is not None and episode_outcome.status == "env_error"
        )
        if env_error or (
            proxy_client.system_error
            and (episode_outcome is not None or self.group_recovery is not None)
        ):
            logger.warning(
                "Rejecting rollout slot: status=%s, reason=%s, proxy_system_error=%s.",
                episode_outcome.status if episode_outcome else None,
                episode_outcome.reason if episode_outcome else None,
                proxy_client.system_error,
            )
            stats_tracker.get(workflow_context.stat_scope()).scalar(
                context_overflow=float(proxy_client.context_overflow),
                invalid_tool_json=float(invalid_tool_json),
                proxy_system_error=float(proxy_client.system_error),
            )
            if agent_error is not None:
                await self._call_agent_hook(
                    "record_failure_disposition",
                    data,
                    agent_error,
                    "system_failure_reject",
                )
            self._record_episode_outcome_metrics(episode_outcome)
            await self._call_agent_hook(
                "persist_episode_result",
                data,
                None,
            )
            if (
                env_error
                and not proxy_client.system_error
                and self.group_recovery is not None
            ):
                await self.group_recovery.handle_slot_failure(None, data)
            return None

        if (
            agent_error is None
            and (proxy_client.context_overflow or invalid_tool_json)
            and proxy_client.system_error
        ):
            agent_error = RuntimeError(
                "Proxy session had a system failure as well as a model failure"
            )
        failure_disposition: AgentFailureDisposition | None = None
        if agent_error is not None:
            failure_disposition = self._classify_agent_failure(
                agent_error,
                context_overflow=proxy_client.context_overflow,
                interaction_count=proxy_client.interaction_count,
                system_error=proxy_client.system_error,
                invalid_tool_json=invalid_tool_json,
                model_execution_timeout=model_execution_timeout,
            )
            await self._call_agent_hook(
                "record_failure_disposition",
                data,
                agent_error,
                failure_disposition,
            )

        # A backend can have a verified artifact even when a subsequent model
        # request ran out of context. Only that backend can opt into keeping
        # the score. Never suppress a concurrent failure or the overflow metric.
        overflow_failure = proxy_client.context_overflow
        if (
            overflow_failure
            and episode_outcome is not None
            and episode_outcome.status == "ok"
            and isinstance(rewards, float)
            and agent_error is None
            and not (invalid_tool_json or model_execution_timeout)
            and proxy_client.interaction_count > 0
        ):
            preserve = await self._call_agent_hook(
                "preserve_reward_on_context_overflow",
                episode_outcome,
                export_style=self.export_style,
            )
            overflow_failure = preserve is not True

        if self.group_recovery is not None:
            if agent_error is not None and failure_disposition != "model_failure_zero":
                await self.group_recovery.handle_slot_failure(agent_error, data)
                return None
            if (
                agent_error is None
                and (episode_outcome is None or episode_outcome.status == "ok")
                and not (overflow_failure or invalid_tool_json)
            ):
                await self._assign_rewards(proxy_client, rewards)

        reject_failed_sample = getattr(self.agent, "should_reject_failed_sample", None)
        if (
            agent_error is not None
            and not proxy_client.system_error
            and callable(reject_failed_sample)
            and reject_failed_sample(agent_error, failure_disposition)
        ):
            logger.warning(
                "Agent task failed with disposition %s (%s: %s). "
                "Rejecting this sample from its rollout group.",
                failure_disposition,
                type(agent_error).__name__,
                agent_error,
            )
            stats_tracker.get(workflow_context.stat_scope()).scalar(
                context_overflow=float(proxy_client.context_overflow),
                invalid_tool_json=float(invalid_tool_json),
                proxy_system_error=float(proxy_client.system_error),
            )
            return None

        if agent_error is not None and failure_disposition != "model_failure_zero":
            logger.warning(
                "Agent task failed with disposition %s (%s: %s). This "
                "trajectory will be rejected.",
                failure_disposition,
                type(agent_error).__name__,
                agent_error,
                exc_info=agent_error,
            )
            stats_tracker.get(workflow_context.stat_scope()).scalar(
                context_overflow=float(proxy_client.context_overflow),
                invalid_tool_json=float(invalid_tool_json),
                proxy_system_error=float(proxy_client.system_error),
            )
            raise agent_error

        recover_model_failure = (
            overflow_failure
            or invalid_tool_json
            or failure_disposition == "model_failure_zero"
            or (episode_outcome is not None and episode_outcome.status == "model_error")
        )
        # Episode-level scoring is an agent opt-in, including a zero return.
        episode_reward: float | None = None
        export_kwargs = {}
        if recover_model_failure:
            logger.warning(
                "Recovering model failure with reward 0: context_overflow=%s, "
                "invalid_tool_json=%s, model_execution_timeout=%s, "
                "interactions=%d, agent_error=%s",
                proxy_client.context_overflow,
                invalid_tool_json,
                model_execution_timeout,
                proxy_client.interaction_count,
                agent_error,
            )
            stats_tracker.get(workflow_context.stat_scope()).scalar(
                context_overflow=float(proxy_client.context_overflow),
                invalid_tool_json=float(invalid_tool_json),
                proxy_system_error=float(proxy_client.system_error),
            )
            if proxy_client.interaction_count == 0 and not task_reward_submitted:
                self._record_episode_outcome_metrics(episode_outcome)
                await self._call_agent_hook(
                    "persist_episode_result",
                    data,
                    None,
                )
                return None
            if task_reward_submitted:
                # The scalar was written before end_session reported the failure.
                # A background request may now be the newest interaction.
                export_kwargs["reset_task_reward"] = True
            else:
                await proxy_client.set_last_reward(0.0, final_task_reward=True)
            episode_reward = await self._call_agent_hook(
                "get_failure_reward_for_export",
                data,
                export_style=self.export_style,
            )
        else:
            stats_tracker.get(workflow_context.stat_scope()).scalar(
                context_overflow=float(proxy_client.context_overflow),
                invalid_tool_json=0.0,
                proxy_system_error=float(proxy_client.system_error),
            )
            if agent_error is None and isinstance(rewards, float):
                episode_reward = await self._call_agent_hook(
                    "get_episode_reward_for_export",
                    data,
                    rewards,
                    export_style=self.export_style,
                )

        if episode_reward is not None:
            export_kwargs["episode_reward"] = episode_reward
            if not recover_model_failure:
                policy = await self._call_agent_hook(
                    "get_response_validation_policy_for_export",
                    data,
                    rewards,
                    export_style=self.export_style,
                )
                if policy is not None and policy != "final_response":
                    export_kwargs["response_validation_policy"] = policy

        # Apply turn-level discount and export interactions
        interactions = await proxy_client.export_interactions(
            discount=self.discount,
            style=self.export_style,
            drop_retry_orphans=self.drop_retry_orphans,
            is_eval=workflow_context.get().is_eval,
            **export_kwargs,
        )
        self._configure_r3_interactions(interactions)

        if not interactions or (
            episode_reward is not None
            and any(
                leaf.metadata.get(EPISODE_TERMINAL_FILTERED)
                for leaf in interactions.values()
            )
        ):
            logger.warning(
                "Task %s exported no usable interactions or episode reward; "
                "trajectory will be rejected.",
                task_id,
            )
            self._record_episode_outcome_metrics(episode_outcome)
            await self._call_agent_hook(
                "persist_episode_result",
                data,
                None,
            )
            return None

        self._set_individual_rollout_reward(interactions)
        episode_metadata = await self._get_agent_episode_metadata()
        if episode_outcome is not None:
            for key, value in episode_outcome.metadata.items():
                episode_metadata.setdefault(key, value)
            episode_metadata.setdefault(
                "harness_failed", episode_outcome.status != "ok"
            )
            if episode_outcome.reason is not None:
                episode_metadata.setdefault(
                    "harness_outcome_code", episode_outcome.reason
                )
        episode_metadata["session_id"] = proxy_client.session_id
        self._stamp_interaction_metadata(interactions, episode_metadata)

        score = resolve_interaction_rollout_reward(
            list(interactions.values()), fallback_to_last=True
        )
        await self._call_agent_hook("persist_episode_result", data, score)
        self._record_interaction_stats(
            interactions,
            score=score,
            is_harness_error=bool(episode_metadata.get("harness_failed"))
            or episode_metadata.get("arena_status") == "HARNESS_FAILED",
            harness_outcome_code=episode_metadata.get("harness_outcome_code"),
        )
        self._record_episode_outcome_metrics(episode_outcome)
        self.record_episode_metrics(data, score)

        if episode_reward is not None and not context.is_eval:
            unscored = [leaf for leaf in interactions.values() if leaf.reward is None]
            if unscored:
                if context.sample_idx is None:
                    logger.warning("Task %s has an unscored episode branch", task_id)
                    return None
                # The group consumes this local marker before converting rows to
                # tensors. It still retains the observed score for pass@k.
                for leaf in unscored:
                    leaf.metadata[UNSCORED_EPISODE_BRANCH] = True

        # Let the agent attach tensor fields while each exported interaction
        # still carries its response-validation and episode metadata.
        await self._call_agent_hook("augment_exported_interactions", interactions)
        return interactions
