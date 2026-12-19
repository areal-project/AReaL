# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from types import TracebackType
from typing import TYPE_CHECKING, Any

import aiohttp
from pydantic import BaseModel
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    stop_never,
    wait_exponential,
)

from areal.infra.rpc.serialization import deserialize_value
from areal.infra.utils.http import ensure_end_with_slash
from areal.utils.logging import getLogger

from .server import (
    EXPORT_TRAJECTORIES_PATHNAME,
    RL_END_SESSION_PATHNAME,
    RL_FETCH_SHARED_TENSORS_PATHNAME,
    RL_SET_REWARD_PATHNAME,
    RL_START_SESSION_PATHNAME,
    FetchSharedTensorsRequest,
    SetRewardRequest,
    StartSessionRequest,
    deserialize_interactions,
)
from .tensor_reference import SharedTensorResolver

if TYPE_CHECKING:
    from ..finalization import ResponseValidationPolicy
    from ..types import InteractionWithTokenLogpReward

logger = getLogger("OpenAIProxyClient")


class OpenAIProxyClient:
    """Client session for interacting with the OpenAI proxy server.

    This class manages RL session lifecycle (start/end session) and provides
    methods for setting rewards and exporting interactions. It uses composition
    rather than inheritance - an aiohttp.ClientSession must be passed in.

    Session isolation is achieved via unique API keys (not URL paths).
    The admin API key is used for management operations (start_session,
    grant_capacity), while a per-session API key is used for
    generation endpoints (set_reward, end_session, export_trajectories).

    Parameters
    ----------
    session : aiohttp.ClientSession
        The HTTP session to use for requests
    base_url : str
        Base URL of the proxy server (fixed, no session_id in path)
    task_id : str
        Unique identifier for this task
    admin_api_key : str
        Admin API key for management operations
    sampling_seed_identity : str | None
        Logical task and sample identity used for deterministic request seeds.
        Defaults to the task ID when omitted.
    processor_cache_group_id : str | None
        Shared processor-cache identity for grouped rollout sessions.
    processor_cache_group_size : int
        Expected number of sessions sharing the processor cache.
    shared_tensor_resolver : SharedTensorResolver | None
        Group-local resolver used to fetch each referenced image tensor once.

    Example
    -------
    ```python
    async with aiohttp.ClientSession() as http_session:
        proxy_client = OpenAIProxyClient(
            session=http_session,
            base_url="http://localhost:8000",
            task_id="task-1",
            admin_api_key="my-admin-key",
        )
        async with proxy_client:
            # Session API key is available for agents
            api_key = proxy_client.session_api_key
            await proxy_client.set_last_reward(1.0)

        # After context exit, export interactions
        interactions = await proxy_client.export_interactions()
    ```
    """

    def __init__(
        self,
        session: aiohttp.ClientSession,
        base_url: str,
        task_id: str,
        admin_api_key: str,
        processor_cache_group_id: str | None = None,
        processor_cache_group_size: int = 1,
        shared_tensor_resolver: SharedTensorResolver | None = None,
        metadata: dict[str, Any] | None = None,
        sampling_seed_identity: str | None = None,
    ):
        self._session = session
        self.base_url = ensure_end_with_slash(base_url)
        self.task_id = task_id
        self._admin_api_key = admin_api_key
        self._processor_cache_group_id = processor_cache_group_id
        self._processor_cache_group_size = processor_cache_group_size
        self._shared_tensor_resolver = shared_tensor_resolver
        self._metadata = metadata
        self._sampling_seed_identity = sampling_seed_identity
        if processor_cache_group_id is not None and shared_tensor_resolver is None:
            self._shared_tensor_resolver = SharedTensorResolver()
        self.session_id: str | None = None
        self._session_api_key: str | None = None
        self._final_task_reward_failed = False
        self.interaction_count = 0
        self.context_overflow = False
        self.context_overflow_message = ""
        self.invalid_tool_json = False
        self.invalid_tool_json_message = ""
        self.system_error = False
        self.system_error_message = ""
        self.model_execution_timeout = False

    @property
    def session_api_key(self) -> str:
        """Return the session API key for this session."""
        if self._session_api_key is None:
            raise ValueError("Session API key is not set")
        return self._session_api_key

    def _admin_auth_headers(self) -> dict[str, str]:
        """Return Authorization headers with admin API key."""
        return {"Authorization": f"Bearer {self._admin_api_key}"}

    def _session_auth_headers(self) -> dict[str, str]:
        """Return Authorization headers with session API key."""
        if self._session_api_key is None:
            raise ValueError("Session API key is not set")
        return {"Authorization": f"Bearer {self._session_api_key}"}

    async def set_reward(self, completion_id: str, reward: float):
        """Set reward for a specific completion/response by its ID."""
        if self.session_id is None:
            raise ValueError("Session ID is not set")
        await set_interaction_reward(
            self._session,
            interaction_id=completion_id,
            reward=reward,
            url=f"{self.base_url}{RL_SET_REWARD_PATHNAME}",
            headers=self._session_auth_headers(),
        )

    async def set_last_reward(
        self, reward: float, *, final_task_reward: bool = False
    ) -> bool:
        """Return whether the write succeeded. A rejected final score invalidates this sample."""
        if self.session_id is None:
            raise ValueError("Session ID is not set")
        accepted = await set_last_interaction_reward(
            self._session,
            reward=reward,
            final_task_reward=final_task_reward,
            url=f"{self.base_url}{RL_SET_REWARD_PATHNAME}",
            headers=self._session_auth_headers(),
        )
        if final_task_reward and not accepted:
            self._final_task_reward_failed = True
        return accepted

    async def export_interactions(
        self,
        discount: float = 1.0,
        style: str = "individual",
        drop_retry_orphans: bool = False,
        is_eval: bool = False,
        episode_reward: float | None = None,
        response_validation_policy: ResponseValidationPolicy = "final_response",
        reset_task_reward: bool = False,
        eval_suite: str | None = None,
        collect_eval_scores: bool = False,
    ) -> dict[str, InteractionWithTokenLogpReward]:
        """Export interactions for this session via HTTP.

        This method should be called after the session context exits
        (i.e., after ``__aexit__`` has ended the RL session), since
        ``/export_trajectories`` waits for the session to finish.

        The request always includes the explicit ``session_id`` so that
        the server resolves the correct session regardless of any
        API-key-to-session remapping that may have occurred during a
        refresh cycle.  Admin auth is used because the session key is
        not guaranteed to still map to this session.

        Parameters
        ----------
        discount : float
            Discount factor for reward propagation
        style : str
            Export style ("individual" or "concat")
        drop_retry_orphans : bool
            If True, instruct the server to drop completions that look like
            orphaned outputs from agent-side retries before reward discounting
            and export. Useful when the upstream Agent SDK times out and
            retries the same request, leaving the proxy with two completions
            for the same input messages.
        is_eval : bool
            Route process-reward metrics to the evaluation scope.
        episode_reward : float, optional
            Assign an episode return to disjoint concat segments before tensor
            serialization and optional PRM scoring.
        response_validation_policy : {"final_response", "artifact_reward", "all_leaves"}
            "all_leaves" validates every retained branch of a concat episode.
            "artifact_reward" accepts an empty final response for externally
            scored artifacts and requires an episode reward and no PRM runner.
        reset_task_reward : bool
            Zero the previously scored task response during model failure recovery.
            The episode reward must be zero or omitted.
        eval_suite : str, optional
            Named validation suite for process-reward metrics.
        collect_eval_scores : bool, optional
            Preserve raw response scores, including missing ones, for evaluation.

        Returns
        -------
        dict[str, InteractionWithTokenLogpReward]
            Dictionary mapping interaction IDs to their data. An unsuccessful
            final reward write discards the session and returns an empty mapping.

        Raises
        ------
        ValueError
            If ``session_id`` has not been set on this client.
        """
        if self.session_id is None:
            raise ValueError("session_id must be set before exporting interactions")

        url = f"{self.base_url}{EXPORT_TRAJECTORIES_PATHNAME}"
        payload = {
            "session_id": self.session_id,
            "discount": discount,
            "style": style,
            "drop_retry_orphans": drop_retry_orphans,
            "supports_shared_tensor_references": (
                self._processor_cache_group_id is not None
            ),
            "is_eval": is_eval,
        }
        if eval_suite is not None:
            payload["eval_suite"] = eval_suite
        if collect_eval_scores:
            payload["collect_eval_scores"] = True
        if episode_reward is not None:
            payload["episode_reward"] = episode_reward
        if reset_task_reward:
            payload["reset_task_reward"] = True
        if response_validation_policy != "final_response":
            payload["response_validation_policy"] = response_validation_policy
        if self._final_task_reward_failed:
            # Retire the session without sending a score that could be applied
            # to a later, unrelated response via legacy episode inference.
            payload = {"session_id": self.session_id, "discard": True}
        headers = self._admin_auth_headers()
        async with self._session.post(url, json=payload, headers=headers) as resp:
            resp.raise_for_status()
            data = await resp.json()

        if self._final_task_reward_failed:
            return {}  # Also reject rows from a server that ignored discard.
        serialized_interactions = data["interactions"]
        if reset_task_reward and not data.get("task_reward_reset", False):
            # Older servers can ignore unknown request fields and return the
            # provisional positive score. Reject that export before training.
            return {}
        tensor_group_id = data.get("tensor_reference_group_id")
        if tensor_group_id is not None:
            if self._shared_tensor_resolver is None:
                raise RuntimeError(
                    "Proxy returned shared tensor references without a resolver"
                )

            async def fetch_shared_tensors(ref_ids: list[str]):
                fetch_payload = FetchSharedTensorsRequest(
                    group_id=tensor_group_id,
                    ref_ids=ref_ids,
                )
                async with self._session.post(
                    f"{self.base_url}{RL_FETCH_SHARED_TENSORS_PATHNAME}",
                    json=fetch_payload.model_dump(),
                    headers=headers,
                ) as response:
                    response.raise_for_status()
                    response_data = await response.json()
                return deserialize_value(response_data["tensors"])

            serialized_interactions = await self._shared_tensor_resolver.resolve(
                serialized_interactions,
                group_id=tensor_group_id,
                fetch=fetch_shared_tensors,
            )

        return deserialize_interactions(serialized_interactions)

    async def __aenter__(self) -> OpenAIProxyClient:
        """Start the RL session via HTTP request."""
        data = await _start_session(
            self._session,
            url=f"{self.base_url}{RL_START_SESSION_PATHNAME}",
            payload=StartSessionRequest(
                task_id=self.task_id,
                sampling_seed_identity=self._sampling_seed_identity,
                processor_cache_group_id=self._processor_cache_group_id,
                processor_cache_group_size=self._processor_cache_group_size,
                metadata=self._metadata,
            ),
            headers=self._admin_auth_headers(),
        )
        self.session_id = data["session_id"]
        self._session_api_key = data["api_key"]
        self._final_task_reward_failed = False
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ):
        """End the RL session via HTTP request.

        Always attempts to end the session, even on exception, to avoid
        leaving zombie sessions on the server.
        """
        if self.session_id is None:
            return  # Session was never started

        # Always try to end the session, even on exception
        try:
            data = await post_json_with_retry(
                self._session,
                url=f"{self.base_url}{RL_END_SESSION_PATHNAME}",
                headers=self._session_auth_headers(),
            )
            self.interaction_count = int(data.get("interaction_count", 0))
            self.context_overflow = bool(data.get("context_overflow", False))
            self.context_overflow_message = str(
                data.get("context_overflow_message", "")
            )
            self.invalid_tool_json = bool(data.get("invalid_tool_json", False))
            self.invalid_tool_json_message = str(
                data.get("invalid_tool_json_message", "")
            )
            self.system_error = bool(data.get("system_error", False))
            self.system_error_message = str(data.get("system_error_message", ""))
            self.model_execution_timeout = bool(
                data.get("model_execution_timeout", False)
            )
        except Exception as e:
            # Raised errors will be properly handled by OpenAIProxyWorkflow
            logger.warning(f"Failed to end session {self.session_id}: {e}")
            raise


async def post_json(
    session: aiohttp.ClientSession,
    url: str,
    payload: dict | BaseModel | None = None,
    total_timeout: int = 10,
    headers: dict[str, str] | None = None,
) -> dict:
    timeout = aiohttp.ClientTimeout(total=total_timeout)

    if payload is None:
        payload = {}
    elif isinstance(payload, BaseModel):
        payload = payload.model_dump()

    async with session.post(
        url, json=payload, timeout=timeout, headers=headers
    ) as response:
        response.raise_for_status()
        return await response.json()


def should_retry(exception: Exception):
    """Check if exception is a retryable HTTP error (503, 502, 429, etc.)"""
    if isinstance(exception, aiohttp.ClientResponseError):
        return exception.status in [504, 503, 502, 429, 408]
    if isinstance(exception, aiohttp.ClientConnectionError):
        return True
    elif isinstance(exception, asyncio.TimeoutError):
        return True
    return False


def log_retry(retry_state: RetryCallState):
    exception = retry_state.outcome.exception()

    exception_message = (
        "Timeout" if isinstance(exception, asyncio.TimeoutError) else str(exception)
    )
    message = f"Retry #{retry_state.attempt_number} due to: {exception_message}"
    logger.warning(message)


def get_retry_strategy(
    allowed_attempt: int, multiplier: float = 0.5, min: float = 0.5, max: float = 5
):
    return retry(
        retry=retry_if_exception(should_retry),
        wait=wait_exponential(multiplier=multiplier, min=min, max=max),
        stop=stop_never if allowed_attempt < 0 else stop_after_attempt(allowed_attempt),
        reraise=True,
        # before_sleep=log_retry,
    )


@get_retry_strategy(allowed_attempt=10)
async def post_json_with_retry(
    session: aiohttp.ClientSession,
    url: str,
    payload: dict | BaseModel | None = None,
    total_timeout: float = 10,
    headers: dict[str, str] | None = None,
) -> dict:
    return await post_json(session, url, payload, total_timeout, headers=headers)


async def _set_reward(
    http_session: aiohttp.ClientSession,
    interaction_id: str | None,
    reward: float,
    url: str = RL_SET_REWARD_PATHNAME,
    headers: dict[str, str] | None = None,
    *,
    final_task_reward: bool = False,
) -> bool:
    payload = SetRewardRequest(
        interaction_id=interaction_id,
        reward=reward,
        final_task_reward=final_task_reward,
    )
    try:
        await post_json_with_retry(
            http_session, url=url, payload=payload, headers=headers
        )
    except aiohttp.ClientResponseError as e:
        if e.status != 400:
            raise
        logger.error(f"[error code {e.status}] Error setting reward: {e.message}")
        return False
    return True


async def set_interaction_reward(
    http_session: aiohttp.ClientSession,
    interaction_id: str,
    reward: float,
    url: str = RL_SET_REWARD_PATHNAME,
    headers: dict[str, str] | None = None,
):
    await _set_reward(
        http_session,
        interaction_id=interaction_id,
        reward=reward,
        url=url,
        headers=headers,
    )


async def set_last_interaction_reward(
    http_session: aiohttp.ClientSession,
    reward: float,
    url: str = RL_SET_REWARD_PATHNAME,
    headers: dict[str, str] | None = None,
    *,
    final_task_reward: bool = False,
) -> bool:
    return await _set_reward(
        http_session,
        interaction_id=None,
        reward=reward,
        url=url,
        headers=headers,
        final_task_reward=final_task_reward,
    )


@get_retry_strategy(allowed_attempt=-1)
async def _start_session(*args, **kwargs):
    return await post_json(*args, **kwargs)
