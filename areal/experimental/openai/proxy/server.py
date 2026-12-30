# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import hashlib
import hmac
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from areal.experimental.openai.cache import ExportValidationError, InteractionCache
from areal.experimental.openai.finalization import (
    EpisodeRewardError,
    ResponseValidationPolicy,
    finalize_interactions,
    response_validator_for_policy,
)
from areal.utils.errors import ModelExecutionTimeoutError
from areal.utils.session_request_ids import SessionRequestIds

if TYPE_CHECKING:
    from areal.experimental.openai.types import InteractionWithTokenLogpReward
    from areal.infra.processor_cache import ProcessorCallCache

    from .tensor_reference import GroupTensorStore

# Session timeout for cleanup (1 hour)
SESSION_TIMEOUT_SECONDS = 3600

_SESSION_GATEWAY_KEY_CONTEXT = b"areal-session-gateway-key-v1"
_SESSION_GATEWAY_TOKEN_CONTEXT = b"areal-session-gateway-token-v1:"


def derive_session_gateway_api_key(admin_api_key: str) -> str:
    """Derive a generation-only gateway credential from the admin key."""

    digest = hmac.new(
        admin_api_key.encode(),
        _SESSION_GATEWAY_KEY_CONTEXT,
        hashlib.sha256,
    ).hexdigest()
    return f"areal-gateway-{digest}"


def derive_session_gateway_token(admin_api_key: str, session_id: str) -> str:
    """Bind a public-gateway request to exactly one proxy session."""

    gateway_key = derive_session_gateway_api_key(admin_api_key)
    digest = hmac.new(
        gateway_key.encode(),
        _SESSION_GATEWAY_TOKEN_CONTEXT + session_id.encode(),
        hashlib.sha256,
    ).hexdigest()
    return f"areal-session-{digest}"


# =============================================================================
# Request/Response Models
# =============================================================================


class StartSessionRequest(BaseModel):
    """Request to start a new RL session."""

    task_id: str
    api_key: str | None = None  # Reuse a previously-issued key (refresh)
    processor_cache_group_id: str | None = None
    processor_cache_group_size: int = 1
    metadata: dict[str, Any] | None = None
    sampling_seed_identity: str | None = None


class StartSessionResponse(BaseModel):
    """Response from start_session endpoint."""

    session_id: str
    api_key: str


class ProcessorCacheGroupRequest(BaseModel):
    """Request to discard one completed or aborted processor-cache group."""

    group_id: str
    retire_sessions: bool = False
    discard_sessions: bool = False


class FetchSharedTensorsRequest(BaseModel):
    """Request unique multimodal tensors referenced by grouped trajectories."""

    group_id: str
    ref_ids: list[str]


class FetchSharedTensorsResponse(BaseModel):
    """Response containing tensors keyed by their group-scoped references."""

    tensors: dict[str, Any]


class SetRewardRequest(BaseModel):
    """Request to set reward for an interaction."""

    interaction_id: str | None = None
    reward: float
    # Only a workflow's final scalar result identifies the task boundary.
    final_task_reward: bool = False


class ExportTrajectoriesRequest(BaseModel):
    """Request to export trajectories for a session."""

    session_id: str
    discount: float = 1.0
    style: Literal["individual", "concat"] = "individual"
    drop_retry_orphans: bool = False
    supports_shared_tensor_references: bool = False
    is_eval: bool = False
    # Explicit agent opt-in for episode rewards, applied before PRM scoring.
    episode_reward: float | None = Field(default=None, allow_inf_nan=False)
    response_validation_policy: ResponseValidationPolicy = "final_response"
    reset_task_reward: bool = False
    deduplicate_shared_ancestors: bool = False
    # Consume a rejected session without finalizing or scoring its rows.
    discard: bool = False


class ExportTrajectoriesResponse(BaseModel):
    """Response containing serialized interactions."""

    interactions: dict[str, Any]
    tensor_reference_group_id: str | None = None
    task_reward_reset: bool = False


# =============================================================================
# Session Data
# =============================================================================


class SessionExportStarted(RuntimeError):
    """An export already owns the session's rewards."""


class SessionData:
    """Data associated with a single RL session."""

    def __init__(
        self,
        session_id: str,
        prefix_matcher=None,
        sampling_seed_identity: str | None = None,
        processor_cache: ProcessorCallCache | None = None,
        processor_cache_group_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        self.session_id = session_id
        # Public task/session names may be reused after export. Backend CLOSED
        # tombstones are run-long, so each physical trajectory needs a nonce.
        self.backend_session_id = uuid.uuid4().hex
        self.sglang_request_ids = SessionRequestIds()
        self.sampling_seed_identity = sampling_seed_identity or session_id
        self.processor_cache = processor_cache
        self.processor_cache_group_id = processor_cache_group_id
        self.metadata = dict(metadata or {})

        self._completed = False
        self._export_started = False
        self._completions = InteractionCache(
            session_id=session_id,
            prefix_matcher=prefix_matcher,
        )
        self._completed_event = threading.Event()
        self._start_time = time.time()
        self._last_access_time = time.time()
        self._end_time = None
        self._lock = threading.Lock()
        self.stream_completion_aliases: dict[str, str] = {}
        self.context_overflow = False
        self.context_overflow_message = ""
        self.system_error = False
        self.system_error_message = ""
        self.model_execution_timeout = False
        self._active_model_requests = 0
        self._concurrent_model_requests = False
        self._cancelled_model_request = False
        self._next_sampling_request_index = 0
        self._processor_cache_released = False

    def next_sampling_request_index(self) -> int:
        """Reserve a unique request index without serializing request execution."""
        with self._lock:
            request_index = self._next_sampling_request_index
            self._next_sampling_request_index += 1
        return request_index

    @property
    def generation_args(self) -> dict[str, Any]:
        """Generation defaults for requests that omit the corresponding field."""
        value = self.metadata.get("generation_args")
        return value if isinstance(value, dict) else {}

    def update_last_access(self):
        """Update the last access time for this session."""
        with self._lock:
            self._last_access_time = time.time()

    def take_processor_cache_group_id(self) -> str | None:
        """Detach the cache and return its group ID once for idempotent release."""
        with self._lock:
            if self._processor_cache_released:
                return None
            self._processor_cache_released = True
            self.processor_cache = None
            return self.processor_cache_group_id

    def is_stale(self, timeout_seconds: float = SESSION_TIMEOUT_SECONDS) -> bool:
        """Check if this session has been inactive for too long."""
        with self._lock:
            return time.time() - self._last_access_time > timeout_seconds

    def finish(self):
        with self._lock:
            if self._completed:
                return
            self.completions.freeze_task_interactions()
            self._completed = True
            self._end_time = time.time()
            self._completed_event.set()

    def mark_context_overflow(self, message: str) -> None:
        """Mark the session as recoverable after a context-length failure."""
        with self._lock:
            self.context_overflow = True
            self.context_overflow_message = message

    def mark_system_error(self, message: str) -> None:
        """Record an internal proxy failure for downstream rejection policy."""
        with self._lock:
            self.system_error = True
            if not self.system_error_message:
                self.system_error_message = message

    def begin_model_request(self) -> None:
        """Fence retries after a confirmed model timeout and track ambiguity."""
        with self._lock:
            if self.model_execution_timeout:
                raise ModelExecutionTimeoutError()
            if self._active_model_requests:
                self._concurrent_model_requests = True
            self._active_model_requests += 1

    def end_model_request(self) -> None:
        with self._lock:
            self._active_model_requests -= 1

    def mark_model_execution_timeout(self) -> None:
        with self._lock:
            self.model_execution_timeout = True

    def mark_model_request_cancelled(self) -> None:
        """Cancellation does not prove a dispatched backend request terminated."""
        with self._lock:
            self._cancelled_model_request = True

    @property
    def recoverable_model_execution_timeout(self) -> bool:
        """Concurrent or cancelled requests leave the terminal cause ambiguous."""
        with self._lock:
            return (
                self.model_execution_timeout
                and not self._concurrent_model_requests
                and not self._cancelled_model_request
                and self._active_model_requests == 0
            )

    @property
    def is_completed(self) -> bool:
        """Whether this session has been completed via ``finish()``."""
        return self._completed

    @property
    def completions(self):
        return self._completions

    def set_reward(
        self,
        interaction_id: str | None,
        reward: float,
        *,
        final_task_reward: bool = False,
    ) -> None:
        """Serialize external writes with the start of export, including retries."""
        with self._lock:
            if self._export_started:
                raise SessionExportStarted("Session export already started")
            self._last_access_time = time.time()
            if interaction_id is None:
                try:
                    self.completions.set_last_reward(
                        reward, final_task_reward=final_task_reward
                    )
                except StopIteration as exc:
                    raise ValueError("No interactions in session") from exc
                return
            if final_task_reward:
                raise ValueError("A final task reward requires interaction_id=null")
            target = interaction_id
            if target not in self.completions:
                target = self.stream_completion_aliases.get(
                    interaction_id, interaction_id
                )
            try:
                self.completions.set_reward(target, reward)
            except KeyError as exc:
                raise ValueError(f"Interaction {interaction_id} not found") from exc

    async def wait_for_finish(self, timeout: float | None = None) -> bool:
        loop = asyncio.get_running_loop()
        deadline = time.monotonic() + timeout if timeout else None
        while not self._completed_event.is_set():
            remaining = (deadline - time.monotonic()) if deadline else 1.0
            if deadline and remaining <= 0:
                return False
            poll = min(remaining, 1.0)  # Poll every 1s so cancellation works
            await loop.run_in_executor(None, self._completed_event.wait, poll)
        return True

    def export_interactions(
        self,
        discount: float,
        style: str,
        drop_retry_orphans: bool = False,
        *,
        episode_reward: float | None = None,
        response_validation_policy: ResponseValidationPolicy = "final_response",
        reset_task_reward: bool = False,
        deduplicate_shared_ancestors: bool = False,
        discard: bool = False,
    ) -> dict[str, InteractionWithTokenLogpReward]:
        if response_validation_policy == "artifact_reward" and (
            episode_reward is None or style != "concat"
        ):
            raise EpisodeRewardError(
                "Artifact reward policy requires a concat episode reward"
            )
        if response_validation_policy == "all_leaves" and (
            episode_reward is None or style != "concat"
        ):
            raise EpisodeRewardError(
                "All-leaves policy requires a concat episode reward"
            )
        response_validator = response_validator_for_policy(response_validation_policy)
        # Group recovery can still submit a score after finish(). Claim the
        # rewards only at export, before reset and any asynchronous PRM work.
        with self._lock:
            if self._export_started:
                raise SessionExportStarted("Session export already started")
            self._export_started = True
        if discard:
            return {}
        try:
            interactions = finalize_interactions(
                self.completions,
                style=style,
                scope_to_task=True,
                reward_discount=discount,
                episode_reward=episode_reward,
                reset_task_reward=reset_task_reward,
                response_validator=response_validator,
                validate_all_leaves=response_validation_policy == "all_leaves",
                drop_retry_orphans=drop_retry_orphans,
                deduplicate_shared_ancestors=deduplicate_shared_ancestors,
            )
        except ExportValidationError:
            # A rejected request can be corrected before scoring starts.
            with self._lock:
                self._export_started = False
            raise
        for interaction in interactions.values():
            # Interaction-specific values override session defaults.
            interaction.metadata = {**self.metadata, **interaction.metadata}
        return interactions


# =============================================================================
# Serialization Helpers
# =============================================================================


def serialize_interactions(
    interactions: dict[str, InteractionWithTokenLogpReward],
    tensor_store: GroupTensorStore | None = None,
    *,
    r3_num_moe_layers: int | None = None,
    r3_topk: int | None = None,
) -> dict[str, Any]:
    """Serialize interactions into a json-compatible format for HTTP transport."""
    from areal.experimental.openai.types import configure_r3_interactions
    from areal.infra.rpc.serialization import serialize_value

    configure_r3_interactions(
        interactions,
        num_moe_layers=r3_num_moe_layers,
        topk=r3_topk,
    )

    result = {}
    for key, interaction in interactions.items():
        if interaction.has_tensor_data:
            result[key] = {
                "tensor_dict": interaction.to_tensor_dict(),
                "reward": interaction.reward,
                "interaction_id": interaction.interaction_id,
            }
        else:
            result[key] = {
                "messages": interaction.messages,
                "output_message_list": interaction.output_message_list,
                "reward": interaction.reward,
                "interaction_id": interaction.interaction_id,
            }
        result[key]["rollout_reward"] = interaction.rollout_reward
        result[key]["rollout_index"] = interaction.rollout_index
        result[key]["metadata"] = dict(interaction.metadata)
    if tensor_store is not None:
        result = tensor_store.encode_multimodal_tensors(result)
    return serialize_value(result)


def deserialize_interactions(
    data: dict[str, Any],
) -> dict[str, InteractionWithTokenLogpReward]:
    """Deserialize interactions from HTTP response."""
    from areal.experimental.openai.types import InteractionWithTokenLogpReward
    from areal.infra.rpc.serialization import deserialize_value

    data = deserialize_value(data)
    result = {}
    for key, item in data.items():
        interaction = InteractionWithTokenLogpReward()
        if "tensor_dict" in item:
            interaction._cache = item["tensor_dict"]
        else:
            interaction.messages = item["messages"]
            interaction.output_message_list = item["output_message_list"]
        interaction.reward = item["reward"]
        interaction.rollout_reward = item.get("rollout_reward")
        interaction.rollout_index = item.get("rollout_index")
        interaction.interaction_id = item["interaction_id"]
        interaction.metadata = dict(item.get("metadata") or {})
        result[key] = interaction
    return result


# =============================================================================
# Path Constants (must match client_session.py expectations)
# =============================================================================

RL_START_SESSION_PATHNAME = "rl/start_session"
RL_END_SESSION_PATHNAME = "rl/end_session"
RL_END_PROCESSOR_CACHE_GROUP_PATHNAME = "rl/end_processor_cache_group"
RL_FETCH_SHARED_TENSORS_PATHNAME = "rl/fetch_shared_tensors"
RL_SET_REWARD_PATHNAME = "rl/set_reward"
CHAT_COMPLETIONS_PATHNAME = "chat/completions"
OPENAI_CHAT_COMPLETIONS_PATHNAME = "v1/chat/completions"
RESPONSES_PATHNAME = "responses"
ANTHROPIC_MESSAGES_PATHNAME = "v1/messages"
GRANT_CAPACITY_PATHNAME = "grant_capacity"
EXPORT_TRAJECTORIES_PATHNAME = "export_trajectories"
INTERNAL_WAIT_FOR_SESSION_PATHNAME = "internal/wait_for_session"

# Shared default for admin API key — used by cli_args.py and workflow.py
# to avoid independent duplication.
DEFAULT_ADMIN_API_KEY = "areal-admin-key"


class WaitForSessionRequest(BaseModel):
    """Request from _OnlineAgent to register a worker and wait for a session."""

    worker_addr: str


class WaitForSessionResponse(BaseModel):
    """Response with completed session credentials."""

    session_api_key: str
    session_id: str
    worker_addr: str
