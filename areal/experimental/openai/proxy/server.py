# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import threading
import time
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from areal.experimental.openai.cache import InteractionCache

if TYPE_CHECKING:
    from areal.experimental.openai.types import InteractionWithTokenLogpReward
    from areal.infra.processor_cache import ProcessorCallCache

    from .tensor_reference import GroupTensorStore

# Session timeout for cleanup (1 hour)
SESSION_TIMEOUT_SECONDS = 3600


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
    request_id: str | None = None  # Stable across retries of one session start.


class StartSessionResponse(BaseModel):
    """Response from start_session endpoint."""

    session_id: str
    api_key: str


class ProcessorCacheGroupRequest(BaseModel):
    """Request to discard one completed or aborted processor-cache group."""

    group_id: str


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
    final_task_reward: bool = False


class ExportTrajectoriesRequest(BaseModel):
    """Request to export trajectories for a session."""

    session_id: str
    discount: float = 1.0
    style: str = "individual"
    supports_shared_tensor_references: bool = False


class ExportTrajectoriesResponse(BaseModel):
    """Response containing serialized interactions."""

    interactions: dict[str, Any]
    tensor_reference_group_id: str | None = None


# =============================================================================
# Session Data
# =============================================================================


class SessionExportStarted(RuntimeError):
    """A session can only be consumed once."""


class SessionData:
    """Data associated with a single RL session."""

    def __init__(
        self,
        session_id: str,
        processor_cache: ProcessorCallCache | None = None,
        processor_cache_group_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        start_request: StartSessionRequest | None = None,
    ):
        self.session_id = session_id
        self.start_request = start_request
        self.start_request_id = start_request.request_id if start_request else None
        self.processor_cache = processor_cache
        self.processor_cache_group_id = processor_cache_group_id
        self.metadata = dict(metadata or {})

        self._completed = False
        self._task: InteractionCache | None = None
        self._export_started = False
        self._invalid_score = False
        self._completions = InteractionCache()
        self._completed_event = threading.Event()
        self._start_time = time.time()
        self._last_access_time = time.time()
        self._end_time = None
        self._lock = threading.Lock()
        self._processor_cache_released = False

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
            self._freeze_task()
            self._completed = True
            self._end_time = time.time()
            self._completed_event.set()

    def _freeze_task(self) -> InteractionCache:
        # Called under the session lock. Even an empty boundary is permanent.
        if self._task is None:
            self._task = self.completions.completed_view()
        return self._task

    def set_reward(self, request: SetRewardRequest) -> None:
        with self._lock:
            if self._export_started:
                raise SessionExportStarted("Session export already started")
            self._last_access_time = time.time()
            target = request.interaction_id
            if request.final_task_reward:
                task = self._freeze_task()
                if target is not None or not task:
                    self._invalid_score = True
                    raise ValueError("Final reward requires a completed task response")
                target = task.last_interaction_id
            elif target is None:
                if not self.completions:
                    raise ValueError("No interactions in session")
                target = self.completions.last_interaction_id
            if target not in self.completions or (
                self._task is not None
                and self._task.get(target) is not self.completions[target]
            ):
                if request.final_task_reward:
                    self._invalid_score = True
                raise ValueError("Interaction missing or outside the task")
            self.completions.set_reward(target, request.reward)

    @property
    def is_completed(self) -> bool:
        """Whether this session has been completed via ``finish()``."""
        return self._completed

    @property
    def completions(self):
        return self._completions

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
        self, discount: float, style: str
    ) -> dict[str, InteractionWithTokenLogpReward]:
        with self._lock:
            if self._export_started:
                raise SessionExportStarted("Session export already started")
            self._export_started = True
            task = self._freeze_task()
            if self._invalid_score or not task:
                return {}
            current = self.completions.completed_view()
            if any(current.get(k) is not row for k, row in task.items()):
                return {}
            # An independent background completion is harmless. A late continuation
            # or a scored branch would make the task boundary ambiguous.
            for key, row in current.items():
                if key not in task and (
                    row.reward is not None
                    or (row.parent is not None and row.parent.interaction_id in task)
                ):
                    return {}
        task.apply_reward_discount(turn_discount=discount)
        interactions = task.export_interactions(style=style)
        for interaction in interactions.values():
            interaction.metadata = {**self.metadata, **interaction.metadata}
        return interactions


# =============================================================================
# Serialization Helpers
# =============================================================================


# Envelope marker for the blob-deduplicated payload shape.
_MM_BLOB_FORMAT = "mm-blobs-v1"
_BLOB_REF_KEY = "__mm_blob__"


def _blob_key(tensor: Any) -> str:
    """Content-address a tensor so identical vision payloads are sent once."""
    import hashlib

    import torch

    cpu_tensor = tensor.detach().cpu().contiguous()
    if cpu_tensor.dtype is torch.bfloat16:
        cpu_tensor = cpu_tensor.to(torch.float32)
    digest = hashlib.blake2b(digest_size=16)
    digest.update(str(tuple(tensor.shape)).encode())
    digest.update(str(tensor.dtype).encode())
    digest.update(cpu_tensor.numpy().tobytes())
    return digest.hexdigest()


def _dedup_multi_modal(
    multi_modal_input: list[dict[str, Any]],
    blobs: dict[str, Any],
) -> list[dict[str, Any]]:
    """Replace vision tensors with references into a shared blob table.

    Multi-turn agents re-process the same images on every turn, so an episode
    exported in ``individual`` style would otherwise ship one full copy of
    ``pixel_values`` per interaction.
    """
    import torch

    deduped = []
    for entry in multi_modal_input:
        ref_entry: dict[str, Any] = {}
        for key, value in entry.items():
            if isinstance(value, torch.Tensor):
                blob_key = _blob_key(value)
                blobs.setdefault(blob_key, value)
                ref_entry[key] = {_BLOB_REF_KEY: blob_key}
            else:
                ref_entry[key] = value
        deduped.append(ref_entry)
    return deduped


def _resolve_blob_refs(value: Any, blobs: dict[str, Any]) -> Any:
    """Substitute blob references back with their tensors."""
    if isinstance(value, dict):
        if len(value) == 1 and _BLOB_REF_KEY in value:
            blob_key = value[_BLOB_REF_KEY]
            if blob_key not in blobs:
                raise KeyError(
                    f"Vision blob {blob_key} missing from the exported payload."
                )
            return blobs[blob_key]
        return {k: _resolve_blob_refs(v, blobs) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_blob_refs(v, blobs) for v in value]
    return value


def serialize_interactions(
    interactions: dict[str, InteractionWithTokenLogpReward],
    tensor_store: GroupTensorStore | None = None,
) -> dict[str, Any]:
    """Serialize interactions into a json-compatible format for HTTP transport."""
    from areal.infra.rpc.serialization import serialize_value

    blobs: dict[str, Any] = {}
    result = {}
    for key, interaction in interactions.items():
        if interaction.has_tensor_data:
            # Copy so popping the vision payload leaves the interaction's own
            # cached tensor dict intact.
            was_cached = interaction._cache is not None
            tensor_dict = dict(interaction.to_tensor_dict())
            # A previously materialized tensor may predate final scoring or discounting.
            if was_cached and interaction.reward is not None:
                if "rewards" in tensor_dict:
                    value = tensor_dict["rewards"]
                    tensor_dict["rewards"] = value.new_full(
                        value.shape, interaction.reward
                    )
            multi_modal_input = tensor_dict.pop("multi_modal_input", None)
            entry: dict[str, Any] = {
                "tensor_dict": tensor_dict,
                "reward": interaction.reward,
                "interaction_id": interaction.interaction_id,
            }
            if multi_modal_input is not None:
                entry["multi_modal_input"] = (
                    multi_modal_input
                    if tensor_store is not None
                    else _dedup_multi_modal(multi_modal_input, blobs)
                )
            result[key] = entry
        else:
            result[key] = {
                "messages": interaction.messages,
                "output_message_list": interaction.output_message_list,
                "reward": interaction.reward,
                "interaction_id": interaction.interaction_id,
            }
        result[key]["rollout_reward"] = interaction.rollout_reward
        result[key]["metadata"] = dict(interaction.metadata)

    if tensor_store is not None:
        result = tensor_store.encode_multimodal_tensors(result)
    return serialize_value(
        {"__format__": _MM_BLOB_FORMAT, "interactions": result, "blobs": blobs}
    )


def deserialize_interactions(
    data: dict[str, Any],
) -> dict[str, InteractionWithTokenLogpReward]:
    """Deserialize interactions from HTTP response."""
    from areal.experimental.openai.types import InteractionWithTokenLogpReward
    from areal.infra.rpc.serialization import deserialize_value

    data = deserialize_value(data)

    blobs: dict[str, Any] = {}
    if isinstance(data, dict) and data.get("__format__") == _MM_BLOB_FORMAT:
        blobs = data.get("blobs") or {}
        data = data.get("interactions") or {}

    result = {}
    for key, item in data.items():
        interaction = InteractionWithTokenLogpReward()
        if "tensor_dict" in item:
            tensor_dict = dict(item["tensor_dict"])
            multi_modal_input = item.get("multi_modal_input")
            if multi_modal_input is not None:
                tensor_dict["multi_modal_input"] = _resolve_blob_refs(
                    multi_modal_input, blobs
                )
            interaction._cache = tensor_dict
        else:
            interaction.messages = item["messages"]
            interaction.output_message_list = item["output_message_list"]
        interaction.reward = item["reward"]
        interaction.rollout_reward = item.get("rollout_reward")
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
