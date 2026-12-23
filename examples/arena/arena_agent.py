"""Arena Stream agent workflow using AReaL's OpenAI-compatible proxy."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import math
import os
import re
import socket
import stat
import uuid
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse

import httpx

from examples.arena.arena_client import (
    ArenaAPIError,
    ArenaConfigurationError,
    ArenaNotFound,
    ArenaOpenAPIClient,
    ArenaTaskFailedError,
    ArenaTaskResult,
    LLMProtocol,
    infer_llm_protocol_from_harness,
)
from examples.arena.arena_config import load_arena_stream_configs
from examples.arena.arena_recovery import training_kwargs
from examples.arena.arena_reward_breakdown import arena_reward_metrics
from examples.arena.arena_reward_mapping import (
    load_harness_mapping,
    load_reward_mapping,
)
from examples.arena.arena_types import ArenaRewardRefConfig, ArenaStreamConfig

from areal.api.env_api import EpisodeOutcome, ProxyEndpoint
from areal.experimental.openai.tool_call_parser import InvalidToolCallError
from areal.infra import workflow_context
from areal.infra.group_recovery import ScopedRolloutWorkflow
from areal.utils import logging, stats_tracker
from areal.utils.dynamic_import import import_from_string
from areal.utils.errors import ModelExecutionTimeoutError
from areal.utils.rollout_metrics import capture_counter

if TYPE_CHECKING:
    from areal.experimental.openai.types import InteractionWithTokenLogpReward

logger = logging.getLogger("ArenaStreamAgent")

ResponseValidationPolicy = Literal["final_response", "artifact_reward"]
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


def _validate_response_validation_policy(policy: str) -> ResponseValidationPolicy:
    if policy not in ("final_response", "artifact_reward"):
        raise ValueError(f"Unknown response validation policy: {policy!r}")
    return policy


def get_arena_stream_name(data: dict[str, Any] | None) -> str | None:
    """Return the configured Arena stream name, falling back to its stream ID."""
    if not data:
        return None
    name = data.get("arena_stream_name") or data.get("stream_id")
    return str(name) if name else None


_ARENA_SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$")
_GAMEAGENT_OUTCOME_CODE_PATTERN = re.compile(
    r"(?:^|\s)GAMEAGENT_OUTCOME_CODE=([A-Z][A-Z0-9_]{0,127})(?=\s|$)"
)
_GAMEAGENT_OUTCOME_CODE_VALUE_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]{0,127}$")
_GAMEAGENT_MODEL_FAILURE_CODES = {
    "AGENT_MAX_TURNS_EXCEEDED",
    "AUTONOMOUS_INCOMPLETE_NO_SHIP",
    "INVALID_TOOL_JSON",
}
_CORE_MODEL_ZERO_FAILURE_MESSAGES = {
    ("LLM_RESPONSE_FAILED", "empty_completion"): (
        "model stopped without visible output or tool calls"
    ),
    ("LLM_OUTPUT_TOKEN_LIMIT_EXCEEDED", "provider_length_stop"): (
        "model stopped with reason: length"
    ),
}
_CLAUDE_AGENT_ERROR_MARKER = "harness: agent phase error: claude reported error:"
_CLAUDE_LIFECYCLE_RECORD_PATTERN = re.compile(
    r"\n(?:\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)? )?"
    r"harness: (running collect hook(?=\r?\n|$)|claude reported error:)"
)
_CLAUDE_MODEL_ERROR_PATTERN = re.compile(
    r"prompt (?:is )?too long|context (?:window|length) (?:exceeded|exhausted)"
    r"|exceeds? (?:the )?(?:maximum )?context (?:window|length)"
    r"|maximum context length|(?:max(?:imum)? turns? (?:exceeded|reached))"
    r"|reached (?:the )?max(?:imum)? (?:number of )?turns?",
    re.IGNORECASE,
)
_HARNESS_SYSTEM_ERROR_PATTERN = re.compile(
    r"authentication|unauthorized|invalid api key|permission denied|rate.?limit"
    r"|connection (?:reset|refused|error)|connectionerror|connecttimeout"
    r"|readtimeout|timed out|timeout|service unavailable|internal server error"
    r"|bad gateway|out of memory|no space left|traceback"
    r"|LLM_RESPONSE_FAILED|SYSTEM_FAILURE|EXPORT_FAILED|SETUP_FAILED|EVAL_FAILED"
    r"|(?:export|collect|setup)[^\n]*(?:failed|error)"
    r"|(?:http(?: error)?|status(?: code)?|api error)\s*[:=]?\s*"
    r"(?:401|403|408|429|500|502|503|504)\b",
    re.IGNORECASE,
)
_GAMEAGENT_OUTCOME_METRIC_CODES = tuple(sorted(HARNESS_OUTCOME_METRIC_CODES))
_WORKER_GATEWAY_REGISTRY_ATTR = "_arena_session_gateway_registry_v1"
_WORKER_GATEWAY_CLEANUP_KEY = "arena-session-gateway-registrations"
_PROXY_INVALID_TOOL_JSON_MESSAGE = InvalidToolCallError.message.encode("utf-8")
_PROXY_INVALID_TOOL_JSON_SHA256 = hashlib.sha256(
    _PROXY_INVALID_TOOL_JSON_MESSAGE
).hexdigest()


def _record_arena_metrics(**metrics: float) -> None:
    tracker = stats_tracker.get(workflow_context.stat_scope())
    # Operational counters are reported on the wall clock, even for prefetched jobs.
    if metrics and all(key.startswith("arena/") for key in metrics):
        tracker.scalar(capture=False, **metrics)
    else:
        tracker.scalar(**metrics)


def _record_arena_domain_reward(reward: float, arena_task_type: str) -> None:
    _record_arena_metrics(
        **{
            f"{arena_task_type}/reward": float(reward),
            f"domain/{arena_task_type}/reward": float(reward),
        }
    )


@dataclass
class _WorkerGatewayTarget:
    target: tuple[str, str]
    deployment_id: str
    client: ArenaOpenAPIClient
    http_client: httpx.AsyncClient
    proxy_gateway_api_key: str
    registration_timeout: float
    probe_interval: float
    last_probe_at: float
    known_missing: bool = False
    users: int = 0
    probe_task: asyncio.Task[None] | None = None


class _WorkerSessionGatewayRegistry:
    """Own Arena registrations for one rollout worker lifetime."""

    def __init__(self, *, persistent: bool) -> None:
        self.persistent = persistent
        self._lock = asyncio.Lock()
        self._targets: dict[tuple[str, str], _WorkerGatewayTarget] = {}
        self._closed = False

    async def acquire(
        self,
        *,
        arena_client: ArenaOpenAPIClient,
        proxy_base_url: str,
        proxy_gateway_api_key: str,
        http_client: httpx.AsyncClient,
        registration_timeout: float,
        probe_interval: float,
    ) -> tuple[str, str]:
        key = (arena_client.base_url, proxy_base_url)
        async with self._lock:
            if self._closed:
                raise RuntimeError("Arena worker session gateway registry is closed")
            entry = self._targets.get(key)
            if entry is None:
                suffix = uuid.uuid4().hex[:16]
                model_name = f"stream-areal-session-{suffix}"
                deployment_id = f"session-{suffix}"
                try:
                    target = await self._register_target(
                        arena_client=arena_client,
                        model_name=model_name,
                        deployment_id=deployment_id,
                        proxy_base_url=proxy_base_url,
                        proxy_gateway_api_key=proxy_gateway_api_key,
                        http_client=http_client,
                        registration_timeout=registration_timeout,
                    )
                except (Exception, asyncio.CancelledError):
                    _record_arena_metrics(**{"arena/registration_success": 0.0})
                    _record_arena_metrics(**{"arena/call_success": 0.0})
                    # A POST may have reached Arena even when its response was
                    # lost or the local task was cancelled. The generated name
                    # is exact and DELETE treats 404 as success, so remove any
                    # uncertain registration before propagating the failure.
                    try:
                        await asyncio.wait_for(
                            arena_client.delete_llm_proxy_async(
                                model_name,
                                client=http_client,
                                timeout=registration_timeout,
                            ),
                            timeout=registration_timeout,
                        )
                        _record_arena_metrics(**{"arena/cleanup_success": 1.0})
                    except Exception:
                        logger.exception(
                            "Failed to delete uncertain worker-scoped Arena "
                            "session gateway: model_id=%s",
                            model_name,
                        )
                        _record_arena_metrics(**{"arena/cleanup_success": 0.0})
                    raise
                entry = _WorkerGatewayTarget(
                    target=target,
                    deployment_id=deployment_id,
                    client=arena_client,
                    http_client=http_client,
                    proxy_gateway_api_key=proxy_gateway_api_key,
                    registration_timeout=registration_timeout,
                    probe_interval=probe_interval,
                    last_probe_at=asyncio.get_running_loop().time(),
                )
                self._targets[key] = entry
                _record_arena_metrics(**{"arena/registration_success": 1.0})
                logger.info(
                    "Registered worker-scoped Arena session gateway: "
                    "model_id=%s, proxy_base_url=%s",
                    target[1],
                    proxy_base_url,
                )
            elif not hmac.compare_digest(
                entry.proxy_gateway_api_key, proxy_gateway_api_key
            ):
                raise RuntimeError(
                    "Arena proxy gateway key changed within one rollout worker"
                )
            else:
                entry.client = arena_client
                entry.http_client = http_client
                entry.registration_timeout = registration_timeout
                entry.probe_interval = min(entry.probe_interval, probe_interval)
                await self._ensure_target_locked(key, entry)
            entry.users += 1
            if entry.probe_task is None:
                entry.probe_task = asyncio.create_task(
                    self._probe_while_active(key, entry),
                    name=f"arena-model-probe-{entry.target[1]}",
                )
            return entry.target

    @staticmethod
    async def _register_target(
        *,
        arena_client: ArenaOpenAPIClient,
        model_name: str,
        deployment_id: str,
        proxy_base_url: str,
        proxy_gateway_api_key: str,
        http_client: httpx.AsyncClient,
        registration_timeout: float,
    ) -> tuple[str, str]:
        return await asyncio.wait_for(
            arena_client.register_llm_proxy_async(
                model_name=model_name,
                upstream_base_url=proxy_base_url,
                upstream_api_key=proxy_gateway_api_key,
                deployment_id=deployment_id,
                protocol="chat_completions",
                client=http_client,
                timeout=registration_timeout,
            ),
            timeout=registration_timeout,
        )

    async def _ensure_target_locked(
        self,
        key: tuple[str, str],
        entry: _WorkerGatewayTarget,
    ) -> None:
        now = asyncio.get_running_loop().time()
        if now - entry.last_probe_at < entry.probe_interval:
            if entry.known_missing:
                raise ArenaAPIError(
                    "Arena session gateway registration is unavailable while "
                    f"restore retries are throttled: model_id={entry.target[1]}"
                )
            return

        model_name = entry.target[1]
        missing_error = None
        try:
            exists = await asyncio.wait_for(
                entry.client.llm_proxy_exists_async(
                    model_name,
                    client=entry.http_client,
                    timeout=entry.registration_timeout,
                ),
                timeout=entry.registration_timeout,
            )
        except ArenaNotFound as exc:
            # Restore the worker-owned route for its other users. This caller
            # still receives the original exhausted 404 after restoration.
            missing_error = exc
            exists = False
        except asyncio.CancelledError:
            raise
        except Exception:
            if getattr(entry.client, "group_recovery_enabled", False) is True:
                raise
            # The probe is advisory unless Arena explicitly confirms a 404.
            # Throttle failures too, otherwise task concurrency can become a
            # control-plane request storm during an Arena outage.
            entry.last_probe_at = asyncio.get_running_loop().time()
            _record_arena_metrics(**{"arena/registration_probe_success": 0.0})
            logger.warning(
                "Arena session gateway probe failed; retaining cached route: "
                "model_id=%s",
                model_name,
                exc_info=True,
            )
            if entry.known_missing:
                raise ArenaAPIError(
                    "Arena session gateway registration remains unavailable after "
                    f"a failed liveness probe: model_id={model_name}"
                )
            return

        entry.last_probe_at = asyncio.get_running_loop().time()
        _record_arena_metrics(**{"arena/registration_probe_success": 1.0})
        _record_arena_metrics(**{"arena/registration_present": float(exists)})
        if exists:
            entry.known_missing = False
            return

        entry.known_missing = True
        logger.warning(
            "Arena session gateway registration is missing (possibly garbage-"
            "collected); restoring the original model_id=%s",
            model_name,
        )
        try:
            restored_target = await self._register_target(
                arena_client=entry.client,
                model_name=model_name,
                deployment_id=entry.deployment_id,
                proxy_base_url=key[1],
                proxy_gateway_api_key=entry.proxy_gateway_api_key,
                http_client=entry.http_client,
                registration_timeout=entry.registration_timeout,
            )
        except asyncio.CancelledError:
            entry.last_probe_at = asyncio.get_running_loop().time()
            _record_arena_metrics(**{"arena/registration_restore_success": 0.0})
            raise
        except Exception:
            # Reusing the original name is required by already-queued tasks.
            # A concurrent restore or a lost POST response can therefore look
            # like a failed create even though the exact route now exists.
            try:
                restored = await asyncio.wait_for(
                    entry.client.llm_proxy_exists_async(
                        model_name,
                        client=entry.http_client,
                        timeout=entry.registration_timeout,
                    ),
                    timeout=entry.registration_timeout,
                )
            except Exception:
                restored = False
            if not restored:
                entry.last_probe_at = asyncio.get_running_loop().time()
                _record_arena_metrics(**{"arena/registration_restore_success": 0.0})
                raise
            restored_target = entry.target
        entry.target = restored_target
        entry.known_missing = False
        entry.last_probe_at = asyncio.get_running_loop().time()
        _record_arena_metrics(**{"arena/registration_restore_success": 1.0})
        logger.info(
            "Restored missing Arena session gateway: model_id=%s, proxy_base_url=%s",
            model_name,
            key[1],
        )

        if missing_error is not None:
            raise missing_error

    async def _probe_while_active(
        self,
        key: tuple[str, str],
        expected_entry: _WorkerGatewayTarget,
    ) -> None:
        try:
            while True:
                await asyncio.sleep(expected_entry.probe_interval)
                async with self._lock:
                    entry = self._targets.get(key)
                    if self._closed or entry is not expected_entry or entry.users <= 0:
                        return
                    try:
                        await self._ensure_target_locked(key, entry)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.warning(
                            "Failed to restore Arena session gateway during "
                            "background probe: model_id=%s",
                            entry.target[1],
                            exc_info=True,
                        )
        except asyncio.CancelledError:
            return

    async def release(
        self,
        *,
        arena_base_url: str,
        proxy_base_url: str,
        http_client: httpx.AsyncClient,
        registration_timeout: float,
    ) -> None:
        key = (arena_base_url, proxy_base_url)
        probe_task: asyncio.Task[None] | None = None
        delete_entry: _WorkerGatewayTarget | None = None
        async with self._lock:
            entry = self._targets.get(key)
            if entry is None or entry.users <= 0:
                logger.error(
                    "Arena session gateway reference underflow: proxy_base_url=%s",
                    proxy_base_url,
                )
                _record_arena_metrics(**{"arena/cleanup_success": 0.0})
                return
            entry.users -= 1
            if entry.users == 0:
                probe_task = entry.probe_task
                entry.probe_task = None
            if not self.persistent and entry.users == 0:
                delete_entry = self._targets.pop(key)

        if probe_task is not None:
            probe_task.cancel()
            try:
                await probe_task
            except asyncio.CancelledError:
                pass

        if delete_entry is not None:
            try:
                await asyncio.wait_for(
                    delete_entry.client.delete_llm_proxy_async(
                        delete_entry.target[1],
                        client=http_client,
                        timeout=registration_timeout,
                    ),
                    timeout=registration_timeout,
                )
                logger.info(
                    "Deleted prompt-scoped Arena session gateway: model_id=%s",
                    delete_entry.target[1],
                )
                _record_arena_metrics(**{"arena/cleanup_success": 1.0})
            except Exception:
                logger.exception(
                    "Failed to delete prompt-scoped Arena session gateway: model_id=%s",
                    delete_entry.target[1],
                )
                _record_arena_metrics(**{"arena/cleanup_success": 0.0})

    def close(self) -> None:
        """Synchronously remove persistent registrations during worker destroy."""

        if self._closed:
            return
        self._closed = True
        entries = list(self._targets.values())
        self._targets.clear()
        for entry in entries:
            if entry.probe_task is not None:
                loop = entry.probe_task.get_loop()
                try:
                    if loop.is_running():
                        loop.call_soon_threadsafe(entry.probe_task.cancel)
                    elif not loop.is_closed():
                        entry.probe_task.cancel()
                except RuntimeError:
                    logger.warning(
                        "Failed to cancel Arena session gateway probe during "
                        "worker shutdown: model_id=%s",
                        entry.target[1],
                        exc_info=True,
                    )
            try:
                entry.client.delete_llm_proxy(entry.target[1])
                logger.info(
                    "Deleted worker-scoped Arena session gateway: model_id=%s",
                    entry.target[1],
                )
            except Exception:
                logger.exception(
                    "Failed to delete worker-scoped Arena session gateway: model_id=%s",
                    entry.target[1],
                )


def _open_directory_no_symlinks(path: Path) -> int:
    """Create/open an absolute directory path without traversing symlinks."""

    absolute_path = Path(os.path.abspath(path))
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory_fd = os.open(absolute_path.anchor, directory_flags)
    try:
        for part in absolute_path.parts[1:]:
            try:
                os.mkdir(part, mode=0o700, dir_fd=directory_fd)
            except FileExistsError:
                pass
            next_fd = os.open(part, directory_flags, dir_fd=directory_fd)
            os.close(directory_fd)
            directory_fd = next_fd
        return directory_fd
    except BaseException:
        os.close(directory_fd)
        raise


def _arena_task_type(data: dict[str, Any]) -> str:
    arena_task_type = data.get("arena_task_type", "unknown")
    if not isinstance(arena_task_type, str) or not arena_task_type.strip():
        return "unknown"
    return arena_task_type.strip()


class _ArenaTaskWaitTimeout(TimeoutError):
    """The local result deadline expired after a confirmed Arena task launch."""

    def __init__(self, task_id: str, timeout_seconds: float) -> None:
        self.task_id = task_id
        self.timeout_seconds = timeout_seconds
        super().__init__(
            f"Arena task {task_id} exceeded local wait of {timeout_seconds}s"
        )


class ArenaBackend(ScopedRolloutWorkflow):
    """Launch an Arena online task and use its returned reward for RL."""

    name = "arena"
    training_kwargs = staticmethod(training_kwargs)

    _SYSTEM_FAILURE_STATUSES = ArenaOpenAPIClient.FAILED_TASK_STATUSES - {
        "HARNESS_FAILED",
        "NO_OUTPUT",
        "TIMEOUT",
    }

    def __init__(
        self,
        econfig: dict[str, Any] | None = None,
        gen_args: dict[str, Any] | None = None,
        timeout: float = 3600.0,
        reject_terminal_task_failures: bool = False,
        recovery_directory: str | None = None,
        experiment_name: str = "",
        export_reward_validation_mask: bool = False,
    ) -> None:
        self.econfig = econfig or {}
        self.gen_args = gen_args or {}
        self.experiment_name = experiment_name
        self.export_reward_validation_mask = export_reward_validation_mask
        self.reject_terminal_task_failures = reject_terminal_task_failures
        self.timeout = float(self.econfig.get("timeout", timeout))
        self.registration_timeout = float(
            self.econfig.get("arena_registration_timeout", 180.0)
        )
        self.registration_probe_interval = float(
            self.econfig.get("arena_registration_probe_interval", 60.0)
        )
        if not math.isfinite(self.registration_probe_interval) or (
            self.registration_probe_interval <= 0
        ):
            raise ValueError(
                "arena_registration_probe_interval must be finite and positive"
            )
        self.request_timeout = float(self.econfig.get("arena_request_timeout", 60.0))
        if self.request_timeout <= 0:
            raise ValueError("arena_request_timeout must be positive")
        self.llm_route_mode = str(
            self.econfig.get("arena_llm_route_mode", "gateway") or "gateway"
        ).strip()
        if self.llm_route_mode not in {"direct", "gateway", "session_gateway"}:
            raise ValueError(
                "arena_llm_route_mode must be 'direct', 'gateway', or 'session_gateway'"
            )
        stream_configs = load_arena_stream_configs(self.econfig)
        self.stream_configs = {config.name: config for config in stream_configs}
        self.reward_mappings = {
            config.name: load_reward_mapping(
                config.reward_mapping_file, config.stream_id
            )
            for config in stream_configs
            if config.reward_mapping_file
        }
        self.harness_mappings = {
            config.name: load_harness_mapping(
                config.reward_mapping_file, config.stream_id
            )
            for config in self.stream_configs.values()
            if config.reward_mapping_file
        }
        self.default_stream_name = (
            stream_configs[0].name if len(stream_configs) == 1 else ""
        )
        self.reward_transforms = {
            config.name: (
                import_from_string(config.reward_transform_fn)
                if config.reward_transform_fn
                else None
            )
            for config in stream_configs
        }
        self._task_result: ContextVar[ArenaTaskResult | None] = ContextVar(
            "arena_task_result", default=None
        )
        self._task_result_dumped: ContextVar[bool] = ContextVar(
            "arena_task_result_dumped", default=False
        )
        self._task_failure_reason: ContextVar[str | None] = ContextVar(
            "arena_task_failure_reason", default=None
        )
        self._proxy_session_id: ContextVar[str] = ContextVar(
            "arena_proxy_session_id", default=""
        )
        self.result_dump_dir = str(
            self.econfig.get("arena_result_dump_dir", "") or ""
        ).strip()
        self.log_per_task_reward = self.econfig.get("arena_log_per_task_reward", False)
        self.response_validation_policy = self.econfig.get(
            "arena_response_validation_policy", "final_response"
        )
        _validate_response_validation_policy(self.response_validation_policy)
        self.result_dump_max_bytes = int(
            self.econfig.get("arena_result_dump_max_bytes", 1_000_000)
        )
        if self.result_dump_max_bytes <= 0:
            raise ValueError("arena_result_dump_max_bytes must be positive")
        self._result_dump_lock = asyncio.Lock()
        # Unit tests and callers that invoke the agent directly do not provide a
        # rollout-worker runtime. Keep their registration scoped to this agent.
        # Normal inline RL attaches a persistent registry to RemoteInfEngine.
        self._local_session_gateway_registry = _WorkerSessionGatewayRegistry(
            persistent=False
        )
        self.client = ArenaOpenAPIClient(
            base_url=str(self.econfig.get("arena_base_url", "")),
            timeout=self.timeout,
            poll_interval=float(self.econfig.get("arena_poll_interval", 5.0)),
            request_retries=int(self.econfig.get("arena_request_retries", 3)),
            group_recovery_enabled=bool(recovery_directory),
        )

        self.group_recovery = None
        if recovery_directory:
            from examples.arena.arena_recovery import ArenaRecovery

            self.group_recovery = ArenaRecovery(
                recovery_directory,
                self.client,
                stream_ids={
                    name: stream.stream_id
                    for name, stream in self.stream_configs.items()
                },
            )

    def record_group_metrics(
        self,
        data: dict[str, Any],
        rewards: list[float | None],
        group_size: int,
    ) -> None:
        """Record whether any of the k rollouts solved the Arena task."""
        if len(rewards) != group_size:
            raise ValueError(
                f"Expected {group_size} Arena rewards for pass@k, got {len(rewards)}"
            )
        arena_task_type = _arena_task_type(data)
        stream_config = self._stream_config_for_data(data)
        pass_count = sum(
            reward is not None and self._is_solved_reward(reward, stream_config)
            for reward in rewards
        )
        group_quality = {
            "all_correct": float(pass_count == group_size),
            "all_wrong": float(pass_count == 0),
            **{
                f"group_pass_count_{count}_ratio": float(count == pass_count)
                for count in range(group_size + 1)
            },
        }
        group_pass_distribution = {
            f"group_pass_{count}": float(count == pass_count)
            for count in range(group_size + 1)
        }
        _record_arena_metrics(
            **{
                "pass@k": float(pass_count > 0),
                f"{arena_task_type}/pass@k": float(pass_count > 0),
                f"stream/{stream_config.name}/pass@k": float(pass_count > 0),
                **group_pass_distribution,
                **group_quality,
                **{
                    f"{prefix}/{name}": value
                    for prefix in (
                        f"domain/{arena_task_type}",
                        f"stream/{stream_config.name}",
                    )
                    for name, value in group_quality.items()
                },
                f"domain/{arena_task_type}/pass@k": float(pass_count > 0),
            }
        )

    @staticmethod
    def _gameagent_outcome_code(raw: Any) -> str | None:
        """Read one consistent outcome; malformed fields never fall back to logs."""
        if not isinstance(raw, dict):
            return None
        codes = []
        if "outcome" in raw:
            outcome = raw["outcome"]
            if not isinstance(outcome, dict):
                return None
            codes.append(outcome.get("code"))
        if "outcome_code" in raw:
            codes.append(raw["outcome_code"])
        detail = raw.get("error")
        if isinstance(detail, str) and "GAMEAGENT_OUTCOME_CODE=" in detail:
            markers = _GAMEAGENT_OUTCOME_CODE_PATTERN.findall(detail)
            if len(markers) != detail.count("GAMEAGENT_OUTCOME_CODE="):
                return None
            codes.extend(markers)
        if not codes or any(
            not isinstance(code, str)
            or not _GAMEAGENT_OUTCOME_CODE_VALUE_PATTERN.fullmatch(code)
            for code in codes
        ):
            return None
        return codes[0] if len(set(codes)) == 1 else None

    @classmethod
    def _core_model_zero_failure_message(cls, raw: Any) -> str | None:
        """Identify a model-origin terminal failure in Arena's runner envelope."""
        if not isinstance(raw, dict):
            return None
        outcome = raw.get("outcome")
        harness = raw.get("harness")
        if not isinstance(outcome, dict) or not isinstance(harness, dict):
            return None
        if (
            outcome.get("class") != "agent"
            or outcome.get("source") != "core_model"
            or not isinstance(outcome.get("details"), dict)
            or set(outcome["details"]) != {"reason"}
            or not isinstance(outcome["details"]["reason"], str)
            or cls._gameagent_outcome_code(raw) != outcome.get("code")
            or harness.get("phase") != "agent"
            or harness.get("result_status") != "ERROR"
            or type(harness.get("exit_code")) is not int
            or harness["exit_code"] != 1
            or raw.get("failure") is not None
        ):
            return None
        code = outcome["code"]
        if harness.get("summary") != (
            f"GAMEAGENT_OUTCOME_CODE={code} GAMEAGENT_OUTCOME_CLASS=agent"
        ):
            return None
        return _CORE_MODEL_ZERO_FAILURE_MESSAGES.get(
            (code, outcome["details"]["reason"])
        )

    @classmethod
    def _core_context_zero_failure_message(cls, raw: Any) -> str | None:
        """Validate an agent context guard before treating it as a zero reward."""
        if not isinstance(raw, dict):
            return None
        outcome = raw.get("outcome")
        harness = raw.get("harness")
        if not isinstance(outcome, dict) or not isinstance(harness, dict):
            return None
        details = outcome.get("details")
        if (
            outcome.get("code") != "LLM_CONTEXT_WINDOW_EXCEEDED"
            or outcome.get("class") != "agent"
            or outcome.get("source") != "core_context_budget"
            or not isinstance(details, dict)
            or cls._gameagent_outcome_code(raw) != outcome["code"]
            or harness.get("phase") != "agent"
            or harness.get("result_status") != "ERROR"
            or type(harness.get("exit_code")) is not int
            or harness["exit_code"] != 1
            or raw.get("failure") is not None
            or harness.get("summary")
            != "GAMEAGENT_OUTCOME_CODE=LLM_CONTEXT_WINDOW_EXCEEDED "
            "GAMEAGENT_OUTCOME_CLASS=agent"
        ):
            return None
        # The current Core also emits this shape for byte-budget exhaustion;
        # token usage can therefore be below inputLimit. Match the native receipt.
        if set(details) == {"reason", "estimatedTokens", "inputLimit"}:
            if (
                not isinstance(details["reason"], str)
                or not details["reason"]
                or type(details["estimatedTokens"]) is not int
                or type(details["inputLimit"]) is not int
                or details["inputLimit"] < 0
                or details["estimatedTokens"] < 0
            ):
                return None
            return (
                f"context window limit exceeded: {details['reason']} "
                f"({details['estimatedTokens']} estimated tokens / "
                f"{details['inputLimit']} input tokens)"
            )
        if set(details) != {
            "byteLimit",
            "byteLimitExceeded",
            "bytes",
            "compactionEnabled",
            "estimatedTokens",
            "tokenLimit",
            "tokenLimitExceeded",
        }:
            return None
        for key in ("byteLimit", "bytes", "estimatedTokens", "tokenLimit"):
            if type(details[key]) is not int or details[key] <= 0:
                return None
        for key in (
            "byteLimitExceeded",
            "compactionEnabled",
            "tokenLimitExceeded",
        ):
            if type(details[key]) is not bool:
                return None
        byte_exceeded = details["bytes"] > details["byteLimit"]
        token_exceeded = details["estimatedTokens"] >= details["tokenLimit"]
        if (
            details["compactionEnabled"]
            or details["byteLimitExceeded"] != byte_exceeded
            or details["tokenLimitExceeded"] != token_exceeded
            or not (byte_exceeded or token_exceeded)
        ):
            return None
        return (
            "context window limit exceeded: compaction is disabled "
            f"({details['bytes']} bytes / {details['estimatedTokens']} estimated tokens)"
        )

    @classmethod
    def _is_structured_context_failure(cls, raw: Any) -> bool:
        """Recognize the terminal context code independently of its producer."""
        if not isinstance(raw, dict):
            return False
        outcome = raw.get("outcome")
        harness = raw.get("harness")
        if not isinstance(outcome, dict) or not isinstance(harness, dict):
            return False
        if (
            outcome.get("code") != "LLM_CONTEXT_WINDOW_EXCEEDED"
            or outcome.get("class") != "agent"
            or cls._gameagent_outcome_code(raw) != outcome["code"]
            or harness.get("phase") != "agent"
            or harness.get("result_status") != "ERROR"
            or type(harness.get("exit_code")) is not int
            or harness["exit_code"] != 1
            or raw.get("failure") is not None
            or harness.get("summary")
            != "GAMEAGENT_OUTCOME_CODE=LLM_CONTEXT_WINDOW_EXCEEDED "
            "GAMEAGENT_OUTCOME_CLASS=agent"
        ):
            return False
        # Keep validating the known local budget evidence, but do not require
        # provider outcomes to use that producer's details or error message.
        if outcome.get("source") == "core_context_budget":
            return cls._core_context_zero_failure_message(raw) is not None
        return True

    @classmethod
    def _is_core_invalid_tool_json_failure(cls, raw: Any) -> bool:
        """Identify the legacy Core error after its label filter drops our code.

        This envelope alone is not model attribution: callers must also have
        the proxy's session-scoped InvalidToolCallError and a matching receipt.
        """
        return cls._is_core_proxy_model_failure(raw, InvalidToolCallError.code)

    @classmethod
    def _is_core_proxy_model_failure(cls, raw: Any, code: str) -> bool:
        """Recognize a proxy error envelope; local typed evidence is still required."""
        if not isinstance(raw, dict):
            return False
        outcome = raw.get("outcome")
        harness = raw.get("harness")
        if not isinstance(outcome, dict) or not isinstance(harness, dict):
            return False
        details = outcome.get("details")
        if not isinstance(details, dict):
            return False
        source = outcome.get("source")
        return (
            outcome.get("code") == "LLM_RESPONSE_FAILED"
            and cls._gameagent_outcome_code(raw) == "LLM_RESPONSE_FAILED"
            and outcome.get("class") == "infrastructure"
            and isinstance(source, str)
            and source in {"provider_stream", "provider_http"}
            and details.get("errorShape") == "object"
            and details.get("errorType") == "invalid_request_error"
            and details.get("code") in (None, code)
            and details.get("reason") in (None, code)
            and details.get("eventType")
            == ("error" if source == "provider_stream" else "http_error")
            and (source != "provider_http" or details.get("httpStatus") == 422)
            and harness.get("phase") == "agent"
            and harness.get("result_status") == "ERROR"
            and type(harness.get("exit_code")) is int
            and harness["exit_code"] == 1
            and harness.get("summary")
            == "GAMEAGENT_OUTCOME_CODE=LLM_RESPONSE_FAILED "
            "GAMEAGENT_OUTCOME_CLASS=infrastructure"
            and raw.get("failure") is None
        )

    @classmethod
    def _core_terminal_failure_error(
        cls, receipt: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Validate a completed prefix followed by one failed Core turn."""
        turns = receipt.get("turn_statuses")
        errors = receipt.get("error")
        if (
            not isinstance(turns, list)
            or not turns
            or turns[-1] != "failed"
            or any(turn != "completed" for turn in turns[:-1])
            or not isinstance(errors, list)
            or len(errors) != len(turns)
            or any(error is not None for error in errors[:-1])
        ):
            return None
        # Completed turns have no error; the final failed turn owns the outcome.
        # The continuation budget belongs to the runner, not failure attribution.
        multiple_turns = len(turns) > 1
        if multiple_turns or "continuations" in receipt:
            continuations = receipt.get("continuations")
            if type(continuations) is not int or continuations != len(turns) - 1:
                return None
        delivery = receipt.get("delivery")
        if not multiple_turns:
            # Observational runners can report their configured policy without
            # performing a delivery. Do not accept execution results or failures.
            if delivery is not None and (
                not isinstance(delivery, dict)
                or set(delivery) != {"policy", "independent_blender_reopen"}
                or delivery["policy"] != "observation_only"
                or delivery["independent_blender_reopen"] is not False
                or cls._has_harness_receipt_system_failure(receipt)
            ):
                return None
        elif (
            "delivery" not in receipt
            or (
                delivery is not None
                and (
                    not isinstance(delivery, dict)
                    or delivery.get("status") != "incomplete"
                )
            )
            or receipt.get("failure") is not None
            or any(
                receipt.get(flag, False) is not False
                for flag in (
                    "observed_runner_timeout",
                    "observed_external_interruption",
                )
            )
            or (
                "collection" in receipt
                and (
                    not isinstance(receipt["collection"], dict)
                    or receipt["collection"].get("status") != "OK"
                )
            )
        ):
            return None
        terminal_error = errors[-1]
        if (
            not isinstance(terminal_error, dict)
            or not isinstance(terminal_error.get("message"), str)
            or not terminal_error["message"]
        ):
            return None
        return terminal_error

    @staticmethod
    def _core_terminal_diagnostics_match(
        details: Any, *, tool_failure: bool, model_execution_timeout: bool = False
    ) -> bool:
        """Reject service hints and bind legacy tool failures to the last turn."""
        if not isinstance(details, dict):
            return False
        signals = details.get("diagnosticSignals")
        if signals is not None and (
            not isinstance(signals, dict)
            or any(
                signals.get(hint, False) is not False
                for hint in ("authenticationHint", "overloadHint", "rateLimitHint")
            )
        ):
            return False
        if (
            model_execution_timeout
            or tool_failure
            and not (
                details.get("code") == "invalid_tool_json"
                or details.get("reason") == "invalid_tool_json"
            )
        ):
            # A session flag may refer to an earlier, completed turn. The
            # legacy Core drops our code, so bind its terminal diagnostic
            # to the exact typed proxy error instead of guessing from it.
            expected_message = (
                ModelExecutionTimeoutError.message.encode("utf-8")
                if model_execution_timeout
                else _PROXY_INVALID_TOOL_JSON_MESSAGE
            )
            expected_digest = (
                hashlib.sha256(expected_message).hexdigest()
                if model_execution_timeout
                else _PROXY_INVALID_TOOL_JSON_SHA256
            )
            if (
                not isinstance(signals, dict)
                or signals.get("messageSha256") != expected_digest
                or any(
                    type(signals.get(field)) is not int
                    or signals[field] != len(expected_message)
                    for field in ("messageBytes", "messageScannedChars")
                )
            ):
                return False
        return True

    @classmethod
    def _core_tool_argument_budget_failure_message(cls, raw: Any) -> str | None:
        """Identify a model tool call exceeding the native decoder's byte budget."""
        if not isinstance(raw, dict):
            return None
        outcome = raw.get("outcome")
        harness = raw.get("harness")
        if not isinstance(outcome, dict) or not isinstance(harness, dict):
            return None
        details = outcome.get("details")
        if (
            outcome.get("code") != "LLM_RESPONSE_FAILED"
            or outcome.get("class") != "agent"
            or outcome.get("source") != "core_tool_decoder"
            or cls._gameagent_outcome_code(raw) != "LLM_RESPONSE_FAILED"
            or not isinstance(details, dict)
            or set(details) != {"budget", "code", "limit", "observed"}
            or details["budget"] != "argument_bytes"
            or details["code"] != "tool_call_budget_exceeded"
            or type(details["limit"]) is not int
            or type(details["observed"]) is not int
            or details["limit"] <= 0
            or details["observed"] <= details["limit"]
            or harness.get("phase") != "agent"
            or harness.get("result_status") != "ERROR"
            or type(harness.get("exit_code")) is not int
            or harness["exit_code"] != 1
            or harness.get("summary")
            != "GAMEAGENT_OUTCOME_CODE=LLM_RESPONSE_FAILED GAMEAGENT_OUTCOME_CLASS=agent"
            or raw.get("failure") is not None
        ):
            return None
        return (
            "tool_call_budget_exceeded: argument_bytes "
            f"(limit {details['limit']}, observed {details['observed']})"
        )

    @staticmethod
    def _has_harness_receipt_system_failure(receipt: dict[str, Any]) -> bool:
        """Reject explicit runner, collection, or interruption failures."""
        return (
            receipt.get("failure") is not None
            or any(
                receipt.get(flag, False) is not False
                for flag in (
                    "observed_runner_timeout",
                    "observed_external_interruption",
                )
            )
            or (
                "collection" in receipt
                and (
                    not isinstance(receipt["collection"], dict)
                    or receipt["collection"].get("status") != "OK"
                )
            )
        )

    @classmethod
    def _is_core_execution_timeout(cls, raw: Any) -> bool:
        """Identify the runner's agent process deadline, not a provider timeout."""
        if not isinstance(raw, dict):
            return False
        outcome = raw.get("outcome")
        harness = raw.get("harness")
        if not isinstance(outcome, dict) or not isinstance(harness, dict):
            return False
        return (
            cls._gameagent_outcome_code(raw) == "AGENT_RUN_TIMEOUT"
            and outcome.get("class") == "agent"
            and outcome.get("source") == "runner_deadline"
            and outcome.get("details") == {"reason": "process_deadline"}
            and harness.get("phase") == "agent"
            and harness.get("result_status") == "ERROR"
            and type(harness.get("exit_code")) is int
            and harness["exit_code"] == 1
            and harness.get("summary")
            == "GAMEAGENT_OUTCOME_CODE=AGENT_RUN_TIMEOUT GAMEAGENT_OUTCOME_CLASS=agent"
            and raw.get("failure") is None
        )

    @classmethod
    def _is_core_execution_timeout_failure(cls, raw: Any, receipt: Any) -> bool:
        """Bind a trainable deadline to the native process termination receipt.

        A killed runner can leave its final turn in progress. The proxy owns the
        completed interactions and independently vetoes service errors before
        exporting that prefix with zero reward.
        """
        if not cls._is_core_execution_timeout(raw) or not isinstance(receipt, dict):
            return False
        native_raw = receipt.get("raw")
        turns = receipt.get("turn_statuses")
        errors = receipt.get("error")
        delivery = receipt.get("delivery")
        if (
            receipt.get("implementation") != "rust-core-runtime"
            or receipt.get("status") != "ERROR"
            or type(receipt.get("exit_code")) is not int
            or receipt["exit_code"] not in (-9, -15)
            or receipt.get("summary") != raw["harness"]["summary"]
            or cls._has_harness_receipt_system_failure(receipt)
            or not isinstance(turns, list)
            or not turns
            or turns[-1] != "inProgress"
            or any(turn != "completed" for turn in turns[:-1])
            or not isinstance(errors, list)
            or len(errors) != len(turns)
            or any(error is not None for error in errors)
            or (
                delivery is not None
                and (
                    not isinstance(delivery, dict)
                    or delivery.get("status") != "incomplete"
                )
            )
            or not isinstance(native_raw, dict)
            or not isinstance(native_raw.get("outcome"), dict)
            or cls._gameagent_outcome_code(native_raw) != "AGENT_RUN_TIMEOUT"
            or cls._has_harness_receipt_system_failure(native_raw)
        ):
            return False
        return all(
            native_raw["outcome"].get(field) == raw["outcome"].get(field)
            for field in ("code", "class", "source", "details")
        )

    @staticmethod
    def _is_tool_call_budget_exceeded_message(message: Any) -> bool:
        """Recognize the runner's explicit tool-argument byte budget failure."""
        if not isinstance(message, str):
            return False
        match = re.fullmatch(
            r"tool_call_budget_exceeded: argument_bytes "
            r"\(limit ([0-9]{1,20}), observed ([0-9]{1,20})\)",
            message,
        )
        if match is None:
            return False
        limit, observed = map(int, match.groups())
        return 0 < limit < observed

    @classmethod
    def _is_core_agent_zero_failure(
        cls,
        raw: Any,
        receipt: Any,
        *,
        invalid_tool_json: bool = False,
        model_execution_timeout: bool = False,
    ) -> bool:
        """Match the terminal model failure, including completed continuations."""
        message = cls._core_model_zero_failure_message(raw)
        budget_message = cls._core_tool_argument_budget_failure_message(raw)
        if message is None:
            message = budget_message
        if message is None:
            message = cls._core_context_zero_failure_message(raw)
        context_failure = cls._is_structured_context_failure(raw)
        tool_failure = invalid_tool_json and cls._is_core_invalid_tool_json_failure(raw)
        timeout_failure = model_execution_timeout and cls._is_core_proxy_model_failure(
            raw, ModelExecutionTimeoutError.code
        )
        if (
            message is None
            and not context_failure
            and not tool_failure
            and not timeout_failure
        ) or not isinstance(receipt, dict):
            return False
        if (
            receipt.get("implementation") != "rust-core-runtime"
            or receipt.get("status") != "ERROR"
            or type(receipt.get("exit_code")) is not int
            or receipt["exit_code"] != 1
            or receipt.get("summary") != raw["harness"]["summary"]
        ):
            return False
        if (
            budget_message is not None or timeout_failure
        ) and cls._has_harness_receipt_system_failure(receipt):
            return False
        terminal_error = cls._core_terminal_failure_error(receipt)
        if terminal_error is None:
            return False
        multiple_turns = len(receipt["turn_statuses"]) > 1
        if timeout_failure:
            details = raw["outcome"]["details"]

            def label(value: str | None) -> str:
                return "None" if value is None else f'Some("{value}")'

            expected_message = (
                "model reported a streaming error "
                f"(event={details['eventType']}, code={label(details.get('code'))}, "
                f"type={label(details['errorType'])}, "
                f"reason={label(details.get('reason'))})"
            )
            allowed_messages = {expected_message}
            if details["eventType"] == "http_error":
                allowed_messages.update(
                    {
                        "model HTTP status 422",
                        "model HTTP status 422 Unprocessable Entity",
                    }
                )
            if terminal_error["message"] not in allowed_messages:
                return False
        if (
            message is not None
            and terminal_error["message"] != message
            and not (
                message == "model stopped with reason: length"
                and terminal_error["message"]
                == "provider terminal response includes final usage"
            )
        ):
            return False
        if (
            not timeout_failure
            and (tool_failure or multiple_turns)
            and _HARNESS_SYSTEM_ERROR_PATTERN.search(terminal_error["message"])
        ):
            return False
        expected = raw["outcome"]
        for outcome in (
            terminal_error.get("outcome"),
            receipt.get("raw", {}).get("outcome")
            if isinstance(receipt.get("raw"), dict)
            else None,
        ):
            if not isinstance(outcome, dict) or any(
                outcome.get(field) != expected.get(field)
                for field in ("code", "class", "source", "details")
            ):
                return False
        return not (
            multiple_turns or timeout_failure
        ) or cls._core_terminal_diagnostics_match(
            expected.get("details"),
            tool_failure=tool_failure,
            model_execution_timeout=timeout_failure,
        )

    @staticmethod
    def _is_abbreviated_runner_failure(raw: Any) -> bool:
        """Recognize Arena's error-only wrapper, including adopted Harness tasks."""
        if not isinstance(raw, dict) or set(raw) != {"error"}:
            return False
        detail = raw["error"]
        return (
            isinstance(detail, str)
            and re.match(
                r"harness: (?:adopted harness: )?"
                r"harness agent phase exited with code 1: ",
                detail,
            )
            is not None
            and re.search(
                r"harness: running task lifecycle(?: for [^\n]*)? "
                r"\(runner=[^\n)]+/runner\)",
                detail,
            )
            is not None
        )

    @classmethod
    def _harness_result_format(
        cls,
        raw: Any,
    ) -> Literal["native", "native-runner", "gameagent", "legacy-claude"] | None:
        """Identify the envelope before validation, including broken receipts.

        Presence of reserved fields identifies a family even if their values are
        invalid. Multiple families are ambiguous, never an ordered parser list.
        """
        if not isinstance(raw, dict):
            return None
        detail = raw.get("error")
        detail = detail if isinstance(detail, str) else ""
        native = any(
            isinstance(key, str) and key.startswith("native") for key in raw
        ) or any(
            key in raw for key in ("runTerminals", "runFailures", "exportedRunCount")
        )
        # Recognize the older native wrapper too, without treating it as a v1
        # health receipt. This prevents a partial wrapper becoming legacy data.
        native = native or raw.get("harness") == "AReaLHarness"
        gameagent = (
            "outcome" in raw
            or "outcome_code" in raw
            or "GAMEAGENT_OUTCOME_CODE=" in detail
            or "gameagent.envarena:" in detail
        )
        claude = "harness: harness agent phase exited with code" in detail.lower() and (
            "harness: agent phase error: claude " in detail.lower()
            or "(claude=" in detail
        )
        runner = "implementation" in raw or (
            (
                isinstance(raw.get("harness"), dict)
                or cls._is_abbreviated_runner_failure(raw)
            )
            and not any((native, gameagent, claude))
        )
        if sum((native, runner, gameagent, claude)) != 1:
            return None
        if native:
            return "native"
        if runner:
            return "native-runner"
        return "gameagent" if gameagent else "legacy-claude"

    @staticmethod
    def _is_runner_context_failure(raw: dict[str, Any]) -> bool:
        """Validate the runner terminal receipt or Arena's abbreviated envelope.

        Requires a typed proxy overflow at the caller. Arena currently returns
        only the beginning of the harness log, not the terminal receipt. Normal
        setup/collect timeout settings in that prefix are not timeout failures.
        Proxy system errors remain a separate, sticky veto in the workflow.
        """
        if "implementation" in raw:
            if (
                raw["implementation"] != "rust-core-runtime"
                or raw.get("status") != "ERROR"
                or type(raw.get("exit_code")) is not int
                or raw["exit_code"] != 1
                or raw.get("execution_state") != "exited"
                or raw.get("unconfirmed_tools") != []
                or raw.get("unconfirmed_tool_count") != 0
                or raw.get("delivery") is not None
            ):
                return False
            for field in (
                "turn_statuses",
                "recorded_turn_statuses",
                "root_turn_statuses",
            ):
                statuses = raw.get(field)
                if (
                    not isinstance(statuses, list)
                    or not statuses
                    or any(status != "failed" for status in statuses)
                ):
                    return False
            errors = raw.get("error")
            return (
                isinstance(errors, list)
                and bool(errors)
                and all(
                    isinstance(error, dict)
                    and re.fullmatch(
                        r"model reported a streaming error \(event=error, "
                        r'code=Some\("context_length_exceeded"\), '
                        r'type=Some\("context_length_exceeded"\), reason=None\)',
                        str(error.get("message", "")),
                    )
                    is not None
                    for error in errors
                )
            )
        detail = raw.get("error", "")
        if not isinstance(detail, str):
            return False
        # Ignore only known lifecycle configuration records, not actual timeout
        # failures or later collect/export/provider errors in the same log.
        detail = re.sub(
            r"running (?:setup|collect) hook \(timeout=[0-9.hms]+\)",
            "running hook",
            detail,
        )
        if _HARNESS_SYSTEM_ERROR_PATTERN.search(detail):
            return False
        harness = raw.get("harness")
        return (
            isinstance(harness, dict)
            and harness.get("phase") == "agent"
            and harness.get("result_status") == "ERROR"
            and type(harness.get("exit_code")) is int
            and harness["exit_code"] == 1
        )

    @classmethod
    def _is_runner_model_failure(cls, raw: dict[str, Any], receipt: Any) -> bool:
        """Accept explicit native model failures with a healthy runner envelope."""

        abbreviated = cls._is_abbreviated_runner_failure(raw)
        if not isinstance(receipt, dict) or not (
            cls._is_runner_context_failure(raw) or abbreviated
        ):
            return False
        if abbreviated:
            detail = re.sub(
                r"running (?:setup|collect) hook \(timeout=[0-9.hms]+\)",
                "running hook",
                raw["error"],
            )
            collection = receipt.get("collection")
            if (
                _HARNESS_SYSTEM_ERROR_PATTERN.search(detail)
                or "delivery" not in receipt
                or receipt.get("failure") is not None
                or not isinstance(collection, dict)
                or collection.get("status") != "OK"
                or type(collection.get("file_count")) is not int
                or collection["file_count"] < 0
            ):
                return False
        if (
            receipt.get("implementation") != "rust-core-runtime"
            or cls._harness_result_format(receipt) != "native-runner"
            or receipt.get("raw") is not None
            or receipt.get("status") != "ERROR"
            or type(receipt.get("exit_code")) is not int
            or receipt["exit_code"] != 1
            or receipt.get("delivery") is not None
            or receipt.get("turn_statuses") != ["failed"]
            or cls._has_harness_receipt_system_failure(receipt)
        ):
            return False
        errors = receipt.get("error")
        if (
            not isinstance(errors, list)
            or len(errors) != 1
            or not isinstance(errors[0], dict)
            or not isinstance(errors[0].get("message"), str)
        ):
            return False
        # Structured outcomes require Core admission and matching envelopes;
        # a runner message alone cannot override their attribution or health.
        if "outcome" in errors[0]:
            return False
        message = errors[0]["message"]
        return (
            message == "model stopped with reason: length"
            or message == "model stopped without visible output or tool calls"
            or cls._is_tool_call_budget_exceeded_message(message)
            or re.fullmatch(
                r"context window limit exceeded: compaction is disabled "
                r"\([1-9][0-9]* bytes / [1-9][0-9]* estimated tokens\)",
                message,
            )
            is not None
        )

    @classmethod
    def _harness_failure_reason(cls, error: BaseException | None) -> str | None:
        """Identify verified model failure causes before trajectory filtering.

        The metric describes the Harness cause, not whether the proxy can export
        usable interactions. Reuse admission checks to exclude unhealthy receipts.
        """
        if (
            not isinstance(error, ArenaTaskFailedError)
            or error.status != "HARNESS_FAILED"
            or error.result is None
            or not cls._is_model_attributed_harness_failure(error)
        ):
            return None
        raw = error.result.raw
        result_format = cls._harness_result_format(raw)
        if result_format == "gameagent":
            if cls._core_tool_argument_budget_failure_message(raw) is not None:
                return "tool_call_argument_bytes_exceeded"
            if (
                cls._core_model_zero_failure_message(raw)
                == (
                    _CORE_MODEL_ZERO_FAILURE_MESSAGES[
                        ("LLM_RESPONSE_FAILED", "empty_completion")
                    ]
                )
            ):
                return "empty_completion"
        elif result_format == "native-runner" and cls._is_runner_model_failure(
            raw, error.harness_result
        ):
            # Admission above validates a single terminal error in this receipt.
            message = error.harness_result["error"][0]["message"]
            if cls._is_tool_call_budget_exceeded_message(message):
                return "tool_call_argument_bytes_exceeded"
            if message == "model stopped without visible output or tool calls":
                return "empty_completion"
        return None

    @classmethod
    def _is_tool_call_budget_failure(cls, error: BaseException | None) -> bool:
        """Retain the budget predicate for callers using the upstream helper."""
        return cls._harness_failure_reason(error) == "tool_call_argument_bytes_exceeded"

    @staticmethod
    def _is_native_model_failure(raw: Any) -> bool:
        """Require a complete, healthy native receipt with only model failures."""
        if not isinstance(raw, dict):
            return False
        if (
            type(raw.get("nativeRlReceiptVersion")) is not int
            or raw.get("nativeRlReceiptVersion") != 1
            or raw.get("nativeExecutionHealthy") is not True
            or raw.get("nativeExportHealthy") is not True
            or raw.get("status") != "ERROR"
            or raw.get("trajectoryHealth") != "healthy"
            or raw.get("nativeStopReason") != "completed"
            or "nativeFailure" not in raw
            or raw["nativeFailure"] is not None
        ):
            return False
        terminals = raw.get("runTerminals")
        failures = raw.get("runFailures")
        if (
            not isinstance(terminals, dict)
            or not terminals
            or type(raw.get("exportedRunCount")) is not int
            or raw.get("exportedRunCount") != len(terminals)
            or not isinstance(failures, list)
            or not failures
        ):
            return False
        if any(
            not isinstance(run_id, str)
            or not run_id
            or terminal not in ("run.completed", "run.failed")
            for run_id, terminal in terminals.items()
        ):
            return False
        failed_runs = {
            run_id for run_id, terminal in terminals.items() if terminal == "run.failed"
        }
        seen = set()
        for failure in failures:
            if not isinstance(failure, dict):
                return False
            run_id = failure.get("runId")
            if (
                not isinstance(run_id, str)
                or run_id not in failed_runs
                or run_id in seen
            ):
                return False
            error = failure.get("error")
            if (
                not isinstance(error, dict)
                or error.get("code") != "RUNTIME_EXECUTION_FAILED"
            ):
                return False
            details = error.get("details")
            native = (
                details.get("runtimeFailure") if isinstance(details, dict) else None
            )
            if not isinstance(native, dict) or (
                native.get("code") != "DSH_PUBLIC_ANSWER_MISSING"
                or native.get("reason") != "public_answer_missing"
            ):
                return False
            seen.add(run_id)
        return seen == failed_runs

    @classmethod
    def _gameagent_outcome_metric_code(cls, raw: Any) -> str:
        """Normalize Harness outcomes to the bounded metric cardinality."""

        code = cls._gameagent_outcome_code(raw)
        return code if code in HARNESS_OUTCOME_METRIC_CODES else "OTHER"

    @staticmethod
    def _is_abbreviated_whitebox_failure(raw: Any) -> bool:
        """Recognize Arena's adopted Whitebox wrapper without Harness metadata."""
        if not isinstance(raw, dict) or set(raw) != {"error"}:
            return False
        detail = raw["error"]
        return (
            isinstance(detail, str)
            and re.match(
                r"harness: (?:adopted harness: )?"
                r"harness agent phase exited with code 1: ",
                detail,
            )
            is not None
            and re.search(
                r"\(runner=[^\n)]+/skills/scene-whitebox-unified-b-bridge/"
                r"scripts/runner\.py\)",
                detail,
            )
            is not None
            and "GAMEAGENT_OUTCOME_CODE=" not in detail
        )

    @classmethod
    def _is_whitebox_execution_timeout(cls, error: ArenaTaskFailedError) -> bool:
        """Accept only the bridge's explicit execution deadline, not generic kills."""
        lifecycle = error.whitebox_lifecycle
        raw = error.result.raw if error.result is not None else None
        if not isinstance(lifecycle, dict) or not isinstance(raw, dict):
            return False
        abbreviated = cls._is_abbreviated_whitebox_failure(raw)
        # An existing terminal receipt may precede a collection/exit deadline.
        # Do not overwrite it or bypass conflicting result-family evidence.
        if (
            (not abbreviated and cls._harness_result_format(raw) != "native-runner")
            or error.harness_result is not None
            or (
                not abbreviated
                and (
                    not isinstance(raw.get("harness"), dict)
                    or raw["harness"].get("phase") != "agent"
                )
            )
            or raw.get("outcome")
            or raw.get("outcome_code")
            or raw.get("failure") is not None
            or raw.get("trajectoryHealth", "healthy") != "healthy"
            or raw.get("status", "ERROR") != "ERROR"
        ):
            return False
        return (
            lifecycle.get("schema") == "whitebox-runner-lifecycle/v1"
            and lifecycle.get("trigger") == "BRIDGE_EXECUTION_DEADLINE"
            and lifecycle.get("status") == "INTERRUPTED"
            and lifecycle.get("remaining_pids") == []
            and lifecycle.get("native_receipt_synthesized") is False
            and type(lifecycle.get("native_exit_code")) is int
            and lifecycle["native_exit_code"] in (-9, -15)
        )

    @classmethod
    def _is_model_attributed_harness_failure(
        cls,
        error: ArenaTaskFailedError,
        *,
        context_overflow: bool = False,
        invalid_tool_json: bool = False,
        model_execution_timeout: bool = False,
    ) -> bool:
        """Select one result family, then apply only that family's admission rules."""
        result = error.result
        raw = result.raw if result is not None else None
        if cls._is_whitebox_execution_timeout(error):
            return True
        result_format = cls._harness_result_format(raw)
        if result_format is None:
            return False
        if "trajectoryHealth" in raw and raw["trajectoryHealth"] != "healthy":
            return False
        if raw.get("failure") is not None:
            return False
        if "status" in raw and raw["status"] != "ERROR":
            return False
        if result_format == "native-runner":
            if cls._is_abbreviated_runner_failure(raw) and result.score != 0.0:
                return False
            receipt = error.harness_result
            if isinstance(receipt, dict) and cls._has_harness_receipt_system_failure(
                receipt
            ):
                return False
            # An earlier proxy overflow cannot override a conflicting terminal
            # receipt. Without a receipt, retain the typed-overflow fallback.
            return (
                context_overflow
                and cls._is_runner_context_failure(raw)
                and (
                    receipt is None
                    or isinstance(receipt, dict)
                    and cls._is_runner_context_failure(receipt)
                )
            ) or cls._is_runner_model_failure(raw, receipt)
        if (
            result_format == "gameagent"
            and result is not None
            and result.score == 0.0
            and (
                (
                    result.status == "HARNESS_FAILED"
                    and cls._is_core_execution_timeout_failure(
                        raw, error.harness_result
                    )
                )
                or cls._is_core_agent_zero_failure(
                    raw,
                    error.harness_result,
                    invalid_tool_json=invalid_tool_json,
                    model_execution_timeout=model_execution_timeout,
                )
            )
        ):
            return True
        detail = raw.get("error")
        if detail is not None and not isinstance(detail, str):
            return False
        detail = detail or ""
        # Explicit runtime/provider errors cannot be overridden by a model code
        # or by an overflow from an earlier request in the same trajectory.
        if _HARNESS_SYSTEM_ERROR_PATTERN.search(detail):
            return False
        if result_format == "native":
            return cls._is_native_model_failure(raw)
        if result_format == "gameagent":
            return cls._gameagent_outcome_code(raw) in _GAMEAGENT_MODEL_FAILURE_CODES
        normalized = detail.lower()
        if normalized.count(_CLAUDE_AGENT_ERROR_MARKER) != 1:
            return False
        _, _, reason = normalized.partition(_CLAUDE_AGENT_ERROR_MARKER)
        # EnvArena runs collect after the agent error, then logs that error
        # again. Keep multiline error details, but do not interpret collect
        # output as the Claude reason. The whole-log system veto above still
        # applies, and a conflicting repeated error is not model attribution.
        records = _CLAUDE_LIFECYCLE_RECORD_PATTERN.split(reason)
        if len(records) > 1 and records[-2] != "claude reported error:":
            # A truncated collect log can hide a later infrastructure failure.
            return False
        reason = records[0].strip()
        for marker, body in zip(records[1::2], records[2::2], strict=True):
            if marker == "claude reported error:" and body.strip() != reason:
                return False
        if reason:
            return _CLAUDE_MODEL_ERROR_PATTERN.search(reason) is not None
        # Some Claude result events omit their error detail. Only the proxy's
        # typed overflow can attribute that otherwise empty agent error.
        return context_overflow

    @classmethod
    def classify_proxy_failure(
        cls,
        error: Exception,
        *,
        context_overflow: bool,
        interaction_count: int,
        invalid_tool_json: bool = False,
        model_execution_timeout: bool = False,
    ) -> str:
        """Retain model-attributed failures using the identified Harness format.

        Format detection and admission are separate. An invalid native receipt,
        conflicting outcome, or infrastructure error cannot be rescued by a
        different parser or an earlier overflow. The proxy independently rejects
        service errors and must successfully export usable interactions.
        """
        if not isinstance(error, ArenaTaskFailedError):
            return "system_failure_reject"
        if error.status in cls._SYSTEM_FAILURE_STATUSES:
            return "system_failure_reject"
        if (
            error.status == "HARNESS_FAILED"
            and interaction_count > 0
            and cls._is_model_attributed_harness_failure(
                error,
                context_overflow=context_overflow,
                invalid_tool_json=invalid_tool_json,
                model_execution_timeout=model_execution_timeout,
            )
        ):
            return "model_failure_zero"
        return "unknown_failure_reject"

    def should_reject_failed_sample(self, error: Exception, disposition: str) -> bool:
        """Drop a failed Arena sample while retaining healthy group siblings."""
        if not self.reject_terminal_task_failures:
            return False
        if isinstance(error, _ArenaTaskWaitTimeout):
            return disposition == "system_failure_reject"
        if not isinstance(error, ArenaTaskFailedError):
            return False
        # Keep terminal system failures consistent with classify_proxy_failure:
        # the failed task stays unscored without invalidating healthy siblings.
        # OpenAIProxyWorkflow still propagates proxy service errors first.
        if error.status in self._SYSTEM_FAILURE_STATUSES:
            return disposition == "system_failure_reject"
        return (
            error.status in {"HARNESS_FAILED", "NO_OUTPUT", "TIMEOUT"}
            and disposition == "unknown_failure_reject"
        )

    def augment_exported_interactions(
        self, interactions: dict[str, InteractionWithTokenLogpReward]
    ) -> None:
        """Expose row validity when the training recipe selects binary shaping."""
        if self.export_reward_validation_mask:
            from examples.swe.efficiency import add_reward_validation_mask

            add_reward_validation_mask(interactions)

    def get_episode_reward_for_export(
        self,
        data: dict[str, Any],
        reward: float,
        *,
        export_style: str,
    ) -> float | None:
        """Opt successful Arena concat episodes into segment reward assignment.

        The proxy validates and scores the full conversation graph before tensor
        serialization removes parent links. Arena's terminal score applies to
        the whole episode, including context-compaction requests.
        """
        result = self._task_result.get()
        if (
            export_style == "concat"
            and result is not None
            and result.status in {"OK", "DONE"}
            and math.isfinite(reward)
        ):
            return reward
        return None

    def get_response_validation_policy_for_export(
        self,
        data: dict[str, Any],
        reward: float,
        *,
        export_style: str,
    ) -> ResponseValidationPolicy:
        """Opt successful artifact episodes into external-score validation only."""
        if (
            self.get_episode_reward_for_export(data, reward, export_style=export_style)
            is None
        ):
            return "final_response"
        return self.response_validation_policy

    def get_failure_reward_for_export(
        self, data: dict[str, Any], *, export_style: str
    ) -> float | None:
        """Score every valid concat segment after approved model-failure recovery.

        Called only after the proxy workflow's failure classification and system
        error veto. The cache still validates the conversation graph, preserving
        explicit process rewards and rejecting ambiguous unscored branches.
        """
        return 0.0 if export_style == "concat" else None

    def record_episode_metrics(
        self,
        data: dict[str, Any],
        reward: float,
    ) -> None:
        """Record reward metrics after a valid interaction export."""
        result = self._task_result.get()
        stream_config = self._stream_config_for_data(data)
        arena_task_type = _arena_task_type(data)
        metrics = {
            "training_score": float(reward),
            f"stream/{stream_config.name}/training_score": float(reward),
        }
        if result is not None and result.score is not None:
            metrics.update(
                {
                    "arena_score": result.score,
                    # Compatibility alias: this has always meant the scalar score,
                    # never the heterogeneous Arena ``raw`` object.
                    "raw_reward": result.score,
                    f"{arena_task_type}/raw_reward": result.score,
                    f"domain/{arena_task_type}/raw_reward": result.score,
                    "arena_raw_present": float(result.raw is not None),
                    "arena_trace_present": float(result.trace_id is not None),
                    "arena_artifacts_present": float(result.artifacts_uri is not None),
                    f"stream/{stream_config.name}/arena_score": result.score,
                }
            )
        if result is not None:
            reward_metrics = arena_reward_metrics(
                sub_scores=result.sub_scores, raw=result.raw, score=result.score
            )
            # Grader-defined components are only comparable within their stream.
            metrics.update(
                {
                    f"stream/{stream_config.name}/{key}": value
                    for key, value in reward_metrics.items()
                }
            )
        try:
            _record_arena_metrics(**metrics)
            if (
                self.log_per_task_reward
                and result is not None
                and result.score is not None
            ):
                data_id = str(data.get("data_id") or "").strip()
                if data_id:
                    stats_tracker.get("debug").scalar(
                        **{f"task/{data_id}/raw_reward": result.score}
                    )
            _record_arena_domain_reward(reward, arena_task_type)
        finally:
            self._task_result.set(None)
            self._task_result_dumped.set(False)
            self._task_failure_reason.set(None)

    def get_episode_metadata(self) -> dict[str, str]:
        """Return bounded identifiers used to join rollout and Arena audits."""

        metadata: dict[str, str] = {}
        session_id = self._proxy_session_id.get()
        if session_id:
            metadata["session_id"] = session_id
        result = self._task_result.get()
        if result is None:
            return metadata
        metadata.update(
            {
                "arena_task_id": result.task_id,
                "arena_status": result.status,
            }
        )
        if result.status == "HARNESS_FAILED":
            metadata["harness_outcome_code"] = self._gameagent_outcome_metric_code(
                result.raw
            )
            reason = self._task_failure_reason.get()
            if reason is not None:
                metadata["harness_failure_reason"] = reason
        return metadata

    async def persist_episode_result(
        self,
        data: dict[str, Any],
        reward: float | None,
    ) -> None:
        """Persist the final reward after proxy-level failure recovery."""

        result = self._task_result.get()
        if result is None or self._task_result_dumped.get():
            return
        await self._dump_task_result(
            data,
            self._stream_config_for_data(data),
            result,
            training_score=None if reward is None else float(reward),
        )
        self._task_result_dumped.set(True)

    def get_session_metadata(self, data: dict[str, Any]) -> dict[str, Any]:
        """Supply generation defaults for requests that omit these fields."""
        del data
        metadata = {"generation_args": dict(self.gen_args)} if self.gen_args else {}
        auxiliary_prompts = self.econfig.get("arena_auxiliary_system_prompts", [])
        if auxiliary_prompts:
            if not isinstance(auxiliary_prompts, list) or any(
                not isinstance(prompt, str) or not prompt
                for prompt in auxiliary_prompts
            ):
                raise ValueError(
                    "Arena auxiliary system prompts must be nonempty strings"
                )
            metadata["auxiliary_system_prompts"] = list(auxiliary_prompts)
        return metadata

    async def record_failure_disposition(
        self,
        data: dict[str, Any],
        error: Exception,
        disposition: str,
    ) -> None:
        """Audit rejected results now; recovered failures use the final reward hook."""

        if isinstance(error, ArenaTaskFailedError) and error.result is not None:
            self._task_result.set(error.result)
        if disposition == "model_failure_zero":
            return
        await self.persist_episode_result(data, None)

    async def _maintain_gateway_registration(
        self,
        *,
        model_name: str,
        deployment_id: str,
        proxy_base_url: str,
        proxy_api_key: str,
        protocol: LLMProtocol,
        client: httpx.AsyncClient,
    ) -> None:
        """Keep a prompt route alive while colocated training pauses generation."""
        while True:
            await asyncio.sleep(self.registration_probe_interval)
            try:
                present = await asyncio.wait_for(
                    self.client.renew_llm_proxy_async(
                        model_name, client=client, timeout=self.registration_timeout
                    ),
                    timeout=self.registration_timeout,
                )
                if not present:
                    await asyncio.wait_for(
                        self.client.register_llm_proxy_async(
                            model_name=model_name,
                            upstream_base_url=proxy_base_url,
                            upstream_api_key=proxy_api_key,
                            deployment_id=deployment_id,
                            protocol=protocol,
                            client=client,
                            timeout=self.registration_timeout,
                        ),
                        timeout=self.registration_timeout,
                    )
                _record_arena_metrics(**{"arena/registration_renew_success": 1.0})
            except asyncio.CancelledError:
                raise
            except Exception:
                _record_arena_metrics(**{"arena/registration_renew_success": 0.0})
                logger.warning(
                    "Failed to renew active Arena gateway registration: model_id=%s",
                    model_name,
                )

    async def aclose(self) -> None:
        """Release local registrations. Worker-owned registrations outlive a prompt."""
        await asyncio.to_thread(self._local_session_gateway_registry.close)

    async def run_episode(
        self, task: dict[str, Any], proxy: ProxyEndpoint
    ) -> EpisodeOutcome:
        """Execute one Stream row, preserving terminal receipts for proxy adjudication."""
        try:
            reward = await self._run(
                task,
                base_url=proxy.base_url,
                api_key=proxy.api_key,
                session_id=proxy.session_id,
                http_client=proxy.http_client,
                proxy_gateway_api_key=proxy.gateway_api_key,
                proxy_session_token=proxy.session_token,
                worker_runtime=proxy.worker_runtime,
            )
        except ArenaConfigurationError:
            # Keep configuration errors fatal for the trainer's recovery policy.
            raise
        except ArenaTaskFailedError as exc:
            if exc.result is not None:
                self._task_result.set(exc.result)
            metadata = self.get_episode_metadata()
            metadata.update(arena_task_id=exc.task_id, arena_status=exc.status)
            if exc.status == "HARNESS_FAILED":
                return _HarnessFailure(exc, metadata)
            return EpisodeOutcome(
                status="env_error", reason=exc.status, metadata=metadata
            )
        except (ArenaAPIError, httpx.RequestError, TimeoutError) as exc:
            if self.group_recovery is not None:
                # The recovery policy needs the original route and status for
                # service probes, including result-route 404s.
                raise
            return EpisodeOutcome(
                status="env_error",
                reason=type(exc).__name__,
                metadata=self.get_episode_metadata(),
            )
        return EpisodeOutcome(reward=reward, metadata=self.get_episode_metadata())

    async def _run(
        self,
        data: dict[str, Any],
        **extra_kwargs: Any,
    ) -> float:
        """Launch the row's task with the current rollout proxy session."""
        self._task_result.set(None)
        self._task_result_dumped.set(False)
        self._task_failure_reason.set(None)
        self._proxy_session_id.set("")
        error: BaseException | None = None
        try:
            return await self._run_task(data, **extra_kwargs)
        except BaseException as exc:
            error = exc
            raise
        finally:
            self._record_attempt_metrics(data, error)

    def _record_attempt_metrics(
        self, data: dict[str, Any], error: BaseException | None
    ) -> None:
        """Count calls and observed terminal results before trajectory filtering.

        Local cancellation/timeouts do not establish the remote task's outcome.
        Keep them in the call denominator, outside the terminal-result denominator.
        """
        cancelled = isinstance(error, asyncio.CancelledError)
        failure_reason = self._harness_failure_reason(error)
        self._task_failure_reason.set(failure_reason)
        metrics = {
            "task_attempt/success": float(error is None),
            "task_attempt/error": float(error is not None and not cancelled),
            "task_attempt/cancelled": float(cancelled),
        }
        result = self._task_result.get()
        status = result.status if result is not None else None
        if isinstance(error, ArenaTaskFailedError):
            status = error.status
            result = error.result or result
        terminal_statuses = ArenaOpenAPIClient.FAILED_TASK_STATUSES | {"DONE", "OK"}
        if status in terminal_statuses:
            is_harness_error = status == "HARNESS_FAILED"
            success = status in {"DONE", "OK"}
            outcome_code = (
                self._gameagent_outcome_metric_code(result.raw)
                if is_harness_error and result is not None
                else None
            )
            metrics["harness_success"] = float(success)
            metrics["harness_error"] = float(is_harness_error)
            metrics["task_error"] = float(not success)
            for terminal_status in sorted(terminal_statuses):
                metrics[f"task_status/{terminal_status}"] = float(
                    status == terminal_status
                )
            for code in _GAMEAGENT_OUTCOME_METRIC_CODES:
                metrics[f"harness_error/{code}"] = float(outcome_code == code)
            metrics["harness_error/OTHER"] = float(
                is_harness_error and outcome_code not in _GAMEAGENT_OUTCOME_METRIC_CODES
            )
            metrics["harness_error/tool_call_budget_exceeded_rate"] = float(
                failure_reason == "tool_call_argument_bytes_exceeded"
            )
            metrics["harness_error/tool_call_argument_bytes_exceeded"] = float(
                failure_reason == "tool_call_argument_bytes_exceeded"
            )
            metrics["harness_error/empty_completion"] = float(
                failure_reason == "empty_completion"
            )
        stream_name = get_arena_stream_name(data) or self.default_stream_name
        scope = workflow_context.stat_scope()
        scopes = [scope]
        if stream_name:
            scopes.append(f"{scope}/stream/{stream_name}")
            metrics.update(
                {f"stream/{stream_name}/{key}": value for key, value in metrics.items()}
            )
        for prefix in scopes:
            capture_counter(f"{prefix}/task_attempt_count")
            if status in terminal_statuses:
                capture_counter(f"{prefix}/task_result_count")
        _record_arena_metrics(**metrics)

    async def _run_task(
        self,
        data: dict[str, Any],
        **extra_kwargs: Any,
    ) -> float:
        stream_config = self._stream_config_for_data(data)
        stream_id = str(data.get("stream_id") or stream_config.stream_id or "")
        data_id = str(data.get("data_id") or "")
        llm_protocol: LLMProtocol = data.get(
            "llm_protocol", stream_config.llm_protocol or "chat_completions"
        )
        proxy_base_url = extra_kwargs.get("base_url")
        proxy_api_key = extra_kwargs.get("api_key")
        proxy_session_id = str(extra_kwargs.get("session_id") or "").strip()
        self._proxy_session_id.set(proxy_session_id)
        arena_http_client: httpx.AsyncClient | None = extra_kwargs.get(
            "arena_http_client"
        ) or extra_kwargs.get("http_client")

        if not stream_id:
            raise ValueError("stream_id is required for ArenaBackend")
        if not data_id:
            raise ValueError("data_id is required for ArenaBackend")
        if not proxy_base_url:
            raise ValueError("base_url is required for ArenaBackend")
        if not proxy_api_key:
            raise ValueError("api_key is required for ArenaBackend")
        if self.llm_route_mode in {"direct", "session_gateway"} and not (
            proxy_session_id and _ARENA_SESSION_ID_PATTERN.fullmatch(proxy_session_id)
        ):
            raise ValueError(
                "a valid session_id is required when arena_llm_route_mode is "
                "'direct' or 'session_gateway'"
            )
        proxy_gateway_api_key = str(
            extra_kwargs.get("proxy_gateway_api_key") or ""
        ).strip()
        proxy_session_token = str(extra_kwargs.get("proxy_session_token") or "").strip()
        worker_runtime = extra_kwargs.get("worker_runtime")
        get_version = getattr(worker_runtime, "get_version", None)
        # Snapshot the rollout weight version before asynchronous setup can advance
        # it. Arena's metadata values must be strings.
        task_metadata = {"step": str(get_version())} if callable(get_version) else None
        if self.llm_route_mode == "session_gateway" and not (
            proxy_gateway_api_key and proxy_session_token
        ):
            raise ValueError(
                "proxy_gateway_api_key and proxy_session_token are required when "
                "arena_llm_route_mode='session_gateway'"
            )
        self._validate_row_reward_ref(data, stream_config)
        harness = self._expected_harness(data, stream_config)
        if self.harness_mappings.get(stream_config.name):
            expected_protocol = (
                stream_config.llm_protocol
                if stream_config.harness_override and stream_config.llm_protocol
                else infer_llm_protocol_from_harness(harness)
            )
            llm_protocol = data.get("llm_protocol", expected_protocol)
            if llm_protocol != expected_protocol:
                raise ValueError("Arena row LLM protocol mismatch with task Harness")
        else:
            self._validate_row_llm_protocol(llm_protocol, stream_config)
        if arena_http_client is None:
            async with httpx.AsyncClient(timeout=self.request_timeout) as check_client:
                await self._validate_live_reward_ref(
                    stream_id, stream_config, check_client
                )
        else:
            await self._validate_live_reward_ref(
                stream_id, stream_config, arena_http_client
            )

        suffix = uuid.uuid4().hex[:12]
        model_name = f"stream-areal-{suffix}"
        deployment_id = str(uuid.uuid4())
        registered_model_id = model_name
        registered_url = str(proxy_base_url).rstrip("/")
        launch_api_key = str(proxy_api_key)
        launch_task_envs = dict(stream_config.task_envs)
        registration_created = False
        registration_keepalive: asyncio.Task[None] | None = None
        session_gateway_acquired = False
        session_gateway_registry: _WorkerSessionGatewayRegistry | None = None
        session_gateway_key = str(proxy_base_url).rstrip("/")
        owns_client = arena_http_client is None
        client = arena_http_client or httpx.AsyncClient(timeout=self.timeout)
        launch_recorded = False
        launched_task_id: str | None = None

        def record_launch_success(task_id: str | None) -> None:
            nonlocal launch_recorded, launched_task_id
            launched_task_id = task_id
            if not launch_recorded:
                _record_arena_metrics(**{"arena/launch_success": 1.0})
                launch_recorded = True

        async def audit_incomplete_task(status: str) -> None:
            if not launched_task_id:
                return
            # The client cancels the launched job before propagating a local
            # cancellation/timeout. Keep the local failure receipt unscored.
            incomplete_result = ArenaTaskResult(
                task_id=launched_task_id,
                status=status,
                score=None,
            )
            self._task_result.set(incomplete_result)
            await self._dump_task_result(
                data,
                stream_config,
                incomplete_result,
                training_score=None,
            )
            self._task_result_dumped.set(True)

        try:
            if self.llm_route_mode == "gateway":
                # Registration POST retries can have an uncertain-success
                # outcome, so always attempt exact-name cleanup afterward.
                registration_created = True
                try:
                    (
                        registered_url,
                        registered_model_id,
                    ) = await asyncio.wait_for(
                        self.client.register_llm_proxy_async(
                            model_name=model_name,
                            upstream_base_url=str(proxy_base_url),
                            upstream_api_key=str(proxy_api_key),
                            deployment_id=deployment_id,
                            protocol=llm_protocol,
                            client=client,
                            timeout=self.registration_timeout,
                        ),
                        timeout=self.registration_timeout,
                    )
                except Exception:
                    _record_arena_metrics(**{"arena/registration_success": 0.0})
                    _record_arena_metrics(**{"arena/call_success": 0.0})
                    raise
                registration_keepalive = asyncio.create_task(
                    self._maintain_gateway_registration(
                        model_name=registered_model_id,
                        deployment_id=deployment_id,
                        proxy_base_url=str(proxy_base_url),
                        proxy_api_key=str(proxy_api_key),
                        protocol=llm_protocol,
                        client=client,
                    )
                )
                launch_api_key = self.client.llm_gateway_api_key
                _record_arena_metrics(**{"arena/registration_success": 1.0})
                logger.info(
                    "Registered Arena LLM proxy: model_name=%s, model_id=%s, "
                    "registered_url=%s, protocol=%s",
                    model_name,
                    registered_model_id,
                    registered_url,
                    llm_protocol,
                )
            elif self.llm_route_mode == "direct":
                # The launch API injects these values into the Harness.  Route
                # directly with the existing least-privilege per-session key;
                # this avoids a control-plane model registration for every leaf.
                proxy_host = urlparse(registered_url).hostname
                if not proxy_host:
                    raise ValueError(
                        f"Direct Arena LLM route has no hostname: {registered_url!r}"
                    )
                no_proxy_hosts = [
                    host.strip()
                    for host in str(
                        launch_task_envs.get("NO_PROXY")
                        or launch_task_envs.get("no_proxy")
                        or ""
                    ).split(",")
                    if host.strip()
                ]
                if proxy_host not in no_proxy_hosts:
                    no_proxy_hosts.append(proxy_host)
                no_proxy = ",".join(no_proxy_hosts)
                launch_task_envs.update(
                    {
                        "ANTHROPIC_BASE_URL": registered_url,
                        "ANTHROPIC_API_KEY": launch_api_key,
                        "OPENAI_BASE_URL": registered_url,
                        "OPENAI_API_KEY": launch_api_key,
                        # ARCA installs an egress gateway in Harness sandboxes.
                        # The rollout proxy is a cluster-private address and
                        # must bypass that gateway to remain reachable.
                        "NO_PROXY": no_proxy,
                        "no_proxy": no_proxy,
                    }
                )
                _record_arena_metrics(**{"arena/direct_route": 1.0})
                logger.info(
                    "Using direct Arena LLM route: model_name=%s, protocol=%s, "
                    "session_id=%s",
                    model_name,
                    llm_protocol,
                    proxy_session_id,
                )
            else:
                session_gateway_registry = self._session_gateway_registry(
                    worker_runtime
                )
                (
                    registered_url,
                    registered_model_id,
                ) = await session_gateway_registry.acquire(
                    arena_client=self.client,
                    proxy_base_url=session_gateway_key,
                    proxy_gateway_api_key=proxy_gateway_api_key,
                    http_client=client,
                    registration_timeout=self.registration_timeout,
                    probe_interval=self.registration_probe_interval,
                )
                session_gateway_acquired = True
                launch_api_key = self.client.llm_gateway_api_key
                custom_headers = str(
                    launch_task_envs.get("ANTHROPIC_CUSTOM_HEADERS") or ""
                ).strip()
                session_headers = (
                    f"X-Session-Id: {proxy_session_id}\n"
                    f"X-Session-Token: {proxy_session_token}"
                )
                launch_task_envs["ANTHROPIC_CUSTOM_HEADERS"] = (
                    f"{custom_headers}\n{session_headers}"
                    if custom_headers
                    else session_headers
                )
                _record_arena_metrics(**{"arena/session_gateway_route": 1.0})
                logger.info(
                    "Using Arena session gateway route: model_id=%s, "
                    "protocol=%s, session_id=%s",
                    registered_model_id,
                    llm_protocol,
                    proxy_session_id,
                )
            logger.info(
                f"Launching Arena task: stream_id={stream_id}, data_id={data_id}"
            )
            reward_kwargs = {}
            if stream_config.reward_mapping_file:
                ref = self._expected_reward_ref(data, stream_config)
                reward_kwargs["reward"] = f"{ref.key}@{ref.version}"
            task_deadline = asyncio.timeout(self.timeout)
            try:
                async with task_deadline:
                    task_result_or_score = await self.client.launch_one_task_result(
                        stream_id=stream_id,
                        data_id=data_id,
                        model_name=registered_model_id,
                        proxy_base_url=registered_url,
                        proxy_api_key=launch_api_key,
                        session_id=proxy_session_id,
                        harness=harness,
                        task_envs=launch_task_envs,
                        experiment=self.experiment_name,
                        metadata=task_metadata,
                        client=client,
                        on_launch_success=record_launch_success,
                        **reward_kwargs,
                    )
            except ArenaTaskFailedError as exc:
                _record_arena_metrics(**{"arena/terminal_success": 0.0})
                _record_arena_metrics(**{"arena/call_success": 0.0})
                if exc.result is not None:
                    self._task_result.set(exc.result)
                    if exc.status == "HARNESS_FAILED" and (
                        self._harness_result_format(exc.result.raw) == "native-runner"
                        or self._is_abbreviated_whitebox_failure(exc.result.raw)
                        or self._core_model_zero_failure_message(exc.result.raw)
                        is not None
                        or self._core_tool_argument_budget_failure_message(
                            exc.result.raw
                        )
                        is not None
                        or self._is_structured_context_failure(exc.result.raw)
                        or self._is_core_invalid_tool_json_failure(exc.result.raw)
                        or self._is_core_proxy_model_failure(
                            exc.result.raw, ModelExecutionTimeoutError.code
                        )
                        or self._is_core_execution_timeout(exc.result.raw)
                    ):
                        try:
                            exc.harness_result = (
                                await self.client.get_harness_result_async(
                                    exc.task_id,
                                    client=client,
                                    timeout=min(self.request_timeout, 15.0),
                                )
                            )
                        except Exception:
                            logger.warning(
                                "Failed to fetch Harness receipt for task %s; "
                                "keeping the failure unscored.",
                                exc.task_id,
                                exc_info=True,
                            )
                if (
                    exc.status == "HARNESS_FAILED"
                    and isinstance(harness, str)
                    and harness.split("@", 1)[0] == "whitebox-unified-b-areal"
                ):
                    try:
                        exc.whitebox_lifecycle = (
                            await self.client.get_whitebox_lifecycle_async(
                                exc.task_id,
                                client=client,
                                timeout=min(self.request_timeout, 15.0),
                            )
                        )
                    except Exception:
                        logger.warning(
                            "Failed to fetch Whitebox lifecycle for task %s; "
                            "deadline recovery unavailable.",
                            exc.task_id,
                            exc_info=True,
                        )
                raise
            except asyncio.CancelledError:
                await audit_incomplete_task("LOCAL_WAIT_CANCELLED")
                if launch_recorded:
                    _record_arena_metrics(**{"arena/terminal_success": 0.0})
                _record_arena_metrics(**{"arena/call_success": 0.0})
                logger.warning(
                    "Arena task wait cancelled locally: task_id=%s data_id=%s",
                    launched_task_id or "unknown",
                    data_id,
                )
                raise
            except TimeoutError as exc:
                if launch_recorded:
                    _record_arena_metrics(**{"arena/terminal_success": 0.0})
                else:
                    _record_arena_metrics(**{"arena/launch_success": 0.0})
                _record_arena_metrics(**{"arena/call_success": 0.0})
                # An inner client timeout can also arrive after launch. Only
                # our own expired deadline identifies a sample-local failure.
                if not task_deadline.expired():
                    raise
                await audit_incomplete_task("LOCAL_WAIT_TIMEOUT")
                logger.warning(
                    "Arena task wait timed out: task_id=%s data_id=%s "
                    "timeout_seconds=%s",
                    launched_task_id or "unknown",
                    data_id,
                    self.timeout,
                )
                if launch_recorded and launched_task_id:
                    raise _ArenaTaskWaitTimeout(launched_task_id, self.timeout) from exc
                raise
            except Exception:
                if launch_recorded:
                    _record_arena_metrics(**{"arena/terminal_success": 0.0})
                else:
                    _record_arena_metrics(**{"arena/launch_success": 0.0})
                _record_arena_metrics(**{"arena/call_success": 0.0})
                raise
            if isinstance(task_result_or_score, ArenaTaskResult):
                task_result = task_result_or_score
            elif isinstance(task_result_or_score, Real) and not isinstance(
                task_result_or_score, bool
            ):
                # Compatibility for existing custom fakes and older clients.
                task_result = ArenaTaskResult(
                    task_id=launched_task_id or "legacy-result",
                    status="DONE",
                    score=float(task_result_or_score),
                )
            else:
                raise ArenaAPIError(
                    "Arena launch returned neither ArenaTaskResult nor numeric score"
                )
            self._task_result.set(task_result)
            try:
                if task_result.score is None:
                    raise ArenaAPIError("Successful Arena task result is missing score")
                if not math.isfinite(task_result.score):
                    raise ArenaAPIError("Successful Arena task score must be finite")
                reward = self._transform_reward(task_result.score, data, stream_config)
            except Exception:
                await self._dump_task_result(
                    data,
                    stream_config,
                    task_result,
                    training_score=None,
                )
                self._task_result_dumped.set(True)
                _record_arena_metrics(**{"arena/terminal_success": 1.0})
                _record_arena_metrics(**{"arena/result_processing_success": 0.0})
                _record_arena_metrics(**{"arena/call_success": 0.0})
                raise
            _record_arena_metrics(**{"arena/result_processing_success": 1.0})
            _record_arena_metrics(**{"arena/terminal_success": 1.0})
            _record_arena_metrics(**{"arena/call_success": 1.0})
        finally:
            if registration_keepalive is not None:
                # Stop renewal/restoration before DELETE, including cancellation,
                # so the background task cannot resurrect a finished route.
                registration_keepalive.cancel()
                with suppress(asyncio.CancelledError):
                    await registration_keepalive
            if session_gateway_acquired and session_gateway_registry is not None:
                await session_gateway_registry.release(
                    arena_base_url=self.client.base_url,
                    proxy_base_url=session_gateway_key,
                    http_client=client,
                    registration_timeout=self.registration_timeout,
                )
            elif registration_created:
                try:
                    await asyncio.wait_for(
                        self.client.delete_llm_proxy_async(
                            registered_model_id,
                            client=client,
                            timeout=self.registration_timeout,
                        ),
                        timeout=self.registration_timeout,
                    )
                    logger.info(
                        "Deleted Arena LLM proxy registration: model_id=%s",
                        registered_model_id,
                    )
                    _record_arena_metrics(**{"arena/cleanup_success": 1.0})
                except Exception:
                    logger.exception(
                        "Failed to delete Arena LLM proxy registration: model_id=%s",
                        registered_model_id,
                    )
                    _record_arena_metrics(**{"arena/cleanup_success": 0.0})
            if owns_client:
                await client.aclose()
        logger.info(
            f"Finished Arena task: stream_id={stream_id}, data_id={data_id}, "
            f"reward={reward}"
        )
        self._task_result.set(task_result)
        return reward

    def _session_gateway_registry(
        self, worker_runtime: Any | None
    ) -> _WorkerSessionGatewayRegistry:
        """Return the registry owned by this rollout worker.

        ``RemoteInfEngine`` survives across prompt submissions even though each
        submission reconstructs this agent. Keeping the registry on that
        runtime makes registration cardinality equal the number of proxy
        workers, not the number of prompts or samples.
        """

        if worker_runtime is None:
            return self._local_session_gateway_registry

        registry = getattr(worker_runtime, _WORKER_GATEWAY_REGISTRY_ATTR, None)
        if registry is None:
            registry = _WorkerSessionGatewayRegistry(persistent=True)
            setattr(worker_runtime, _WORKER_GATEWAY_REGISTRY_ATTR, registry)
        if not isinstance(registry, _WorkerSessionGatewayRegistry):
            raise TypeError(
                f"{_WORKER_GATEWAY_REGISTRY_ATTR} is not an Arena gateway registry"
            )

        register_cleanup = getattr(worker_runtime, "register_destroy_callback", None)
        if not callable(register_cleanup):
            raise TypeError(
                "worker_runtime must provide register_destroy_callback for "
                "persistent Arena session gateway cleanup"
            )
        register_cleanup(_WORKER_GATEWAY_CLEANUP_KEY, registry.close)
        return registry

    def _stream_config_for_data(self, data: dict[str, Any]) -> ArenaStreamConfig:
        stream_name = str(data.get("arena_stream_name") or self.default_stream_name)
        if not stream_name:
            raise ValueError("arena_stream_name is required for a multi-Stream run")
        try:
            stream_config = self.stream_configs[stream_name]
        except KeyError as exc:
            raise ValueError(f"Unknown Arena Stream name: {stream_name!r}") from exc
        row_stream_id = str(data.get("stream_id") or "")
        if (
            row_stream_id
            and stream_config.stream_id
            and row_stream_id != stream_config.stream_id
        ):
            raise ValueError(
                f"Arena row Stream mismatch for {stream_name!r}: "
                f"{row_stream_id!r} != {stream_config.stream_id!r}"
            )
        return stream_config

    def _expected_harness(
        self, data: dict[str, Any], stream_config: ArenaStreamConfig
    ) -> str:
        mapping = self.harness_mappings.get(stream_config.name, {})
        data_id = str(data.get("data_id") or "")
        if mapping and data_id not in mapping:
            raise ValueError(f"Arena Harness mapping has no data_id {data_id!r}")
        expected = stream_config.harness_override or (
            mapping[data_id] if mapping else stream_config.harness
        )
        if data.get("harness") and data["harness"] != expected:
            raise ValueError("Arena row Harness mismatch with effective binding")
        return expected

    def _expected_reward_ref(
        self, data: dict[str, Any], stream_config: ArenaStreamConfig
    ) -> ArenaRewardRefConfig:
        if stream_config.reward_mapping_file:
            mapping = self.reward_mappings[stream_config.name]
            data_id = str(data.get("data_id") or "")
            if data_id not in mapping:
                raise ValueError(f"Arena reward mapping has no data_id {data_id!r}")
            return mapping[data_id]
        return stream_config.expected_reward_ref

    def _validate_row_reward_ref(
        self, data: dict[str, Any], stream_config: ArenaStreamConfig
    ) -> None:
        expected = self._expected_reward_ref(data, stream_config)
        row_key = str(data.get("reward_ref_key") or "")
        row_version = str(data.get("reward_ref_version") or "")
        if expected.key and (row_key, row_version) != (
            expected.key,
            expected.version,
        ):
            raise ValueError(
                f"Arena row reward_ref mismatch for {stream_config.name!r}: "
                f"{row_key}@{row_version} != {expected.key}@{expected.version}"
            )

    @staticmethod
    def _validate_row_llm_protocol(
        row_protocol: str, stream_config: ArenaStreamConfig
    ) -> None:
        if row_protocol not in ("anthropic", "responses", "chat_completions"):
            raise ValueError(f"Unsupported Arena row LLM protocol: {row_protocol!r}")
        if stream_config.llm_protocol and row_protocol != stream_config.llm_protocol:
            raise ValueError(
                f"Arena row LLM protocol mismatch for {stream_config.name!r}: "
                f"{row_protocol!r} != {stream_config.llm_protocol!r}"
            )

    async def _validate_live_reward_ref(
        self,
        stream_id: str,
        stream_config: ArenaStreamConfig,
        client: httpx.AsyncClient,
    ) -> None:
        """Fail before launch when a Stream's default grader has drifted."""

        expected = stream_config.expected_reward_ref
        if not expected.key:
            return
        try:
            stream = await asyncio.wait_for(
                self.client.resolve_stream_async(
                    stream_id,
                    client=client,
                    timeout=self.request_timeout,
                ),
                timeout=self.request_timeout,
            )
            actual = stream.get("default_reward_ref")
            if not isinstance(actual, dict):
                raise ArenaConfigurationError(
                    f"Arena Stream {stream_config.name!r} has no default_reward_ref"
                )
            actual_key = actual.get("key")
            actual_version = actual.get("version")
            if (actual_key, actual_version) != (expected.key, expected.version):
                raise ArenaConfigurationError(
                    f"Arena Stream {stream_config.name!r} reward_ref drifted before "
                    f"launch: expected {expected.key}@{expected.version}, got "
                    f"{actual_key}@{actual_version}"
                )
        except Exception:
            _record_arena_metrics(**{"arena/reward_ref_validation_success": 0.0})
            raise
        _record_arena_metrics(**{"arena/reward_ref_validation_success": 1.0})

    def _transform_reward(
        self,
        reward: float,
        data: dict[str, Any],
        stream_config: ArenaStreamConfig | None = None,
    ) -> float:
        """Apply the configured Arena reward mapping at the RL boundary."""
        if stream_config is None:
            stream_config = self._stream_config_for_data(data)
        reward_transform = self.reward_transforms[stream_config.name]
        if reward_transform is not None:
            transform_kwargs = (
                {"reward_threshold": stream_config.reward_threshold}
                if stream_config.reward_threshold is not None
                else {}
            )
            transformed = float(reward_transform(reward, data, **transform_kwargs))
            if not math.isfinite(transformed):
                raise ValueError(
                    f"Arena reward transform for {stream_config.name!r} returned "
                    f"a non-finite value: {transformed}"
                )
            return transformed
        if stream_config.reward_threshold is not None:
            return float(reward >= stream_config.reward_threshold)
        return reward

    async def _dump_task_result(
        self,
        data: dict[str, Any],
        stream_config: ArenaStreamConfig,
        result: ArenaTaskResult,
        *,
        training_score: float | None,
    ) -> None:
        """Optionally append one bounded result envelope to a private audit shard."""

        if not self.result_dump_dir:
            return
        expected_ref = self._expected_reward_ref(data, stream_config)

        def encode_record() -> bytes:
            raw_json = json.dumps(result.raw, ensure_ascii=False, separators=(",", ":"))
            raw_size_bytes = len(raw_json.encode("utf-8"))
            raw_truncated = raw_size_bytes > self.result_dump_max_bytes
            sub_scores_json = json.dumps(
                result.sub_scores, ensure_ascii=False, separators=(",", ":")
            )
            sub_scores_size_bytes = len(sub_scores_json.encode("utf-8"))
            sub_scores_truncated = sub_scores_size_bytes > self.result_dump_max_bytes
            record = {
                "arena_stream_name": stream_config.name,
                "stream_id": str(data.get("stream_id") or stream_config.stream_id),
                "data_id": str(data.get("data_id") or ""),
                "task_id": result.task_id,
                "arena_task_id": result.task_id,
                "session_id": self._proxy_session_id.get() or None,
                "status": result.status,
                "harness_outcome_code": (
                    self._gameagent_outcome_metric_code(result.raw)
                    if result.status == "HARNESS_FAILED"
                    else None
                ),
                "expected_harness": self._expected_harness(data, stream_config),
                "expected_reward_ref": {
                    "key": expected_ref.key,
                    "version": expected_ref.version,
                },
                "arena_score": result.score,
                "training_score": training_score,
                "sub_scores": None if sub_scores_truncated else result.sub_scores,
                "sub_scores_present": result.sub_scores is not None,
                "sub_scores_size_bytes": sub_scores_size_bytes,
                "sub_scores_truncated": sub_scores_truncated,
                "raw": None if raw_truncated else result.raw,
                "raw_present": result.raw is not None,
                "raw_size_bytes": raw_size_bytes,
                "raw_truncated": raw_truncated,
                "artifacts_uri": result.artifacts_uri,
                "trace_id": result.trace_id,
                "computed_at": result.computed_at,
            }
            return (
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            ).encode("utf-8")

        try:
            encoded = await asyncio.to_thread(encode_record)
        except (TypeError, ValueError):
            logger.exception(
                "Failed to encode Arena result audit record: task_id=%s",
                result.task_id,
            )
            _record_arena_metrics(**{"arena/result_dump_success": 0.0})
            return
        dump_dir = Path(self.result_dump_dir)
        dump_path = (
            dump_dir / f"arena_results_{socket.gethostname()}_{os.getpid()}.jsonl"
        )

        def append_record() -> None:
            directory_fd = _open_directory_no_symlinks(dump_dir)
            try:
                directory_stat = os.fstat(directory_fd)
                if not stat.S_ISDIR(directory_stat.st_mode):
                    raise NotADirectoryError(str(dump_dir))
                if directory_stat.st_uid != os.geteuid():
                    raise PermissionError(
                        f"Arena result directory must be owned by uid "
                        f"{os.geteuid()}: {dump_dir}"
                    )
                os.fchmod(directory_fd, 0o700)
                file_descriptor = os.open(
                    dump_path.name,
                    os.O_APPEND | os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=directory_fd,
                )
                try:
                    file_stat = os.fstat(file_descriptor)
                    if not stat.S_ISREG(file_stat.st_mode):
                        raise OSError(
                            f"Arena result shard must be a regular file: {dump_path}"
                        )
                    if file_stat.st_uid != os.geteuid():
                        raise PermissionError(
                            f"Arena result shard must be owned by uid "
                            f"{os.geteuid()}: {dump_path}"
                        )
                    os.fchmod(file_descriptor, 0o600)
                    with os.fdopen(file_descriptor, "ab", closefd=False) as output:
                        output.write(encoded)
                finally:
                    os.close(file_descriptor)
            finally:
                os.close(directory_fd)

        try:
            async with self._result_dump_lock:
                await asyncio.to_thread(append_record)
        except Exception:
            logger.exception(
                "Failed to persist Arena result audit record: task_id=%s",
                result.task_id,
            )
            _record_arena_metrics(**{"arena/result_dump_success": 0.0})
        else:
            _record_arena_metrics(**{"arena/result_dump_success": 1.0})

    def _is_solved_reward(
        self, reward: float, stream_config: ArenaStreamConfig
    ) -> bool:
        if self.reward_transforms[stream_config.name] is None:
            # Threshold-only mapping has already converted the score to 0/1.
            return reward > 0.0
        if stream_config.reward_threshold is not None:
            return reward >= stream_config.reward_threshold
        return reward > 0.0


class _HarnessFailure(EpisodeOutcome):
    """A receipt can need corroboration from the proxy after end_session."""

    __slots__ = ("_error",)

    def __init__(self, error: ArenaTaskFailedError, metadata: dict[str, str]) -> None:
        self._error = error
        model_error = ArenaBackend._is_model_attributed_harness_failure(error)
        super().__init__(
            status="model_error" if model_error else "env_error",
            reason=metadata.get("harness_failure_reason", error.status),
            metadata=metadata,
        )

    def resolve_proxy_status(
        self,
        *,
        context_overflow: bool,
        invalid_tool_json: bool,
        model_execution_timeout: bool,
        interaction_count: int,
    ) -> EpisodeOutcome:
        disposition = ArenaBackend.classify_proxy_failure(
            self._error,
            context_overflow=context_overflow,
            invalid_tool_json=invalid_tool_json,
            model_execution_timeout=model_execution_timeout,
            interaction_count=interaction_count,
        )
        return EpisodeOutcome(
            status="model_error"
            if disposition == "model_failure_zero"
            else "env_error",
            reason=self.reason,
            metadata=self.metadata,
        )


class ArenaStreamAgentWorkflow(ArenaBackend):
    """Compatibility adapter for callers using the legacy scalar agent API."""

    async def run(self, data: dict[str, Any], **extra_kwargs: Any) -> float:
        return await self._run(data, **extra_kwargs)
