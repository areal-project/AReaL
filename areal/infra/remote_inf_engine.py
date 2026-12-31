# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import random
import shutil
import subprocess
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import replace
from datetime import datetime
from logging import Logger
from threading import Lock
from typing import TYPE_CHECKING, Any, Protocol

import aiohttp
import numpy as np
import requests
import torch
import torch.distributed as dist
import uvloop
from torchdata.stateful_dataloader import StatefulDataLoader

from areal.api import (
    InferenceEngine,
    LocalInfServerInfo,
    ModelRequest,
    ModelResponse,
    ParamSpec,
    RolloutWorkflow,
    WeightUpdateMeta,
    WorkflowLike,
)
from areal.api.cli_args import InferenceEngineConfig
from areal.api.io_struct import (
    HttpGenerationResult,
    HttpRequest,
    SGLangServerTiming,
    WeightUpdateRequests,
)
from areal.infra import workflow_context
from areal.infra.group_recovery import group_recovery_for
from areal.infra.platforms import current_platform
from areal.infra.rollout_group import run_rollout_group
from areal.infra.utils.concurrent import get_executor
from areal.infra.utils.http import (
    _read_http_error_body,
    arequest_with_retry,
    get_default_connector,
)
from areal.infra.utils.launcher import wait_llm_server_addrs
from areal.infra.utils.proc import kill_process_tree
from areal.utils import logging, name_resolve, names, stats_tracker
from areal.utils.data import RolloutGroup, concat_padded_tensors, get_batch_size
from areal.utils.dynamic_import import bind_filter_kwargs, import_from_string
from areal.utils.environ import envs
from areal.utils.errors import ModelExecutionTimeoutError
from areal.utils.network import (
    find_free_ports,
    format_hostport,
    gethostip,
    split_hostport,
)
from areal.utils.perf_tracer import trace_perf
from areal.utils.session_request_ids import SessionRequestIds
from areal.v2.inference_service.router.client import (
    GenerationConnectionError,
    GenerationRejectedError,
    RouteClient,
    backend_session,
    current_backend_session,
)

from .workflow_executor import (
    WorkflowContractError,
    WorkflowContractFailure,
    WorkflowExecutor,
    validate_rollout_group_sizes,
)

if TYPE_CHECKING:
    from areal.experimental.openai import InteractionWithTokenLogpReward

RID_CACHE_SIZE = 128
# A fenced client rid stays registered while one of its backend requests is in
# flight or still awaits an acknowledged abort, so the registry grows with the
# requests a backend serves at once, not with the requests it has served.
FENCED_RID_CACHE_SIZE = 10_000

logger = logging.getLogger("RemoteInfEngine")


class GroupedRolloutWorkflow(RolloutWorkflow):
    def __init__(
        self,
        workflow: RolloutWorkflow,
        group_size: int,
        logger: Logger,
        reward_normalization: bool = False,
        drop_incomplete_group: bool = False,
        min_usable_group_size: int = 1,
        reward_normalization_use_std: bool = True,
    ):
        validate_rollout_group_sizes(group_size, min_usable_group_size)
        self.workflow = workflow
        self.group_size = group_size
        self.min_usable_group_size = min_usable_group_size
        self.logger = logger
        self.reward_normalization_use_std = reward_normalization_use_std
        self.reward_normalization = reward_normalization
        self.drop_incomplete_group = drop_incomplete_group

    def _record_group_stats(self, usable_slot_count: int, *, trainable: bool) -> None:
        trainable_slot_count = usable_slot_count if trainable else 0
        stats_tracker.get(workflow_context.stat_scope()).scalar(
            target_slot_count=self.group_size,
            usable_slot_count=usable_slot_count,
            trainable_slot_count=trainable_slot_count,
            fully_masked_group=usable_slot_count == 0,
            singleton_slot_group=usable_slot_count == 1,
            pre_filter_usable_slot_yield=usable_slot_count / self.group_size,
            pre_filter_trainable_slot_yield=trainable_slot_count / self.group_size,
        )

    async def arun_episode(
        self, engine: InferenceEngine, data: dict[str, Any]
    ) -> dict[str, Any] | None:
        recovery = group_recovery_for(self.workflow)
        if recovery is None:
            return await self._run_group_attempt(engine, data, None, None)
        return await recovery.run_group(
            data,
            lambda attempt: self._run_group_attempt(engine, data, attempt, recovery),
        )

    async def _run_group_attempt(self, engine, data, attempt_id, recovery):
        from areal.experimental.openai import InteractionWithTokenLogpReward
        from areal.experimental.openai.types import (
            UNSCORED_EPISODE_BRANCH,
            resolve_interaction_rollout_reward,
        )
        from areal.infra import workflow_context
        from areal.infra.processor_cache import ProcessorCallCache
        from areal.infra.workflow_context import WorkflowContext

        parent = workflow_context.get()
        shared_processor_cache = ProcessorCallCache()
        group_context = WorkflowContext(
            is_eval=parent.is_eval,
            task_id=parent.task_id,
            group_size=self.group_size,
            processor_cache=shared_processor_cache,
            attempt_id=attempt_id if attempt_id is not None else parent.attempt_id,
            group_execution_id=uuid.uuid4().hex,
        )

        completed_results: list[Any] = [None] * self.group_size
        group_error: Exception | None = None

        contract_error: WorkflowContractError | None = None
        unscored_slots: set[int] = set()
        check_unscored = self.reward_normalization and self.group_size > 1
        pruned: set[int] = set()

        async def run_sample(sample_idx: int) -> bool:
            nonlocal contract_error
            workflow_context.set(replace(group_context, sample_idx=sample_idx))
            try:
                async with backend_session(engine):
                    episode = self.workflow.arun_episode(engine, data)
                    if recovery is None:
                        result = await episode
                    else:
                        result = await recovery.run_slot(data, episode)
            except WorkflowContractError as exc:
                # The group runner also drains siblings cancelled during pruning.
                contract_error = exc
                raise
            completed_results[sample_idx] = result
            if (
                result
                and isinstance(result, dict)
                and all(
                    isinstance(v, InteractionWithTokenLogpReward)
                    for v in result.values()
                )
                and any(
                    v.reward is None
                    and (
                        check_unscored
                        or (v.metadata or {}).get(UNSCORED_EPISODE_BRANCH)
                    )
                    for v in result.values()
                )
            ):
                unscored_slots.add(sample_idx)
                reason = "reward_normalization" if check_unscored else "episode_reward"
                self.logger.warning(
                    f"{reason}: rejecting rollout sample_idx={sample_idx} "
                    "with unscored interactions"
                )
                return False
            return bool(result)

        minimum = (
            self.group_size
            if self.drop_incomplete_group
            else self.min_usable_group_size
        )
        # A zero pruning threshold waits for every member. The training
        # eligibility checks below still use the configured minimum.
        if not getattr(self.workflow, "supports_group_pruning", True):
            minimum = 0
        cancelled = False
        try:
            pruned = await run_rollout_group(
                run_sample,
                self.group_size,
                minimum,
            )
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception as exc:
            group_error = exc
        finally:
            finalizer = getattr(self.workflow, "_afinalize_processor_cache_group", None)
            if finalizer is not None:
                try:
                    await finalizer(group_context)
                except Exception as exc:
                    if recovery is not None and not cancelled:
                        raise WorkflowContractError(
                            "Failed to retire rollout attempt resources"
                        ) from exc
                    self.logger.warning(
                        "Failed to finalize rollout group resources (%s: %s).",
                        type(exc).__name__,
                        exc,
                    )
        if attempt_id is not None:
            if contract_error is not None:
                raise contract_error
            if group_error is not None:
                raise group_error
        results = [
            result if result and index not in pruned else None
            for index, result in enumerate(completed_results)
        ]
        # Keep observed terminal rewards for episode metrics, even if another
        # unscored interaction makes the logical sample unusable for training.
        valid_results = [
            result
            for index, result in enumerate(results)
            if result is not None and index not in unscored_slots
        ]
        usable_slot_count = len(valid_results)
        failed_slot_count = self.group_size - len(pruned) - usable_slot_count
        is_incomplete = failed_slot_count > 0
        if is_incomplete:
            self.logger.warning(
                "GroupedRolloutWorkflow: "
                f"{failed_slot_count}/{self.group_size} trajectories are incomplete"
            )
        # Include complete groups in the denominator, rather than reporting
        # a conditional mean over incomplete groups only.
        stats_tracker.get(workflow_context.stat_scope()).scalar(
            incomplete_trajectories=failed_slot_count,
            incomplete_group=float(is_incomplete or bool(pruned)),
        )

        interaction_group = not valid_results or all(
            isinstance(result, dict)
            and all(
                isinstance(v, InteractionWithTokenLogpReward) for v in result.values()
            )
            for result in valid_results
        )
        if interaction_group and not pruned:
            record_group_metrics = getattr(self.workflow, "record_group_metrics", None)
            if callable(record_group_metrics):
                rewards = [
                    resolve_interaction_rollout_reward(
                        list(result.values()), fallback_to_last=True
                    )
                    if result
                    else None
                    for result in results
                ]
                record_group_metrics(data, rewards, self.group_size)
        if group_error is not None:
            raise group_error

        if pruned:
            # Fixed-size group yields and pass@k require observing every member.
            self.logger.warning(
                f"Dropping rollout group below its required minimum: "
                f"{usable_slot_count} usable, {len(pruned)} unfinished members cancelled"
            )
            return None

        if not valid_results:
            self._record_group_stats(usable_slot_count, trainable=False)
            return None

        # Some results None -> drop entire group if requested.
        if len(valid_results) < len(results):
            n_failed = len(results) - len(valid_results)
            if self.drop_incomplete_group:
                self.logger.warning(
                    f"GroupedRolloutWorkflow: {n_failed}/{len(results)} "
                    "trajectories returned None, dropping entire group "
                    "(drop_incomplete_group=True). prepare_batch will retry "
                    "with a new prompt from the dataloader."
                )
                self._record_group_stats(usable_slot_count, trainable=False)
                return None
            if not self.reward_normalization:
                action = (
                    "dropping group below min_usable_group_size"
                    if usable_slot_count < self.min_usable_group_size
                    else "using remaining results"
                )
                self.logger.warning(
                    f"GroupedRolloutWorkflow: {n_failed}/{len(results)} "
                    f"trajectories returned None, {action}"
                )

        if usable_slot_count < self.min_usable_group_size:
            self._record_group_stats(usable_slot_count, trainable=False)
            return None

        # Check if results are InteractionWithTokenLogpReward dicts
        first = valid_results[0]
        if (
            isinstance(first, dict)
            and first
            and all(
                isinstance(v, InteractionWithTokenLogpReward) for v in first.values()
            )
        ):
            if self.reward_normalization and self.group_size > 1:
                if not self._normalize_group_rewards(valid_results):
                    self._record_group_stats(usable_slot_count, trainable=False)
                    return None
            # Merge dicts - each result is {completion_id: InteractionWithTokenLogpReward}
            merged: dict[str, InteractionWithTokenLogpReward] = {}
            for index, result in enumerate(valid_results):
                if merged.keys() & result.keys():
                    raise WorkflowContractError(
                        "Rollout interaction IDs must be unique"
                    )
                for interaction in result.values():
                    interaction.rollout_index = index
                merged.update(result)
            self._record_group_stats(usable_slot_count, trainable=bool(merged))
            return merged if merged else None

        # Otherwise, tensor dicts - concatenate
        try:
            group = RolloutGroup(
                tuple(get_batch_size(result) for result in valid_results),
                tuple(result.get("rollout_reward") for result in valid_results),
            )
        except (TypeError, ValueError) as exc:
            raise WorkflowContractError(str(exc)) from exc
        tensors = [
            {k: v for k, v in result.items() if k != "rollout_reward"}
            for result in valid_results
        ]
        concatenated = concat_padded_tensors(tensors)
        concatenated["rollout_group"] = group
        self._record_group_stats(usable_slot_count, trainable=bool(concatenated))
        return concatenated if concatenated else None

    def _normalize_group_rewards(
        self,
        results: list[dict[str, InteractionWithTokenLogpReward]],
    ) -> bool:
        """Apply per-prompt reward normalization across the usable rollouts.

        References come from explicit rollout_reward or equal row rewards.
        Missing row rewards drop the group; ambiguous references are a contract error.
        """
        from areal.experimental.openai.types import normalize_logical_rollout_rewards

        try:
            if normalize_logical_rollout_rewards(
                results, use_std=self.reward_normalization_use_std
            ):
                return True
        except (ValueError, RuntimeError) as exc:
            raise WorkflowContractError(str(exc)) from exc
        invalid_count = sum(
            1
            for result in results
            if not result or any(v.reward is None for v in result.values())
        )
        if invalid_count > 0:
            self.logger.warning(
                f"reward_normalization: dropping group ({invalid_count}/"
                f"{len(results)} usable rollouts have None reward)"
            )
        return False


class RemoteInfBackendProtocol(Protocol):
    """Protocol defining backend-specific operations for remote inference engines.

    This protocol abstracts the differences between various remote inference servers
    (SGLang, vLLM, etc.) by defining a common interface for:
    - Building HTTP requests with backend-specific formats
    - Parsing backend-specific responses
    - Handling weight updates
    - Managing control flow (pause/resume)
    - Supporting optional features (LoRA)

    Implementations can raise NotImplementedError for unsupported features.
    """

    def build_generation_request(
        self, req: ModelRequest, with_lora: bool, version: int
    ) -> HttpRequest:
        """Build HTTP request for text generation.

        Parameters
        ----------
        req : ModelRequest
            The generation request containing input and parameters
        with_lora : bool
            Whether to specify a LoRA to use
        version : int
            The current weight version for versioned LoRA names

        Returns
        -------
        HttpRequest
            The HTTP request with endpoint and payload
        """
        ...

    def parse_generation_response(
        self, response: dict[str, Any]
    ) -> HttpGenerationResult:
        """Parse generation response into standard format.

        Parameters
        ----------
        response : Dict[str, Any]
            The raw JSON response from the server

        Returns
        -------
        HttpGenerationResult
            Parsed result with tokens, logprobs, and stop reason
        """
        ...

    def build_score_request(
        self, input_ids: list[int], target_len: int, with_lora: bool, version: int
    ) -> HttpRequest:
        """Build HTTP request for token log-prob scoring."""
        ...

    def parse_score_response(
        self, response: dict[str, Any], target_len: int
    ) -> list[float]:
        """Parse token log-prob scoring response."""
        ...

    def build_disk_weight_update_requests(
        self, meta: WeightUpdateMeta
    ) -> WeightUpdateRequests:
        """Build requests for loading weights from disk.

        Parameters
        ----------
        meta : WeightUpdateMeta
            Metadata containing path and configuration

        Returns
        -------
        WeightUpdateRequests
            Collection of HTTP requests (may be multiple for LoRA workflows)
        """
        ...

    def build_distributed_weight_update_requests(
        self,
        meta: WeightUpdateMeta,
        param_specs: list[ParamSpec],
    ) -> WeightUpdateRequests:
        """Build requests for distributed weight update via NCCL/XCCL.

        Parameters
        ----------
        meta : WeightUpdateMeta
            Metadata containing communication group info
        param_specs : List[ParamSpec]
            Specifications for parameters to be updated

        Returns
        -------
        WeightUpdateRequests
            Collection of HTTP requests for distributed update
        """
        ...

    def build_init_weights_group_request(
        self, addr: str, server_idx: int, meta: WeightUpdateMeta
    ) -> HttpRequest:
        """Build request to initialize weight update xccl group.

        Parameters
        ----------
        addr : str
            Server address
        server_idx : int
            Index of this server in the server list
        meta : WeightUpdateMeta
            Metadata containing communication backend configuration

        Returns
        -------
        HttpRequest
            The HTTP request to initialize the group
        """
        ...

    def get_pause_request(self) -> HttpRequest:
        """Get request to pause generation.

        Returns
        -------
        HttpRequest
            The HTTP request to pause generation

        Raises
        ------
        NotImplementedError
            If pause is not supported by this backend
        """
        ...

    def get_resume_request(self) -> HttpRequest:
        """Get request to resume generation.

        Returns
        -------
        HttpRequest
            The HTTP request to resume generation

        Raises
        ------
        NotImplementedError
            If resume is not supported by this backend
        """
        ...

    def get_health_check_request(self) -> HttpRequest:
        """Get the health check request.

        Returns
        -------
        HttpRequest
            The HTTP request for health checks
        """
        ...

    def get_abort_all_request(self) -> HttpRequest:
        """Get request to abort all in-flight requests."""
        ...

    def get_offload_request(self, tags: list[str] | None = None) -> HttpRequest:
        """Get request to offload model memory.

        Returns
        -------
        HttpRequest
            The HTTP request to offload model memory

        Raises
        ------
        NotImplementedError
            If offload is not supported by this backend
        """
        ...

    def get_onload_request(self, tags: list[str] | None = None) -> HttpRequest:
        """Get request to onload model memory.

        Parameters
        ----------
        tags : list[str], optional
            Tags to onload specific components. If None, onloads all components.

        Returns
        -------
        HttpRequest
            The HTTP request to onload model memory

        Raises
        ------
        NotImplementedError
            If onload is not supported by this backend
        """
        ...

    def launch_server(self, server_args: dict[str, Any]) -> subprocess.Popen:
        """Launch inference server subprocess.

        Parameters
        ----------
        server_args : dict[str, Any]
            Server configuration arguments for build_cmd_from_args

        Returns
        -------
        subprocess.Popen
            The launched server process
        """
        ...


class RemoteInfEngine(InferenceEngine):
    """
    Base implementation for HTTP-based remote inference engines.

    This class provides common functionality for communicating with remote
    inference servers via HTTP REST APIs. Backend-specific behaviors are
    delegated to an injected RemoteInfBackendProtocol implementation.

    Uses composition pattern - instantiate directly with a backend rather
    than inheriting from this class.

    Parameters
    ----------
    config : InferenceEngineConfig
        Configuration for the inference engine
    backend : RemoteInfBackendProtocol
        Backend implementation providing server-specific behavior
    """

    def __init__(
        self, config: InferenceEngineConfig, backend: RemoteInfBackendProtocol
    ):
        self.config = config
        self.backend = backend

        self.rid_to_address = {}
        # Maintain the addresses for the recent 128 requests
        self.rid_queue = []
        # client rid -> {wire rid: backend address} for requests that
        # RollPacker-fenced sessions sent without a native request id, so
        # ``abort_fenced_request(client_rid)`` can still target them. It holds
        # the ids whose abort is still unacknowledged. Event-loop only.
        self._fenced_wire_rids: dict[str, dict[str, str]] = {}
        # Whether the backend can abort a single request by id; asked once.
        self._request_abort_supported: bool | None = None
        self.addresses = []
        self.server_idx = 0

        self._version = 0

        self.lock = Lock()

        self._workflow_executor: WorkflowExecutor | None = None
        self._initialized = False
        self._destroy_callbacks: dict[str, Callable[[], None]] = {}
        self._destroy_callbacks_lock = Lock()
        self._proxy_gateway_addr: str | None = None
        self.local_server_processes: list[LocalInfServerInfo] = []
        self.route_client: RouteClient | None = None

    def _wait_for_server(self, address: str, process: subprocess.Popen | None = None):
        """Wait for a server to become healthy."""
        try:
            host, port = split_hostport(address)
            base_url = f"http://{format_hostport(host, port)}"
        except ValueError:
            base_url = f"http://{address}"
        tik = time.time()
        last_report = tik
        while time.time() - tik < self.config.setup_timeout:
            if process is not None and process.poll() is not None:
                raise RuntimeError(
                    f"Inference server process (pid={process.pid}) exited with "
                    f"code {process.returncode} before becoming healthy at "
                    f"{address}. Search the worker log above for the server "
                    "traceback (e.g. scheduler init errors, port EADDRINUSE)."
                )
            if self.check_health(base_url):
                return
            now = time.time()
            if now - last_report >= 60:
                logger.info(
                    "Still waiting for inference server at %s to become "
                    "healthy (%.0fs elapsed, timeout %.0fs, process alive=%s)",
                    address,
                    now - tik,
                    self.config.setup_timeout,
                    process is not None and process.poll() is None,
                )
                last_report = now
            time.sleep(1)
        raise TimeoutError(
            f"Inference server at {address} failed to become healthy within "
            f"{self.config.setup_timeout}s"
        )

    def check_health(self, base_url):
        """Check if server is healthy."""
        try:
            health_req = self.backend.get_health_check_request()
            url = f"{base_url}{health_req.endpoint}"
            response = requests.request(
                health_req.method, url, json=health_req.payload, timeout=30
            )
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False

    def initialize(
        self,
        engine_id: str | None = None,
        addr: str | list[str] | None = None,
        train_data_parallel_size: int | None = None,
    ):
        """Initialize the engine by discovering and connecting to servers.

        Parameters
        ----------
        engine_id : Optional[str]
            Unique identifier for this engine instance
        addr : str | List[str] | None
            Server address(es) to connect to. If None, will auto-discover.
        train_data_parallel_size : int | None
            Data parallel size of the training engine
        """
        if engine_id is None:
            if dist.is_initialized():
                engine_id = str(dist.get_rank())
            else:
                engine_id = uuid.uuid4().hex
        self.engine_id = engine_id
        self.logger = logging.getLogger(f"[RemoteInfEngine Rank {engine_id}]")

        if addr:
            self.addresses = addr if isinstance(addr, list) else [addr]
            self.logger.info("Get server addresses from the `addr` argument.")
        elif len(self.local_server_processes) > 0:
            self.addresses = [
                format_hostport(s.host, s.port) for s in self.local_server_processes
            ]
            self.logger.info("Get server addresses from the local subprocess.")
        elif (
            self.config.experiment_name is not None
            and self.config.trial_name is not None
        ):
            try:
                self.addresses = wait_llm_server_addrs(
                    experiment_name=self.config.experiment_name,
                    trial_name=self.config.trial_name,
                    timeout=1,
                )
                self.logger.info("Get server addresses from name_resolve.")
            except (TimeoutError, RuntimeError):
                self.logger.info(
                    "Failed to get server addresses from name_resolve, "
                    "falling back to environment variable."
                )
                addrs_str = envs.AREAL_LLM_SERVER_ADDRS.get()
                if addrs_str:
                    # When addr is not provided, fallback to reading addrs from env var
                    self.addresses = addrs_str.split(",")
                    self.logger.info("Get server addresses from environment variable.")

        if not self.addresses:
            raise RuntimeError(
                "No configured inference servers. "
                "Please pass in server addresses by arguments "
                "for `initialize` or environment "
                "variable `AREAL_LLM_SERVER_ADDRS`."
            )

        self.logger.info("Waiting for server ready...")
        for addr_ in self.addresses:
            self._wait_for_server(addr_)
        self.server_idx = random.randint(0, len(self.addresses) - 1)
        self.logger.info("Servers are all ready!")

        self.workflow_executor = WorkflowExecutor(
            config=self.config,
            inference_engine=self,
        )
        self.workflow_executor.initialize(
            logger=self.logger, train_data_parallel_size=train_data_parallel_size
        )
        self._initialized = True

    def destroy(self):
        """Destroy the engine and clean up resources."""
        self._initialized = False
        try:
            if self._workflow_executor is not None:
                self._workflow_executor.destroy()
        finally:
            self._run_destroy_callbacks()
            if len(self.local_server_processes) > 0:
                self.teardown_server()

    def register_destroy_callback(self, key: str, callback: Callable[[], None]) -> None:
        """Register one idempotent worker-lifetime cleanup callback.

        Agent workflows are reconstructed for every submitted prompt, while a
        ``RemoteInfEngine`` instance lives for the whole rollout worker. This
        hook lets agents retain bounded worker-scoped resources without leaking
        them when the worker is destroyed.
        """

        if not key:
            raise ValueError("destroy callback key must not be empty")
        with self._destroy_callbacks_lock:
            self._destroy_callbacks.setdefault(key, callback)

    def _run_destroy_callbacks(self) -> None:
        with self._destroy_callbacks_lock:
            callbacks = list(self._destroy_callbacks.items())
            self._destroy_callbacks.clear()
        for key, callback in reversed(callbacks):
            try:
                callback()
            except Exception:
                callback_logger = getattr(self, "logger", logger)
                callback_logger.exception("Destroy callback %s failed", key)

    @property
    def workflow_executor(self) -> WorkflowExecutor:
        """Get the workflow executor of the inference engine."""
        if self._workflow_executor is None:
            raise RuntimeError("WorkflowExecutor is not initialized")
        return self._workflow_executor

    @workflow_executor.setter
    def workflow_executor(self, workflow_executor: WorkflowExecutor):
        """Set the workflow executor of the inference engine."""
        self._workflow_executor = workflow_executor

    @property
    def initialized(self) -> bool:
        return self._initialized

    def set_version(self, version):
        """Set the current weight version."""
        with self.lock:
            self._version = version

    def get_version(self):
        """Get the current weight version."""
        with self.lock:
            return self._version

    def compute_logp(self, data: list[dict[str, Any]]) -> list[torch.Tensor]:
        results: list[torch.Tensor] = []
        timeout = self.config.request_timeout
        version = self.get_version()
        for traj in data:
            input_ids = traj["input_ids"]
            loss_mask = traj["loss_mask"]
            if input_ids.dim() != 2 or loss_mask.dim() != 2:
                raise ValueError("input_ids and loss_mask must be 2D tensors")
            bs = input_ids.shape[0]
            out = torch.zeros_like(loss_mask, dtype=torch.float32)
            for i in range(bs):
                token_ids = input_ids[i].tolist()
                target_len = int(loss_mask[i].sum().item())
                if target_len <= 0:
                    continue
                if "attention_mask" in traj:
                    attn_mask = traj["attention_mask"][i]
                    active_idx = torch.nonzero(attn_mask, as_tuple=False).squeeze(-1)
                    token_ids = input_ids[i, active_idx].tolist()
                else:
                    token_ids = input_ids[i].tolist()
                server_addr = self.choose_server()
                http_req = self.backend.build_score_request(
                    input_ids=token_ids,
                    target_len=target_len,
                    with_lora=self.config.use_lora,
                    version=version,
                )
                response = requests.request(
                    http_req.method,
                    f"http://{server_addr}{http_req.endpoint}",
                    json=http_req.payload,
                    timeout=timeout,
                )
                response.raise_for_status()
                payload = response.json()
                token_logps = self.backend.parse_score_response(payload, target_len)
                if len(token_logps) != target_len:
                    raise ValueError(
                        f"Expected {target_len} token logprobs, got {len(token_logps)}"
                    )
                write_idx = torch.nonzero(loss_mask[i], as_tuple=False).squeeze(-1)
                out[i, write_idx] = torch.tensor(
                    token_logps, device=out.device, dtype=out.dtype
                )
            results.append(out)
        return results

    def set_proxy_gateway_addr(self, addr: str) -> None:
        """Set the proxy gateway address.

        Called by ``RolloutController.start_proxy_gateway()`` via
        collective RPC after the proxy gateway is started.
        """
        # HACK: We'd better not have this kind of setter beyond well-defined APIs,
        # but for now it's a workaround for the next release.
        self._proxy_gateway_addr = addr

    def _wrap_openai_agent(self, agent: Any, proxy_addr: str) -> RolloutWorkflow:
        """Wrap an agent workflow in OpenAIProxyWorkflow (HTTP mode only).

        Parameters
        ----------
        agent : Any | None
            The agent workflow to wrap (any class with async run() method).
            ``None`` is valid when ``mode='online'``.
        proxy_addr : str
            HTTP address of the proxy server (required)
        """
        from areal.experimental.openai import OpenAIProxyWorkflow

        agent_cfg = self.config.agent

        return OpenAIProxyWorkflow(
            mode=agent_cfg.mode,
            agent=agent,
            proxy_addr=proxy_addr,
            admin_api_key=agent_cfg.admin_api_key,
            discount=agent_cfg.turn_discount,
            export_style=agent_cfg.export_style,
            subproc_max_workers=agent_cfg.subproc_max_workers,
            proxy_gateway_addr=self._proxy_gateway_addr,
            drop_retry_orphans=agent_cfg.drop_retry_orphans,
        )

    def _resolve_workflow(
        self,
        workflow: WorkflowLike | None,
        workflow_kwargs: dict[str, Any] | None,
        group_size: int = 1,
        proxy_addr: str | None = None,
        reward_normalization: bool = False,
        drop_incomplete_group: bool = False,
        min_usable_group_size: int = 1,
        reward_normalization_use_std: bool = True,
    ) -> RolloutWorkflow:
        validate_rollout_group_sizes(group_size, min_usable_group_size)
        resolved: RolloutWorkflow

        # 0. None workflow = online mode (config-driven)
        if workflow is None:
            agent_cfg = self.config.agent
            if agent_cfg is None or agent_cfg.mode != "online":
                raise ValueError(
                    "workflow is None but AgentConfig.mode is not 'online'. "
                    "Provide a workflow or set mode='online' in the config."
                )
            if proxy_addr is None:
                raise ValueError("proxy_addr is required for online mode")
            resolved = self._wrap_openai_agent(None, proxy_addr=proxy_addr)
            if group_size > 1:
                resolved = GroupedRolloutWorkflow(
                    resolved,
                    group_size,
                    self.logger,
                    reward_normalization=reward_normalization,
                    reward_normalization_use_std=reward_normalization_use_std,
                    drop_incomplete_group=drop_incomplete_group,
                    min_usable_group_size=min_usable_group_size,
                )
            return resolved

        # 1. Already a RolloutWorkflow instance
        if isinstance(workflow, RolloutWorkflow):
            if workflow_kwargs is not None:
                self.logger.warning(
                    "workflow_kwargs is ignored when workflow is already an instance"
                )
            resolved = workflow

        # 2. RolloutWorkflow class
        elif isinstance(workflow, type) and issubclass(workflow, RolloutWorkflow):
            if workflow_kwargs is None:
                raise ValueError(
                    f"workflow_kwargs is required when workflow is a class. "
                    f"Got workflow={workflow}, but workflow_kwargs=None."
                )
            resolved = workflow(**workflow_kwargs)

        # 3. String import path
        elif isinstance(workflow, str):
            try:
                imported_obj = import_from_string(workflow)
            except (ValueError, ImportError, AttributeError) as e:
                raise ValueError(
                    f"Failed to import workflow from string {workflow!r}: {e}"
                ) from e

            # Check if it's a RolloutWorkflow class
            if isinstance(imported_obj, type) and issubclass(
                imported_obj, RolloutWorkflow
            ):
                if workflow_kwargs is None:
                    raise ValueError(
                        f"workflow_kwargs is required when workflow is a class or string. "
                        f"Got workflow={workflow}, but workflow_kwargs=None."
                    )
                resolved = imported_obj(**workflow_kwargs)

            # Check if it's a RolloutWorkflow instance
            elif isinstance(imported_obj, RolloutWorkflow):
                if workflow_kwargs is not None:
                    self.logger.warning(
                        "workflow_kwargs is ignored when workflow resolves to an instance"
                    )
                resolved = imported_obj

            # Otherwise, treat it as an agent-like workflow (needs proxy)
            else:
                if proxy_addr is None:
                    raise ValueError(
                        f"proxy_addr is required for agent workflows (non-RolloutWorkflow). "
                        f"Ensure proxy workers are initialized via RolloutController.start_proxy(). "
                        f"Got workflow={workflow!r}"
                    )

                # Instantiate if it's a class
                if isinstance(imported_obj, type):
                    agent = imported_obj(**(workflow_kwargs or {}))
                else:
                    # Already an instance
                    agent = imported_obj

                resolved = self._wrap_openai_agent(agent, proxy_addr=proxy_addr)

        # 4. Callable class (agent-like workflow)
        elif isinstance(workflow, type):
            if proxy_addr is None:
                raise ValueError(
                    "proxy_addr is required for agent workflows (non-RolloutWorkflow). "
                    "Ensure proxy workers are initialized via RolloutController.start_proxy()."
                )
            agent = workflow(**(workflow_kwargs or {}))
            resolved = self._wrap_openai_agent(agent, proxy_addr=proxy_addr)

        # 5. Instance of agent-like workflow
        else:
            if proxy_addr is None:
                raise ValueError(
                    "proxy_addr is required for agent workflows (non-RolloutWorkflow). "
                    "Ensure proxy workers are initialized via RolloutController.start_proxy()."
                )
            if workflow_kwargs is not None:
                self.logger.warning(
                    "workflow_kwargs is ignored when workflow is already an instance"
                )
            resolved = self._wrap_openai_agent(workflow, proxy_addr=proxy_addr)

        # Let a resolved plugin workflow bind worker-side context that only the
        # engine knows here (e.g. the RollPacker packed workflow needs the proxy
        # address to run agent-like inner workflows).
        if proxy_addr is not None:
            binder = getattr(resolved, "bind_proxy_addr", None)
            if callable(binder):
                binder(proxy_addr)

        if group_size > 1 or group_recovery_for(resolved) is not None:
            resolved = GroupedRolloutWorkflow(
                resolved,
                group_size,
                self.logger,
                reward_normalization=reward_normalization,
                reward_normalization_use_std=reward_normalization_use_std,
                drop_incomplete_group=drop_incomplete_group,
                min_usable_group_size=min_usable_group_size,
            )

        return resolved

    def _resolve_should_accept_fn(
        self,
        should_accept_fn: Callable[[dict[str, Any]], bool] | str | None,
        should_accept_kwargs: dict[str, Any] | None = None,
    ) -> Callable[[dict[str, Any]], bool] | None:
        """Resolve should_accept_fn parameter to a callable or None.

        Parameters
        ----------
        should_accept_fn : Callable[[Dict[str, Any]], bool] | str | None
            The should_accept_fn specification

        Returns
        -------
        Callable[[Dict[str, Any]], bool] | None
            A callable for trajectory filtering, or None

        Raises
        ------
        ValueError
            If string import fails
        TypeError
            If imported object is not callable
        """
        if should_accept_kwargs:
            return bind_filter_kwargs(
                self._resolve_should_accept_fn(should_accept_fn), should_accept_kwargs
            )
        if should_accept_fn is None or callable(should_accept_fn):
            return should_accept_fn

        if isinstance(should_accept_fn, str):
            try:
                func = import_from_string(should_accept_fn)
            except (ValueError, ImportError, AttributeError) as e:
                raise ValueError(
                    f"Failed to import should_accept_fn from string {should_accept_fn!r}: {e}"
                ) from e
            if not callable(func):
                raise TypeError(
                    f"Imported object {func} from {should_accept_fn!r} is not callable"
                )
            return func

        raise TypeError(
            f"Invalid should_accept_fn type: {type(should_accept_fn)}. "
            f"Expected callable or string module path."
        )

    def choose_server(self) -> str:
        """Choose a server based on the routing strategy.

        Returns
        -------
        str
            Selected server address

        Raises
        ------
        NotImplementedError
            If routing strategy other than round-robin is used
        """
        if self.config.routing_strategy == "round_robin":
            server = self.addresses[self.server_idx]
            self.server_idx = (self.server_idx + 1) % len(self.addresses)
            return server
        raise NotImplementedError("Only round-robin scheduling is implemented.")

    def configure_backend_routing(self, **kwargs) -> None:
        if self.route_client is not None:
            if (
                self.route_client.router_addr == kwargs["router_addr"].rstrip("/")
                and self.route_client.identity
                == {"pool_id": kwargs["pool_id"], "run_id": kwargs["run_id"]}
                and self.route_client.headers["Authorization"]
                == f"Bearer {kwargs['admin_api_key']}"
            ):
                return
            raise RuntimeError("Backend routing cannot change during a run")
        self.route_client = RouteClient(**kwargs)

    def set_sender_state(self, paused: bool, control_seq: int) -> None:
        if self.route_client is not None:
            self.route_client.set_sender_state(paused, control_seq)

    async def close_backend_session(self, session_id: str) -> None:
        if self.route_client is not None:
            # The local fence is installed before any await; late acquire
            # responses can only release their reservation, never send.
            self.route_client.close_local_session(session_id)
            session = await workflow_context.get_aiohttp_session()
            await asyncio.shield(self.route_client.close_session(session, session_id))

    async def agenerate(self, req: ModelRequest) -> ModelResponse:
        if (
            getattr(self, "route_client", None) is not None
            and current_backend_session.get() is None
        ):
            async with backend_session(self):
                return await self._agenerate(req)
        return await self._agenerate(req)

    async def _agenerate(self, req: ModelRequest) -> ModelResponse:
        """Asynchronously generate a response for the given request.

        Parameters
        ----------
        req : ModelRequest
            The model request containing input data and generation parameters

        Returns
        -------
        ModelResponse
            The generated response from the model
        """
        limits = self.config.generation_limits
        req = req.copy_for_generation(limits)

        # Populate return_routed_experts from config to metadata
        if self.config.return_routed_experts:
            req.metadata["return_routed_experts"] = True

        # Validate n_samples
        gconfig = req.gconfig
        if gconfig.n_samples != 1:
            raise ValueError(
                "Inference engines do not support n_samples > 1. "
                "Please call generate multiple times with n_samples = 1."
            )

        # Resolve once so resumed requests only spend the remaining budget.
        max_new_tokens = req.effective_max_new_tokens()
        if max_new_tokens <= 0:
            raise RuntimeError(
                f"max_new_tokens ({max_new_tokens}) is non-positive! "
                f"max_tokens={gconfig.max_tokens}, prompt_len={len(req.input_ids)}, "
                f"max_new_tokens={gconfig.max_new_tokens}."
            )

        # Update max_new_tokens in request
        req.gconfig.max_new_tokens = max_new_tokens

        # Make request
        start_time = time.perf_counter()
        accumulated_output_tokens = []
        accumulated_output_logprobs = []
        accumulated_head_ids = []
        accumulated_head_logprobs = []
        accumulated_versions = []
        final_routed_experts: np.ndarray | None = None

        # A single "rid" shares the same server to allow KV cache reuse
        if getattr(self, "route_client", None) is not None:
            server_addr = None  # Each actual execution gets its own lease address.
        elif req.rid in self.rid_to_address:
            server_addr = self.rid_to_address[req.rid]
        else:
            server_addr = self.choose_server()
            if len(self.rid_queue) >= RID_CACHE_SIZE:
                # Remove the oldest entry if cache is full
                oldest_rid = self.rid_queue.pop(0)
                self.rid_to_address.pop(oldest_rid, None)
            self.rid_to_address[req.rid] = server_addr
            self.rid_queue.append(req.rid)

        # Get the shared session from workflow context
        session = await workflow_context.get_aiohttp_session()
        request_ids = SessionRequestIds.current()
        request_id_field = getattr(self.backend, "request_id_field", None)

        call_index: int | None = None
        if request_ids is not None:
            call_index = request_ids.next_call_index()
        else:
            session_uuid = req.metadata.get("_areal_sglang_session_uuid")
            supplied_call_index = req.metadata.get("_areal_sglang_call_index")
            if (
                isinstance(session_uuid, str)
                and session_uuid
                and type(supplied_call_index) is int
                and supplied_call_index > 0
            ):
                request_ids = SessionRequestIds(session_uuid)
                call_index = supplied_call_index
        # RollPacker cancels individual rollout sessions and aborts their
        # in-flight requests by request id. Without a native request id nothing
        # would reach the backend and a cancel could only drop the connection,
        # so mint request ids for fenced sessions and remember them per client
        # rid (``_fenced_wire_rids``) for ``abort_fenced_request``.
        from areal.rollpacker.cancel import current_session_fence

        minted_rids = False
        if (
            request_ids is None
            and request_id_field is not None
            and current_session_fence() is not None
        ):
            request_ids = SessionRequestIds(req.rid)
            call_index = 1
            minted_rids = True
        send_index = 0
        issued_rids: dict[str, tuple[int, int, str]] = {}
        server_timings: list[SGLangServerTiming] = []

        def with_request_id(
            payload: dict[str, Any], backend_addr: str
        ) -> dict[str, Any]:
            nonlocal send_index
            if request_ids is None or request_id_field is None or call_index is None:
                return payload
            send_index += 1
            rid = request_ids.request_rid(call_index, send_index)
            issued_rids[rid] = (call_index, send_index, backend_addr)
            if minted_rids:
                issued = self._fenced_wire_rids.setdefault(req.rid, {})
                issued[rid] = backend_addr
                if len(self._fenced_wire_rids) > FENCED_RID_CACHE_SIZE:
                    oldest_rid = next(iter(self._fenced_wire_rids))
                    self._fenced_wire_rids.pop(oldest_rid, None)
            logger.debug(
                "SGLang dispatch rid=%s session_uuid=%s call_index=%d attempt=%d backend=%s",
                rid,
                request_ids.session_uuid,
                call_index,
                send_index,
                backend_addr,
            )
            return {**payload, request_id_field: rid}

        def record_server_timing(result: dict[str, Any]) -> None:
            if request_ids is None or request_id_field is None:
                return
            meta_info = result.get("meta_info")
            if not isinstance(meta_info, dict):
                return
            response_rid = meta_info.get("id")
            server_latency = meta_info.get("e2e_latency")
            if (
                isinstance(response_rid, str)
                and response_rid in issued_rids
                and isinstance(server_latency, (int, float))
                and 0 <= server_latency < float("inf")
            ):
                finished_at = time.time()
                correlation = issued_rids[response_rid]
                server_timings.append(
                    (response_rid, float(server_latency), finished_at, *correlation)
                )
                index, attempt, backend = correlation
                request_ids.record_server_timing(
                    response_rid,
                    float(server_latency),
                    finished_at,
                    call_index=index,
                    attempt=attempt,
                    backend=backend,
                )

        # Deal with rollout interruption
        stop_reason = None
        # Preserve uncertainty across every pause/resubmit segment of this
        # logical model request, not just one HTTP retry loop.
        generation_errors: list[Exception] = []
        ori_max_new_tokens = gconfig.max_new_tokens
        while (
            stop_reason not in ["stop", "tool_calls", "length"]
            and len(accumulated_output_tokens) < ori_max_new_tokens
        ):
            # Request is interrupted, wait for some time to avoid interfering
            # with update weights requests
            while self.workflow_executor.is_paused():
                await asyncio.sleep(0.5)

            # Pin the version that serves this request. A trajectory may span
            # several weight versions, so each segment must be attributed to the
            # version that actually generated it rather than to whichever
            # version is current once the response arrives.
            request_version = self.get_version()

            # Loop until the generation is complete
            if getattr(self, "route_client", None) is not None:

                async def generate(lease):
                    routed_request = self.backend.build_generation_request(
                        req,
                        with_lora=self.config.use_lora,
                        version=lease.weight_version,
                    )
                    base = lease.backend_addr.rstrip("/")
                    if not base.startswith(("http://", "https://")):
                        base = "http://" + base
                    try:
                        response = await session.request(
                            routed_request.method,
                            f"{base}/{routed_request.endpoint.lstrip('/')}",
                            json=with_request_id(
                                routed_request.payload, lease.backend_addr
                            ),
                            timeout=aiohttp.ClientTimeout(
                                total=self.config.request_timeout
                            ),
                            allow_redirects=False,
                        )
                    except aiohttp.ClientConnectorError as exc:
                        # With redirects disabled, a connector failure occurs
                        # before the generation request reaches the backend.
                        logger.warning(
                            "Routed generation connection failed before send "
                            "backend=%s weight_version=%d error_type=%s",
                            lease.backend_id,
                            lease.weight_version,
                            type(exc).__name__,
                        )
                        raise GenerationConnectionError(
                            "Could not connect to the backend before sending generation"
                        ) from exc
                    async with response:
                        if 300 <= response.status < 400:
                            raise RuntimeError("Unexpected routed generation redirect")
                        if response.status >= 400:
                            error_body = await _read_http_error_body(response)
                            classify_error = getattr(
                                self.backend, "generation_error", None
                            )
                            if classify_error is not None:
                                terminal_error = classify_error(
                                    response.status, error_body
                                )
                                if isinstance(
                                    terminal_error, ModelExecutionTimeoutError
                                ):
                                    # The backend confirmed termination. Release the
                                    # route lease before propagating the model error.
                                    return terminal_error, "aborted"
                            try:
                                response.raise_for_status()
                            except aiohttp.ClientResponseError as exc:
                                exc.message = (
                                    f"{exc.message}. Response body: {error_body}"
                                )
                                rejected = getattr(
                                    self.backend, "is_generation_rejection", None
                                )
                                if rejected is not None and rejected(
                                    response.status, error_body
                                ):
                                    raise GenerationRejectedError(
                                        "Backend rejected generation before scheduling"
                                    ) from exc
                                raise
                        response.raise_for_status()
                        result = await response.json()
                    if not isinstance(result, dict):
                        raise ValueError(
                            f"Expected JSON dict response, got {type(result).__name__}"
                        )
                    record_server_timing(result)
                    try:
                        parsed = self.backend.parse_generation_response(result)
                    except ModelExecutionTimeoutError as exc:
                        return exc, "aborted"
                    if parsed.stop_reason not in (
                        "stop",
                        "tool_calls",
                        "length",
                        "abort",
                    ):
                        raise RuntimeError(
                            "Generation did not return a known terminal state"
                        )
                    return (
                        parsed,
                        "aborted" if parsed.stop_reason == "abort" else "completed",
                    )

                try:
                    gen_result, request_version = await self.route_client.execute(
                        session,
                        current_backend_session.get(),
                        generate,
                    )
                except asyncio.CancelledError:
                    await self._abort_issued_requests(
                        issued_rids, client_rid=req.rid if minted_rids else None
                    )
                    raise
                if isinstance(gen_result, ModelExecutionTimeoutError):
                    raise gen_result
            else:
                http_req = self.backend.build_generation_request(
                    req,
                    with_lora=self.config.use_lora,
                    version=request_version,
                )
                try:
                    try:
                        result = await arequest_with_retry(
                            session=session,
                            addr=server_addr,
                            endpoint=http_req.endpoint,
                            payload=http_req.payload,
                            method=http_req.method,
                            max_retries=self.config.request_retries,
                            timeout=self.config.request_timeout,
                            generation_error=getattr(
                                self.backend, "generation_error", None
                            ),
                            on_retry_error=generation_errors.append,
                            payload_factory=(
                                (lambda: with_request_id(http_req.payload, server_addr))
                                if request_ids is not None
                                and request_id_field is not None
                                else None
                            ),
                        )
                    except asyncio.CancelledError:
                        await self._abort_issued_requests(
                            issued_rids, client_rid=req.rid if minted_rids else None
                        )
                        raise
                    if not isinstance(result, dict):
                        raise ValueError(
                            f"Expected JSON dict response, got {type(result).__name__}"
                        )
                    record_server_timing(result)
                    gen_result = self.backend.parse_generation_response(result)
                except ModelExecutionTimeoutError as exc:
                    if generation_errors:
                        raise RuntimeError(
                            "Model timeout followed an uncertain generation HTTP attempt"
                        ) from exc
                    raise
            stop_reason = gen_result.stop_reason
            # This segment's request ids are no longer in flight; do not abort
            # them if a later segment is cancelled.
            if minted_rids:
                self._retire_fenced_rids(req.rid, issued_rids)
            issued_rids.clear()

            if (
                req.metadata.get("return_routed_experts", False)
                and gen_result.routed_experts is None
            ):
                if stop_reason != "abort":  # Only validate for successful generations
                    raise RuntimeError(
                        "Requested return_routed_experts=True but received None from SGLang. "
                        "This usually means the model is not a MoE (Mixture of Experts) model. "
                        "Please use a MoE model to get routed_experts information."
                    )

            if gconfig.score_centering_top_k and gen_result.output_tokens:
                from areal.utils.score_centering import validate_heads

                validate_heads(
                    gen_result.sampler_head_ids,
                    gen_result.sampler_head_logprobs,
                    len(gen_result.output_tokens),
                    gconfig.score_centering_top_k,
                )
                accumulated_head_ids.extend(gen_result.sampler_head_ids)
                accumulated_head_logprobs.extend(gen_result.sampler_head_logprobs)

            # Update accumulated outputs
            accumulated_output_tokens.extend(gen_result.output_tokens)
            accumulated_output_logprobs.extend(gen_result.output_logprobs)
            accumulated_versions.extend(
                [request_version] * len(gen_result.output_tokens)
            )
            # Accumulate routed_experts for MoE models. SGLang returns routing
            # for the full request prefix on abort/resubmit, so keep already
            # accepted rows and append only the newly covered suffix.
            if gen_result.routed_experts is not None:
                if final_routed_experts is None:
                    final_routed_experts = gen_result.routed_experts
                else:
                    consumed_rows = final_routed_experts.shape[0]
                    if gen_result.routed_experts.shape[0] < consumed_rows:
                        raise RuntimeError(
                            "SGLang routed_experts for a resubmitted request is "
                            "shorter than the previously accumulated routing rows: "
                            f"new_shape={gen_result.routed_experts.shape}, "
                            f"accumulated_shape={final_routed_experts.shape}."
                        )
                    final_routed_experts = np.concatenate(
                        [
                            final_routed_experts,
                            gen_result.routed_experts[consumed_rows:],
                        ],
                        axis=0,
                    )

            # Record speculative-decoding acceptance metrics from SGLang
            # meta_info. Recorded per generation segment (partial rollout may
            # issue multiple /generate calls); exported as a segment-level mean.
            if gen_result.spec_accept_rate is not None:
                stats_tracker.get("rollout").scalar(
                    spec_accept_rate=gen_result.spec_accept_rate
                )
            if gen_result.spec_accept_length is not None:
                stats_tracker.get("rollout").scalar(
                    spec_accept_length=gen_result.spec_accept_length
                )

            # Update request for next iteration
            req.input_ids += gen_result.output_tokens
            req.gconfig.max_new_tokens -= len(gen_result.output_tokens)
            assert req.gconfig.max_new_tokens >= 0, (
                req.gconfig.max_new_tokens,
                len(gen_result.output_tokens),
                len(req.input_ids),
            )

            # Accepted tokens become part of the expanded prompt on resubmission.
            if (
                stop_reason == "abort"
                and limits.prompt_error(len(req.input_ids)) is not None
            ):
                break

        if stop_reason == "abort":
            # Either the output budget or the next prompt's limit was reached.
            stop_reason = "length"

        latency = time.perf_counter() - start_time

        if (
            req.metadata.get("return_routed_experts", False)
            and accumulated_output_tokens
            and final_routed_experts is None
        ):
            raise RuntimeError(
                "Requested return_routed_experts=True but no routed_experts were "
                "received after abort/resubmit. This usually means the SGLang "
                "server was not launched with enable_return_routed_experts=True "
                "or the model is not a MoE model."
            )

        response = ModelResponse(
            input_tokens=req.input_ids[
                : len(req.input_ids) - len(accumulated_output_tokens)
            ],
            input_images=req.image_data,
            input_videos=req.video_data,
            sampler_head_ids=accumulated_head_ids
            if gconfig.score_centering_top_k
            else None,
            sampler_head_logprobs=accumulated_head_logprobs
            if gconfig.score_centering_top_k
            else None,
            output_tokens=accumulated_output_tokens,
            output_logprobs=accumulated_output_logprobs,
            output_versions=accumulated_versions,
            stop_reason=stop_reason,
            latency=latency,
            ttft=latency,  # Simplified for non-streaming
            tokenizer=req.tokenizer,
            processor=req.processor,
            routed_experts=final_routed_experts,
            sglang_server_timings=server_timings,
            sglang_worker_finished_at=time.time() if server_timings else None,
        )
        return response

    def init_weights_update_group(
        self, meta: WeightUpdateMeta, xccl_group_ranks: list[int] | None = None
    ) -> Future[None]:
        """Initialize the weight update process group for distributed weight updates.

        Parameters
        ----------
        meta : WeightUpdateMeta
            Metadata containing information about the weight update
        xccl_group_ranks : list[int] | None, optional
            Explicit rank assignment for each remote inference worker, aligned with
            ``self.addresses`` (same length, same order).

            - If provided, worker at ``self.addresses[i]`` will initialize the
            communication group using rank ``xccl_group_ranks[i]``.
            - If None, ranks are assigned by address order: rank ``i`` for
            ``self.addresses[i]``.

        Returns
        -------
        Future[None]
            A future object representing the asynchronous initialization operation
        """
        assert meta.type == "xccl"

        self.logger.info(
            "Initializing weight update group: group=%s, addresses=%s",
            meta.nccl_group_name,
            self.addresses,
        )

        fut = get_executor().submit(
            _init_weights_update_group_remote,
            self.backend,
            meta,
            self.addresses,
            self.config.request_timeout,
            xccl_group_ranks,
        )

        def callback(fut):
            if fut.cancelled():
                return
            if fut.exception() is not None:
                self.logger.error(
                    "Failed to initialize %s group for distributed weight update for %s: %s",
                    current_platform.communication_backend.upper(),
                    meta.nccl_group_name,
                    repr(fut.exception()),
                )
                return
            self.logger.info(
                f"Initialized {current_platform.communication_backend.upper()} group "
                f"for distributed weight update for {meta.nccl_group_name}."
            )

        fut.add_done_callback(callback)
        return fut

    def update_weights_from_distributed(
        self, meta: WeightUpdateMeta, param_specs: list[ParamSpec]
    ) -> Future[None]:
        """Update weights in the inference engine from distributed memory.

        Parameters
        ----------
        meta : WeightUpdateMeta
            Metadata containing information about the weight update
        param_specs : List[ParamSpec]
            A list of parameter specifications for the weights to be updated

        Returns
        -------
        Future[None]
            A future object representing the asynchronous weight update operation
        """
        assert meta.type == "xccl"

        fut = get_executor().submit(
            _update_weights_from_distributed,
            self.backend,
            meta,
            param_specs,
            self.addresses,
            self.config.request_timeout,
        )

        return fut

    def update_weights_from_disk(self, meta: WeightUpdateMeta) -> Future[None]:
        """Update weights in the inference engine from disk.

        Parameters
        ----------
        meta : WeightUpdateMeta
            Metadata containing information about the weight update

        Returns
        -------
        Future[None]
            A future object representing the asynchronous weight update operation
        """
        assert meta.type == "disk"

        tik = time.perf_counter()

        # Use ProcessPool to bypass python GIL for running async coroutines
        if self.config.experiment_name is None or self.config.trial_name is None:
            raise RuntimeError(
                "Experiment and trial names must be set for disk-based weight updates."
            )

        fut = get_executor().submit(
            _update_weights_from_disk,
            self.backend,
            self.config.experiment_name,
            self.config.trial_name,
            self.get_version(),
            self.addresses,
            meta,
            self.config.request_retries,
            self.config.request_timeout,
        )

        def callback(fut):
            respond_time = fut.result()
            self.logger.info(
                f"Loading weights from disk done "
                f"in {(time.perf_counter() - tik):.2f}s. "
                f"Respond time: {respond_time:.2f}s."
            )
            if meta.clear_checkpoint_after_load:
                shutil.rmtree(meta.path, ignore_errors=True)

        fut.add_done_callback(callback)
        return fut

    def submit(
        self,
        data: dict[str, Any],
        workflow: WorkflowLike,
        workflow_kwargs: dict[str, Any] | None = None,
        should_accept_fn: Callable[[dict[str, Any]], bool] | str | None = None,
        group_size: int = 1,
        task_id: int | None = None,
        callback_addr: str | None = None,
        is_eval: bool = False,
        proxy_addr: str | None = None,
        reward_normalization: bool = False,
        drop_incomplete_group: bool = False,
        min_usable_group_size: int = 1,
        reward_normalization_use_std: bool = True,
        should_accept_kwargs: dict[str, Any] | None = None,
    ) -> int:
        """Submit a request to the inference engine and return immediately.

        Parameters
        ----------
        data : Dict[str, Any]
            The input data for rollout
        workflow : WorkflowLike
            The workflow to use for rollout generation
        workflow_kwargs : Dict[str, Any], optional
            Keyword arguments to pass to the workflow constructor
        should_accept_fn : Callable[[Dict[str, Any]], bool] | str, optional
            A function or module path for trajectory filtering
        group_size : int
            Number of times to run the workflow per input and concatenate results.
            Default is 1 (no grouping).
        min_usable_group_size : int
            Estimator-owned minimum number of usable logical rollout slots. Must be
            between 1 and ``group_size``. Default is 1.
        task_id : int, optional
            The task ID to use. If None, a new task ID will be generated internally.
        is_eval : bool, optional
            Whether this is an evaluation workflow. Affects variables like trajectory dump path
            and statistics keys. By default False.
        proxy_addr : str, optional
            HTTP address of the proxy server for AgentWorkflow. If provided,
            AgentWorkflow will use this proxy instead of a local one.
        """
        if workflow is None and (
            self.config.agent is None or self.config.agent.mode != "online"
        ):
            raise ValueError(
                "workflow must be specified for submit (unless mode='online')"
            )

        # Resolve workflow to a RolloutWorkflow instance
        resolved_workflow = self._resolve_workflow(
            workflow,
            workflow_kwargs,
            group_size,
            min_usable_group_size=min_usable_group_size,
            proxy_addr=proxy_addr,
            reward_normalization=reward_normalization,
            reward_normalization_use_std=reward_normalization_use_std,
            drop_incomplete_group=drop_incomplete_group,
        )
        resolved_should_accept_fn = self._resolve_should_accept_fn(
            should_accept_fn, should_accept_kwargs
        )

        return self.workflow_executor.submit(
            data,
            workflow=resolved_workflow,
            should_accept_fn=resolved_should_accept_fn,
            task_id=task_id,
            is_eval=is_eval,
            callback_addr=callback_addr,
        )

    def wait(
        self, count: int, timeout: float | None = None, raise_timeout: bool = True
    ) -> list[dict[str, Any] | None]:
        """Wait for a specified number of requests to complete.

        Parameters
        ----------
        count : int
            The number of accepted trajectories to wait for
        timeout : float, optional
            Timeout in seconds
        raise_timeout : bool, optional
            Whether to raise a TimeoutError when the timeout is exceeded, by default True

        Returns
        -------
        list[dict[str, Any] | None]
            A list of trajectory dictionaries. Each element may be None for rejected trajectories.
            Returns an empty list if timeout exceeded and raise_timeout is False.
        """
        return self.workflow_executor.wait(
            count, timeout=timeout, raise_timeout=raise_timeout
        )

    def get_rollout_result(
        self, task_id: int, timeout: float | None = None, raise_timeout: bool = True
    ) -> dict[str, Any] | None:
        """Transfer a result and its metrics without consuming them on the worker."""
        result = self.workflow_executor.dispatcher.wait_for_task(
            task_id, timeout, raise_timeout, consume=False, raise_terminal_error=False
        )
        if result is None or isinstance(result, WorkflowContractFailure):
            return result
        # Keep tensors inside plain containers for RPC RTensor.remotize.
        return {"trajectory": result.trajectory, "metrics": result.metrics}

    def wait_for_task(
        self, task_id: int, timeout: float | None = None, raise_timeout: bool = True
    ) -> dict[str, Any] | None:
        """Wait for a specific submitted task to complete."""
        return self.workflow_executor.wait_for_task(task_id, timeout, raise_timeout)

    def cancel_task(self, task_id: int) -> bool:
        """Cancel a submitted (queued, running, or pending-result) rollout task.

        RollPacker calls this for the loser candidate groups once enough groups
        have completed. Returns True if the task was tracked and cancellation was
        requested or applied; False if the task id is unknown or already
        consumed.
        """
        return self.workflow_executor.cancel_task(task_id)

    def wait_quiesce(self, timeout: float = 30.0) -> bool:
        """Wait until all cancelled tasks have finished cleaning up."""
        return self.workflow_executor.wait_quiesce(timeout)

    def wait_for_any_task(
        self,
        task_ids: list[int],
        timeout: float | None = None,
        raise_timeout: bool = False,
    ) -> tuple[int, dict[str, Any] | None] | None:
        """Wait for the first completed task among ``task_ids``.

        Returns ``(task_id, trajectory_or_None)`` or ``None`` when timeout
        elapses and ``raise_timeout`` is False.
        """
        return self.workflow_executor.wait_for_any_task(
            task_ids, timeout=timeout, raise_timeout=raise_timeout
        )

    async def abort_request(self, request_id: str, address: str | None = None) -> bool:
        """Best-effort abort of a single in-flight generation request.

        ``request_id`` is the id the backend knows: the one it was sent in the
        generation request. Uses the backend's per-request abort endpoint
        (SGLang ``/abort_request`` with ``rid``). Backends without such an
        endpoint (vLLM) return False and rely on client-side HTTP cancellation.
        When ``address`` is given (e.g. the backend lease that served the
        request in route mode) only that backend is contacted; otherwise all
        configured addresses are tried. Raises on transport failure so callers
        can wrap it with ``areal.rollpacker.cancel.abort_with_retry``. The
        requests of a RollPacker-fenced session are aborted through
        :meth:`abort_fenced_request`, which resolves their backend ids.
        """
        if not self._backend_aborts_by_request_id():
            return False
        abort_req = self.backend.get_abort_request(request_id)
        session = await workflow_context.get_aiohttp_session()
        targets = [address] if address else list(self.addresses)
        for addr in targets:
            normalized = str(addr).strip().rstrip("/")
            for prefix in ("http://", "https://"):
                if normalized.startswith(prefix):
                    normalized = normalized[len(prefix) :]
                    break
            await arequest_with_retry(
                session=session,
                addr=normalized,
                endpoint=abort_req.endpoint,
                payload=abort_req.payload,
                method=abort_req.method,
                max_retries=1,
                timeout=min(self.config.request_timeout, 10.0),
            )
        return True

    def _backend_aborts_by_request_id(self) -> bool:
        """Whether the backend can abort a single in-flight request by its id.

        Asked once. A backend without a per-request abort endpoint (vLLM) has
        dropping the client request as its abort protocol, so no abort is sent,
        waited for or retried for it.
        """
        if self._request_abort_supported is None:
            declared = getattr(self.backend, "supports_request_abort", None)
            self._request_abort_supported = (
                bool(declared)
                if declared is not None
                else callable(getattr(self.backend, "get_abort_request", None))
            )
        return self._request_abort_supported

    async def abort_fenced_request(self, client_rid: str) -> bool:
        """Abort the backend requests that a RollPacker-fenced session sent.

        ``client_rid`` is the client-side id of the request. Only the request
        ids minted for it are sent to the backend: the client rid itself never
        reaches a backend, also when no id was minted for it or their aborts
        were already acknowledged. Returns ``False`` while one of them is still
        unacknowledged, so that the caller may retry.
        """
        issued = self._fenced_wire_rids.get(client_rid)
        if issued is None:
            return True
        return await self._abort_mapped_requests(client_rid, issued)

    def _retire_fenced_rids(self, client_rid: str, rids) -> None:
        """Forget request ids of ``client_rid`` that are no longer in flight."""
        issued = self._fenced_wire_rids.get(client_rid)
        if issued is None:
            return
        for rid in rids:
            issued.pop(rid, None)
        if not issued:
            self._fenced_wire_rids.pop(client_rid, None)

    async def _abort_mapped_requests(
        self, client_rid: str, issued: dict[str, str]
    ) -> bool:
        """Abort the backend request ids issued for a fenced client rid.

        Ids whose abort was acknowledged are forgotten so a retry only contacts
        the remaining ones. Returns ``False`` while some id is unacknowledged.
        """
        quiescent = True
        if not self._backend_aborts_by_request_id():
            # Nothing can be sent for them; the requests are dropped with the
            # client connection, which is the abort protocol of such a backend.
            self._retire_fenced_rids(client_rid, tuple(issued))
            return True
        for wire_rid, backend_addr in list(issued.items()):
            try:
                await self.abort_request(wire_rid, address=backend_addr)
            except Exception as exc:  # noqa: BLE001 - surfaced through the return value
                logger.warning(
                    "Abort of fenced request %s (backend rid %s) failed: %s",
                    client_rid,
                    wire_rid,
                    exc,
                )
                quiescent = False
                continue
            self._retire_fenced_rids(client_rid, (wire_rid,))
        return quiescent

    async def _abort_issued_requests(
        self,
        issued_rids: dict[str, tuple[int, int, str]],
        client_rid: str | None = None,
    ) -> None:
        """Abort every request id issued for a cancelled ``_agenerate`` call.

        When ``client_rid`` is given the ids were minted for a fenced request
        and registered for it. Those whose abort ``abort_fenced_request()``
        already had acknowledged are no longer registered and are not sent
        again, while an id whose abort fails here stays registered so that
        ``abort_fenced_request(client_rid)`` can retry it.
        """
        if not issued_rids:
            return
        from areal.rollpacker.cancel import abort_with_retry, current_session_fence

        # No further request of a fenced session may be issued once the abort
        # of its in-flight requests has begun.
        fence = current_session_fence()
        if fence is not None:
            fence.close()
        if client_rid is not None:
            registered = self._fenced_wire_rids.get(client_rid)
            if registered is not None:
                issued_rids = {
                    rid: correlation
                    for rid, correlation in issued_rids.items()
                    if rid in registered
                }
                if not issued_rids:
                    return
        if not self._backend_aborts_by_request_id():
            # The requests are dropped with the client connection, which is the
            # abort protocol of such a backend: nothing is sent or retried.
            if client_rid is not None:
                self._retire_fenced_rids(client_rid, tuple(issued_rids))
            return

        for rid, correlation in list(issued_rids.items()):
            backend_addr = correlation[2] if len(correlation) >= 3 else None
            acknowledged = await abort_with_retry(
                lambda rid=rid, addr=backend_addr: self.abort_request(
                    rid, address=addr
                ),
                max_retries=2,
                retry_delay=0.05,
                label=f"agenerate:{rid}",
                logger=logger,
            )
            if acknowledged and client_rid is not None:
                self._retire_fenced_rids(client_rid, (rid,))

    def _wait_for_task_result(
        self, task_id: int, timeout: float | None = None, raise_timeout: bool = True
    ) -> dict[str, Any] | WorkflowContractFailure | None:
        result = self.workflow_executor._wait_for_task_result(
            task_id, timeout, raise_timeout
        )
        # Keep successful payloads visible to the RPC guard's RTensor traversal.
        if result is None or isinstance(result, WorkflowContractFailure):
            return result
        return result.trajectory

    def rollout_batch(
        self,
        data: list[dict[str, Any]],
        workflow: WorkflowLike,
        workflow_kwargs: dict[str, Any] | None = None,
        group_size: int = 1,
        reward_normalization: bool = False,
        drop_incomplete_group: bool = False,
        min_usable_group_size: int = 1,
        reward_normalization_use_std: bool = True,
    ) -> list[dict[str, Any]]:
        """Submit a batch of requests and wait for results.

        This method does not support asynchronous rollout and should be used for offline
        data collection or debugging, not in production experiments.

        Parameters
        ----------
        data : List[Dict[str, Any]]
            A list of input data dictionaries for rollout
        workflow : WorkflowLike
            The workflow to use for rollout generation
        workflow_kwargs : Dict[str, Any], optional
            Keyword arguments to pass to the workflow constructor
        group_size : int
            Number of times to run the workflow per input and concatenate results.
            Default is 1 (no grouping).

        Returns
        -------
        list[dict[str, Any]]
            A list of trajectory dictionaries, one per accepted rollout result.
            Each trajectory is a dict of tensors with shape [batch_size, seqlen, ...],
            where batch_size can vary per trajectory depending on the workflow output.
        """
        assert workflow is not None, "Workflow must be specified for rollout_batch."

        # Resolve workflow to a RolloutWorkflow instance
        resolved_workflow = self._resolve_workflow(
            workflow,
            workflow_kwargs,
            group_size,
            min_usable_group_size=min_usable_group_size,
            reward_normalization=reward_normalization,
            reward_normalization_use_std=reward_normalization_use_std,
            drop_incomplete_group=drop_incomplete_group,
        )

        return self.workflow_executor.rollout_batch(
            data=data,
            workflow=resolved_workflow,
        )

    def prepare_batch(
        self,
        dataloader: StatefulDataLoader,
        workflow: WorkflowLike,
        workflow_kwargs: dict[str, Any] | None = None,
        should_accept_fn: Callable[[dict[str, Any]], bool] | str | None = None,
        group_size: int = 1,
        dynamic_bs: bool = False,
        reward_normalization: bool = False,
        drop_incomplete_group: bool = False,
        min_usable_group_size: int = 1,
        reward_normalization_use_std: bool = True,
        should_accept_kwargs: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Asynchronously submit and wait until a full batch is ready.

        Parameters
        ----------
        dataloader : StatefulDataLoader
            The data loader to pull data from
        workflow : WorkflowLike
            The workflow to use for rollout generation
        workflow_kwargs : Dict[str, Any], optional
            Keyword arguments to pass to the workflow constructor
        should_accept_fn : Callable[[Dict[str, Any]], bool] | str, optional
            A function or module path for trajectory filtering
        group_size : int
            Number of times to run the workflow per input and concatenate results.
            Default is 1 (no grouping).
        dynamic_bs : bool, optional
            If True, enables dynamic batch sizing. Default is False.
        min_usable_group_size : int
            Estimator-owned minimum number of usable logical rollout slots. Must be
            between 1 and ``group_size``. Default is 1.

        Returns
        -------
        list[dict[str, Any]]
            A list of trajectory dictionaries, one per accepted rollout result.
            Each trajectory is a dict of tensors with shape [batch_size, seqlen, ...],
            where batch_size can vary per trajectory depending on the workflow output.
        """
        assert workflow is not None, "Workflow must be specified for prepare_batch."

        # Resolve workflow to a RolloutWorkflow instance
        resolved_workflow = self._resolve_workflow(
            workflow,
            workflow_kwargs,
            group_size,
            min_usable_group_size=min_usable_group_size,
            reward_normalization=reward_normalization,
            reward_normalization_use_std=reward_normalization_use_std,
            drop_incomplete_group=drop_incomplete_group,
        )
        resolved_should_accept_fn = self._resolve_should_accept_fn(
            should_accept_fn, should_accept_kwargs
        )

        return self.workflow_executor.prepare_batch(
            dataloader=dataloader,
            workflow=resolved_workflow,
            should_accept_fn=resolved_should_accept_fn,
            dynamic_bs=dynamic_bs,
        )

    @trace_perf("remote_inf_engine.pause_generation", category="misc")
    def pause_generation(self):
        """Pause request submission for async rollout."""
        # SGLang needs a two-stage pause before colocated memory can be
        # released: ``abort`` closes admission and waits for in-flight work to
        # drain, then ``retract`` puts the now-idle scheduler into its paused
        # state. Other backends keep their existing single-request protocol.
        get_pause_requests = getattr(self.backend, "get_pause_requests", None)
        pause_requests = (
            get_pause_requests()
            if get_pause_requests is not None
            else [self.backend.get_pause_request()]
        )
        pause_logger = getattr(self, "logger", logger)
        for stage, pause_req in enumerate(pause_requests, start=1):
            started = time.monotonic()
            mode = (pause_req.payload or {}).get("mode", "default")
            pause_logger.info(
                "Inference pause stage %d/%d (%s) started",
                stage,
                len(pause_requests),
                mode,
            )
            try:
                self._run_request_on_all_servers(pause_req)
            except Exception:
                pause_logger.exception(
                    "Inference pause stage %d/%d (%s) failed after %.1fs",
                    stage,
                    len(pause_requests),
                    mode,
                    time.monotonic() - started,
                )
                raise
            pause_logger.info(
                "Inference pause stage %d/%d (%s) completed in %.1fs",
                stage,
                len(pause_requests),
                mode,
                time.monotonic() - started,
            )

        # The above http request may require some time to be scheduled and executed.
        # The following line waits until all requests are indeed dropped.
        time.sleep(self.config.pause_grace_period)

    @trace_perf("remote_inf_engine.continue_generation", category="misc")
    def continue_generation(self):
        """Resume request submission for async rollout."""
        resume_req = self.backend.get_resume_request()
        self._run_request_on_all_servers(resume_req)

    def pause(self):
        """Pause request submission for async rollout.
        Used during evaluation to prevent data over generation.
        """
        return self.workflow_executor.pause()

    def resume(self):
        """Resume request submission for async rollout."""
        return self.workflow_executor.resume()

    def offload(self, tags: list[str] | None = None) -> None:
        """Offload model memory on all servers."""
        offload_req = self.backend.get_offload_request(tags=tags)
        self.logger.info(
            "RemoteInfEngine.offload(tags=%s) sending to %s: endpoint=%s",
            tags,
            self.addresses,
            offload_req.endpoint,
        )
        self._run_request_on_all_servers(offload_req)
        self.logger.info("RemoteInfEngine.offload(tags=%s) completed", tags)

    def abort_all_requests(self) -> None:
        """Abort all in-flight requests on all servers."""
        abort_req = self.backend.get_abort_all_request()
        self._run_request_on_all_servers(abort_req)

    def onload(self, tags: list[str] | None = None) -> None:
        """Onload model memory on all servers."""
        onload_req = self.backend.get_onload_request(tags=tags)
        self._run_request_on_all_servers(onload_req)

    def _run_request_on_all_servers(self, req: HttpRequest):
        async def _fn():
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.config.request_timeout),
                read_bufsize=1024 * 1024 * 10,
                connector=get_default_connector(),
            ) as session:
                jobs = []
                for addr in self.addresses:
                    jobs.append(
                        arequest_with_retry(
                            session=session,
                            addr=addr,
                            endpoint=req.endpoint,
                            payload=req.payload,
                            method=req.method,
                            max_retries=self.config.request_retries,
                            timeout=self.config.request_timeout,
                        )
                    )
                await asyncio.gather(*jobs)

        uvloop.run(_fn())

    def launch_server(self, server_args: dict[str, Any]) -> LocalInfServerInfo:
        """Launch a local inference server."""
        server_args["host"] = gethostip()
        server_args["port"] = find_free_ports(1)[0]
        server_config = self.config.with_server_context(server_args)
        process = self.backend.launch_server(server_args)
        address = format_hostport(server_args["host"], server_args["port"])
        server_info = LocalInfServerInfo(
            host=server_args["host"],
            port=server_args["port"],
            process=process,
        )
        try:
            self._wait_for_server(address, process=process)
            self.config = server_config
            self.local_server_processes.append(server_info)
            return server_info
        except (TimeoutError, RuntimeError) as e:
            logger.warning(f"Launch local server failed at {address}: {e}")
            self._shutdown_one_server(server_info)
            raise

    def _shutdown_one_server(self, server_info: LocalInfServerInfo):
        addr = format_hostport(server_info.host, server_info.port)
        if addr in self.addresses:
            self.addresses.remove(addr)
        if server_info.process.poll() is not None:
            return
        kill_process_tree(server_info.process.pid, graceful=True)

    def teardown_server(self):
        """Teardown all locally launched servers."""
        for server_info in self.local_server_processes:
            self._shutdown_one_server(server_info)
        self.local_server_processes.clear()


# Helper functions that run in ProcessPoolExecutor


def _update_weights_from_disk(
    backend: RemoteInfBackendProtocol,
    experiment_name: str,
    trial_name: str,
    model_version: int,
    addresses: list[str],
    meta: WeightUpdateMeta,
    request_retries: int,
    request_timeout: float,
):
    """Helper to update weights from disk in a separate process."""

    async def _fn():
        update_name = names.update_weights_from_disk(
            experiment_name, trial_name, model_version
        )
        save_timestamp = float(name_resolve.wait(update_name, timeout=120))
        load_timestamp = datetime.now().timestamp()

        # Get requests from backend with version for LoRA name
        weight_reqs = backend.build_disk_weight_update_requests(meta)

        # Execute all requests
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=request_timeout),
            read_bufsize=1024 * 1024 * 10,
            connector=get_default_connector(),
        ) as session:
            for http_req in weight_reqs.requests:
                jobs = [
                    arequest_with_retry(
                        session=session,
                        addr=addr,
                        endpoint=http_req.endpoint,
                        payload=http_req.payload,
                        method=http_req.method,
                        max_retries=request_retries,
                        timeout=request_timeout,
                    )
                    for addr in addresses
                ]
                if http_req.best_effort:
                    # Cleanup requests (e.g. unloading a stale LoRA adapter) must
                    # not fail the weight update: the target may already be gone.
                    results = await asyncio.gather(*jobs, return_exceptions=True)
                    for r in results:
                        if isinstance(r, Exception):
                            logger.warning(
                                f"Best-effort request to {http_req.endpoint} "
                                f"failed (ignored): {r}"
                            )
                else:
                    await asyncio.gather(*jobs)

        return load_timestamp - save_timestamp

    return uvloop.run(_fn())


def _init_weights_update_group_remote(
    backend: RemoteInfBackendProtocol,
    meta: WeightUpdateMeta,
    addresses: list[str],
    request_timeout: float,
    xccl_group_ranks: list[int] | None = None,
):
    """Helper to initialize weight update group in a separate process.

    If xccl_group_ranks is provided, it must have the same length as addresses and will be
    used as the per-address rank passed to the backend request builder.
    Otherwise, ranks default to enumerate(addresses).
    """

    if xccl_group_ranks is not None and len(xccl_group_ranks) != len(addresses):
        raise ValueError(
            f"xccl_group_ranks must have the same length as addresses "
            f"(got {len(xccl_group_ranks)} vs {len(addresses)})"
        )

    async def _fn():
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=request_timeout),
            read_bufsize=1024 * 1024 * 10,
            connector=get_default_connector(),
        ) as session:
            jobs = []
            for i, addr in enumerate(addresses):
                xccl_group_rank = (
                    xccl_group_ranks[i] if xccl_group_ranks is not None else i
                )
                http_req = backend.build_init_weights_group_request(
                    addr, xccl_group_rank, meta
                )
                jobs.append(
                    arequest_with_retry(
                        session=session,
                        addr=addr,
                        endpoint=http_req.endpoint,
                        payload=http_req.payload,
                        method=http_req.method,
                        max_retries=1,
                        timeout=request_timeout,
                    )
                )
            results = await asyncio.gather(*jobs, return_exceptions=True)
            for _idx, _r in enumerate(results):
                if isinstance(_r, Exception):
                    logger.error(
                        "init_weights_update_group request %d to %s failed: %s",
                        _idx,
                        addresses[_idx],
                        _r,
                    )
            # Re-raise first exception if any failed
            for _r in results:
                if isinstance(_r, Exception):
                    raise _r

    return uvloop.run(_fn())


def _update_weights_from_distributed(
    backend: RemoteInfBackendProtocol,
    meta: WeightUpdateMeta,
    param_specs: list[ParamSpec],
    addresses: list[str],
    request_timeout: float,
):
    """Helper to update weights from distributed memory in a separate process."""

    async def _fn():
        # Get requests from backend
        weight_reqs = backend.build_distributed_weight_update_requests(
            meta, param_specs
        )

        # Execute all requests sequentially (they may have dependencies)
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=request_timeout),
            read_bufsize=1024 * 1024 * 10,
            connector=get_default_connector(),
        ) as session:
            for http_req in weight_reqs.requests:
                jobs = [
                    arequest_with_retry(
                        session=session,
                        addr=addr,
                        endpoint=http_req.endpoint,
                        payload=http_req.payload,
                        method=http_req.method,
                        max_retries=1,
                        timeout=request_timeout,
                    )
                    for addr in addresses
                ]
                await asyncio.gather(*jobs)

    return uvloop.run(_fn())
