# SPDX-License-Identifier: Apache-2.0

"""RolloutControllerV2 — parallel implementation to RolloutController.

Routes inference and pause/continue traffic through the gateway HTTP stack
(Gateway → Router → Data Proxy → inference backend).
All servers are launched as worker processes via the scheduler.  Inference
server processes are forked through RPCGuard (a lightweight process manager).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import secrets
import shutil
import sys
import tempfile
import threading
import time
import traceback
import uuid
import weakref
from collections import deque
from collections.abc import AsyncGenerator, Callable
from copy import deepcopy
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from threading import Condition, Lock
from typing import TYPE_CHECKING, Any, cast

import httpx
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from areal.infra.utils.http import async_http_retry, create_httpx_client
from areal.infra.workflow_executor import validate_rollout_group_sizes

if TYPE_CHECKING:
    from areal.api.alloc_mode import ModelAllocation
    from areal.api.scheduler_api import Scheduler, Worker

from areal.api.cli_args import InferenceEngineConfig
from areal.api.io_struct import LocalInfServerInfo
from areal.utils import logging, stats_tracker
from areal.utils.dynamic_import import bind_filter_kwargs
from areal.utils.network import format_hostport
from areal.v2.inference_service.controller.frontend_pool import FrontendPool
from areal.v2.inference_service.controller.ring_buffer import (
    ReplicaRecord as _ReplicaRecord,
)
from areal.v2.inference_service.controller.ring_buffer import (
    TrajectoryRingBuffer,
)
from areal.v2.reconfiguration import RayDevicePool

logger = logging.getLogger("RolloutControllerV2")

_MAX_COMPLETED_ONLINE_RESULTS = 1024
_DEFAULT_SERVICE_LOG_LEVEL = "warning"


@dataclass
class _OnlineWaiter:
    future: asyncio.Future


class _DummyDataLoader:
    """Minimal dataloader that yields a single batch of empty dicts.

    Used by :meth:`RolloutControllerV2.prepare_batch` when
    ``dataloader`` is ``None`` (online-agent mode).
    """

    def __init__(self, batch_size: int) -> None:
        self.batch_size = batch_size

    def __iter__(self):
        yield [{} for _ in range(self.batch_size)]


class RolloutControllerV2:
    """Inference controller that routes everything through the gateway HTTP stack.

    This is a **parallel** implementation to ``RolloutController`` (NOT a
    subclass).  It is duck-type compatible: the trainer can use either one
    without code changes.

    All servers (inference backend, Router, Data Proxy, Gateway) are launched
    as worker sub-processes via the scheduler.  The controller talks to them
    directly over HTTP — no engine creation or RPC calls on workers.

    The inference backend is determined from ``config.backend``
    (``"sglang"`` and ``"vllm"`` are supported).
    """

    # Worker role suffix for RPCGuard workers
    _INF_SUFFIX = "-inf"

    def __init__(
        self,
        config: InferenceEngineConfig,
        scheduler: Scheduler,
    ) -> None:
        if config.admin_api_key is None or not config.admin_api_key.strip():
            raise ValueError(
                "InferenceEngineConfig.admin_api_key must be set (not None or empty)"
            )
        if not config.model:
            raise ValueError("InferenceEngineConfig.model must not be empty")
        if (
            config.api_url is not None
            and config.agent is not None
            and config.agent.prm.enabled
            and config.agent.prm.scorers
        ):
            raise ValueError(
                "PRM scorers do not support v2 external-model mode "
                "(rollout.api_url); scoring requires token-backed interactions"
            )
        self.config = config
        self.scheduler = scheduler
        self._ray_pool = RayDevicePool.for_scheduler(scheduler)

        if config.gpu_devices is not None:
            from areal.infra.scheduler.local import LocalScheduler

            if not isinstance(scheduler, LocalScheduler) and self._ray_pool is None:
                raise ValueError("gpu_devices requires a local or Ray GPU pool")
            if config.api_url is not None:
                raise ValueError("gpu_devices requires locally launched model servers")

        if config.api_url is not None:
            self.rollout_alloc = None
        else:
            from areal.api.alloc_mode import ModelAllocation

            self.rollout_alloc = ModelAllocation.from_str(config.backend)

        # Multi-node: derive nnodes_per_instance from scheduler's n_gpus_per_node.
        # External servers and explicit Ray pools use one Guard per replica head.
        if self.rollout_alloc is None or self._ray_pool is not None:
            nnodes_per_instance = 1
        else:
            total_gpus = (
                self.rollout_alloc.parallel.tp_size
                * self.rollout_alloc.parallel.pp_size
            )
            n_gpus_per_node = self.scheduler.n_gpus_per_node
            if n_gpus_per_node < 1:
                raise ValueError(f"n_gpus_per_node must be >= 1, got {n_gpus_per_node}")
            if total_gpus <= n_gpus_per_node:
                nnodes_per_instance = 1
            elif total_gpus % n_gpus_per_node != 0:
                raise ValueError(
                    f"tp_size * pp_size ({total_gpus}) must be divisible "
                    f"by n_gpus_per_node ({n_gpus_per_node})"
                )
            else:
                nnodes_per_instance = total_gpus // n_gpus_per_node
        self._nnodes_per_instance = nnodes_per_instance

        # Worker management
        self.workers: list[Worker] = []
        self._inference_workers: list[Worker] = []
        self._inference_gpu_devices: dict[str, list[int]] = {}
        self._guard_gpu_devices: dict[str, list[int]] = {}
        self._model_server_args: dict[str, Any] = {}
        self._server_infos: list[LocalInfServerInfo] = []
        self._worker_role: str = ""

        # Addresses resolved after initialization
        self._inf_addrs: list[str] = []
        self._router_addr: str = ""
        self._data_proxy_addrs: list[str] = []
        self._data_proxy_backends: dict[str, str] = {}
        self._gateway_addr: str = ""

        # Worker ID mapping (data proxy addr → router-assigned worker_id)
        self._worker_ids: dict[str, str] = {}  # data_proxy_addr -> worker_id

        # Version management
        self.publication_lock = Condition()
        self.retiring_peers = 0
        self.retired_peer_urls: set[str] = set()
        self.peer_membership_changed = False
        self._frontends = FrontendPool()
        self._peer_key = secrets.token_urlsafe(32)
        self._version_lock = Lock()
        self._version = 0

        # WorkflowExecutor (created in initialize)
        self._workflow_executor = None

        # Staleness manager (created in initialize)
        self._staleness_manager = None

        # Single-instance ReplicaTable & monotonic IDs
        self._replicas: dict[int, _ReplicaRecord] = {}
        self._next_instance_id: int = 0
        self._next_fork_index: int = 0
        self._latest_weight_path: str | None = None
        self._latest_weight_version: int = 0

        # Non-blocking Online Serving RL trajectory ring buffer
        event_writer = None
        if config.scheduling_spec:
            ev_dir = config.scheduling_spec[0].env_vars.get("AREAL_ELASTIC_EVENT_DIR")
            if ev_dir:
                from areal.elastic.observation import EventWriter

                event_writer = EventWriter(ev_dir)
        self._elastic_events = event_writer
        self.rollout_concurrency_mode = (
            config.scheduling_spec[0].env_vars.get(
                "AREAL_ELASTIC_ROLLOUT_CONCURRENCY_MODE", "shared"
            )
            if config.scheduling_spec
            else "shared"
        )
        if self.rollout_concurrency_mode not in {"shared", "per_replica"}:
            raise ValueError(
                f"Unknown rollout concurrency mode: {self.rollout_concurrency_mode}"
            )
        self._ring_buffer = TrajectoryRingBuffer(
            batch_size=config.consumer_batch_size or 1,
            max_staleness=config.max_head_offpolicyness,
            event_writer=event_writer,
        )
        self._online_waiters: deque[_OnlineWaiter] = deque()
        self._online_waiters_lock = Lock()
        self._seen_trajectories: set[tuple[str | None, int | None]] = set()
        self._inflight_training_sids: list[str] = []
        self._callback_app = None
        self._callback_server = None
        self._callback_server_thread: threading.Thread | None = None
        self._callback_port: int | None = None
        self._callback_host: str | None = None
        self._callback_loop: asyncio.AbstractEventLoop | None = None
        self._callback_loop_ready = threading.Event()

        # Track which service roles were created for cleanup
        self._service_roles: list[str] = []

        # Track services forked directly via RPCGuard /fork (raw_cmd mode).
        # Each entry: (guard_addr, role, worker_index) for /kill_forked_worker.
        self._forked_services: list[tuple[str, str, int]] = []

        # Shared HTTP clients (sync + per-event-loop async)
        self._sync_client = httpx.Client(timeout=30.0)
        self._async_clients: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, httpx.AsyncClient
        ] = weakref.WeakKeyDictionary()
        self._async_clients_lock = Lock()
        self._destroyed = False

        # Proxy compatibility (no-ops — gateway IS the proxy)
        self._proxy_started = False
        self.proxy_workers: list = []
        self.proxy_addrs: list[str] = []

        # Pipelined initialization state
        self._init_future: concurrent.futures.Future | None = None
        self._init_lock = threading.Lock()
        self._workers_ready = threading.Event()
        self._shutdown_requested = threading.Event()

    # -- Initialize --------------------------------------------------------

    def initialize(
        self,
        role: str,
        server_args: dict[str, Any] | None = None,
        server_infos: list[LocalInfServerInfo] | None = None,
        r3_num_moe_layers: int | None = None,
        r3_topk: int | None = None,
        *args: Any,
        wait: bool = False,
        **kwargs: Any,
    ) -> concurrent.futures.Future | None:
        from areal.infra.utils.concurrent import get_executor

        if self.config.gpu_devices is not None and server_infos is not None:
            raise ValueError(
                "gpu_devices cannot be used with pre-existing server_infos"
            )
        if self._init_future is not None:
            raise RuntimeError(
                "initialize() called while a previous initialization is in progress"
            )

        self._worker_role = role
        self._start_online_callback_server()

        self._workers_ready.clear()
        self._shutdown_requested.clear()
        self._init_future = get_executor("ctrl_init").submit(
            self._guarded_bg_initialize,
            server_args,
            server_infos,
            r3_num_moe_layers,
            r3_topk,
            *args,
            **kwargs,
        )

        ready_timeout = self.config.workers_ready_timeout
        if not self._workers_ready.wait(timeout=ready_timeout):
            raise TimeoutError(f"Worker creation timed out after {ready_timeout}s")
        if self._init_future.done():
            self._init_future.result()

        if wait:
            self._ensure_initialized()
            return None
        return self._init_future

    def _guarded_bg_initialize(self, *args: Any, **kwargs: Any) -> None:
        """Ensure _workers_ready is signaled even if _bg_initialize fails."""
        try:
            self._bg_initialize(*args, **kwargs)
        except BaseException:
            self._workers_ready.set()
            raise

    def _bg_initialize(
        self,
        server_args: dict[str, Any] | None,
        server_infos: list[LocalInfServerInfo] | None = None,
        r3_num_moe_layers: int | None = None,
        r3_topk: int | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        from areal.infra.utils.concurrent import run_async_task

        run_async_task(
            self._async_initialize,
            server_args,
            server_infos,
            r3_num_moe_layers,
            r3_topk,
            *args,
            **kwargs,
        )

        if self._shutdown_requested.is_set():
            return

        self._register_data_proxies_in_router()

        if self._shutdown_requested.is_set():
            return

        from areal.infra.remote_inf_engine import RemoteInfEngine
        from areal.infra.staleness_manager import StalenessManager
        from areal.infra.workflow_executor import WorkflowExecutor

        max_concurrent = (
            self.config.max_concurrent_rollouts or self.config.consumer_batch_size
        )
        self._staleness_manager = StalenessManager(
            version_provider=self,
            max_concurrent_rollouts=max_concurrent,
            consumer_batch_size=self.config.consumer_batch_size,
            max_staleness=self.config.max_head_offpolicyness,
        )

        self._workflow_executor = WorkflowExecutor(
            config=self.config,
            inference_engine=cast(RemoteInfEngine, self),
            staleness_manager=self._staleness_manager,
        )
        self._workflow_executor.initialize()

        if self._shutdown_requested.is_set():
            return

        logger.info("RolloutControllerV2 initialized (role=%s)", self._worker_role)

        if self.config.model:
            # Call _register_model_impl directly to avoid _ensure_initialized()
            # which would deadlock: the main thread holds _init_lock waiting for
            # this future to complete, but _ensure_initialized() also needs _init_lock.
            self._register_model_impl(
                model=self.config.model,
                url=self.config.api_url or "",
                api_key=self.config.provider_api_key,
            )
        if self.external_mode:
            logger.info(
                "External model mode: url=%s, model=%s",
                self.config.api_url,
                self.config.model,
            )

    def _ensure_initialized(self) -> None:
        if self._init_future is None:
            return
        with self._init_lock:
            future = self._init_future
            if future is None:
                return
            future.result(timeout=self.config.setup_timeout)
            self._init_future = None

    async def _async_initialize(
        self,
        server_args: dict[str, Any] | None,
        server_infos: list[LocalInfServerInfo] | None = None,
        r3_num_moe_layers: int | None = None,
        r3_topk: int | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        from dataclasses import asdict

        from areal.api.cli_args import SchedulingSpec, SchedulingStrategy
        from areal.api.scheduler_api import Job
        from areal.infra.scheduler.local import LocalScheduler

        cfg = self.config
        admin_api_key = self.config.admin_api_key
        agent_cfg = self._agent_config
        fixed_guard_pool = False
        worker_groups = None
        guard_pool = kwargs.pop("guard_gpu_devices", None)
        if guard_pool is not None and (
            (not isinstance(self.scheduler, LocalScheduler) and self._ray_pool is None)
            or self.external_mode
            or server_infos is not None
            or not isinstance(guard_pool, list)
            or not guard_pool
            or any(type(device) is not int for device in guard_pool)
            or len(set(guard_pool)) != len(guard_pool)
            or not set(guard_pool).issubset(self.scheduler.gpu_devices)
            or cfg.gpu_devices is None
            or len(cfg.gpu_devices) != self.rollout_alloc.parallel.world_size
            or len(set(cfg.gpu_devices)) != len(cfg.gpu_devices)
            or any(type(device) is not int for device in cfg.gpu_devices)
            or not set(cfg.gpu_devices).issubset(guard_pool)
            or cfg.scheduling_spec[0].gpu <= 0
        ):
            raise ValueError("guard_gpu_devices must contain the active GPU slots")

        if self.external_mode:
            dp_size = 1
            inf_backend = None
        else:
            alloc = self.rollout_alloc
            dp_size = alloc.parallel.dp_size
            inf_backend = alloc.backend

        # ==================================================================
        # Step 0: Keep a per-GPU Guard pool for locally allocated devices.
        # ==================================================================
        if self.external_mode:
            inf_spec = SchedulingSpec(
                task_type="worker",
                port_count=2,
                gpu=0,
                mem=8,
                cmd="python -m areal.v2.inference_service.guard",
            )
            total_workers = dp_size
        else:
            inf_spec = SchedulingSpec(**asdict(cfg.scheduling_spec[0]))
            instance_size = alloc.parallel.tp_size * alloc.parallel.pp_size
            nnodes_per_instance = self._nnodes_per_instance
            gpus_per_worker = instance_size // nnodes_per_instance

            if server_infos is not None:
                total_workers = dp_size
                inf_spec.gpu = 0
            else:
                fixed_guard_pool = (
                    isinstance(self.scheduler, LocalScheduler)
                    or self._ray_pool is not None
                ) and inf_spec.gpu > 0
                if fixed_guard_pool:
                    total_workers = (
                        len(guard_pool)
                        if guard_pool is not None
                        else dp_size * instance_size
                    )
                    inf_spec.gpu = 1
                else:
                    total_workers = dp_size * nnodes_per_instance
                    inf_spec.cpu *= gpus_per_worker
                    inf_spec.mem *= gpus_per_worker
                    if inf_spec.gpu > 0:
                        inf_spec.gpu = gpus_per_worker

            inf_spec.cmd = "python -m areal.v2.inference_service.guard"

        inf_role = f"{self._worker_role}{self._INF_SUFFIX}"
        inf_job = Job(
            replicas=total_workers,
            tasks=[inf_spec for _ in range(total_workers)],
            scheduling_strategy=SchedulingStrategy(),
            role=inf_role,
        )

        placement = {}
        if guard_pool is not None:
            placement["gpu_devices"] = guard_pool
        elif cfg.gpu_devices is not None:
            placement["gpu_devices"] = cfg.gpu_devices
        self.scheduler.create_workers(job=inf_job, **placement)
        self._service_roles.append(inf_role)
        inf_workers = self.scheduler.get_workers(role=inf_role)
        if len(inf_workers) != total_workers:
            raise RuntimeError(
                f"Expected {total_workers} workers for role {inf_role!r}, "
                f"got {len(inf_workers)}"
            )
        self.workers = inf_workers
        self._inference_workers = list(inf_workers)
        if fixed_guard_pool:
            self._guard_gpu_devices = {
                worker.id: list(self.scheduler._get_colocated_gpus(inf_role, index))
                for index, worker in enumerate(inf_workers)
            }
            if (
                guard_pool
                and inf_backend == "sglang"
                and (
                    self.rollout_concurrency_mode == "per_replica"
                    or self._ring_buffer.max_staleness >= 0
                )
            ):
                server_args = dict(
                    server_args or {},
                    max_running_requests=self._ring_buffer.batch_size
                    * (
                        (self._ring_buffer.max_staleness + 1)
                        if self.rollout_concurrency_mode == "shared"
                        else 1
                    ),
                )
            self._model_server_args = deepcopy(server_args or {})
            active = (
                cfg.gpu_devices
                if cfg.gpu_devices is not None
                else [
                    device
                    for devices in self._guard_gpu_devices.values()
                    for device in devices
                ]
            )
            worker_groups, self._inference_gpu_devices = self._guard_layout(
                alloc, active
            )
            self._inference_workers = [
                worker for group in worker_groups for worker in group
            ]
        logger.info("RPCGuard workers ready: %s", [w.id for w in inf_workers])

        self._workers_ready.set()

        if self._shutdown_requested.is_set():
            return

        guard_addr_0 = f"http://{format_hostport(self.workers[0].ip, int(self.workers[0].worker_ports[0]))}"

        # ==================================================================
        # Step 1+2: Launch inference servers AND fork Router in PARALLEL
        # Router does not depend on inference servers.
        # ==================================================================
        router_cmd = [
            sys.executable,
            "-m",
            "areal.v2.inference_service.router",
            "--admin-api-key",
            admin_api_key,
            "--routing-strategy",
            cfg.routing_strategy,
            "--poll-interval",
            str(cfg.poll_interval),
            "--log-level",
            _DEFAULT_SERVICE_LOG_LEVEL,
        ]
        if (
            guard_pool
            and self.rollout_concurrency_mode == "shared"
            and inf_backend == "sglang"
        ):
            router_cmd += [
                "--max-concurrent-sessions",
                str(
                    self._ring_buffer.batch_size * (self._ring_buffer.max_staleness + 1)
                ),
            ]
        router_task = asyncio.ensure_future(
            self._async_fork_on_guard(
                guard_addr=guard_addr_0,
                role="router",
                worker_index=0,
                raw_cmd=router_cmd,
            )
        )

        if self.external_mode:
            logger.info("External mode — skipping inference server launch")
        elif server_infos is not None:
            self._server_infos = server_infos
            self._inf_addrs = [
                f"http://{format_hostport(info.host, info.port)}"
                for info in server_infos
            ]
            logger.info(
                "Using %d pre-existing server_infos, skipping inference server fork",
                len(server_infos),
            )
        else:
            assert alloc is not None and inf_backend is not None
            await self._async_fork_inf_servers(
                cfg,
                alloc,
                inf_backend,
                self._inference_workers,
                dp_size,
                nnodes_per_instance,
                dict(inf_spec.env_vars),
                server_args,
                worker_groups=worker_groups,
            )
        logger.info("Inference servers: %s", self._inf_addrs)

        router_host, router_port = await router_task
        self._forked_services.append((guard_addr_0, "router", 0))
        self._router_addr = f"http://{format_hostport(router_host, router_port)}"
        logger.info("Router: %s", self._router_addr)

        if self._shutdown_requested.is_set():
            return

        # ==================================================================
        # Step 3+4: Fork Data Proxies AND Gateway in PARALLEL
        # Data Proxies need _inf_addrs (ready); Gateway needs _router_addr (ready).
        # ==================================================================
        data_proxy_base_cmd = [
            sys.executable,
            "-m",
            "areal.v2.inference_service.data_proxy",
            "--tokenizer-path",
            cfg.tokenizer_path,
            "--admin-api-key",
            admin_api_key,
            "--log-level",
            _DEFAULT_SERVICE_LOG_LEVEL,
            "--request-timeout",
            str(cfg.request_timeout),
            "--set-reward-finish-timeout",
            str(cfg.agent.set_reward_finish_timeout),
            "--callback-server-addr",
            f"http://{self.callback_addr}",
            "--tool-call-parser",
            agent_cfg.tool_call_parser,
            "--reasoning-parser",
            agent_cfg.reasoning_parser,
            "--chat-template-type",
            agent_cfg.chat_template_type,
        ]
        if agent_cfg.engine_max_tokens is not None:
            data_proxy_base_cmd += [
                "--engine-max-tokens",
                str(agent_cfg.engine_max_tokens),
            ]
        if cfg.return_routed_experts:
            data_proxy_base_cmd.append("--return-routed-experts")
            if r3_num_moe_layers is not None:
                data_proxy_base_cmd += [
                    "--r3-num-moe-layers",
                    str(r3_num_moe_layers),
                ]
            if r3_topk is not None:
                data_proxy_base_cmd += ["--r3-topk", str(r3_topk)]
        if cfg.deterministic_sampling:
            data_proxy_base_cmd.append("--deterministic-sampling")
        for preprocessor_path in agent_cfg.message_preprocessors:
            data_proxy_base_cmd += [
                "--message-preprocessor",
                preprocessor_path,
            ]
        if agent_cfg.prefix_matcher:
            data_proxy_base_cmd += [
                "--prefix-matcher",
                agent_cfg.prefix_matcher,
            ]
        if agent_cfg.prm.enabled and agent_cfg.prm.scorers:
            data_proxy_base_cmd += ["--prm-config", json.dumps(asdict(agent_cfg.prm))]

        async def _fork_data_proxy(group_idx: int) -> tuple[str, int, str]:
            if self.external_mode or fixed_guard_pool:
                head_worker = inf_workers[group_idx]
            else:
                head_worker = inf_workers[
                    group_idx
                    if server_infos is not None
                    else group_idx * nnodes_per_instance
                ]
            guard_addr = f"http://{format_hostport(head_worker.ip, int(head_worker.worker_ports[0]))}"
            if self.external_mode:
                dp_cmd = data_proxy_base_cmd + ["--backend-addr", ""]
            else:
                dp_cmd = data_proxy_base_cmd + [
                    "--backend-addr",
                    self._inf_addrs[group_idx % dp_size],
                    "--backend-type",
                    inf_backend or "sglang",
                    "--router-addr",
                    self._router_addr,
                ]
            host, port = await self._async_fork_on_guard(
                guard_addr=guard_addr,
                role="data-proxy",
                worker_index=group_idx,
                raw_cmd=dp_cmd,
            )
            return host, port, guard_addr

        gw_cmd = [
            sys.executable,
            "-m",
            "areal.v2.inference_service.gateway",
            "--admin-api-key",
            admin_api_key,
            "--router-addr",
            self._router_addr,
            "--forward-timeout",
            str(cfg.request_timeout),
            "--log-level",
            _DEFAULT_SERVICE_LOG_LEVEL,
        ]

        gw_task = asyncio.ensure_future(
            self._async_fork_on_guard(
                guard_addr=guard_addr_0,
                role="gateway",
                worker_index=0,
                raw_cmd=gw_cmd,
            )
        )
        dp_results = await asyncio.gather(
            *[
                _fork_data_proxy(i)
                for i in range(total_workers if fixed_guard_pool else dp_size)
            ]
        )

        # Track data-proxies in group order, then gateway — deterministic cleanup.
        for group_idx, (dp_host, dp_port, dp_guard) in enumerate(dp_results):
            proxy_addr = f"http://{format_hostport(dp_host, dp_port)}"
            self._data_proxy_addrs.append(proxy_addr)
            if not self.external_mode:
                self._data_proxy_backends[proxy_addr] = self._inf_addrs[
                    group_idx % dp_size
                ]
            self._forked_services.append((dp_guard, "data-proxy", group_idx))
        logger.info("Data proxies: %s", self._data_proxy_addrs)

        gw_host, gw_port = await gw_task
        self._forked_services.append((guard_addr_0, "gateway", 0))
        self._gateway_addr = f"http://{format_hostport(gw_host, gw_port)}"
        logger.info("Gateway: %s", self._gateway_addr)

        if not self.external_mode and self._inf_addrs and alloc is not None:
            self._latest_weight_path = (server_args or {}).get("model_path")
            await self._async_seed_initial_replicas(alloc)

    async def _async_cleanup_inf_forks(
        self,
        owners: list[tuple[str, int]],
    ) -> None:
        """Best-effort rollback for owner-bound inference reservations."""
        client = await self._get_async_client()

        async def _cleanup_owner(guard_addr: str, worker_index: int) -> None:
            payload = {"role": "inf-server", "worker_index": worker_index}
            for endpoint in ("kill_forked_worker", "release_ports"):
                try:
                    await client.post(
                        f"{guard_addr}/{endpoint}",
                        json=payload,
                        timeout=10.0,
                    )
                except Exception:
                    pass

        await asyncio.gather(*[_cleanup_owner(guard, index) for guard, index in owners])
        for owner in owners:
            await self._frontends.release(self, owner)

    async def _async_fork_inf_group(
        self,
        *,
        inf_backend: str,
        group_workers: list[Worker],
        start_index: int,
        worker_env: dict[str, str],
        server_args: dict[str, Any] | None,
        guard_devices: dict[str, list[int]],
        on_ports_allocated: Callable[[str], Any] | None = None,
    ) -> tuple[str, int, list[tuple[str, str, int]]]:
        if inf_backend == "sglang":
            from areal.api.cli_args import SGLangConfig

            _build_launch_cmd = SGLangConfig.build_cmd_from_args
        elif inf_backend == "vllm":
            from areal.api.cli_args import vLLMConfig

            _build_launch_cmd = vLLMConfig.build_cmd_from_args
        else:
            raise ValueError(f"Unsupported inference backend: {inf_backend!r}")

        nnodes = len(group_workers)
        client = await self._get_async_client()
        owners = [
            (
                f"http://{format_hostport(worker.ip, int(worker.worker_ports[0]))}",
                start_index + node_rank,
            )
            for node_rank, worker in enumerate(group_workers)
        ]

        async def _alloc_node(
            node_rank: int, guard_addr: str, worker_index: int
        ) -> dict[str, Any]:
            count = 2 if node_rank == 0 and nnodes > 1 else 1
            resp = await client.post(
                f"{guard_addr}/alloc_ports",
                json={
                    "count": count,
                    "role": "inf-server",
                    "worker_index": worker_index,
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            return resp.json()

        allocation_results = await asyncio.gather(
            *[
                _alloc_node(rank, guard, worker_index)
                for rank, (guard, worker_index) in enumerate(owners)
            ],
            return_exceptions=True,
        )
        allocation_error = next(
            (
                result
                for result in allocation_results
                if isinstance(result, BaseException)
            ),
            None,
        )
        if allocation_error is not None:
            await self._async_cleanup_inf_forks(owners)
            raise allocation_error

        port_data_by_node = cast(list[dict[str, Any]], allocation_results)
        dist_init_addr = (
            format_hostport(
                port_data_by_node[0]["host"], port_data_by_node[0]["ports"][1]
            )
            if nnodes > 1
            else None
        )
        head_host: str = port_data_by_node[0]["host"]
        head_port: int = port_data_by_node[0]["ports"][0]

        if on_ports_allocated is not None:
            try:
                maybe_coro = on_ports_allocated(
                    f"http://{format_hostport(head_host, head_port)}"
                )
                if asyncio.iscoroutine(maybe_coro):
                    await maybe_coro
            except BaseException:
                await self._async_cleanup_inf_forks(owners)
                raise

        async def _fork_node(
            node_rank: int,
            worker_index: int,
            guard_addr: str,
            port_data: dict[str, Any],
        ) -> tuple[str, int, str]:
            inf_host: str = port_data["host"]
            inf_port: int = port_data["ports"][0]
            local_args = {
                **(server_args or {}),
                "host": inf_host,
                "port": inf_port,
                "nnodes": nnodes,
                "node_rank": node_rank,
                "dist_init_addr": dist_init_addr,
            }
            cmd = _build_launch_cmd(local_args)
            env_map = dict(worker_env)
            if inf_backend == "sglang":
                if "AREAL_ELASTIC_EVENT_DIR" in env_map:
                    env_map["AREAL_PEER_COPY_KEY"] = self._peer_key
                from areal.infra.utils.launcher import (
                    TRITON_CACHE_PATH as _TRITON_CACHE,
                )

                cache_suffix = f"inf-server-{worker_index}-{uuid.uuid4()}"
                triton_cache_dir = worker_env.get(
                    "TRITON_CACHE_DIR",
                    os.environ.get("TRITON_CACHE_DIR", _TRITON_CACHE),
                )
                triton_cache_path = worker_env.get(
                    "TRITON_CACHE_PATH",
                    os.environ.get("TRITON_CACHE_PATH", triton_cache_dir),
                )
                env_map.update(
                    {
                        "TRITON_CACHE_DIR": os.path.join(
                            triton_cache_dir, cache_suffix
                        ),
                        "TRITON_CACHE_PATH": os.path.join(
                            triton_cache_path, cache_suffix
                        ),
                    }
                )
                if event_dir := env_map.get("AREAL_ELASTIC_EVENT_DIR"):
                    from areal.v2.inference_service.sglang.elastic_startup import (
                        configure_cache,
                    )

                    cache = configure_cache(event_dir)
                    if "TRITON_CACHE_MANAGER" in env_map:
                        cache.pop("TRITON_CACHE_MANAGER", None)
                    env_map.update(cache)
            elif inf_backend == "vllm":
                from areal.infra.utils.launcher import (
                    TRITON_CACHE_PATH as _TRITON_CACHE,
                )
                from areal.infra.utils.launcher import (
                    VLLM_CACHE_ROOT as _VLLM_CACHE,
                )

                env_map.update(
                    {
                        "TRITON_CACHE_PATH": os.path.join(
                            os.environ.get("TRITON_CACHE_PATH", _TRITON_CACHE),
                            str(uuid.uuid4()),
                        ),
                        "VLLM_CACHE_ROOT": os.path.join(
                            os.environ.get("VLLM_CACHE_ROOT", _VLLM_CACHE),
                            str(uuid.uuid4()),
                        ),
                        "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",
                    }
                )

            devices = guard_devices.get(group_workers[node_rank].id)
            if devices is not None:
                from areal.infra.platforms import current_platform

                if self._ray_pool is not None:
                    devices = self._ray_pool.local_gpu_ids(
                        group_workers[node_rank].ip, devices
                    )
                env_map[current_platform.device_control_env_var] = ",".join(
                    str(device) for device in devices
                )

            fork_payload: dict[str, Any] = {
                "role": "inf-server",
                "worker_index": worker_index,
                "raw_cmd": cmd,
                "env": env_map,
            }
            resp = await client.post(
                f"{guard_addr}/fork",
                json=fork_payload,
                timeout=30.0,
            )
            resp.raise_for_status()
            return inf_host, inf_port, guard_addr

        if (
            inf_backend == "sglang"
            and worker_env.get("AREAL_ELASTIC_EVENT_DIR")
            and worker_env.get("AREAL_SHARED_FRONTEND", "1") == "1"
        ):
            try:
                front_env = await self._frontends.acquire(
                    self, owners[0], server_args, worker_env
                )
                worker_env = {**worker_env, **front_env}
            except BaseException:
                await self._async_cleanup_inf_forks(owners)
                raise
        node_results = await asyncio.gather(
            *[
                _fork_node(rank, worker_index, guard, port_data_by_node[rank])
                for rank, (guard, worker_index) in enumerate(owners)
            ],
            return_exceptions=True,
        )
        fork_error = next(
            (result for result in node_results if isinstance(result, BaseException)),
            None,
        )
        if fork_error is not None:
            await self._async_cleanup_inf_forks(owners)
            raise fork_error

        successful_nodes = cast(list[tuple[str, int, str]], node_results)
        forked: list[tuple[str, str, int]] = [
            (guard_addr, "inf-server", start_index + rank)
            for rank, (_, _, guard_addr) in enumerate(successful_nodes)
        ]
        return (head_host, head_port, forked)

    async def _async_fork_inf_servers(
        self,
        cfg: Any,
        alloc: Any,
        inf_backend: str,
        inf_workers: list,
        dp_size: int,
        nnodes_per_instance: int,
        worker_env: dict[str, str],
        server_args: dict[str, Any] | None,
        *,
        worker_groups: list[list[Worker]] | None = None,
        guard_devices: dict[str, list[int]] | None = None,
    ) -> None:
        if worker_groups is None:
            worker_groups = [
                inf_workers[i * nnodes_per_instance : (i + 1) * nnodes_per_instance]
                for i in range(dp_size)
            ]
        if len(worker_groups) != dp_size or not all(worker_groups):
            raise ValueError(
                "Expected a nonempty Guard group for each inference DP rank"
            )
        offsets = accumulate(map(len, worker_groups), initial=0)
        if guard_devices is None:
            guard_devices = self._inference_gpu_devices

        raw_group_results = await asyncio.gather(
            *[
                self._async_fork_inf_group(
                    inf_backend=inf_backend,
                    group_workers=group,
                    start_index=start,
                    worker_env=worker_env,
                    server_args=server_args,
                    guard_devices=guard_devices,
                )
                for group, start in zip(worker_groups, offsets)
            ],
            return_exceptions=True,
        )
        group_error = next(
            (
                result
                for result in raw_group_results
                if isinstance(result, BaseException)
            ),
            None,
        )
        successful_groups = [
            result
            for result in raw_group_results
            if not isinstance(result, BaseException)
        ]
        if group_error is not None:
            await self._async_cleanup_inf_forks(
                [
                    (guard_addr, worker_index)
                    for _, _, forked in successful_groups
                    for guard_addr, _, worker_index in forked
                ]
            )
            raise group_error

        group_results = cast(
            list[tuple[str, int, list[tuple[str, str, int]]]], successful_groups
        )
        inf_addrs = [
            f"http://{format_hostport(host, port)}" for host, port, _ in group_results
        ]

        try:
            await asyncio.gather(
                *[
                    self._async_wait_for_service(
                        f"{addr}/health", f"InfServer-{i}", timeout=cfg.setup_timeout
                    )
                    for i, addr in enumerate(inf_addrs)
                ]
            )
        except BaseException:
            await self._async_cleanup_inf_forks(
                [
                    (guard_addr, worker_index)
                    for _, _, forked in group_results
                    for guard_addr, _, worker_index in forked
                ]
            )
            raise

        for addr, (host, port, forked) in zip(inf_addrs, group_results, strict=True):
            self._inf_addrs.append(addr)
            self._server_infos.append(
                LocalInfServerInfo(
                    host=host,
                    port=port,
                    process=None,  # type: ignore[arg-type]
                )
            )
            self._forked_services.extend(forked)

    # -- Service health checks & registration ------------------------------

    def _wait_for_service(
        self, url: str, name: str, timeout: float | None = None
    ) -> None:
        """Wait for a service to become healthy."""
        timeout = timeout or self.config.setup_timeout
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                resp = self._sync_client.get(url, timeout=2)
                if resp.status_code == 200:
                    logger.info("%s is ready at %s", name, url)
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.1)
        raise TimeoutError(f"{name} did not become healthy at {url} within {timeout}s")

    async def _async_wait_for_service(
        self, url: str, name: str, timeout: float | None = None
    ) -> None:
        timeout = timeout or self.config.setup_timeout
        deadline = time.monotonic() + timeout
        client = await self._get_async_client()
        while time.monotonic() < deadline:
            try:
                resp = await client.get(url, timeout=2.0)
                if resp.status_code == 200:
                    logger.info("%s is ready at %s", name, url)
                    return
            except httpx.HTTPError:
                pass
            except Exception as exc:
                raise RuntimeError(
                    f"{name} health check failed unexpectedly at {url}: {exc}"
                ) from exc
            await asyncio.sleep(0.1)
        raise TimeoutError(f"{name} did not become healthy at {url} within {timeout}s")

    def _register_data_proxies_in_router(self) -> None:
        """Register all data proxy workers in the router and store their worker IDs."""
        if not self._data_proxy_addrs:
            return

        from concurrent.futures import ThreadPoolExecutor

        admin_key = self.config.admin_api_key
        router_addr = self._router_addr

        def _register_one(data_proxy_addr: str) -> tuple[str, str | None]:
            # Each thread gets its own httpx.Client because httpx.Client
            # is not thread-safe and must not be shared across threads.
            with httpx.Client() as client:
                resp = client.post(
                    f"{router_addr}/register",
                    json={"worker_addr": data_proxy_addr},
                    headers={"Authorization": f"Bearer {admin_key}"},
                    timeout=5,
                )
            resp.raise_for_status()
            worker_id = resp.json().get("worker_id")
            logger.info(
                "Registered data proxy %s in router (worker_id=%s)",
                data_proxy_addr,
                worker_id,
            )
            return data_proxy_addr, worker_id

        with ThreadPoolExecutor(max_workers=len(self._data_proxy_addrs)) as pool:
            results = list(pool.map(_register_one, self._data_proxy_addrs))

        for data_proxy_addr, worker_id in results:
            if worker_id:
                self._worker_ids[data_proxy_addr] = worker_id

    def register_model(
        self,
        model: str,
        url: str = "",
        api_key: str | None = None,
        data_proxy_addrs: list[str] | None = None,
    ) -> None:
        self._ensure_initialized()
        self._register_model_impl(model, url, api_key, data_proxy_addrs)

    def _register_model_impl(
        self,
        model: str,
        url: str = "",
        api_key: str | None = None,
        data_proxy_addrs: list[str] | None = None,
    ) -> None:
        if data_proxy_addrs is None:
            data_proxy_addrs = self._data_proxy_addrs
        resp = self._sync_client.post(
            f"{self._gateway_addr}/register_model",
            json={
                "model": model,
                "url": url,
                "api_key": api_key,
                "data_proxy_addrs": data_proxy_addrs,
            },
            headers={"Authorization": f"Bearer {self.config.admin_api_key}"},
            timeout=self.config.request_timeout,
        )
        resp.raise_for_status()

    @property
    def external_mode(self) -> bool:
        return self.config.api_url is not None

    def _start_online_callback_server(self) -> None:
        """Start callback server used by the router to deliver ready trajectories."""
        if self._callback_server is not None:
            return

        from flask import Flask, jsonify, request
        from werkzeug.serving import make_server

        from areal.utils.network import find_free_ports, gethostip

        app = Flask("online_rollout_callback")

        @app.route("/callback/online_ready", methods=["POST"])
        def online_ready():
            if request.headers.get("Authorization") != (
                f"Bearer {self.config.admin_api_key}"
            ):
                return jsonify({"error": "Invalid admin API key"}), 403
            payload = request.get_json() or {}
            try:
                if self._callback_loop is None:
                    raise RuntimeError("Callback loop not ready")
                result = self._callback_loop.run_until_complete(
                    self._handle_online_ready_callback(payload)
                )
                return jsonify(result)
            except RuntimeError as exc:
                return jsonify({"error": str(exc)}), 425
            except Exception as exc:  # pragma: no cover - defensive
                logger.error("Online callback handler error: %s", exc, exc_info=True)
                return jsonify({"error": str(exc)}), 500

        self._callback_port = int(find_free_ports(1)[0])
        self._callback_host = gethostip()
        self._callback_app = app
        assert self._callback_host is not None
        assert self._callback_port is not None
        self._callback_server = make_server(
            self._callback_host,
            self._callback_port,
            app,
            threaded=False,
        )
        self._callback_server.RequestHandlerClass.log_request = (  # type: ignore[attr-defined]
            lambda self, *args, **kwargs: None
        )

        def serve_forever():
            self._callback_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._callback_loop)
            self._callback_loop_ready.set()
            logger.info(
                "Online callback server started on %s",
                format_hostport(self._callback_host, self._callback_port),
            )
            assert self._callback_server is not None
            self._callback_server.serve_forever()

        self._callback_server_thread = threading.Thread(
            target=serve_forever, daemon=True
        )
        self._callback_server_thread.start()
        self._callback_loop_ready.wait()

    def _stop_online_callback_server(self) -> None:
        if self._callback_server is not None:
            logger.info("Stopping online callback server...")
            self._callback_server.shutdown()
            if self._callback_server_thread is not None:
                self._callback_server_thread.join(timeout=5.0)
            if self._callback_loop is not None:
                self._callback_loop.close()
            self._callback_server = None
            self._callback_app = None
            self._callback_server_thread = None
            self._callback_port = None
            self._callback_host = None
            self._callback_loop = None
            self._callback_loop_ready.clear()

    @property
    def callback_addr(self) -> str:
        if self._callback_host is None or self._callback_port is None:
            raise RuntimeError("Callback server not started")
        return format_hostport(self._callback_host, self._callback_port)

    def _remove_online_waiter(self, future: asyncio.Future) -> None:
        with self._online_waiters_lock:
            self._online_waiters = deque(
                waiter for waiter in self._online_waiters if waiter.future is not future
            )

    async def _release_router_session_ids(self, session_ids: list[str]) -> None:
        sids = [s for s in session_ids if s]
        if not self._router_addr or not sids:
            return
        client = await self._get_async_client()
        headers = {"Authorization": f"Bearer {self.config.admin_api_key}"}
        try:
            await client.post(
                f"{self._router_addr}/elastic/release_session",
                json={"session_ids": sids},
                headers=headers,
                timeout=5.0,
            )
        except httpx.HTTPError:
            pass

    async def wait_for_online_trajectory(
        self, timeout: float | None = None
    ) -> dict[str, Any]:
        future = asyncio.get_running_loop().create_future()
        evicted: list[str] = []
        with self._online_waiters_lock:
            evicted = self._ring_buffer.evict_stale_sessions(self.get_version())
            item = self._ring_buffer.pop_valid(self.get_version())
            if item is not None:
                sid = item.get("session_id")
                if sid:
                    self._inflight_training_sids.append(sid)
        if evicted:
            await self._release_router_session_ids(evicted)
        if item is not None:
            return item
        with self._online_waiters_lock:
            self._online_waiters.append(_OnlineWaiter(future=future))
        try:
            res = (
                await future
                if timeout is None
                else await asyncio.wait_for(future, timeout=timeout)
            )
            sid = res.get("session_id") if isinstance(res, dict) else None
            if sid:
                with self._online_waiters_lock:
                    self._inflight_training_sids.append(sid)
            return res
        finally:
            self._remove_online_waiter(future)

    async def _handle_online_ready_callback(
        self, payload: dict[str, Any]
    ) -> dict[str, Any]:
        session_id = payload.get("session_id")
        trajectory_id = payload.get("trajectory_id")
        execution_failed = payload.get("execution_failed") is True
        if not execution_failed and (not session_id or trajectory_id is None):
            raise RuntimeError("Missing session_id or trajectory_id")

        dedup_key = (
            session_id or payload.get("task_id"),
            None if execution_failed else int(trajectory_id),
        )
        export_request: dict[str, Any] = {
            "session_id": session_id,
            "trajectory_id": None if execution_failed else int(trajectory_id),
            "version": payload.get("version"),
            "input_tokens": int(payload.get("input_tokens") or 0),
            "output_tokens": int(payload.get("output_tokens") or 0),
        }
        if execution_failed:
            export_request["execution_failed"] = True

        if self._elastic_events is not None and not execution_failed:
            await asyncio.to_thread(
                self._elastic_events.write,
                "trajectory_arrival",
                at=time.time(),
                session_id=session_id,
                trajectory_id=trajectory_id,
                turn_lengths=payload.get("turn_lengths", ()),
            )

        curr_ver = self.get_version()
        to_release: list[str] = []
        with self._online_waiters_lock:
            if dedup_key in self._seen_trajectories:
                return {"status": "ok"}
            self._seen_trajectories.add(dedup_key)

            if execution_failed:
                if session_id:
                    to_release.append(session_id)
                waiter = None
            elif (
                export_request.get("version") is not None
                and curr_ver - int(export_request["version"])
                > self._ring_buffer.max_staleness
            ):
                self._ring_buffer._record_eviction(export_request, "version_staleness")
                if session_id:
                    to_release.append(session_id)
                waiter = None
            else:
                waiter = None
                while self._online_waiters:
                    candidate = self._online_waiters.popleft()
                    if not candidate.future.done():
                        waiter = candidate
                        break
                if waiter is None:
                    to_release.extend(self._ring_buffer.push(export_request, curr_ver))

        if to_release:
            await self._release_router_session_ids(to_release)

        if waiter is not None:

            def deliver():
                if waiter.future.done():
                    with self._online_waiters_lock:
                        self._ring_buffer.push(export_request, self.get_version())
                else:
                    waiter.future.set_result(export_request)

            waiter.future.get_loop().call_soon_threadsafe(deliver)
        return {
            "status": "ok",
            "session_id": session_id,
            "trajectory_id": export_request["trajectory_id"],
        }

    # -- Destroy -----------------------------------------------------------

    def destroy(self) -> None:
        """Tear down all services and release resources."""
        if self._destroyed:
            return
        self._destroyed = True

        self._shutdown_requested.set()
        future = self._init_future
        self._init_future = None
        if future is not None:
            future.cancel()

        self._stop_online_callback_server()

        # Destroy workflow executor
        if self._workflow_executor is not None:
            self._workflow_executor.destroy()
            self._workflow_executor = None

        # Kill services forked directly via RPCGuard /fork
        # (router, data proxies, gateway, and inference servers when applicable)
        for guard_addr, role, worker_index in reversed(self._forked_services):
            try:
                self._kill_forked_service(guard_addr, role, worker_index)
            except Exception:
                logger.error(
                    "Error killing forked service %s/%d: %s",
                    role,
                    worker_index,
                    traceback.format_exc(),
                )
        self._forked_services.clear()
        self._frontends.cleanup_directories()

        # Close sync client; per-loop AsyncClients close automatically via register_loop_cleanup
        self._sync_client.close()
        with self._async_clients_lock:
            self._async_clients.clear()

        # RPCGuard's shutdown `finally` block automatically kills all
        # forked children, so explicit teardown above is best-effort.
        # Delete all RPCGuard workers via scheduler
        for role in reversed(self._service_roles):
            try:
                self.scheduler.delete_workers(role=role)
                logger.info("Workers deleted for role: %s", role)
            except Exception:
                logger.error(
                    "Error deleting workers for role %s: %s",
                    role,
                    traceback.format_exc(),
                )

        self._service_roles.clear()
        self.workers.clear()
        self._inference_workers.clear()
        self._inference_gpu_devices.clear()
        self._guard_gpu_devices.clear()
        self._model_server_args.clear()
        self._server_infos.clear()
        with self._online_waiters_lock:
            for waiter in self._online_waiters:
                if not waiter.future.done():
                    waiter.future.cancel()
            self._online_waiters.clear()
            self._ring_buffer.clear()
            self._seen_trajectories.clear()
        self._replicas.clear()
        self._inf_addrs.clear()
        self._data_proxy_addrs.clear()
        self._data_proxy_backends.clear()
        self._worker_ids.clear()
        self._router_addr = ""
        self._gateway_addr = ""
        self._staleness_manager = None

    # -- Version management ------------------------------------------------

    def set_version(self, version: int) -> None:
        """Set version locally and broadcast to all data proxy workers."""
        from areal.infra.utils.concurrent import run_async_task

        self._ensure_initialized()

        if self._gateway_addr:
            run_async_task(self._async_set_version, version)
        with self._version_lock:
            self._version = version
        with self._online_waiters_lock:
            released = list(self._inflight_training_sids)
            self._inflight_training_sids.clear()
            released.extend(self._ring_buffer.evict_stale_sessions(version))
        if self._gateway_addr and released:
            run_async_task(self._release_router_session_ids, released)

    async def _async_set_version(self, version: int) -> None:
        await self._post_to_proxies(
            self._data_proxy_addrs, "/set_version", {"version": version}
        )
        if self._router_addr and self._replicas:
            client = await self._get_async_client()
            headers = {"Authorization": f"Bearer {self.config.admin_api_key}"}
            for iid, rec in list(self._replicas.items()):
                if rec.state == "ACTIVE":
                    rec.version = version
                    try:
                        resp = await client.patch(
                            f"{self._router_addr}/elastic/instances/{iid}",
                            json={"version": version},
                            headers=headers,
                            timeout=5.0,
                        )
                        resp.raise_for_status()
                    except httpx.HTTPError as exc:
                        logger.warning(
                            "Failed to sync version=%d for replica %d on router: %s",
                            version,
                            iid,
                            exc,
                        )

    def get_version(self) -> int:
        """Return the local version (compatible with VersionProvider protocol)."""
        with self._version_lock:
            return self._version

    # -- Capacity ----------------------------------------------------------

    def get_capacity(self) -> int:
        if self.staleness_manager is None:
            raise RuntimeError("RolloutControllerV2.initialize() must be called first")
        return self.staleness_manager.get_capacity()

    # -- Submit / Wait / Batch ---------------------------------------------

    def submit(
        self,
        data: dict[str, Any],
        workflow: Any,
        workflow_kwargs: dict[str, Any] | None = None,
        should_accept_fn: Any = None,
        task_id: int | None = None,
        is_eval: bool = False,
        group_size: int = 1,
        reward_normalization: bool = False,
        drop_incomplete_group: bool = False,
        min_usable_group_size: int = 1,
        should_accept_kwargs: dict[str, Any] | None = None,
    ) -> int:
        self._ensure_initialized()
        validate_rollout_group_sizes(group_size, min_usable_group_size)
        resolved_workflow = self._resolve_workflow(
            workflow,
            workflow_kwargs,
            group_size,
            reward_normalization,
            drop_incomplete_group,
            min_usable_group_size,
        )
        resolved_accept_fn = bind_filter_kwargs(
            self._resolve_should_accept_fn(should_accept_fn), should_accept_kwargs
        )
        return self.workflow_executor.submit(
            data,
            workflow=resolved_workflow,
            should_accept_fn=resolved_accept_fn,
            task_id=task_id,
            is_eval=is_eval,
        )

    def wait(
        self,
        count: int,
        timeout: float | None = None,
        raise_timeout: bool = True,
    ) -> list[dict[str, Any] | None]:
        self._ensure_initialized()
        return self.workflow_executor.wait(
            count, timeout=timeout, raise_timeout=raise_timeout
        )

    def wait_for_task(
        self,
        task_id: int,
        timeout: float | None = None,
        raise_timeout: bool = True,
    ) -> dict[str, Any] | None:
        return self.workflow_executor.wait_for_task(
            task_id,
            timeout=timeout,
            raise_timeout=raise_timeout,
        )

    def rollout_batch(
        self,
        data: list[dict[str, Any]] | None,
        workflow: Any,
        workflow_kwargs: dict[str, Any] | None = None,
        should_accept_fn: Any = None,
        group_size: int = 1,
        batch_size: int | None = None,
        reward_normalization: bool = False,
        drop_incomplete_group: bool = False,
        min_usable_group_size: int = 1,
        should_accept_kwargs: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Submit a batch of data items and wait for all results.

        Parameters
        ----------
        data : list[dict[str, Any]] | None
            A list of data dicts to submit for rollout.  When ``None``
            (online-agent mode), a list of ``batch_size`` empty dicts is
            used automatically; ``batch_size`` **must** be provided in
            this case.
        workflow : Any
            Agent instance, agent class, import-path string, or ``None``
            for online mode.
        workflow_kwargs : dict[str, Any] | None
            Keyword arguments forwarded to the workflow/agent constructor.
        should_accept_fn : Any
            Optional predicate ``(trajectory_dict) -> bool`` used to
            filter results.
        group_size : int
            Number of times to run the workflow per input (default ``1``).
        batch_size : int | None
            Expected batch size.  **Required** when ``data`` is ``None``;
            when ``data`` is provided, an optional consistency check
            ensures ``len(data) == batch_size``.  Pass ``None`` (default)
            to skip the check.

        Returns
        -------
        list[dict[str, Any]]
            A list of trajectory dicts (one per completed rollout).
        """
        self._ensure_initialized()
        validate_rollout_group_sizes(group_size, min_usable_group_size)
        if not self._gateway_addr:
            raise RuntimeError("RolloutControllerV2.initialize() must be called first")
        if data is None:
            if batch_size is None:
                raise ValueError(
                    "batch_size must be specified when data is None (online-agent mode)"
                )
            data = [{} for _ in range(batch_size)]
        elif batch_size is not None and len(data) != batch_size:
            raise ValueError(
                f"len(data)={len(data)} does not match batch_size={batch_size}"
            )
        resolved_workflow = self._resolve_workflow(
            workflow,
            workflow_kwargs,
            group_size,
            reward_normalization,
            drop_incomplete_group,
            min_usable_group_size,
        )
        resolved_accept_fn = bind_filter_kwargs(
            self._resolve_should_accept_fn(should_accept_fn), should_accept_kwargs
        )
        for item in data:
            self.workflow_executor.submit(
                data=item,
                workflow=resolved_workflow,
                should_accept_fn=resolved_accept_fn,
            )
        results = self.workflow_executor.wait(count=len(data))
        # Return list of trajectories (matching RolloutController API)
        return [r for r in results if r is not None]

    def prepare_batch(
        self,
        dataloader: Any,
        workflow: Any,
        workflow_kwargs: dict[str, Any] | None = None,
        should_accept_fn: Any = None,
        group_size: int = 1,
        dynamic_bs: bool = False,
        batch_size: int | None = None,
        reward_normalization: bool = False,
        drop_incomplete_group: bool = False,
        min_usable_group_size: int = 1,
        should_accept_kwargs: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Prepare a full training batch by consuming data from a dataloader.

        Parameters
        ----------
        dataloader : Any | None
            An iterable that yields batches of data dicts and exposes a
            ``batch_size`` attribute.  When ``None`` (online-agent mode),
            an internal dummy dataloader is used that produces a single
            batch of empty dicts sized by ``batch_size``.
        workflow : Any
            Agent instance, agent class, import-path string, or ``None``
            for online mode.
        workflow_kwargs : dict[str, Any] | None
            Keyword arguments forwarded to the workflow/agent constructor.
        should_accept_fn : Any
            Optional predicate ``(trajectory_dict) -> bool`` used to
            filter results.
        group_size : int
            Number of times to run the workflow per input (default ``1``).
        dynamic_bs : bool
            Enable dynamic batch sizing (default ``False``).
        batch_size : int | None
            Batch size for the dummy dataloader when ``dataloader`` is
            ``None``.  **Required** when ``dataloader`` is ``None``.
            Ignored when ``dataloader`` is not ``None``.

        Returns
        -------
        list[dict[str, Any]]
            A list of trajectory dicts (matching ``RolloutController`` API).
        """
        self._ensure_initialized()
        validate_rollout_group_sizes(group_size, min_usable_group_size)
        if not self._gateway_addr:
            raise RuntimeError("RolloutControllerV2.initialize() must be called first")
        if dataloader is None:
            if batch_size is None:
                raise ValueError(
                    "batch_size must be specified when dataloader is None "
                    "(online-agent mode)"
                )
            dataloader = _DummyDataLoader(batch_size=batch_size)
        resolved_workflow = self._resolve_workflow(
            workflow,
            workflow_kwargs,
            group_size,
            reward_normalization,
            drop_incomplete_group,
            min_usable_group_size,
        )
        resolved_accept_fn = bind_filter_kwargs(
            self._resolve_should_accept_fn(should_accept_fn), should_accept_kwargs
        )
        results = self.workflow_executor.prepare_batch(
            dataloader=dataloader,
            workflow=resolved_workflow,
            should_accept_fn=resolved_accept_fn,
            dynamic_bs=dynamic_bs,
        )
        # Return list of trajectories (matching RolloutController API)
        return [r for r in results if r is not None]

    async def chat_completion(
        self,
        messages: list[dict],
        session_api_key: str | None = None,
        **kwargs,
    ) -> ChatCompletion | AsyncGenerator[ChatCompletionChunk, None]:
        """Send a chat completion request through the gateway HTTP stack.

        Parameters
        ----------
        messages : list[dict]
            OpenAI-style chat messages.
        session_api_key : str | None
            If provided, authenticate as this session; otherwise use the
            admin API key from the OpenAI proxy config.
        **kwargs
            Optional overrides: ``temperature``, ``top_p``,
            ``max_completion_tokens``, ``stream``.

        Returns
        -------
        ChatCompletion | AsyncGenerator[ChatCompletionChunk, None]
            When ``stream=False`` (default): parsed OpenAI ChatCompletion object.
            When ``stream=True``: async generator yielding ChatCompletionChunk.
        """
        self._ensure_initialized()
        import aiohttp

        stream = kwargs.get("stream", False)
        body: dict[str, Any] = {
            "messages": messages,
            "temperature": kwargs.get("temperature", 1.0),
            "top_p": kwargs.get("top_p", 1.0),
            "max_completion_tokens": kwargs.get("max_completion_tokens", 512),
            "stream": stream,
        }
        # Forward extra body params (e.g. chat_template_kwargs)
        extra_body = kwargs.get("extra_body")
        if extra_body and isinstance(extra_body, dict):
            body.update(extra_body)

        body["model"] = self.config.model
        api_key = (
            session_api_key
            if session_api_key is not None
            else self.config.admin_api_key
        )
        url = f"{self._gateway_addr}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

        if stream:
            return self._stream_chat_completion(url, body, headers)

        # Non-streaming path
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.config.request_timeout)
        ) as session:
            async with session.post(url, json=body, headers=headers) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise RuntimeError(
                        f"Gateway /chat/completions returned {resp.status}: {text}"
                    )
                resp_json = await resp.json()

        return ChatCompletion.model_validate(resp_json)

    async def _stream_chat_completion(
        self,
        url: str,
        body: dict[str, Any],
        headers: dict[str, str],
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        """Parse SSE stream from the gateway into ChatCompletionChunk objects."""
        import aiohttp

        session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.config.request_timeout)
        )
        try:
            resp = await session.post(url, json=body, headers=headers)
            if resp.status != 200:
                text = await resp.text()
                await resp.release()
                await session.close()
                raise RuntimeError(
                    f"Gateway /chat/completions returned {resp.status}: {text}"
                )

            async for line in resp.content:
                decoded = line.decode("utf-8").strip()
                if not decoded or not decoded.startswith("data: "):
                    continue
                payload = decoded[len("data: ") :]
                if payload == "[DONE]":
                    break
                import json as _json

                chunk_data = _json.loads(payload)
                yield ChatCompletionChunk.model_validate(chunk_data)

            await resp.release()
        finally:
            await session.close()

    # -- Pause / Resume / Offload -------------------------------------------

    def validate_reconfiguration(
        self, backend: str, gpu_devices: list[int]
    ) -> ModelAllocation:
        """Resolve a target within the original Guard pool."""
        from areal.api.alloc_mode import ModelAllocation

        self._ensure_initialized()
        if not self._guard_gpu_devices or not self._model_server_args:
            raise RuntimeError("Reconfiguration requires locally launched GPU servers")
        alloc = ModelAllocation.from_str(backend)
        if alloc.backend != "sglang" or self.rollout_alloc.backend != "sglang":
            raise ValueError("Model server reconfiguration currently supports SGLang")
        if any(
            getattr(alloc.parallel, name) != getattr(self.rollout_alloc.parallel, name)
            for name in ("cp_size", "ep_size", "etp_size")
        ):
            raise ValueError("Reconfiguration supports changing DP, TP and PP")
        count = alloc.parallel.dp_size * alloc.parallel.tp_size * alloc.parallel.pp_size
        pool = {
            device for devices in self._guard_gpu_devices.values() for device in devices
        }
        if (
            len(gpu_devices) != count
            or any(type(device) is not int for device in gpu_devices)
            or len(set(gpu_devices)) != count
            or not set(gpu_devices).issubset(pool)
        ):
            raise ValueError(
                "Target GPUs must match the layout and original Guard pool"
            )
        if self._ray_pool is not None:
            self._ray_pool.rollout_groups(
                gpu_devices, alloc.parallel.tp_size, alloc.parallel.pp_size
            )
        return alloc

    def _guard_layout(
        self, alloc: ModelAllocation, gpu_devices: list[int]
    ) -> tuple[list[list[Worker]], dict[str, list[int]]]:
        parallel = alloc.parallel
        width = parallel.tp_size * parallel.pp_size
        if self._ray_pool is not None and alloc.backend == "sglang":
            slots = self._ray_pool.rollout_groups(
                gpu_devices, parallel.tp_size, parallel.pp_size
            )
        else:
            slots = [
                [gpu_devices[i : i + width]] for i in range(0, len(gpu_devices), width)
            ]
        owners = {
            device: worker
            for worker in self.workers
            for device in self._guard_gpu_devices[worker.id]
        }
        groups = [[owners[node[0]] for node in replica] for replica in slots]
        assigned = {
            worker.id: node
            for workers, replica in zip(groups, slots, strict=True)
            for worker, node in zip(workers, replica, strict=True)
        }
        return groups, assigned

    def pause(self) -> None:
        """Pause dispatcher + pause all workers."""
        self._ensure_initialized()
        assert self._workflow_executor is not None
        self._workflow_executor.pause()

    def resume(self) -> None:
        """Resume all workers + resume dispatcher."""
        self._ensure_initialized()
        assert self._workflow_executor is not None
        self._workflow_executor.resume()

    def offload(self) -> None:
        """Offload model memory on all inference workers."""
        from areal.infra.utils.concurrent import run_async_task

        self._ensure_initialized()
        run_async_task(self._async_offload)

    def _backend_proxy_addrs(self) -> list[str]:
        """Choose one proxy per backend for shared inference control requests."""
        representatives: dict[str, str] = {}
        for addr in self._data_proxy_addrs:
            backend = self._data_proxy_backends.get(addr, addr)
            representatives.setdefault(backend, addr)
        return list(representatives.values())

    async def _post_to_proxies(
        self, addrs: list[str], endpoint: str, payload: dict[str, Any]
    ) -> None:
        results = await asyncio.gather(
            *(self._async_data_proxy_post(addr, endpoint, payload) for addr in addrs),
            return_exceptions=True,
        )
        failed = [result for result in results if isinstance(result, BaseException)]
        if failed:
            raise RuntimeError(
                f"{endpoint} failed on {len(failed)}/{len(addrs)} proxies"
            ) from failed[0]

    def _live_replica_addrs(self) -> list[str]:
        return [
            r.backend_addr
            for _, r in sorted(self._replicas.items())
            if r.health_ready
            and not r.peer_copy_pending
            and r.state in {"ACTIVE", "WARMING", "DRAINING"}
        ]

    async def _post_to_backends(
        self,
        addrs: list[str],
        endpoint: str,
        payload: dict[str, Any],
        *,
        timeout: float = 10.0,
    ) -> None:
        if not addrs:
            return
        client = await self._get_async_client()
        results = await asyncio.gather(
            *(
                client.post(f"{addr}{endpoint}", json=payload, timeout=timeout)
                for addr in addrs
            ),
            return_exceptions=True,
        )
        for addr, res in zip(addrs, results):
            if isinstance(res, BaseException):
                raise RuntimeError(
                    f"{endpoint} failed on backend {addr}: {res}"
                ) from res
            if res.status_code >= 400:
                raise RuntimeError(
                    f"{endpoint} on backend {addr} returned {res.status_code}: {res.text}"
                )

    async def _async_offload(self) -> None:
        if self._replicas:
            await self._post_to_backends(
                self._live_replica_addrs(),
                "/release_memory_occupation",
                {},
                timeout=30.0,
            )
            return
        await self._post_to_proxies(
            self._backend_proxy_addrs(), "/release_memory_occupation", {}
        )

    def onload(self, tags: list[str] | None = None) -> None:
        """Reload model memory once per inference backend."""
        from areal.infra.utils.concurrent import run_async_task

        self._ensure_initialized()
        run_async_task(self._async_onload, tags)

    async def _async_onload(self, tags: list[str] | None = None) -> None:
        payload = {"tags": tags} if tags is not None else {}
        if self._replicas:
            await self._post_to_backends(
                self._live_replica_addrs(),
                "/resume_memory_occupation",
                payload,
                timeout=30.0,
            )
            return
        await self._post_to_proxies(
            self._backend_proxy_addrs(), "/resume_memory_occupation", payload
        )

    def pause_generation(self) -> None:
        """Hold all proxies, abort each backend and collect segment responses."""
        from areal.infra.utils.concurrent import run_async_task

        self._ensure_initialized()
        run_async_task(self._async_pause_generation)

    async def _async_pause_generation(self) -> None:
        await self._post_to_proxies(self._data_proxy_addrs, "/hold_generation", {})
        if self._replicas:
            live_backends = self._live_replica_addrs()
            async with asyncio.TaskGroup() as group:
                idle = group.create_task(
                    self._post_to_proxies(
                        self._data_proxy_addrs, "/wait_generation_idle", {}
                    )
                )
                while not idle.done():
                    await self._post_to_backends(
                        live_backends, "/abort_request", {"abort_all": True}
                    )
                    await asyncio.wait({idle}, timeout=1.0)
            await self._post_to_backends(live_backends, "/pause_generation", {})
            return

        backends = self._backend_proxy_addrs()
        if self.rollout_alloc is not None and self.rollout_alloc.backend == "sglang":
            # Keep SGLang admission open until segments already sent by the
            # proxies have arrived and returned their (possibly partial) tokens.
            async with asyncio.TaskGroup() as group:
                idle = group.create_task(
                    self._post_to_proxies(
                        self._data_proxy_addrs, "/wait_generation_idle", {}
                    )
                )
                while not idle.done():
                    await self._post_to_proxies(backends, "/interrupt_generation", {})
                    await asyncio.wait({idle}, timeout=1.0)
            await self._post_to_proxies(backends, "/pause_generation", {})
        else:
            await self._post_to_proxies(backends, "/pause_generation", {})
            await self._post_to_proxies(
                self._data_proxy_addrs, "/wait_generation_idle", {}
            )

    def continue_generation(self) -> None:
        """Resume each backend, then release all retained logical requests."""
        from areal.infra.utils.concurrent import run_async_task

        self._ensure_initialized()
        run_async_task(self._async_continue_generation)

    async def _async_continue_generation(self) -> None:
        if self._replicas:
            await self._post_to_backends(
                self._live_replica_addrs(), "/continue_generation", {}
            )
        else:
            await self._post_to_proxies(
                self._backend_proxy_addrs(), "/continue_generation", {}
            )
        await self._post_to_proxies(self._data_proxy_addrs, "/release_generation", {})

    # -- Stats -------------------------------------------------------------

    def export_stats(self) -> dict[str, float]:
        """Export and reset statistics recorded by the local workflow executor."""
        stats = stats_tracker.export_all()
        if self._workflow_executor is not None:
            stats.update(self._workflow_executor.consumed_metrics.export())
        return stats

    def config_perf_tracer(self, config: Any = None, role: str = "") -> None:
        """No-op — gateway does not have per-worker perf tracing."""

    def save_perf_tracer(self, step: int | None = None, force: bool = False) -> None:
        """No-op."""

    # -- Proxy compatibility (gateway IS the proxy) ------------------------

    @property
    def proxy_gateway_addr(self) -> str:
        self._ensure_initialized()
        return self._gateway_addr

    # -- Single-Instance Elastic Rollout Primitives -------------------------

    def _router_instance_caps(self) -> tuple[int, int]:
        max_seq = int(self._model_server_args.get("max_running_requests") or 256)
        ctx = int(self._model_server_args.get("context_length") or 32768)
        return max_seq, max(ctx, max_seq * 2048)

    async def _async_seed_initial_replicas(self, alloc: ModelAllocation) -> None:
        """Populate ReplicaTable & Router elastic table with initial ACTIVE instances."""
        tp = alloc.parallel.tp_size
        pp = alloc.parallel.pp_size
        width = tp * pp
        active_slots = list(
            self.config.gpu_devices
            if self.config.gpu_devices is not None
            else range(len(self._inf_addrs) * width)
        )
        inf_forks = [row for row in self._forked_services if row[1] == "inf-server"]
        nodes_per = max(1, len(inf_forks) // max(1, len(self._inf_addrs)))
        max_seq, kv_cap = self._router_instance_caps()
        client = await self._get_async_client()
        headers = {"Authorization": f"Bearer {self.config.admin_api_key}"}

        for idx, addr in enumerate(self._inf_addrs):
            iid = self._next_instance_id
            self._next_instance_id += 1
            slots = tuple(active_slots[idx * width : (idx + 1) * width])
            owners = inf_forks[idx * nodes_per : (idx + 1) * nodes_per]
            for _, _, widx in owners:
                self._next_fork_index = max(self._next_fork_index, widx + 1)
            self._replicas[iid] = _ReplicaRecord(
                instance_id=iid,
                backend_addr=addr,
                tp=tp,
                pp=pp,
                gpu_slots=slots,
                forked_owners=list(owners),
                state="ACTIVE",
                version=self._version,
            )
            if self._router_addr:
                resp = await client.post(
                    f"{self._router_addr}/elastic/instances",
                    json={
                        "instance_id": iid,
                        "backend_addr": addr,
                        "state": "ACTIVE",
                        "tp": tp,
                        "pp": pp,
                        "slots": list(slots),
                        "max_batch_sequences": max_seq,
                        "kv_capacity_tokens": kv_cap,
                        "version": self._version,
                    },
                    headers=headers,
                    timeout=10.0,
                )
                resp.raise_for_status()

    def _sync_active_inf_addrs(self) -> None:
        """Keep ``_inf_addrs`` / ``_server_infos`` reflecting ACTIVE replicas."""
        active = [
            r.backend_addr
            for _, r in sorted(self._replicas.items())
            if r.state == "ACTIVE"
        ]
        self._inf_addrs = active
        self._server_infos = [
            LocalInfServerInfo(
                host=url.host,
                port=url.port or (443 if url.scheme == "https" else 80),
                process=None,
            )
            for url in (httpx.URL(addr) for addr in active)
        ]

    def active_homogeneous_replicas(
        self, exclude: tuple[int, ...] = ()
    ) -> tuple[bool, list[str], list[str]]:
        """Check if non-retiring replicas are healthy and share a single (tp, pp) shape.

        Healthy ``WARMING`` replicas awaiting AWEX weight sync are included so
        ``attach_awex`` can push Actor weights into them before marking ``ACTIVE``.
        """
        if not self._replicas:
            return True, list(self._inf_addrs), self.inference_guard_addrs
        ordered = [
            r
            for iid, r in sorted(self._replicas.items())
            if iid not in exclude and not r.peer_copy_pending
        ]
        if not ordered or any(
            r.state in {"DRAINING", "RELEASING"} or not r.health_ready for r in ordered
        ):
            return False, [], []
        shapes = {(r.tp, r.pp) for r in ordered}
        if len(shapes) > 1:
            return False, [], []
        urls = [r.backend_addr for r in ordered]
        guards = [
            r.forked_owners[0][0] for r in ordered if r.forked_owners
        ] or self.inference_guard_addrs
        return True, urls, guards

    def activate_synced_replicas(
        self, version: int, exclude: tuple[int, ...] = ()
    ) -> None:
        """Promote healthy ``WARMING`` replicas to ``ACTIVE`` after AWEX weight sync."""
        from areal.infra.utils.concurrent import run_async_task

        self._ensure_initialized()
        run_async_task(self._async_activate_synced_replicas, int(version), exclude)

    async def _async_activate_synced_replicas(
        self,
        version: int,
        exclude: tuple[int, ...] = (),
        *,
        peer_ids: set[int] | None = None,
    ) -> None:
        with self._version_lock:
            self._version = version
        with self._online_waiters_lock:
            released = list(self._inflight_training_sids)
            self._inflight_training_sids.clear()
            released.extend(self._ring_buffer.evict_stale_sessions(version))
        if released:
            await self._release_router_session_ids(released)
        promoted: list[int] = []
        for iid, rec in sorted(self._replicas.items()):
            if (
                iid not in exclude
                and (
                    iid in peer_ids
                    if peer_ids is not None
                    else not rec.peer_copy_pending
                )
                and rec.health_ready
                and rec.state in {"ACTIVE", "WARMING"}
            ):
                rec.state = "ACTIVE"
                rec.version = version
                promoted.append(iid)
        self._sync_active_inf_addrs()
        if self._router_addr and promoted:
            client = await self._get_async_client()
            headers = {"Authorization": f"Bearer {self.config.admin_api_key}"}
            for iid in promoted:
                resp = await client.patch(
                    f"{self._router_addr}/elastic/instances/{iid}",
                    json={"state": "ACTIVE", "version": version},
                    headers=headers,
                    timeout=10.0,
                )
                resp.raise_for_status()

            # All target routes are accepting requests before retiring any old route.
            for iid in exclude:
                rec = self._replicas[iid]
                response = await client.patch(
                    f"{self._router_addr}/elastic/instances/{iid}",
                    json={"state": "DRAINING"},
                    headers=headers,
                    timeout=10.0,
                )
                response.raise_for_status()
                rec.state = "DRAINING"
            self._sync_active_inf_addrs()

    def set_latest_weight_path(
        self, path: str | None, version: int | None = None
    ) -> None:
        """Record latest published model checkpoint path and version for ``launch_rollout``."""
        self._latest_weight_path = path
        if version is not None:
            self._latest_weight_version = int(version)

    def ring_buffer_snapshot(self) -> list[dict[str, Any]]:
        """Thread-safe snapshot of buffered online trajectory metadata."""
        with self._online_waiters_lock:
            return self._ring_buffer.snapshot()

    def fetch_router_elastic_state(self) -> dict[str, Any] | None:
        """Read ``/elastic/state`` from InferenceRouter if available."""
        if not self._router_addr:
            return None
        headers = {"Authorization": f"Bearer {self.config.admin_api_key}"}
        try:
            resp = self._sync_client.get(
                f"{self._router_addr}/elastic/state", headers=headers, timeout=3.0
            )
            if resp.status_code == 200:
                from areal.infra.utils.concurrent import run_async_task
                from areal.v2.inference_service.sglang.progress import (
                    add_lease_progress,
                )

                payload = resp.json()
                requests = payload.get("inflight_requests", [])
                if any(req.get("lease_id") for req in requests):
                    addresses = {
                        i: r.backend_addr for i, r in self._replicas.copy().items()
                    }

                    async def sample():
                        client = await self._get_async_client()
                        await add_lease_progress(
                            requests, addresses, client, self._peer_key
                        )

                    run_async_task(sample)
                return payload
        except httpx.HTTPError:
            pass
        return None

    def spawn_replica(
        self,
        tp: int,
        pp: int = 1,
        gpu_slots: list[int] | None = None,
        *,
        weight_path: str | None = None,
        activate: bool = True,
        peer_copy: bool = False,
    ) -> int:
        """Primitive helper for ``launch_rollout``: launch 1 instance and wait for /health."""
        from areal.api.alloc_mode import ModelAllocation
        from areal.infra.utils.concurrent import run_async_task

        self._ensure_initialized()
        alloc = ModelAllocation.from_str(f"sglang:d1t{tp}p{pp}")
        if gpu_slots is None:
            raise ValueError("spawn_replica requires explicit gpu_slots")
        if peer_copy and activate:
            raise ValueError("A peer receiver must start outside routing")
        self.validate_reconfiguration(str(alloc), list(gpu_slots))
        return run_async_task(
            self._async_spawn_replica,
            alloc,
            list(gpu_slots),
            weight_path,
            activate,
            peer_copy,
        )

    async def _async_spawn_replica(
        self,
        alloc: ModelAllocation,
        gpu_slots: list[int],
        weight_path: str | None = None,
        activate: bool = True,
        peer_copy: bool = False,
    ) -> int:
        tp = alloc.parallel.tp_size
        pp = alloc.parallel.pp_size
        groups, assigned = self._guard_layout(alloc, gpu_slots)
        group_workers = groups[0]
        nnodes = len(group_workers)
        client = await self._get_async_client()
        headers = {"Authorization": f"Bearer {self.config.admin_api_key}"}
        max_seq, kv_cap = self._router_instance_caps()

        with self._version_lock:
            iid = self._next_instance_id
            self._next_instance_id += 1
            start_idx = self._next_fork_index
            self._next_fork_index += nnodes

        base_args = deepcopy(self._model_server_args)
        resolved_model = (
            weight_path or self._latest_weight_path or base_args.get("model_path")
        )
        loaded_version = (
            self._latest_weight_version
            if (
                weight_path is None
                and self._latest_weight_path
                and resolved_model == self._latest_weight_path
            )
            else 0
        )
        base_args.update(tp_size=tp, pp_size=pp, base_gpu_id=0)
        if peer_copy:
            base_args["load_format"] = "dummy"
        if resolved_model:
            base_args["model_path"] = resolved_model

        async def _register_warming(head_addr: str) -> None:
            if self._router_addr:
                await client.post(
                    f"{self._router_addr}/elastic/instances",
                    json={
                        "instance_id": iid,
                        "backend_addr": head_addr,
                        "state": "WARMING",
                        "tp": tp,
                        "pp": pp,
                        "slots": list(gpu_slots),
                        "max_batch_sequences": max_seq,
                        "kv_capacity_tokens": kv_cap,
                        "version": loaded_version,
                    },
                    headers=headers,
                    timeout=10.0,
                )

        worker_env = dict(self.config.scheduling_spec[0].env_vars)
        loader_dir = None
        if peer_copy:
            worker_env["AREAL_ELASTIC_LAZY_GRAPHS"] = "1"
            if event_dir := worker_env.get("AREAL_ELASTIC_EVENT_DIR"):
                if not base_args.get("speculative_algorithm"):
                    loader_dir = Path(
                        tempfile.mkdtemp(prefix="peer-loader-", dir=event_dir)
                    )
                    worker_env.update(
                        AREAL_PEER_LOADER_DIR=str(loader_dir),
                        AREAL_PEER_LOADER_TIMEOUT=str(self.config.setup_timeout),
                    )
        forked: list[tuple[str, str, int]] = []
        try:
            head_host, head_port, forked = await self._async_fork_inf_group(
                inf_backend="sglang",
                group_workers=group_workers,
                start_index=start_idx,
                worker_env=worker_env,
                server_args=base_args,
                guard_devices=assigned,
                on_ports_allocated=_register_warming,
            )
            head_addr = f"http://{format_hostport(head_host, head_port)}"
            if loader_dir is not None:
                # Unsupported runtime versions follow the established post-start copy path.
                health_task = asyncio.create_task(
                    self._async_wait_for_service(
                        f"{head_addr}/health",
                        f"InfReplica-{iid}",
                        timeout=self.config.setup_timeout,
                    )
                )
                try:
                    while not all(
                        (loader_dir / f"{stage}-{rank}.ready").exists()
                        for stage in range(pp)
                        for rank in range(tp)
                    ):
                        if health_task.done():
                            await health_task
                            shutil.rmtree(loader_dir)
                            loader_dir = None
                            break
                        await asyncio.sleep(0.05)
                finally:
                    health_task.cancel()
                    await asyncio.gather(health_task, return_exceptions=True)
            else:
                await self._async_wait_for_service(
                    f"{head_addr}/health",
                    f"InfReplica-{iid}",
                    timeout=self.config.setup_timeout,
                )
        except BaseException:
            if loader_dir is not None:
                shutil.rmtree(loader_dir, ignore_errors=True)
            if forked:
                await self._async_cleanup_inf_forks(
                    [(guard_addr, widx) for guard_addr, _, widx in forked]
                )
            if self._router_addr:
                await client.delete(
                    f"{self._router_addr}/elastic/instances/{iid}", headers=headers
                )
            raise

        init_state = "ACTIVE" if activate else "WARMING"
        self._forked_services.extend(forked)
        self._replicas[iid] = _ReplicaRecord(
            instance_id=iid,
            backend_addr=head_addr,
            tp=tp,
            pp=pp,
            gpu_slots=tuple(gpu_slots),
            forked_owners=forked,
            state=init_state,
            version=loaded_version,
            health_ready=loader_dir is None,
            peer_copy_pending=peer_copy,
            peer_loader_dir=str(loader_dir) if loader_dir else None,
        )
        self._sync_active_inf_addrs()
        if activate and self._router_addr:
            resp = await client.patch(
                f"{self._router_addr}/elastic/instances/{iid}",
                json={"state": "ACTIVE", "version": loaded_version},
                headers=headers,
                timeout=10.0,
            )
            resp.raise_for_status()
        return iid

    def copy_and_activate_replicas(self, source_id: int) -> None:
        from areal.infra.utils.concurrent import run_async_task

        with self.publication_lock:
            source = self._replicas[source_id]
            targets = [r for r in self._replicas.values() if r.peer_copy_pending]
            if (
                source.state != "ACTIVE"
                or not source.health_ready
                or source.version != self.get_version()
                or not targets
                or any(
                    r.state != "WARMING"
                    or not (r.health_ready or r.peer_loader_dir)
                    or (r.tp, r.pp) != (source.tp, source.pp)
                    for r in targets
                )
            ):
                raise RuntimeError("Peer copy requires healthy homogeneous replicas")
            run_async_task(self._async_copy_replicas, source, targets)
            run_async_task(
                self._async_activate_synced_replicas,
                source.version,
                peer_ids={r.instance_id for r in targets},
            )
            for r in targets:
                r.peer_copy_pending = False
            self.peer_membership_changed = True

    async def _async_copy_replicas(self, source, targets) -> None:
        early = [r for r in targets if getattr(r, "peer_loader_dir", None)]
        if early and len(early) < len(targets):
            await self._async_copy_replicas(source, early)
            await self._async_copy_replicas(
                source, [r for r in targets if r not in early]
            )
            return
        event_dir = self.config.scheduling_spec[0].env_vars["AREAL_ELASTIC_EVENT_DIR"]
        client = await self._get_async_client()
        replicas = [source, *targets]
        ticket = uuid.uuid4().hex
        timeout = int(self.config.setup_timeout)
        # A private per-broadcast directory, shared by this job's Guard workers.
        directory = Path(event_dir) / ticket
        directory.mkdir(mode=0o700)
        try:
            (directory / "group.json").write_text(
                json.dumps(
                    dict(
                        replicas=len(replicas),
                        loader_copy=any(
                            getattr(r, "peer_loader_dir", None) for r in targets
                        ),
                        tp=source.tp,
                        pp=source.pp,
                        timeout=timeout,
                    )
                )
            )

            async def copy(index, replica):
                if index and getattr(replica, "peer_loader_dir", None):
                    path = Path(replica.peer_loader_dir)
                    temp = path / "transfer.tmp"
                    temp.write_text(
                        json.dumps({"ticket": ticket, "participant": index})
                    )
                    temp.replace(path / "transfer.json")
                    return
                response = await client.post(
                    f"{replica.backend_addr}/awex/peer_copy",
                    headers={"Authorization": f"Bearer {self._peer_key}"},
                    json={"ticket": ticket, "participant": index},
                    timeout=timeout,
                )
                response.raise_for_status()

            results = await asyncio.gather(
                *(copy(i, r) for i, r in enumerate(replicas)), return_exceptions=True
            )
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            # A reply from the head stage may precede the final PP stage.
            markers = [
                directory / f"{pp}-{tp}.{i}.done"
                for pp in range(source.pp)
                for tp in range(source.tp)
                for i in range(len(replicas))
            ]
            deadline = time.monotonic() + timeout
            while not all(marker.is_file() for marker in markers):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Incomplete peer weight transfer")
                await asyncio.sleep(0.05)
            # Drop any prefixes computed during dummy server warmup before admission.
            legacy = [
                r.backend_addr
                for r in targets
                if not getattr(r, "peer_loader_dir", None)
            ]
            if legacy:
                await self._post_to_backends(legacy, "/flush_cache", {})
            await asyncio.gather(
                *(
                    self._async_wait_for_service(
                        f"{r.backend_addr}/health_generate",
                        f"PeerReplica-{r.instance_id}",
                        timeout,
                    )
                    for r in targets
                )
            )

            async def arm(replica):
                response = await client.post(
                    f"{replica.backend_addr}/awex/arm_graphs",
                    headers={"Authorization": f"Bearer {self._peer_key}"},
                    timeout=timeout,
                )
                response.raise_for_status()

            await asyncio.gather(*(arm(r) for r in targets))
            for replica in targets:
                if getattr(replica, "peer_loader_dir", None):
                    shutil.rmtree(replica.peer_loader_dir)
                    replica.peer_loader_dir = None
                    replica.health_ready = True
        finally:
            shutil.rmtree(directory)

    def drain_and_remove_replica(
        self,
        instance_id: int,
        tau: float = 0.0,
        on_released: Callable[[], None] | None = None,
    ) -> None:
        """Primitive helper for ``release_rollout(id, tau)``: drain <= tau, abort stragglers, kill & free."""
        from areal.infra.utils.concurrent import run_async_task

        self._ensure_initialized()
        # Retire in parallel with training and other drains, never with publication.
        with self.publication_lock:
            rec = self._replicas.get(instance_id)
            if rec is not None and rec.state == "ACTIVE":
                self.peer_membership_changed = True
            self.retiring_peers += 1
        try:
            run_async_task(
                self._async_drain_and_remove_replica, instance_id, tau, on_released
            )
        finally:
            with self.publication_lock:
                if rec is not None and instance_id not in self._replicas:
                    self.retired_peer_urls.add(rec.backend_addr)
                self.retiring_peers -= 1
                self.publication_lock.notify_all()

    async def _async_drain_and_remove_replica(
        self,
        instance_id: int,
        tau: float,
        on_released: Callable[[], None] | None = None,
    ) -> None:
        rec = self._replicas.get(instance_id)
        if rec is None:
            if on_released is not None:
                on_released()
            return

        if rec.peer_loader_dir:
            shutil.rmtree(rec.peer_loader_dir, ignore_errors=True)
        rec.state = "DRAINING"
        self._sync_active_inf_addrs()
        client = await self._get_async_client()
        headers = {"Authorization": f"Bearer {self.config.admin_api_key}"}

        if self._router_addr:
            await client.patch(
                f"{self._router_addr}/elastic/instances/{instance_id}",
                json={"state": "DRAINING"},
                headers=headers,
                timeout=10.0,
            )

        # Wait up to tau seconds for active_requests on this instance to drain naturally
        deadline = time.monotonic() + max(0.0, float(tau))
        while time.monotonic() < deadline:
            active_cnt = 0
            if self._router_addr:
                r = await client.get(
                    f"{self._router_addr}/elastic/state",
                    headers=headers,
                    timeout=5.0,
                )
                if r.status_code == 200:
                    insts = r.json().get("instances", [])
                    match = next(
                        (x for x in insts if x["instance_id"] == instance_id), None
                    )
                    active_cnt = int(match["active_requests"]) if match else 0
            if active_cnt == 0:
                break
            await asyncio.sleep(min(0.1, max(0.01, deadline - time.monotonic())))

        # Abort any remaining stragglers ONLY on this retiring instance (InfBridge auto-reroutes prefix)
        try:
            await client.post(
                f"{rec.backend_addr}/abort_request",
                json={"abort_all": True},
                timeout=10.0,
            )
        except Exception:
            pass

        # Brief grace for InfBridge to receive partial abort response before process kill
        if self._router_addr:
            unwind_deadline = time.monotonic() + 2.0
            while time.monotonic() < unwind_deadline:
                r = await client.get(
                    f"{self._router_addr}/elastic/state", headers=headers, timeout=5.0
                )
                if r.status_code == 200:
                    match = next(
                        (
                            x
                            for x in r.json().get("instances", [])
                            if x["instance_id"] == instance_id
                        ),
                        None,
                    )
                    if not match or int(match["active_requests"]) == 0:
                        break
                await asyncio.sleep(0.05)
            await client.delete(
                f"{self._router_addr}/elastic/instances/{instance_id}",
                headers=headers,
                timeout=10.0,
            )

        rec.state = "RELEASING"
        for guard_addr, role, widx in rec.forked_owners:
            for ep in ("kill_forked_worker", "release_ports"):
                response = await client.post(
                    f"{guard_addr}/{ep}",
                    json={"role": role, "worker_index": widx},
                    timeout=10.0,
                )
                if ep != "kill_forked_worker" or response.status_code != 404:
                    response.raise_for_status()
            if (guard_addr, role, widx) in self._forked_services:
                self._forked_services.remove((guard_addr, role, widx))
        for guard, _, widx in rec.forked_owners:
            await self._frontends.release(self, (guard, widx))
        self._replicas.pop(instance_id, None)
        self._sync_active_inf_addrs()
        if on_released is not None:
            on_released()

    # -- Properties --------------------------------------------------------

    @property
    def inference_worker_urls(self) -> list[str]:
        self._ensure_initialized()
        return list(self._inf_addrs)

    @property
    def inference_guard_addrs(self) -> list[str]:
        self._ensure_initialized()
        return [
            f"http://{format_hostport(w.ip, int(w.worker_ports[0]))}"
            for w in self._inference_workers
        ]

    @property
    def server_infos(self) -> list[LocalInfServerInfo]:
        self._ensure_initialized()
        return self._server_infos

    @property
    def worker_ids(self) -> dict[str, str]:
        """Return mapping from data proxy address to router-assigned worker_id."""
        self._ensure_initialized()
        return dict(self._worker_ids)

    @property
    def staleness_manager(self):
        self._ensure_initialized()
        return self._staleness_manager

    @property
    def workflow_executor(self):
        self._ensure_initialized()
        if self._workflow_executor is None:
            raise RuntimeError("RolloutControllerV2.initialize() must be called first")
        return self._workflow_executor

    # -- Workflow resolution helpers ----------------------------------------

    def _wrap_agent(
        self,
        agent: Any,
        group_size: int = 1,
        reward_normalization: bool = False,
        drop_incomplete_group: bool = False,
        min_usable_group_size: int = 1,
    ):
        """Wrap an agent in an InferenceServiceWorkflow.

        Parameters
        ----------
        agent : Any
            The agent to wrap (any object with an async ``run()`` method).
        group_size : int
            Number of parallel trajectories per episode.
        reward_normalization : bool
            Normalize rewards across the episode's trajectory group before export.
        """
        from areal.v2.inference_service.controller.workflow import (
            InferenceServiceWorkflow,
        )

        if not self._gateway_addr:
            raise ValueError(
                "Gateway address is unavailable; initialize the controller first"
            )

        agent_cfg = self._agent_config
        admin_api_key = self.config.admin_api_key
        turn_discount = agent_cfg.turn_discount
        export_style = agent_cfg.export_style

        return InferenceServiceWorkflow(
            controller=self,
            agent=agent,
            gateway_addr=self._gateway_addr,
            admin_api_key=admin_api_key,
            discount=turn_discount,
            export_style=export_style,
            group_size=group_size,
            serialize_group_samples=self.config.serialize_group_samples,
            drop_retry_orphans=agent_cfg.drop_retry_orphans,
            reward_normalization=reward_normalization,
            drop_incomplete_group=drop_incomplete_group,
            min_usable_group_size=min_usable_group_size,
        )

    def _resolve_workflow(
        self,
        workflow,
        workflow_kwargs=None,
        group_size=1,
        reward_normalization=False,
        drop_incomplete_group=False,
        min_usable_group_size=1,
    ):
        """Resolve a workflow-like input to an InferenceServiceWorkflow.

        Unlike ``RolloutController._resolve_workflow``, this method does
        **not** accept ``RolloutWorkflow`` instances or subclasses directly.
        It accepts agent objects/classes with an async ``run()`` method, or
        ``None`` for online mode.

        Parameters
        ----------
        workflow : Any
            An agent instance, agent class, import-path string, or ``None``.
        workflow_kwargs : dict, optional
            Keyword arguments passed to the agent constructor.
        group_size : int
            Number of times to run the workflow per input.
        reward_normalization : bool
            Normalize rewards across each offline agent trajectory group.
        """
        from areal.api.workflow_api import RolloutWorkflow
        from areal.utils.dynamic_import import import_from_string

        # External mode only supports online mode (workflow=None)
        if self.external_mode and workflow is not None:
            raise ValueError(
                "External model mode only supports online mode (workflow=None). "
                "Agent-based workflows are not supported with external models."
            )

        if self.external_mode and group_size > 1:
            raise ValueError(
                "External model mode requires group_size=1, "
                f"got group_size={group_size}."
            )

        # (a) None → online mode: create InferenceServiceWorkflow without agent
        if workflow is None:
            if drop_incomplete_group:
                raise ValueError(
                    "Online mode (workflow=None) does not support "
                    "drop_incomplete_group."
                )
            if reward_normalization:
                raise ValueError(
                    "Online mode (workflow=None) does not support reward_normalization."
                )
            if group_size > 1:
                raise ValueError(
                    "Online mode (workflow=None) does not support group_size > 1. "
                    f"Got group_size={group_size}."
                )

            from areal.v2.inference_service.controller.workflow import (
                InferenceServiceWorkflow,
            )

            online_kwargs = dict(workflow_kwargs or {})
            online_kwargs.pop("controller", None)
            if self.config.scheduling_spec:
                directory = self.config.scheduling_spec[0].env_vars.get(
                    "AREAL_ELASTIC_EVENT_DIR"
                )
                if directory:
                    online_kwargs["elastic_event_dir"] = directory
            online_kwargs.setdefault(
                "drop_retry_orphans", self._agent_config.drop_retry_orphans
            )
            online_kwargs.setdefault("export_style", self._agent_config.export_style)
            if self._agent_config.prm.enabled and self._agent_config.prm.scorers:
                online_kwargs.setdefault("discount", self._agent_config.turn_discount)
            return InferenceServiceWorkflow(
                controller=self,
                agent=None,
                gateway_addr=self._gateway_addr,
                admin_api_key=self.config.admin_api_key,
                **online_kwargs,
            )

        # (b) Resolve workflow input (string import path, class, or instance).
        #     Defer instantiation until after the RolloutWorkflow guard.
        if isinstance(workflow, str):
            agent = import_from_string(workflow)
        else:
            agent = workflow

        # (c) Reject RolloutWorkflow classes and instances
        if isinstance(agent, type) and issubclass(agent, RolloutWorkflow):
            raise TypeError(
                "RolloutControllerV2 only accepts agent classes or instances with a "
                "run() method or None for online mode; direct RolloutWorkflow "
                "classes are not supported"
            )
        if isinstance(agent, RolloutWorkflow):
            raise TypeError(
                "RolloutControllerV2 only accepts agent classes or instances with a "
                "run() method or None for online mode; direct RolloutWorkflow "
                "instances are not supported"
            )

        if isinstance(agent, type):
            agent = agent(**(workflow_kwargs or {}))
        if not callable(getattr(agent, "run", None)):
            raise TypeError(
                f"workflow must be an agent with a callable run() method. "
                f"Got workflow={workflow!r}"
            )

        # (d) Wrap the agent in InferenceServiceWorkflow (with group_size)
        resolved = self._wrap_agent(
            agent,
            group_size=group_size,
            reward_normalization=reward_normalization,
            drop_incomplete_group=drop_incomplete_group,
            min_usable_group_size=min_usable_group_size,
        )

        return resolved

    @staticmethod
    def _resolve_should_accept_fn(
        should_accept_fn: Callable[[dict[str, Any]], bool] | str | None,
    ) -> Callable[[dict[str, Any]], bool] | None:
        """Resolve should_accept_fn to a callable or None."""
        if should_accept_fn is None:
            return None
        if callable(should_accept_fn):
            return should_accept_fn
        if isinstance(should_accept_fn, str):
            from areal.utils.dynamic_import import import_from_string

            func = import_from_string(should_accept_fn)
            if not callable(func):
                raise TypeError(f"Imported {should_accept_fn!r} is not callable")
            return cast(Callable[[dict[str, Any]], bool], func)
        raise TypeError(f"Invalid should_accept_fn type: {type(should_accept_fn)}")

    @property
    def _agent_config(self):
        return self.config.agent

    # -- Internal HTTP helpers ---------------------------------------------

    def _fork_on_guard(
        self,
        guard_addr: str,
        role: str,
        worker_index: int,
        raw_cmd: list[str],
        health_path: str = "/health",
    ) -> tuple[str, int]:
        """Fork a process on a RPCGuard worker via ``/fork`` with ``raw_cmd``.

        Returns ``(host, port)`` of the forked service and records the entry
        in ``_forked_services`` for cleanup.
        """
        resp = self._sync_client.post(
            f"{guard_addr}/alloc_ports",
            json={"count": 1, "role": role, "worker_index": worker_index},
        )
        resp.raise_for_status()
        port_data = resp.json()
        host = port_data["host"]
        port = port_data["ports"][0]

        cmd = list(raw_cmd) + ["--host", host, "--port", str(port)]

        try:
            resp = self._sync_client.post(
                f"{guard_addr}/fork",
                json={
                    "role": role,
                    "worker_index": worker_index,
                    "raw_cmd": cmd,
                },
            )
            resp.raise_for_status()
            self._forked_services.append((guard_addr, role, worker_index))
            addr = f"http://{format_hostport(host, port)}"
            self._wait_for_service(f"{addr}{health_path}", role)
        except BaseException:
            for endpoint in ("kill_forked_worker", "release_ports"):
                try:
                    self._sync_client.post(
                        f"{guard_addr}/{endpoint}",
                        json={"role": role, "worker_index": worker_index},
                    )
                except Exception:
                    pass
            raise

        return host, port

    async def _async_fork_on_guard(
        self,
        guard_addr: str,
        role: str,
        worker_index: int,
        raw_cmd: list[str],
        health_path: str = "/health",
        service_env: dict[str, str] | None = None,
    ) -> tuple[str, int]:
        """Async fork a process on a RPCGuard worker via ``/fork``.

        Returns ``(host, port)`` of the forked service.  The caller is
        responsible for appending to ``_forked_services`` to maintain
        deterministic cleanup ordering when multiple forks run concurrently.
        """
        client = await self._get_async_client()
        resp = await client.post(
            f"{guard_addr}/alloc_ports",
            json={"count": 1, "role": role, "worker_index": worker_index},
            timeout=30.0,
        )
        resp.raise_for_status()
        port_data = resp.json()
        host = port_data["host"]
        port = port_data["ports"][0]

        cmd = list(raw_cmd) + ["--host", host, "--port", str(port)]
        fork_payload: dict[str, Any] = {
            "role": role,
            "worker_index": worker_index,
            "raw_cmd": cmd,
            "env": {
                **(service_env or {}),
                "CUDA_VISIBLE_DEVICES": "",
                "ASCEND_RT_VISIBLE_DEVICES": "",
            },
        }

        try:
            resp = await client.post(
                f"{guard_addr}/fork", json=fork_payload, timeout=30.0
            )
            resp.raise_for_status()
            addr = f"http://{format_hostport(host, port)}"
            await self._async_wait_for_service(f"{addr}{health_path}", role)
        except BaseException:
            for endpoint in ("kill_forked_worker", "release_ports"):
                try:
                    await client.post(
                        f"{guard_addr}/{endpoint}",
                        json={"role": role, "worker_index": worker_index},
                        timeout=10.0,
                    )
                except Exception:
                    pass
            raise

        return host, port

    def _kill_forked_service(
        self, guard_addr: str, role: str, worker_index: int
    ) -> None:
        try:
            resp = self._sync_client.post(
                f"{guard_addr}/kill_forked_worker",
                json={"role": role, "worker_index": worker_index},
                timeout=10,
            )
            if resp.status_code == 200:
                logger.info("Killed forked service %s/%d", role, worker_index)
            else:
                logger.warning(
                    "Failed to kill forked service %s/%d: %s",
                    role,
                    worker_index,
                    resp.text,
                )
        except httpx.HTTPError as exc:
            logger.error(
                "Error killing forked service %s/%d: %s", role, worker_index, exc
            )

    async def _get_async_client(self) -> httpx.AsyncClient:
        """Return an AsyncClient bound to the current running event loop.

        Concurrent ``run_async_task`` threads each own a distinct event loop;
        caching per loop avoids closing another thread's active client while
        reusing connection pools within each loop and cleaning up on loop close.
        """
        from areal.infra.utils.concurrent import register_loop_cleanup

        current_loop = asyncio.get_running_loop()
        with self._async_clients_lock:
            client = self._async_clients.get(current_loop)
            if client is None or client.is_closed:
                client = create_httpx_client(timeout=self.config.request_timeout)
                self._async_clients[current_loop] = client
                register_loop_cleanup(client.aclose, loop=current_loop)
        return client

    @async_http_retry
    async def _async_data_proxy_post(
        self, addr: str, endpoint: str, payload: dict[str, Any]
    ) -> None:
        """POST directly to a data proxy, bypassing gateway/router resolution."""
        url = f"{addr}{endpoint}"
        try:
            client = await self._get_async_client()
            resp = await client.post(
                url,
                json=payload,
                headers={"Authorization": f"Bearer {self.config.admin_api_key}"},
            )
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"Data proxy {url} returned {resp.status_code}: {resp.text}"
                )
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Failed to POST {url}: {exc}") from exc
