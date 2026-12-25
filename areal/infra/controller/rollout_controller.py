# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import shutil
import threading
import time
import traceback
from collections import defaultdict
from collections.abc import Callable, Coroutine, Iterable
from contextlib import suppress
from dataclasses import asdict, dataclass
from threading import Lock
from typing import Any

from flask import Flask, jsonify, request
from torchdata.stateful_dataloader import StatefulDataLoader
from werkzeug.serving import make_server

from areal.api import (
    InferenceEngine,
    Job,
    LocalInfServerInfo,
    ModelRequest,
    ModelResponse,
    ParamSpec,
    RolloutWorkflow,
    Scheduler,
    WeightUpdateMeta,
    Worker,
    WorkflowLike,
)
from areal.api.alloc_mode import ModelAllocation
from areal.api.cli_args import (
    InferenceEngineConfig,
    PerfTracerConfig,
    SchedulingSpec,
    SchedulingStrategyType,
)
from areal.dataset.mopd import MOPD_ROUTE_METADATA_KEY, DatasetRoute
from areal.infra.backend_router import BackendRouterService
from areal.infra.group_recovery import (
    CALLBACK_CLOCK,
    RecoveryClockError,
    recovery_clock,
    replay_progress_path,
    wait_for_completion,
)
from areal.infra.rpc.rtensor import flatten_shard_ids
from areal.infra.rpc.serialization import deserialize_value
from areal.infra.scheduler.exceptions import (
    LauncherFailedError,
    WorkerFailedError,
)
from areal.infra.utils.concurrent import run_async_task
from areal.infra.utils.exp_metadata import get_metadata_dir
from areal.infra.utils.inference_targets import write_inference_targets
from areal.utils import logging, perf_tracer
from areal.utils.arena_stream_dataloader import ArenaStreamDataLoader
from areal.utils.data import cycle_dataloader
from areal.utils.dynamic_import import bind_filter_kwargs, import_from_string
from areal.utils.network import find_free_ports, format_hostport, gethostip
from areal.utils.perf_tracer import trace_perf
from areal.utils.rollout_metrics import ConsumedMetrics
from areal.utils.session_request_ids import SessionRequestIds

from ..staleness_manager import StalenessManager
from ..workflow_executor import (
    BatchTaskDispatcher,
    TaskIdGenerator,
    WorkflowContractFailure,
    WorkflowTaskResult,
    _RolloutResult,
    get_workflow_result_error,
    unwrap_workflow_result,
    validate_rollout_group_sizes,
)
from .worker_cancel_tracker import (
    WorkerCancelTarget,
    WorkerCancelTracker,
    cancel_after_submit,
)

logger = logging.getLogger("RolloutController")


def _merge_worker_stats(
    all_raw_stats: list[dict[str, float]],
) -> dict[str, float]:
    """Merge independently aggregated stats from rollout workers.

    Scalar means carry a ``__count`` companion. Distributions using the
    ``<base>_count`` convention retain weighted averages and extrema. PRM
    count/sum metrics have explicit SUM semantics; omit other tensor metrics
    whose reduction or denominator cannot be determined from the export.
    """
    sums = defaultdict(float)
    scalar_weighted_sums = defaultdict(float)
    scalar_counts = defaultdict(float)
    distribution_weighted_sums = defaultdict(float)
    distribution_counts = defaultdict(float)
    distribution_mins: dict[str, float] = {}
    distribution_maxes: dict[str, float] = {}

    for raw_stats in all_raw_stats:
        for key, value in raw_stats.items():
            if key.endswith("__count"):
                continue

            scalar_count_key = f"{key}__count"
            if scalar_count_key in raw_stats:
                count = raw_stats[scalar_count_key]
                scalar_weighted_sums[key] += value * count
                scalar_counts[key] += count
                continue

            base, separator, reduction = key.rpartition("/")
            distribution_count_key = f"{base}_count"
            if (
                separator
                and reduction in {"avg", "min", "max"}
                and distribution_count_key in raw_stats
            ):
                count = raw_stats[distribution_count_key]
                if count <= 0:
                    continue
                if reduction == "avg":
                    distribution_weighted_sums[key] += value * count
                    distribution_counts[key] += count
                elif reduction == "min":
                    distribution_mins[key] = min(
                        value, distribution_mins.get(key, value)
                    )
                else:
                    distribution_maxes[key] = max(
                        value, distribution_maxes.get(key, value)
                    )
                continue

            metric_key = key.removeprefix("rollout/").removeprefix("eval-rollout/")
            segments = metric_key.split("/")
            is_prm_sum = (
                len(segments) == 5
                and segments[0] == "prm_metric"
                and segments[1] in {"turn", "trajectory"}
                and segments[-1] in {"count", "sum", "observed_count"}
            )
            is_distribution_count = key.endswith("_count") and any(
                f"{key.removesuffix('_count')}/{reduction}" in raw_stats
                for reduction in ("avg", "min", "max")
            )
            if is_prm_sum or is_distribution_count:
                sums[key] += value

    merged = dict(sums)
    for key, weighted_sum in scalar_weighted_sums.items():
        if scalar_counts[key] > 0:
            merged[key] = weighted_sum / scalar_counts[key]
    for key, weighted_sum in distribution_weighted_sums.items():
        if distribution_counts[key] > 0:
            merged[key] = weighted_sum / distribution_counts[key]
    merged.update(distribution_mins)
    merged.update(distribution_maxes)
    return merged


# NOTE: remote task input has a slightly different
# type annotation, which disallows workflow object or types
@dataclass
class _RemoteRolloutTaskInput:
    task_id: int
    data: dict[str, Any]
    workflow: str | None
    workflow_kwargs: dict[str, Any]
    should_accept_fn: str | None
    mopd_route: str | None = None
    is_eval: bool = False
    group_size: int = 1
    min_usable_group_size: int = 1
    proxy_addr: str | None = None
    reward_normalization: bool = False
    reward_normalization_use_std: bool = True
    drop_incomplete_group: bool = False
    should_accept_kwargs: dict[str, Any] | None = None
    arena_stream_dataloader: ArenaStreamDataLoader | None = None


class RolloutController:
    def __init__(
        self,
        inf_engine: type[InferenceEngine],
        config: InferenceEngineConfig,
        scheduler: Scheduler,
    ):
        self.inf_engine = inf_engine
        self.config = config
        self.scheduler = scheduler
        self.consumed_metrics = ConsumedMetrics()

        # Parse allocation from config.backend
        self.rollout_alloc = ModelAllocation.from_str(config.backend)

        # Worker management
        self.workers: list[Worker] = []  # List of Worker objects from scheduler
        self.server_infos: list[LocalInfServerInfo] = []
        self._proxy_engine_kwargs: dict[str, Any] = {}
        self._worker_role: str
        self._gpus_per_server: int = 1

        # Round-robin scheduling
        self._current_worker_idx = 0

        # State
        self._version_lock = Lock()
        self._version = 0
        self._backend_router: BackendRouterService | None = None
        self._owns_backend_router = True
        self._routing_members = [self]
        self._routing_active = True

        self._task_id_generator = TaskIdGenerator()
        self._mopd_routing_enabled = False

        # Use provided staleness manager or create a default one
        # The manager will be properly initialized in initialize()
        self._staleness_manager: StalenessManager | None = None

        # Dispatcher will be initialized in initialize() after staleness_manager is ready
        self._dispatcher: (
            BatchTaskDispatcher[_RemoteRolloutTaskInput, WorkflowTaskResult] | None
        ) = None

        # HTTP callback server
        self._callback_app: Flask | None = None
        self._callback_server = None
        self._callback_server_thread: threading.Thread | None = None
        self._callback_port: int | None = None
        self._callback_host: str | None = None
        self._callback_loop: asyncio.AbstractEventLoop | None = None
        self._callback_loop_ready = threading.Event()

        # Task completion futures
        self._pending_futures: dict[int, asyncio.Future] = {}
        self._futures_lock = threading.Lock()
        # Worker-side cleanup of cancelled rollout tasks (see ``wait_quiesce``).
        self._worker_cancels = WorkerCancelTracker(
            lambda *args, **kwargs: self.scheduler.call_engine(*args, **kwargs)
        )
        self._stop_worker_monitor: Callable[[], None] | None = None
        self._confirmed_worker_failure: Exception | None = None
        self._worker_failure_waiters: set[asyncio.Future[Exception]] = set()

        # Proxy worker management (for AgentWorkflow support)
        self.proxy_workers: list[Worker] = []
        self.proxy_addrs: list[str] = []
        self._proxy_started = False

        # Proxy gateway server (for online/external access)
        self._proxy_gateway_app = None
        self._proxy_gateway_server = None
        self._proxy_gateway_thread: threading.Thread | None = None
        self._proxy_gateway_port: int | None = None
        self._proxy_gateway_host: str | None = None

    @property
    def _proxy_role(self) -> str:
        """Generate a unique proxy role name based on the worker role.

        This avoids collisions when multiple controllers (e.g., rollout and
        eval-rollout) each fork proxy workers into the same scheduler.
        """
        if not hasattr(self, "_worker_role"):
            raise RuntimeError(
                "Cannot access _proxy_role before initialize() is called"
            )
        return f"proxy-{self._worker_role}"

    def _proxy_engine_name(self, rank: int) -> str:
        """Generate engine name for a proxy worker rank."""
        return f"{self._proxy_role}/{rank}"

    def _engine_name(self, rank: int) -> str:
        """Generate engine name for a worker rank.

        Engine names follow the "role/index" format (e.g., "rollout/0", "rollout/1").
        """
        return f"{self._worker_role}/{rank}"

    def enable_mopd_routing(self) -> None:
        """Require dataset-source route metadata for training rollouts."""
        self._mopd_routing_enabled = True

    def _extract_mopd_route(
        self, data: dict[str, Any], *, required: bool
    ) -> tuple[dict[str, Any], str | None]:
        """Remove internal route metadata before data reaches the workflow."""
        if MOPD_ROUTE_METADATA_KEY not in data:
            if required:
                raise ValueError("MOPD dataset-source route metadata is missing")
            return data, None

        provenance = data[MOPD_ROUTE_METADATA_KEY]
        if not isinstance(provenance, DatasetRoute):
            raise ValueError(
                "MOPD dataset-source route must contain DatasetRoute provenance"
            )
        prepared = dict(data)
        prepared.pop(MOPD_ROUTE_METADATA_KEY)
        return prepared, provenance.route

    @staticmethod
    def _propagate_mopd_route(
        route: str | None, trajectory: dict[str, Any]
    ) -> dict[str, Any]:
        """Attach one source route to every trajectory derived from that source."""
        if route is None:
            return trajectory
        existing = trajectory.get("mopd_route")
        if existing is not None and str(existing) != route:
            raise ValueError(
                f"Workflow changed mopd_route from {route!r} to {existing!r}"
            )
        trajectory["mopd_route"] = route
        return trajectory

    def initialize(
        self,
        role: str,
        server_args: dict[str, Any] | None = None,
        server_infos: list[LocalInfServerInfo] | None = None,
        *args,
        backend_router_owner: RolloutController | None = None,
        **kwargs,
    ):
        # Get scheduling config from kwargs or use defaults
        # Schedule inference engines in the granularity of instance sizes,
        # usually TP x PP.
        self._worker_role = role

        # Resolve the effective context window for all inference workers.
        self.config = self.config.with_server_context(server_args)

        # Proxy engines run separately from the server and do not receive its
        # launch arguments. Only forward explicit SGLang image preprocessing.
        self._proxy_engine_kwargs = {}
        if self.rollout_alloc.backend == "sglang" and server_args:
            mm_config = server_args.get("mm_process_config")
            if mm_config:
                self._proxy_engine_kwargs["mm_process_config"] = mm_config

        instance_size = (
            self.rollout_alloc.parallel.tp_size * self.rollout_alloc.parallel.pp_size
        )
        dp_size = self.rollout_alloc.parallel.dp_size
        self._gpus_per_server = instance_size

        # The first element of `self.config.scheduling_spec` is the resource spec
        # of workers, aka the RPC server process. Since a worker exactly matches
        # to a single engine instance in the local environment, we can dirrectly
        # use the spec of engines  as the spec of workers here. Engine scheduling
        # specs are ignored.
        sch_spec = SchedulingSpec(**asdict(self.config.scheduling_spec[0]))
        sch_spec.cpu *= instance_size
        sch_spec.mem *= instance_size
        if sch_spec.gpu > 0:
            sch_spec.gpu = instance_size

        job = Job(
            replicas=dp_size,
            tasks=[sch_spec for _ in range(dp_size)],
            scheduling_strategy=self.config.scheduling_strategy,
            role=self._worker_role,
        )

        # Call async scheduler methods synchronously
        run_async_task(
            self._async_initialize, job, server_args, server_infos, *args, **kwargs
        )
        if self.config.backend_routing.enabled:
            if backend_router_owner is None:
                self._initialize_backend_router(server_args or {})
            else:
                self._backend_router = backend_router_owner._backend_router
                if self._backend_router is None:
                    raise ValueError(
                        "Shared backend routing requires an initialized owner"
                    )
                self._owns_backend_router = False
                self._routing_members = backend_router_owner._routing_members
                self._routing_members.append(self)
                self._routing_active = self._backend_router.state == "READY"
                self._collective_rpc(
                    "configure_backend_routing", **self._backend_router.client_kwargs()
                )
                self._collective_rpc(
                    "set_sender_state",
                    paused=not self._routing_active,
                    control_seq=self._backend_router.control_seq,
                )

        # Initialize staleness manager for global capacity control
        max_concurrent_rollouts = (
            self.config.max_concurrent_rollouts or self.config.consumer_batch_size
        )
        consumer_batch_size = self.config.consumer_batch_size
        self._staleness_manager = StalenessManager(
            version_provider=self,
            max_concurrent_rollouts=max_concurrent_rollouts,
            consumer_batch_size=consumer_batch_size,
            max_staleness=self.config.max_head_offpolicyness,
        )

        # Create and initialize the dispatcher
        qsize = self.config.queue_size or max_concurrent_rollouts * 16
        self._dispatcher = BatchTaskDispatcher[
            _RemoteRolloutTaskInput, WorkflowTaskResult
        ](
            max_queue_size=qsize,
            task_factory=self._create_submit_callback,
            consume_result=lambda result: (
                result
                if isinstance(result, WorkflowContractFailure)
                else self.consumed_metrics.consume(result)
            ),
            staleness_manager=self._staleness_manager,
            enable_tracing=self.config.enable_rollout_tracing,
            terminal_error_fn=get_workflow_result_error,
            deterministic_order=getattr(self.config, "deterministic_sampling", False),
            health_check=self._backend_router.check_health
            if self._backend_router
            else None,
        )
        # Initialize the dispatcher's async task runner
        self._dispatcher.initialize(logger=logger)

        # Start callback server for weight sync coordination
        self._start_callback_server()
        monitor = getattr(self.scheduler, "monitor_worker_failures", None)
        if monitor is not None:
            with self._futures_lock:
                self._confirmed_worker_failure = None
            self._stop_worker_monitor = monitor(role, self._on_worker_failure)

    @staticmethod
    def _notify_worker_failure(
        waiter: asyncio.Future[Exception], error: Exception
    ) -> None:
        if not waiter.done():
            waiter.set_result(error)

    def _on_worker_failure(self, error: Exception) -> None:
        with self._futures_lock:
            if self._confirmed_worker_failure is None:
                self._confirmed_worker_failure = error
                for waiter in self._worker_failure_waiters:
                    # A caller's event loop can close before its waiter is removed.
                    with suppress(RuntimeError):
                        waiter.get_loop().call_soon_threadsafe(
                            self._notify_worker_failure, waiter, error
                        )
        self.dispatcher.fail(error)

    def _initialize_backend_router(self, server_args: dict) -> None:
        from areal.engine.sglang_remote import RemoteSGLangEngine

        if not issubclass(self.inf_engine, RemoteSGLangEngine):
            raise ValueError("v1 backend routing currently requires RemoteSGLangEngine")
        routing = self.config.backend_routing
        capacity = routing.capacity or server_args.get("max_running_requests")
        if not capacity or capacity <= 0:
            raise ValueError(
                "Backend routing requires a positive max_running_requests or capacity"
            )
        log_dir = get_metadata_dir(
            self.config.fileroot,
            self.config.experiment_name,
            self.config.trial_name,
        )
        manager = BackendRouterService(routing, log_dir, self._worker_role)
        self._backend_router = manager
        try:
            manager.start(
                [
                    {
                        "backend_id": str(rank),
                        "backend_addr": f"http://{format_hostport(info.host, info.port)}",
                        "capacity": capacity,
                    }
                    for rank, info in enumerate(self.server_infos)
                ]
            )
            self._collective_rpc("configure_backend_routing", **manager.client_kwargs())
            self._set_routing_senders(False, manager.control_seq + 1)
            manager.set_state("READY")
        except BaseException:
            manager.destroy()
            raise

    def _set_routing_senders(self, paused: bool, control_seq: int) -> None:
        for member in self._routing_members:
            member_paused = paused or not member._routing_active
            member._collective_rpc(
                "set_sender_state",
                paused=member_paused,
                control_seq=control_seq,
                http_timeout=60.0,
            )
            if member._proxy_started:
                member._proxy_collective_rpc(
                    "set_sender_state",
                    paused=member_paused,
                    control_seq=control_seq,
                    http_timeout=60.0,
                )

    def _write_inference_targets(self, source: str) -> None:
        write_inference_targets(
            inf_engine=self.inf_engine,
            server_infos=self.server_infos,
            fileroot=self.config.fileroot,
            experiment_name=self.config.experiment_name,
            trial_name=self.config.trial_name,
            role=self._worker_role,
            source=source,
        )

    async def _async_initialize(
        self,
        job: Job,
        server_args: dict[str, Any],
        server_infos: list[LocalInfServerInfo] | None = None,
        *args,
        **kwargs,
    ):
        # Create workers via scheduler
        logger.info("Creating workers via scheduler...")
        worker_ids = self.scheduler.create_workers(job=job)
        logger.info(f"Workers created: {worker_ids}")

        # Wait for workers to be ready
        logger.info("Waiting for workers to be ready...")
        self.workers = self.scheduler.get_workers(role=job.role)
        logger.info(f"Workers ready: {[w.id for w in self.workers]}")

        # Get engine class path for dynamic import on workers
        engine_class = self.inf_engine

        # Create and initialize engines on workers
        logger.info("Creating engines...")
        tasks = [
            self.scheduler.create_engine(
                worker_id=worker.id,
                engine=f"{engine_class.__module__}.{engine_class.__name__}",
                engine_name=self._engine_name(rank),
                config=self.config,
            )
            for rank, worker in enumerate(self.workers)
        ]
        await asyncio.gather(*tasks)
        logger.info("Engine created on all workers!")

        logger.info("Calling engine initialization...")
        # Workers are controller-managed: the controller handles staleness
        # globally, so workers must NOT apply their own dp-scaled staleness
        # constraints. Force train_data_parallel_size=1 unless explicitly
        # configured; an explicit None must not survive, or workers fall back
        # to dividing capacity by dist.get_world_size().
        if kwargs.get("train_data_parallel_size") is None:
            kwargs["train_data_parallel_size"] = 1
        if server_infos is not None:
            # Connecting to existing local servers for evaluation
            self.server_infos = server_infos
            assert len(self.server_infos) == len(self.workers), (
                len(self.server_infos),
                len(self.workers),
            )
            # Evaluation reuses targets already published by the training owner.
            if self._worker_role != "eval-rollout":
                await asyncio.to_thread(self._write_inference_targets, "provided")
            tasks = [
                self.scheduler.async_call_engine(
                    worker_id=worker.id,
                    method="initialize",
                    engine_name=self._engine_name(rank),
                    # args in `engine_api`
                    engine_id=str(rank),
                    addr=f"{info.host}:{info.port}",
                    *args,
                    **kwargs,
                )
                for rank, (worker, info) in enumerate(
                    zip(self.workers, self.server_infos)
                )
            ]
            await asyncio.gather(*tasks)
        elif (
            self.config.scheduling_strategy.type
            == SchedulingStrategyType.colocation.value
        ):
            # Colocation (AWEX) path: compute a fallback node-local GPU offset.
            # The worker uses `_awex_gpus_per_server` to resolve placement against
            # its actual CUDA_VISIBLE_DEVICES: forked/reused workers may already
            # be isolated, while other workers need a SLURM_LOCALID-based offset.
            # See SGLangBackend.launch_server.
            #
            # NOTE: this assumes a server fits within one node
            # (gpus_per_server <= n_gpus_per_node). Cross-node TP servers would
            # collapse slots_per_node to 1 and collide; only the SLURM_LOCALID
            # path is collision-safe in that case.
            slots_per_node = max(
                1,
                getattr(self.scheduler, "n_gpus_per_node", 8) // self._gpus_per_server,
            )
            launch_tasks = []
            for rank, worker in enumerate(self.workers):
                per_worker_args = {
                    **server_args,
                    "base_gpu_id": (rank % slots_per_node) * self._gpus_per_server,
                    "_awex_gpus_per_server": self._gpus_per_server,
                }
                # A non-forked colocated rollout aliases the actor worker:
                # [0] is RPC and [1] is the actor rendezvous TCPStore, so
                # SGLang needs a separately reserved third port. A forked
                # rollout owns its worker and can use its second port. Always
                # override the global server argument because replicas on the
                # same node cannot safely share one explicit NCCL port.
                port_index = 1 if self.config.scheduling_strategy.fork else 2
                if len(worker.worker_ports) <= port_index:
                    required = port_index + 1
                    raise ValueError(
                        f"Colocated rollout worker {worker.id!r} needs at least "
                        f"{required} allocated ports, but has "
                        f"{len(worker.worker_ports)}. Set SchedulingSpec.port_count="
                        f"{required} for the colocated target role."
                    )
                per_worker_args["nccl_port"] = int(worker.worker_ports[port_index])
                launch_tasks.append(
                    self.scheduler.async_call_engine(
                        worker_id=worker.id,
                        method="launch_server",
                        engine_name=self._engine_name(rank),
                        server_args=per_worker_args,
                    )
                )
            self.server_infos = await asyncio.gather(*launch_tasks)
            await asyncio.to_thread(self._write_inference_targets, "colocation")
            tasks = [
                self.scheduler.async_call_engine(
                    worker_id=worker.id,
                    method="initialize",
                    engine_name=self._engine_name(rank),
                    engine_id=str(rank),
                    addr=f"{info.host}:{info.port}",
                    *args,
                    **kwargs,
                )
                for rank, (worker, info) in enumerate(
                    zip(self.workers, self.server_infos)
                )
            ]
            await asyncio.gather(*tasks)
        else:
            # Separation path: each rollout server gets its own SLURM-isolated GPUs,
            # so we must NOT override base_gpu_id (SLURM already sets
            # CUDA_VISIBLE_DEVICES per worker). Use the collective launch + addr-less
            # initialize that the verified disaggregated baseline relies on; the
            # worker discovers its server address via name_resolve.
            if server_args.get("awex_colocate_mode", False):
                # Isolated CUDA device IDs repeat across replicas. AWEX needs
                # a separate dense transfer base even with separate workers.
                slots_per_node = max(
                    1, self.scheduler.n_gpus_per_node // self._gpus_per_server
                )
                self.server_infos = await asyncio.gather(
                    *[
                        self.scheduler.async_call_engine(
                            worker_id=worker.id,
                            method="launch_server",
                            engine_name=self._engine_name(rank),
                            server_args={
                                **server_args,
                                "_awex_transfer_rank_base": (rank % slots_per_node)
                                * self._gpus_per_server,
                            },
                        )
                        for rank, worker in enumerate(self.workers)
                    ]
                )
            else:
                self.server_infos = await self._collective_rpc_async(
                    "launch_server", server_args=server_args
                )
            await asyncio.to_thread(self._write_inference_targets, "separation")
            tasks = [
                self.scheduler.async_call_engine(
                    worker_id=worker.id,
                    method="initialize",
                    engine_name=self._engine_name(rank),
                    engine_id=str(rank),
                    *args,
                    **kwargs,
                )
                for rank, worker in enumerate(self.workers)
            ]
            await asyncio.gather(*tasks)

        logger.info("All engines are initialized...")

    def destroy(self):
        errors: list[str] = []

        # Stop externally reachable/background work before deleting any role.
        cleanup_steps = [("proxy gateway stop", self._stop_proxy_gateway)]
        if self._stop_worker_monitor is not None:
            cleanup_steps.insert(0, ("worker monitor stop", self._stop_worker_monitor))
            self._stop_worker_monitor = None
        if self._dispatcher is not None:
            cleanup_steps.append(("dispatcher destroy", self._dispatcher.destroy))
        cleanup_steps.append(("callback server stop", self._stop_callback_server))
        for name, cleanup in cleanup_steps:
            try:
                cleanup()
            except Exception as exc:
                # In particular, an OOM here must not skip destroy RPCs: those
                # cancel pending workflows and their external Arena jobs.
                errors.append(f"{name}: {exc}")

        # Proxy is a logical leaf of rollout. Destroy its engines and workers
        # while the rollout alias still resolves to the actual process owner.
        if self._proxy_started or self.proxy_workers:
            if self.proxy_workers:
                try:

                    async def _destroy_proxy_engines():
                        tasks = [
                            self.scheduler.async_call_engine(
                                worker_id=worker.id,
                                method="destroy",
                                engine_name=self._proxy_engine_name(rank),
                            )
                            for rank, worker in enumerate(self.proxy_workers)
                        ]
                        return await asyncio.gather(*tasks, return_exceptions=True)

                    results = run_async_task(_destroy_proxy_engines)
                    errors.extend(
                        f"proxy engine {rank}: {result}"
                        for rank, result in enumerate(results)
                        if isinstance(result, BaseException)
                    )
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"proxy engine destroy: {exc}")
            try:
                self.scheduler.delete_workers(role=self._proxy_role)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"proxy worker delete: {exc}")
            else:
                self.proxy_workers.clear()
                self.proxy_addrs.clear()
                self._proxy_started = False
                logger.info("Proxy workers deleted")

        try:
            self._collective_rpc("destroy", http_timeout=60.0)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"rollout engine destroy: {exc}")

        # Delete workers via scheduler
        if hasattr(self, "_worker_role"):
            try:
                self.scheduler.delete_workers(role=self._worker_role)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"rollout worker delete: {exc}")
            else:
                self.workers.clear()
                logger.info("Workers deleted")

        with self._futures_lock:
            self._pending_futures.clear()
        if getattr(self, "_backend_router", None) is not None:
            try:
                if self._owns_backend_router:
                    # Shared-service retirement needs an external, confirmed
                    # process teardown. Scheduler cancellation alone can be
                    # asynchronous; don't assert that old processes exited.
                    self._backend_router.destroy()
                else:
                    self._routing_members.remove(self)
            except Exception as exc:
                errors.append(f"backend router destroy: {exc}")
        if errors:
            raise RuntimeError("RolloutController cleanup failed: " + "; ".join(errors))

        # Shutdown proxy gateway if initialized
        self._stop_proxy_gateway()
        with self._futures_lock:
            self._pending_futures.clear()

    def start_proxy(self) -> None:
        """Initialize proxy workers for AgentWorkflow support.

        Creates proxy workers colocated with rollout workers. Each proxy worker
        runs a ProxyRolloutServer that connects to the same inference server
        as its corresponding rollout worker.
        """
        if self._proxy_started:
            logger.warning("Proxy workers already initialized")
            return

        if not self.server_infos:
            raise RuntimeError(
                "Cannot initialize proxy workers: rollout not initialized. "
                "Call initialize() first."
            )

        try:
            run_async_task(self._async_start_proxy)
        except Exception:
            try:
                self.scheduler.delete_workers(role=self._proxy_role)
            except Exception:  # noqa: BLE001
                logger.error(
                    "Failed to rollback partially initialized proxy workers:\n%s",
                    traceback.format_exc(),
                )
            self.proxy_workers.clear()
            self.proxy_addrs.clear()
            raise
        else:
            self._proxy_started = True

    async def _async_start_proxy(self) -> None:
        """Async implementation of proxy worker initialization."""
        command = "areal.experimental.openai.proxy.proxy_rollout_server"
        worker_ids = self.scheduler.fork_workers(
            role=self._proxy_role,
            target_role=self._worker_role,
            command=command,
        )
        logger.info(f"Proxy workers forked: {worker_ids}")

        self.proxy_workers = self.scheduler.get_workers(role=self._proxy_role)
        logger.info(f"Proxy workers: {[w.id for w in self.proxy_workers]}")

        engine_class = f"{self.inf_engine.__module__}.{self.inf_engine.__name__}"

        create_tasks = []
        for rank, worker in enumerate(self.proxy_workers):
            create_tasks.append(
                self.scheduler.create_engine(
                    worker_id=worker.id,
                    engine=engine_class,
                    engine_name=self._proxy_engine_name(rank),
                    config=self.config,
                    **self._proxy_engine_kwargs,
                )
            )
        await asyncio.gather(*create_tasks)
        logger.info("Proxy engines created")

        init_tasks = []
        for rank, (worker, server_info) in enumerate(
            zip(self.proxy_workers, self.server_infos, strict=True)
        ):
            init_tasks.append(
                self.scheduler.async_call_engine(
                    worker_id=worker.id,
                    method="initialize",
                    engine_name=self._proxy_engine_name(rank),
                    addr=f"{server_info.host}:{server_info.port}",
                )
            )
            self.proxy_addrs.append(
                f"http://{format_hostport(worker.ip, int(worker.worker_ports[0]))}"
            )
        await asyncio.gather(*init_tasks)

        # Recovery may publish weights before these proxy engines exist.
        # Initialize their request versions before admitting agent workflows.
        await self._proxy_collective_rpc_async(
            "set_version", version=self.get_version(), http_timeout=60.0
        )
        if getattr(self, "_backend_router", None) is not None:
            await self._proxy_collective_rpc_async(
                "configure_backend_routing", **self._backend_router.client_kwargs()
            )
            await self._proxy_collective_rpc_async(
                "set_sender_state",
                paused=not self._routing_active,
                control_seq=self._backend_router.control_seq,
            )

        logger.info(f"Proxy servers initialized. Addresses: {self.proxy_addrs}")

    def get_proxy_addr(self, rank: int) -> str:
        """Get the proxy server address for a given rollout worker rank.

        Parameters
        ----------
        rank : int
            The rank of the rollout worker

        Returns
        -------
        str
            The HTTP address of the corresponding proxy server
        """
        if not self._proxy_started:
            raise RuntimeError(
                "Proxy workers not initialized. Call start_proxy() first."
            )
        if rank >= len(self.proxy_addrs):
            raise IndexError(
                f"Invalid rank {rank}, only {len(self.proxy_addrs)} proxy workers"
            )
        return self.proxy_addrs[rank]

    def start_proxy_gateway(self) -> None:
        """Start the proxy gateway for external access.

        Creates a FastAPI server that routes requests to backend proxy
        workers. Requires ``start_proxy()`` to have been called first.
        """
        if not self._proxy_started:
            raise RuntimeError(
                "Proxy workers not initialized. Call start_proxy() first."
            )
        if self._proxy_gateway_host is not None:
            logger.warning("Proxy gateway already running")
            return

        from areal.experimental.openai.proxy.proxy_gateway import (
            create_proxy_gateway_app,
        )

        agent_cfg = self.config.agent

        app = create_proxy_gateway_app(
            proxy_addrs=self.proxy_addrs,
            admin_api_key=agent_cfg.admin_api_key
            if agent_cfg is not None
            else "areal-admin-key",
        )

        self._proxy_gateway_port = find_free_ports(1)[0]
        self._proxy_gateway_host = gethostip()
        self._proxy_gateway_app = app

        def serve():
            import uvicorn

            try:
                config = uvicorn.Config(
                    app,
                    host="0.0.0.0",
                    port=self._proxy_gateway_port,
                    log_level="warning",
                    access_log=False,
                )
                server = uvicorn.Server(config)
                self._proxy_gateway_server = server
                server.run()
            except Exception:
                logger.error("Proxy gateway thread crashed", exc_info=True)

        self._proxy_gateway_thread = threading.Thread(target=serve, daemon=True)
        self._proxy_gateway_thread.start()

        # Wait for uvicorn to bind the port before propagating the address
        # to worker engines via collective RPC.
        import time

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if (
                self._proxy_gateway_server is not None
                and self._proxy_gateway_server.started
            ):
                break
            time.sleep(0.05)
        else:
            raise RuntimeError(
                "Proxy gateway failed to start within 10s. "
                f"Cannot propagate address "
                f"{self._proxy_gateway_host}:{self._proxy_gateway_port}"
            )

        logger.info(
            "Proxy gateway started on "
            f"{self._proxy_gateway_host}:{self._proxy_gateway_port}"
        )

        # Propagate proxy_gateway_addr to all rollout worker engines
        # so that _resolve_workflow can pick it up for online mode.
        self._collective_rpc(
            "set_proxy_gateway_addr",
            addr=self.proxy_gateway_addr,
        )

    @property
    def proxy_gateway_addr(self) -> str:
        """Single URL for external users."""
        if self._proxy_gateway_host is None:
            raise RuntimeError("Proxy gateway not started")
        return f"http://{format_hostport(self._proxy_gateway_host, self._proxy_gateway_port)}"

    def _stop_proxy_gateway(self) -> None:
        """Stop the proxy gateway server if running."""
        if self._proxy_gateway_host is None:
            return
        logger.info("Stopping proxy gateway...")
        if self._proxy_gateway_server is not None:
            self._proxy_gateway_server.should_exit = True
        if self._proxy_gateway_thread is not None:
            self._proxy_gateway_thread.join(timeout=30.0)
            if self._proxy_gateway_thread.is_alive():
                logger.warning(
                    "Proxy gateway thread did not exit within 30s; "
                    "daemon thread will be killed on process exit"
                )
        self._proxy_gateway_app = None
        self._proxy_gateway_server = None
        self._proxy_gateway_thread = None
        self._proxy_gateway_port = None
        self._proxy_gateway_host = None

    def _start_callback_server(self):
        """Start Flask HTTP server to receive callbacks from RolloutCallback."""
        if self._callback_server is not None:
            logger.warning("Callback server already running")
            return

        app = Flask(__name__)
        app.logger.disabled = True

        @app.route("/callback/init_weights_group", methods=["POST"])
        def init_weights_group():
            payload = request.get_json() or {}
            meta = deserialize_value(payload.get("meta"))
            self._callback_loop.run_until_complete(self.init_weights_update_group(meta))
            return jsonify({"status": "ok"})

        @app.route("/callback/update_weights_xccl", methods=["POST"])
        def update_weights():
            payload = request.get_json() or {}
            meta = deserialize_value(payload.get("meta"))
            param_specs = deserialize_value(payload.get("param_specs"))
            self._callback_loop.run_until_complete(
                self.update_weights_from_distributed(meta, param_specs)
            )
            return jsonify({"status": "ok"})

        @app.route("/callback/update_weights_disk", methods=["POST"])
        def update_weights_disk():
            payload = request.get_json() or {}
            meta = deserialize_value(payload.get("meta"))
            self._callback_loop.run_until_complete(self.update_weights_from_disk(meta))
            return jsonify({"status": "ok"})

        @app.route("/callback/pause_generation", methods=["POST"])
        def pause_generation():
            self._callback_loop.run_until_complete(self.pause_generation())
            return jsonify({"status": "ok"})

        @app.route("/callback/continue_generation", methods=["POST"])
        def continue_generation():
            self._callback_loop.run_until_complete(self.continue_generation())
            return jsonify({"status": "ok"})

        @app.route("/callback/onload", methods=["POST"])
        def onload():
            payload = request.get_json() or {}
            tags = payload.get("tags")
            self.onload(tags=tags)
            return jsonify({"status": "ok"})

        @app.route("/callback/offload", methods=["POST"])
        def offload():
            payload = request.get_json() or {}
            tags = payload.get("tags")
            self.offload(tags=tags)
            return jsonify({"status": "ok"})

        @app.route("/callback/rollout_complete", methods=["POST"])
        def rollout_complete():
            payload = request.get_json() or {}
            task_id = payload.get("task_id")
            try:
                self._resolve_task_future(task_id)
                return jsonify({"status": "ok"})
            except Exception as e:
                return jsonify({"error": str(e)}), 500

        @app.errorhandler(Exception)
        def handle_error(e):
            logger.error(f"Callback handler error: {e}")
            return jsonify({"error": str(e)}), 500

        self._callback_port = find_free_ports(1)[0]
        self._callback_host = gethostip()
        self._callback_app = app
        self._callback_server = make_server(
            self._callback_host, self._callback_port, app, threaded=False
        )

        # Suppress Werkzeug access logs (e.g., "POST /callback/rollout_complete 200 -")
        # Override log_request directly on the request handler class
        self._callback_server.RequestHandlerClass.log_request = (
            lambda self, *args, **kwargs: None
        )

        # Also configure Werkzeug logger level for any other log messages
        import logging as stdlib_logging

        werkzeug_logger = stdlib_logging.getLogger("werkzeug")
        werkzeug_logger.setLevel(stdlib_logging.WARNING)

        def serve_forever():
            # Create and set event loop for this thread
            self._callback_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._callback_loop)
            # Signal that the loop is ready
            self._callback_loop_ready.set()
            logger.info(
                f"Callback server started on {format_hostport(self._callback_host, self._callback_port)}"
            )
            self._callback_server.serve_forever()

        self._callback_server_thread = threading.Thread(
            target=serve_forever, daemon=True
        )
        self._callback_server_thread.start()
        # Wait for loop to be created
        self._callback_loop_ready.wait()

    def _stop_callback_server(self):
        """Stop the callback server if running."""
        if self._callback_server is not None:
            logger.info("Stopping callback server...")
            self._callback_server.shutdown()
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
        """Return callback server address as 'host:port'."""
        if self._callback_host is None or self._callback_port is None:
            raise RuntimeError("Callback server not started")
        return format_hostport(self._callback_host, self._callback_port)

    def _resolve_task_future(self, task_id: int):
        """Resolve a pending future with the task result."""
        with self._futures_lock:
            future = self._pending_futures.pop(task_id, None)
        if future:
            future.get_loop().call_soon_threadsafe(future.set_result, None)

    def _collective_rpc(self, method: str, *args, **kwargs) -> list[Any]:
        return run_async_task(self._collective_rpc_async, method, *args, **kwargs)

    async def _collective_rpc_async(self, method: str, *args, **kwargs) -> list[Any]:
        return await self._generic_collective_rpc_async(
            method, self.workers, self._engine_name, *args, **kwargs
        )

    def _proxy_collective_rpc(self, method: str, *args, **kwargs) -> list[Any]:
        return run_async_task(self._proxy_collective_rpc_async, method, *args, **kwargs)

    async def _proxy_collective_rpc_async(
        self, method: str, *args, **kwargs
    ) -> list[Any]:
        return await self._generic_collective_rpc_async(
            method, self.proxy_workers, self._proxy_engine_name, *args, **kwargs
        )

    async def _generic_collective_rpc_async(
        self,
        method: str,
        workers: list[Worker],
        engine_name_fn: Callable[[int], str],
        *args,
        **kwargs,
    ) -> list[Any]:
        return await self._run_collective_calls(
            self.scheduler.async_call_engine(
                worker_id=worker.id,
                method=method,
                engine_name=engine_name_fn(rank),
                *args,
                **kwargs,
            )
            for rank, worker in enumerate(workers)
        )

    async def _run_collective_calls(
        self, worker_calls: Iterable[Coroutine[Any, Any, Any]]
    ) -> list[Any]:
        router = getattr(self, "_backend_router", None)
        failure = None
        if getattr(self, "_stop_worker_monitor", None) is not None:
            failure = asyncio.get_running_loop().create_future()
            with self._futures_lock:
                if self._confirmed_worker_failure is not None:
                    failure.set_result(self._confirmed_worker_failure)
                self._worker_failure_waiters.add(failure)
        try:
            if failure is not None and failure.done():
                raise failure.result()
            tasks = []
            calls = None
            try:
                for call in worker_calls:
                    tasks.append(asyncio.create_task(call))
                calls = asyncio.gather(*tasks)
                if failure is None:
                    return await asyncio.shield(calls)
                # A confirmed Guard exit can arrive before HTTP sees a disconnect.
                completed, _ = await asyncio.wait(
                    (calls, failure), return_when=asyncio.FIRST_COMPLETED
                )
                if failure in completed:
                    raise failure.result()
                return calls.result()
            finally:
                # A completed gather can still have live siblings after one
                # RPC raises. Await each Task until its transport cleanup ends.
                for task in tasks:
                    if not task.done():
                        task.cancel()
                if calls is not None:
                    tasks_to_drain = [calls, *tasks]
                else:
                    tasks_to_drain = tasks
                await asyncio.gather(*tasks_to_drain, return_exceptions=True)
        except BaseException as exc:
            if router is not None:
                await asyncio.to_thread(router.fail, exc)
            raise
        finally:
            if failure is not None:
                with self._futures_lock:
                    self._worker_failure_waiters.discard(failure)
                failure.cancel()

    def _choose_worker(self) -> tuple[Worker, int]:
        """Choose a worker for the next request using round-robin scheduling.

        Returns
        -------
        tuple[Worker, int]
            The chosen worker object and its rank
        """
        if not self.workers:
            raise RuntimeError("No workers available to choose from.")
        worker = self.workers[self._current_worker_idx]
        rank = self._current_worker_idx
        self._current_worker_idx = (self._current_worker_idx + 1) % len(self.workers)
        return worker, rank

    def _resolve_workflow_str(self, workflow: WorkflowLike | None) -> str | None:
        """Resolve workflow to a string import path.

        Handles RolloutWorkflow, agent workflow instances/classes, string paths,
        and ``None`` (online mode).
        """
        # None workflow = online mode (config-driven)
        if workflow is None:
            return None

        # String paths - return as-is
        if isinstance(workflow, str):
            return workflow

        # RolloutWorkflow classes
        elif isinstance(workflow, type) and issubclass(workflow, RolloutWorkflow):
            return f"{workflow.__module__}.{workflow.__name__}"

        # RolloutWorkflow instances
        elif isinstance(workflow, RolloutWorkflow):
            return f"{workflow.__module__}.{workflow.__class__.__name__}"

        # Agent-like workflow classes
        elif isinstance(workflow, type):
            return f"{workflow.__module__}.{workflow.__name__}"

        # Agent-like workflow instances
        else:
            return f"{workflow.__module__}.{workflow.__class__.__name__}"

    def _resolve_should_accept_fn(
        self,
        should_accept_fn: Callable[[dict[str, Any]], bool] | str | None,
        should_accept_kwargs: dict[str, Any] | None = None,
    ):
        if callable(should_accept_fn):
            raise RuntimeError(
                "If given, `should_accept_fn` must be an importable string path, e.g., 'my_module.filter_func'."
            )
        if should_accept_fn is not None:
            try:
                import_from_string(should_accept_fn)
            except Exception:
                raise RuntimeError(
                    f"Failed to import `should_accept_fn` from string path: {should_accept_fn}"
                )
        if should_accept_kwargs:
            bind_filter_kwargs(
                import_from_string(should_accept_fn) if should_accept_fn else None,
                should_accept_kwargs,
            )
        return should_accept_fn

    def _rollout_stats(self) -> str:
        stats = self._staleness_manager.get_stats()
        return (
            f"enqueued: {stats.enqueued}, "
            f"running: {stats.running}, "
            f"accepted: {stats.accepted}, "
            f"rejected: {stats.rejected}."
        )

    def _report_cancelled_submit_failure(self, exc: BaseException) -> None:
        """Record the failure of a submit RPC whose task was cancelled.

        An uncancelled submit that loses its worker or launcher fails the
        dispatcher, so every later wait reports that failure. A cancelled
        task takes another path, which consumes the exception of its submit
        RPC; without this hook a dead worker would only be noticed as a
        quiesce timeout while ``wait_quiesce`` polls it. Other submit errors
        leave the dispatcher alone: the cancel that follows is still sent,
        since a submit that failed on its way back may have been registered.
        """
        if isinstance(exc, (WorkerFailedError, LauncherFailedError)):
            self.dispatcher.fail(exc)

    async def _cancel_worker_task(
        self, target: WorkerCancelTarget, task_id: int
    ) -> None:
        """Best-effort worker-side cancel for a cancelled rollout task.

        ``target`` must already be recorded in ``_worker_cancels`` by the
        caller, so :meth:`wait_quiesce` tracks the worker-side cleanup even if
        a repeated cancellation interrupts this coroutine. Propagating the
        cancellation to the worker stops the in-flight rollout workflow and
        releases its staleness quota there. Until the worker acknowledges the
        cancel, ``wait_quiesce`` sends it again (never before the task's
        submit RPC has settled); the target is only dropped once the worker
        reports the task as quiescent. Failures are logged and never mask the
        caller's CancelledError.
        """
        acknowledged = False
        try:
            await asyncio.shield(
                self.scheduler.async_call_engine(
                    target.worker_id,
                    "cancel_task",
                    engine_name=target.engine_name,
                    task_id=task_id,
                    http_timeout=5.0,
                    max_retries=3,
                    retry_delay=0.1,
                )
            )
            acknowledged = True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug(
                "Failed to cancel rollout task %s on worker %s: %s",
                task_id,
                target.worker_id,
                exc,
            )
        target.cancel_acknowledged = acknowledged

    def _create_submit_callback(self, pending_task: _RemoteRolloutTaskInput):
        async def _submit_then_wait() -> WorkflowTaskResult | None:
            # NOTE: No need to call `on_rollout_submitted` here.
            # This function will be passed to `BatchTaskDispather` where
            # `on_rollout_submitted` will be called upon dispatching
            task_id = pending_task.task_id

            manager = self.staleness_manager
            worker = None
            engine_name = None
            submit_task: asyncio.Task | None = None

            try:
                # Choose worker via round-robin.
                worker, rank = self._choose_worker()
                engine_name = self._engine_name(rank)
                # Set future for this task
                future = asyncio.get_event_loop().create_future()
                with self._futures_lock:
                    self._pending_futures[task_id] = future

                proxy_addr = pending_task.proxy_addr
                if self._proxy_started and proxy_addr is None:
                    proxy_addr = self.get_proxy_addr(rank)
                worker_kwargs = pending_task.workflow_kwargs
                clock_path = None
                if worker_kwargs and CALLBACK_CLOCK in worker_kwargs:
                    worker_kwargs = worker_kwargs.copy()
                    clock_path = worker_kwargs.pop(CALLBACK_CLOCK)
                initial = (0, False, 0)
                if clock_path:
                    initial = await asyncio.to_thread(
                        recovery_clock,
                        clock_path,
                        replay_progress_path(clock_path, task_id, pending_task.is_eval),
                    )
                # The submit RPC must not be abandoned halfway: a worker that
                # registers a task whose submit was cancelled client-side would
                # run it uncancellable and unobserved. The RPC runs in its own
                # task and a cancellation arriving meanwhile waits (bounded)
                # for the registration before the cancel below is sent.
                submit_task = asyncio.ensure_future(
                    self.scheduler.async_call_engine(
                        worker.id,
                        "submit",
                        engine_name=engine_name,
                        data=pending_task.data,
                        workflow=pending_task.workflow,
                        workflow_kwargs=worker_kwargs,
                        should_accept_fn=pending_task.should_accept_fn,
                        should_accept_kwargs=pending_task.should_accept_kwargs,
                        http_timeout=self.config.request_timeout,
                        is_eval=pending_task.is_eval,
                        group_size=pending_task.group_size,
                        min_usable_group_size=pending_task.min_usable_group_size,
                        task_id=task_id,
                        callback_addr=f"http://{self.callback_addr}/callback/rollout_complete",
                        proxy_addr=proxy_addr,
                        reward_normalization=pending_task.reward_normalization,
                        reward_normalization_use_std=(
                            pending_task.reward_normalization_use_std
                        ),
                        drop_incomplete_group=pending_task.drop_incomplete_group,
                    )
                )
                engine_task_id = await asyncio.shield(submit_task)

                assert task_id == engine_task_id, (task_id, engine_task_id)

                # Wait for callback to resolve the future
                await wait_for_completion(
                    future,
                    self.config.request_timeout,
                    clock_path,
                    task_id,
                    pending_task.is_eval,
                    initial,
                )

                # Fetch the result
                result = await self.scheduler.async_call_engine(
                    worker.id,
                    "get_rollout_result",
                    engine_name=engine_name,
                    task_id=engine_task_id,
                    timeout=0.1,  # A short time to prevent blocking other requests
                    raise_timeout=False,
                    http_timeout=self.config.request_timeout,
                )

                if isinstance(result, WorkflowContractFailure):
                    manager.on_rollout_rejected()
                    return result

                traj = result["trajectory"] if result is not None else None
                if traj is not None:
                    traj = self._propagate_mopd_route(pending_task.mopd_route, traj)
                    manager.on_rollout_accepted()
                    if self.config.enable_rollout_tracing:
                        logger.info(
                            f"Finish and accept rollout. {self._rollout_stats()}"
                        )
                    return _RolloutResult(
                        task_id=task_id, trajectory=traj, metrics=result["metrics"]
                    )

                manager.on_rollout_rejected()
                if self.config.enable_rollout_tracing:
                    logger.info(f"Finish but reject rollout. {self._rollout_stats()}")
                return _RolloutResult(
                    task_id, None, result["metrics"] if result is not None else None
                )

            except (WorkerFailedError, LauncherFailedError) as exc:
                with self._futures_lock:
                    self._pending_futures.pop(task_id, None)
                self.dispatcher.fail(exc)
                return None
            except asyncio.CancelledError:
                with self._futures_lock:
                    self._pending_futures.pop(task_id, None)
                if worker is not None and engine_name is not None:
                    # Record the target before awaiting anything, so
                    # ``wait_quiesce`` tracks the worker-side cleanup even if a
                    # repeated cancellation interrupts the cleanup below. While
                    # the submit RPC is in flight the tracker must not send the
                    # cancel itself: it could reach the worker first.
                    target = self._worker_cancels.record(
                        task_id,
                        worker.id,
                        engine_name,
                        submit_settled=submit_task is None or submit_task.done(),
                    )
                    # Shielded: a repeated cancel must not skip the RPC.
                    try:
                        await asyncio.shield(
                            cancel_after_submit(
                                submit_task,
                                target,
                                lambda: self._cancel_worker_task(target, task_id),
                                task_id,
                                on_submit_failure=(
                                    self._report_cancelled_submit_failure
                                ),
                            )
                        )
                    except asyncio.CancelledError:
                        pass
                raise
            except RecoveryClockError as exc:
                with self._futures_lock:
                    self._pending_futures.pop(task_id, None)
                manager.on_rollout_rejected()
                return WorkflowContractFailure(message=str(exc))
            except TimeoutError:
                if task_id is not None:
                    with self._futures_lock:
                        self._pending_futures.pop(task_id, None)
                manager.on_rollout_rejected()
                logger.error(f"Rollout timed out after {self.config.request_timeout}s")
                return None
            except Exception as exc:
                if task_id is not None:
                    with self._futures_lock:
                        self._pending_futures.pop(task_id, None)
                manager.on_rollout_rejected()
                logger.error("Workflow execution failed: %s", exc, exc_info=True)
                return None

        if pending_task.arena_stream_dataloader is None:
            return _submit_then_wait

        async def _submit_with_arena_stream_feedback() -> WorkflowTaskResult | None:
            accepted = None
            try:
                result = await _submit_then_wait()
                accepted = (
                    isinstance(result, _RolloutResult) and result.trajectory is not None
                )
                return result
            except Exception:
                accepted = False
                raise
            finally:
                # Cancellation releases a reservation without declaring an
                # unfinished base task rejected. Feedback precedes consumption
                # so a partial batch can immediately replenish its source.
                pending_task.arena_stream_dataloader.complete_arena_rollout(
                    pending_task.task_id, accepted
                )

        return _submit_with_arena_stream_feedback

    def get_capacity(self):
        return self.staleness_manager.get_capacity()

    def submit(
        self,
        data: dict[str, Any],
        workflow: WorkflowLike,
        workflow_kwargs: dict[str, Any] | None = None,
        should_accept_fn: str | None = None,
        task_id: int | None = None,
        is_eval: bool = False,
        group_size: int = 1,
        proxy_addr: str | None = None,
        reward_normalization: bool = False,
        drop_incomplete_group: bool = False,
        min_usable_group_size: int = 1,
        reward_normalization_use_std: bool = True,
        should_accept_kwargs: dict[str, Any] | None = None,
    ) -> int:
        validate_rollout_group_sizes(group_size, min_usable_group_size)

        data, mopd_route = self._extract_mopd_route(
            data, required=self._mopd_routing_enabled and not is_eval
        )
        workflow_str = self._resolve_workflow_str(workflow)
        should_accept_fn = self._resolve_should_accept_fn(
            should_accept_fn, should_accept_kwargs
        )
        if workflow_kwargs is None:
            workflow_kwargs = {}

        if task_id is None:
            task_id = self._task_id_generator.next()
        task_input = _RemoteRolloutTaskInput(
            data=data,
            workflow=workflow_str,
            workflow_kwargs=workflow_kwargs,
            should_accept_fn=should_accept_fn,
            should_accept_kwargs=should_accept_kwargs,
            task_id=task_id,
            mopd_route=mopd_route,
            is_eval=is_eval,
            group_size=group_size,
            min_usable_group_size=min_usable_group_size,
            proxy_addr=proxy_addr,
            reward_normalization=reward_normalization,
            reward_normalization_use_std=reward_normalization_use_std,
            drop_incomplete_group=drop_incomplete_group,
        )

        # Delegate to dispatcher
        self.dispatcher.submit_task_input(task_input)
        return task_id

    def wait(
        self, count: int, timeout: float | None = None, raise_timeout: bool = True
    ) -> list[dict[str, Any] | None]:
        # Delegate to dispatcher and extract trajectories
        results = [
            unwrap_workflow_result(result)
            for result in self.dispatcher.wait_results(count, timeout, raise_timeout)
        ]
        # Log and trace
        if self.config.enable_rollout_tracing:
            logger.info("Rollout results are ready!")

        return [r.trajectory if r is not None else None for r in results]

    def cancel_task(self, task_id: int) -> bool:
        """Cancel a pending or running rollout task by id.

        Used by RollPacker to cancel the loser candidate groups of a round.
        Returns True if the task was tracked and cancellation was requested.
        """
        return self.dispatcher.cancel_task(task_id)

    def wait_quiesce(self, timeout: float = 30.0) -> bool:
        """Wait until all cancelled rollout tasks have finished cleanup.

        Returns ``True`` once the controller holds no in-flight cancellation
        and every worker that received a cancel for one of them reports the
        task as quiescent; ``False`` on timeout. Workers are polled with a
        non-blocking RPC (``wait_quiesce`` with ``timeout=0``) so their engine
        thread is never held by this wait, and a cancel the worker has not
        acknowledged yet is sent again.

        Raises ``RuntimeError`` when the dispatcher recorded a failure
        meanwhile, e.g. the loss of a worker that was running a cancelled
        task: that task is never cleaned up, so its failure is reported here
        instead of a timeout.
        """
        return self._worker_cancels.wait(timeout, before=self.dispatcher.wait_quiesce)

    def wait_for_any_task(
        self,
        task_ids: list[int] | set[int],
        timeout: float | None = None,
        raise_timeout: bool = False,
    ) -> tuple[int, dict[str, Any] | None] | None:
        """Wait for the first completed task among ``task_ids``.

        Returns ``(task_id, trajectory)`` (trajectory is None for rejected
        rollouts) or None on timeout when ``raise_timeout`` is False.
        """
        found = self.dispatcher.wait_for_any_task(
            task_ids, timeout=timeout, raise_timeout=raise_timeout
        )
        if found is None:
            return None
        result = unwrap_workflow_result(found.data)
        trajectory = result.trajectory if result is not None else None
        return found.task_id, trajectory

    @trace_perf("rollout_controller.rollout_batch", category="scheduler")
    def rollout_batch(
        self,
        data: list[dict[str, Any]],
        workflow: WorkflowLike,
        workflow_kwargs: dict[str, Any] | None = None,
        should_accept_fn: str | None = None,
        group_size: int = 1,
        reward_normalization: bool = False,
        drop_incomplete_group: bool = False,
        min_usable_group_size: int = 1,
        reward_normalization_use_std: bool = True,
        should_accept_kwargs: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        perf_tracer.instant(
            "rollout_controller.rollout_batch",
            category="scheduler",
            args={"data": len(data)},
        )
        for item in data:
            self.submit(
                data=item,
                workflow=workflow,
                workflow_kwargs=workflow_kwargs,
                should_accept_fn=should_accept_fn,
                should_accept_kwargs=should_accept_kwargs,
                group_size=group_size,
                min_usable_group_size=min_usable_group_size,
                reward_normalization=reward_normalization,
                reward_normalization_use_std=reward_normalization_use_std,
                drop_incomplete_group=drop_incomplete_group,
            )
        results = self.wait(count=len(data))
        # Return list of trajectories
        return [r for r in results if r is not None]

    @trace_perf("rollout_controller.prepare_batch", category="scheduler")
    def prepare_batch(
        self,
        dataloader: StatefulDataLoader | ArenaStreamDataLoader,
        workflow: WorkflowLike,
        workflow_kwargs: dict[str, Any] | None = None,
        should_accept_fn: str | None = None,
        group_size: int = 1,
        dynamic_bs: bool = False,
        reward_normalization: bool = False,
        drop_incomplete_group: bool = False,
        min_usable_group_size: int = 1,
        reward_normalization_use_std: bool = True,
        should_accept_kwargs: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Prepare a batch with controlled staleness.

        Continuously submits from dataloader and waits for results, ensuring at least
        two batches are pending to maximize overlap.

        See :meth:`~areal.api.engine_api.InferenceEngine.prepare_batch` for parameters.
        """

        validate_rollout_group_sizes(group_size, min_usable_group_size)
        workflow_str = self._resolve_workflow_str(workflow)
        if workflow_kwargs is None:
            workflow_kwargs = {}

        should_accept_fn = self._resolve_should_accept_fn(
            should_accept_fn, should_accept_kwargs
        )
        arena_stream_dataloader = (
            dataloader if isinstance(dataloader, ArenaStreamDataLoader) else None
        )

        def task_input_generator():
            base_items = (
                item for data in cycle_dataloader(dataloader) for item in data
            )
            while True:
                task_id = self._task_id_generator.next()
                item = (
                    arena_stream_dataloader.next_arena_rollout(task_id)
                    if arena_stream_dataloader is not None
                    else next(base_items)
                )
                try:
                    workflow_data, mopd_route = self._extract_mopd_route(
                        item, required=self._mopd_routing_enabled
                    )
                    task = _RemoteRolloutTaskInput(
                        data=workflow_data,
                        workflow=workflow_str,
                        workflow_kwargs=workflow_kwargs,
                        should_accept_fn=should_accept_fn,
                        should_accept_kwargs=should_accept_kwargs,
                        task_id=task_id,
                        mopd_route=mopd_route,
                        group_size=group_size,
                        min_usable_group_size=min_usable_group_size,
                        reward_normalization=reward_normalization,
                        reward_normalization_use_std=reward_normalization_use_std,
                        drop_incomplete_group=drop_incomplete_group,
                        arena_stream_dataloader=arena_stream_dataloader,
                    )
                except BaseException:
                    if arena_stream_dataloader is not None:
                        arena_stream_dataloader.complete_arena_rollout(task_id, None)
                    raise
                yield task

        if not hasattr(self, "data_generator"):
            self.data_generator = task_input_generator()

        # Delegate to dispatcher
        assert dataloader.batch_size is not None
        results = [
            unwrap_workflow_result(result)
            for result in self.dispatcher.active_submit_and_wait(
                self.data_generator,
                batch_size=dataloader.batch_size,
                dynamic_bs=dynamic_bs,
            )
        ]

        # Return list of trajectories
        trajectories = [r.trajectory if r is not None else None for r in results]
        return [t for t in trajectories if t is not None]

    def compute_logp(self, data: list[dict[str, Any]]) -> list[Any]:
        """Compute token log-probabilities for trajectories via remote workers."""
        if len(data) == 0:
            return []

        async def _compute():
            indexed_chunks: list[list[int]] = []
            tasks = []
            n_workers = len(self.workers)
            if n_workers == 0:
                raise RuntimeError("No workers available for compute_logp.")

            for rank, worker in enumerate(self.workers):
                idxs = list(range(rank, len(data), n_workers))
                if not idxs:
                    continue
                chunk = [data[i] for i in idxs]
                indexed_chunks.append(idxs)
                tasks.append(
                    self.scheduler.async_call_engine(
                        worker_id=worker.id,
                        method="compute_logp",
                        engine_name=self._engine_name(rank),
                        data=chunk,
                        http_timeout=self.config.request_timeout,
                    )
                )
            rpc_results = await asyncio.gather(*tasks)
            merged: list[Any] = [None] * len(data)
            for idxs, chunk_result in zip(indexed_chunks, rpc_results):
                if len(chunk_result) != len(idxs):
                    raise RuntimeError(
                        f"compute_logp result length mismatch: got {len(chunk_result)}, expected {len(idxs)}"
                    )
                for out_idx, value in zip(idxs, chunk_result):
                    merged[out_idx] = value
            return merged

        return run_async_task(_compute)

    def clear_batches(self, *targets: Any) -> None:
        """Drain worker input caches after teacher scoring.

        The actor controller owns source-storage cleanup. Send only shard IDs
        here so workers can evict cached inputs even after those sources have
        been deleted, without localizing or refetching the batch. Wait for all
        worker drains before propagating a failure.
        """
        shard_ids = list(dict.fromkeys(flatten_shard_ids(targets)))
        if not shard_ids:
            return

        async def _clear() -> list[Any]:
            return await asyncio.gather(
                *[
                    self.scheduler.async_call_engine(
                        worker_id=worker.id,
                        method="clear_batches",
                        engine_name=self._engine_name(rank),
                        shard_ids=shard_ids,
                        rpc_meta={"broadcast": False},
                        http_timeout=self.config.request_timeout,
                    )
                    for rank, worker in enumerate(self.workers)
                ],
                return_exceptions=True,
            )

        results = run_async_task(_clear)
        for worker, result in zip(self.workers, results, strict=True):
            if isinstance(result, BaseException):
                result.add_note(f"clear_batches failed on worker {worker.id}")
                raise result

    async def agenerate(self, req: ModelRequest) -> ModelResponse:
        """Asynchronously generate a response for the given request.

        This method provides direct access to the inference engine's generation capabilities
        for single requests, bypassing the workflow system.

        Parameters
        ----------
        req : ModelRequest
            The model request containing input data and generation parameters

        Returns
        -------
        ModelResponse
            The generated response from the model
        """
        request_ids = SessionRequestIds.current()
        if request_ids is not None:
            req = req.copy()
            req.metadata["_areal_sglang_session_uuid"] = request_ids.session_uuid
            req.metadata["_areal_sglang_call_index"] = request_ids.next_call_index()

        # Choose worker and delegate
        worker, rank = self._choose_worker()

        # Call agenerate on engine via scheduler
        response = await self.scheduler.async_call_engine(
            worker_id=worker.id,
            method="agenerate",
            engine_name=self._engine_name(rank),
            req=req,
        )
        if request_ids is not None and response is not None:
            worker_finished_at = getattr(response, "sglang_worker_finished_at", None)
            if isinstance(worker_finished_at, (int, float)):
                clock_offset = time.time() - worker_finished_at
                for timing in getattr(response, "sglang_server_timings", ()):
                    rid, duration, worker_received_at = timing[:3]
                    call_index, attempt, backend = (
                        timing[3:] if len(timing) == 6 else (None, None, None)
                    )
                    request_ids.record_server_timing(
                        rid,
                        duration,
                        worker_received_at + clock_offset,
                        call_index=call_index,
                        attempt=attempt,
                        backend=backend,
                    )
        return response

    async def init_weights_update_group(self, meta: WeightUpdateMeta) -> None:
        await self._run_collective_calls(
            self.scheduler.async_call_engine(
                worker_id=worker.id,
                method="init_weights_update_group",
                engine_name=self._engine_name(rank),
                meta=meta,
                xccl_group_ranks=[rank],
            )
            for rank, worker in enumerate(self.workers)
        )

    async def update_weights_from_distributed(
        self, meta: WeightUpdateMeta, param_specs: list[ParamSpec]
    ):
        await self._collective_rpc_async(
            "update_weights_from_distributed", meta=meta, param_specs=param_specs
        )

    async def update_weights_from_disk(self, meta: WeightUpdateMeta):
        meta.clear_checkpoint_after_load = False
        await self._collective_rpc_async("update_weights_from_disk", meta=meta)
        shutil.rmtree(meta.path, ignore_errors=True)

    async def pause_generation(self):
        if (
            getattr(self, "_backend_router", None) is not None
            and self._backend_router.state == "READY"
        ):
            await asyncio.to_thread(self.pause)
        if getattr(self, "_backend_router", None) is not None:
            await asyncio.to_thread(
                self._backend_router.drain, abort_inflight=self.abort_all_requests
            )
        await self._collective_rpc_async("pause_generation")

    def pause_generation_sync(self):
        # SGLang first aborts in-flight requests, then pauses the scheduler;
        # the worker also waits for pause_grace_period before returning.
        # A short RPC timeout retries the same pause while the
        # first call is still running and queues work behind the stalled call.
        if (
            getattr(self, "_backend_router", None) is not None
            and self._backend_router.state == "READY"
        ):
            self.pause()
        if getattr(self, "_backend_router", None) is not None:
            # A fenced sender may still have a request in transport. Keep native
            # admission open until repeated abort-only calls release every lease;
            # native pause would strand a late arrival behind its resume gate.
            self._backend_router.drain(abort_inflight=self.abort_all_requests)
        self._collective_rpc("pause_generation", http_timeout=600.0, max_retries=1)

    async def continue_generation(self):
        await self._collective_rpc_async("continue_generation")

    def set_version(self, version: int) -> None:
        with self._version_lock:
            self._version = version
            self._collective_rpc("set_version", version=version, http_timeout=60.0)
            if self._proxy_started:
                self._proxy_collective_rpc(
                    "set_version", version=version, http_timeout=60.0
                )
            if getattr(self, "_backend_router", None) is not None:
                self._backend_router.set_state(
                    self._backend_router.state, version=version
                )

    def get_version(self) -> int:
        with self._version_lock:
            return self._version

    def pause(self):
        if getattr(self, "_backend_router", None) is not None:
            self._backend_router.set_state("PAUSED")
            for member in self._routing_members:
                member._routing_active = False
                member.dispatcher.pause()
            self._set_routing_senders(True, self._backend_router.control_seq)
            members = self._routing_members
        else:
            self.dispatcher.pause()
            members = [self]
        for member in members:
            if member._proxy_started:
                member._proxy_collective_rpc("pause", http_timeout=60.0)
            member._collective_rpc("pause", http_timeout=60.0)

    def resume(self):
        if getattr(self, "_backend_router", None) is not None:
            self._backend_router.check_health()
        self._collective_rpc("resume", http_timeout=60.0)
        if self._proxy_started:
            self._proxy_collective_rpc("resume", http_timeout=60.0)
        if getattr(self, "_backend_router", None) is not None:
            self._routing_active = True
            self._set_routing_senders(False, self._backend_router.control_seq + 1)
            self._backend_router.set_state("READY")
        self.dispatcher.resume()

    def offload(self, tags: list[str] | None = None):
        self._collective_rpc("offload", tags=tags, http_timeout=120.0)

    def abort_all_requests(self):
        self._collective_rpc("abort_all_requests", http_timeout=60.0)

    def onload(self, tags: list[str] | None = None):
        self._collective_rpc("onload", tags=tags, http_timeout=120.0)

    def export_stats(self) -> dict[str, float]:
        all_raw_stats = self._collective_rpc(method="export_stats", http_timeout=60.0)
        agent_config = self.config.agent
        if (
            self._proxy_started
            and self.proxy_workers
            and agent_config is not None
            and agent_config.prm.enabled
            and any(scorer.enabled for scorer in agent_config.prm.scorers)
        ):
            all_raw_stats += self._proxy_collective_rpc(
                method="export_stats", http_timeout=60.0
            )
        consumed = self.consumed_metrics.export()
        merged = _merge_worker_stats([*all_raw_stats, consumed])
        # Expose batch-aligned denominators and counters, including stream scopes.
        merged.update({k: v for k, v in consumed.items() if k.endswith("_count")})
        return merged

    def config_perf_tracer(self, config: PerfTracerConfig, role: str) -> None:
        async def _call():
            tasks = [
                self.scheduler.async_call_engine(
                    worker_id=worker.id,
                    method="config_perf_tracer",
                    engine_name=self._engine_name(rank),
                    rank=rank,
                    role=role,
                    config=config,
                )
                for rank, worker in enumerate(self.workers)
            ]
            return await asyncio.gather(*tasks)

        run_async_task(_call)

    def save_perf_tracer(self, step: int | None = None, force: bool = False) -> None:
        self._collective_rpc("save_perf_tracer", step=step, force=force)

    @property
    def staleness_manager(self):
        return self._staleness_manager

    @property
    def dispatcher(
        self,
    ) -> BatchTaskDispatcher[_RemoteRolloutTaskInput, WorkflowTaskResult]:
        """Get the task dispatcher, ensuring initialization has been called."""
        if self._dispatcher is None:
            raise RuntimeError(
                "RolloutController.initialize() must be called before scheduling rollouts."
            )
        return self._dispatcher

    @property
    def runner(self):
        """For backward compatibility. The runner is now owned by the dispatcher."""
        return self.dispatcher.runner
