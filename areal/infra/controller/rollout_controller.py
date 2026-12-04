# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import queue
import shutil
import threading
import traceback
from collections import defaultdict
from collections.abc import Callable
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
        self._worker_role: str
        self._gpus_per_server: int = 1

        # Round-robin scheduling
        self._current_worker_idx = 0
        # Reservations cover whole workflows, including time spent in tools.
        self._stream_lock = threading.RLock()
        self._stream_collecting = False
        self._stream_events: queue.Queue[dict[str, Any]] = queue.Queue()
        self._stream_active: dict[int, int] = defaultdict(int)
        self._stream_closed: set[int] = set()
        self._stream_drained: set[int] = set()
        self._stream_task_workers: dict[int, int] = {}
        self._stream_failure: BaseException | None = None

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
        self._stop_worker_monitor: Callable[[], None] | None = None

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
            consume_result=self._consume_rollout_result,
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
            self._stop_worker_monitor = monitor(role, self._dispatcher.fail)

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
        tasks = [
            self.scheduler.async_call_engine(
                worker_id=worker.id,
                method=method,
                engine_name=engine_name_fn(rank),
                *args,
                **kwargs,
            )
            for rank, worker in enumerate(workers)
        ]
        try:
            return await asyncio.gather(*tasks)
        except BaseException as exc:
            if getattr(self, "_backend_router", None) is not None:
                await asyncio.to_thread(self._backend_router.fail, exc)
            raise

    def _choose_worker(self, *, reserve_workflow: bool = False) -> tuple[Worker, int]:
        """Choose a worker for the next request using round-robin scheduling.

        Returns
        -------
        tuple[Worker, int]
            The chosen worker object and its rank
        """
        if not self.workers:
            raise RuntimeError("No workers available to choose from.")
        with self._stream_lock:
            self._check_stream_failure()
            for offset in range(len(self.workers)):
                rank = (self._current_worker_idx + offset) % len(self.workers)
                if rank in self._stream_closed:
                    continue
                self._current_worker_idx = (rank + 1) % len(self.workers)
                if reserve_workflow:
                    self._stream_active[rank] += 1
                return self.workers[rank], rank
        raise RuntimeError("All rollout replicas have closed admission")

    def _check_stream_failure(self) -> None:
        if self._stream_failure is not None:
            raise RuntimeError(
                "Stream rollout replica transition failed"
            ) from self._stream_failure

    def _consume_rollout_result(
        self, result: WorkflowTaskResult | None
    ) -> WorkflowTaskResult | None:
        if isinstance(result, WorkflowContractFailure):
            return result
        consumed = self.consumed_metrics.consume(result)
        with self._stream_lock:
            rank = (
                self._stream_task_workers.pop(result.task_id, None)
                if result is not None
                else None
            )
            if self._stream_collecting and consumed is not None:
                if rank is None:
                    raise RuntimeError(
                        "Consumed rollout has no stream worker reservation"
                    )
                self._stream_events.put(
                    {
                        "task_id": consumed.task_id,
                        "worker_rank": rank,
                        "trajectory": consumed.trajectory,
                    }
                )
        return consumed

    def begin_stream_collection(self) -> None:
        """Observe groups consumed by one prepare_batch without changing filtering."""
        with self._stream_lock:
            if self._backend_router is not None:
                raise ValueError(
                    "Stream training requires backend_routing.enabled=False"
                )
            self._check_stream_failure()
            if self._stream_collecting or self._stream_closed:
                raise RuntimeError(
                    "A stream collection or replica transition is already active"
                )
            if any(self._stream_active.values()):
                raise RuntimeError(
                    "Stream collection must begin before submitting workflows"
                )
            self._stream_events = queue.Queue()
            self._stream_task_workers.clear()
            self._stream_collecting = True

    def get_stream_completed(self, timeout: float = 0.0) -> list[dict[str, Any]]:
        """Return newly consumed accepted groups; timeout is in seconds."""
        if timeout < 0:
            raise ValueError("timeout must be nonnegative")
        with self._stream_lock:
            self._check_stream_failure()
        try:
            first = self._stream_events.get(timeout=timeout)
        except queue.Empty:
            return []
        events = [first]
        while True:
            try:
                events.append(self._stream_events.get_nowait())
            except queue.Empty:
                return events

    def try_drain_stream_replica(self, worker_rank: int, keep_one: bool = True) -> bool:
        """Fence and release one idle replica, preserving the single-server API."""
        return self.try_drain_stream_replicas([worker_rank], keep_one=keep_one)

    def try_drain_stream_replicas(
        self, worker_ranks: list[int], keep_one: bool = True
    ) -> bool:
        """Atomically fence the inference replicas sharing one actor TP replica.

        A failed RPC keeps admission closed and poisons the collection; it must
        never be treated as a successful switch to actor ownership.
        """
        if not worker_ranks or len(set(worker_ranks)) != len(worker_ranks):
            raise ValueError("Stream draining requires distinct nonempty worker ranks")
        ranks = set(worker_ranks)
        with self._stream_lock:
            self._check_stream_failure()
            if not self._stream_collecting:
                raise RuntimeError("No active stream collection")
            if any(
                not isinstance(rank, int) or not 0 <= rank < len(self.workers)
                for rank in ranks
            ):
                raise ValueError("worker_rank is outside rollout workers")
            if ranks <= self._stream_drained:
                return True
            if ranks.intersection(self._stream_closed):
                raise RuntimeError(
                    "Stream replica memory transition is incomplete or partially drained"
                )
            if any(self._stream_active[rank] for rank in ranks):
                return False
            if keep_one and len(self._stream_closed | ranks) >= len(self.workers):
                return False
            self._stream_closed.update(ranks)

        async def _drain(worker_rank: int):
            if self._proxy_started:
                await self.scheduler.async_call_engine(
                    worker_id=self.proxy_workers[worker_rank].id,
                    method="pause",
                    engine_name=self._proxy_engine_name(worker_rank),
                    http_timeout=60.0,
                )
            worker = self.workers[worker_rank]
            for method, kwargs in (
                ("pause", {}),
                ("pause_generation", {}),
                ("offload", {"tags": ["kv_cache", "weights", "cuda_graph"]}),
            ):
                await self.scheduler.async_call_engine(
                    worker_id=worker.id,
                    method=method,
                    engine_name=self._engine_name(worker_rank),
                    http_timeout=600.0,
                    max_retries=1,
                    **kwargs,
                )

        async def _drain_all():
            await asyncio.gather(*(_drain(rank) for rank in sorted(ranks)))

        try:
            run_async_task(_drain_all)
        except BaseException as exc:
            with self._stream_lock:
                self._stream_failure = exc
            raise
        with self._stream_lock:
            self._stream_drained.update(ranks)
        return True

    def finish_stream_draining(self) -> list[int]:
        """Drain remaining replicas once the fixed batch has finished collection.

        Keep admission fenced throughout this final transition. The caller must
        join prepare_batch first so no further replacement workflows are needed.
        """
        with self._stream_lock:
            self._check_stream_failure()
            if not self._stream_collecting:
                raise RuntimeError("No active stream collection")
            if any(self._stream_active.values()):
                raise RuntimeError("Cannot finish draining while workflows are active")
            remaining = sorted(set(range(len(self.workers))) - self._stream_drained)
            if remaining:
                if not self.try_drain_stream_replicas(remaining, keep_one=False):
                    raise RuntimeError(
                        "Rollout admission changed during final draining"
                    )
            if self._stream_drained != set(range(len(self.workers))):
                raise RuntimeError("Not all rollout replicas released GPU memory")
            return sorted(self._stream_drained)

    def end_stream_collection(self) -> None:
        """Stop observation; switched replicas stay fenced until global restore."""
        with self._stream_lock:
            self._stream_collecting = False
            self._stream_task_workers.clear()

    def restore_stream_replicas(self) -> None:
        """Reopen admission after the trainer's ordinary global AWEX restore."""
        with self._stream_lock:
            self._check_stream_failure()
            if self._stream_collecting or any(self._stream_active.values()):
                raise RuntimeError("Cannot restore stream admission during collection")
            self._stream_closed.clear()
            self._stream_drained.clear()

    def stream_topology(self) -> list[dict[str, Any]]:
        """Read actual SGLang process GPU UUIDs without initializing CUDA here."""
        records = self._collective_rpc("get_stream_topology", http_timeout=60.0)
        topology = []
        occupied = set()
        for rank, record in enumerate(records):
            uuids = record["gpu_uuids"]
            if len(uuids) != self._gpus_per_server or len(set(uuids)) != len(uuids):
                raise ValueError(
                    "SGLang topology does not match a whole rollout replica: "
                    f"worker={rank}, expected_gpus={self._gpus_per_server}, "
                    f"record={record!r}"
                )
            devices = {(record["host"], uuid) for uuid in uuids}
            if devices & occupied:
                raise ValueError("Rollout replicas overlap physical GPUs")
            occupied.update(devices)
            topology.append({"worker_rank": rank, **record})
        return topology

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

    def _create_submit_callback(self, pending_task: _RemoteRolloutTaskInput):
        async def _submit_then_wait() -> WorkflowTaskResult | None:
            # NOTE: No need to call `on_rollout_submitted` here.
            # This function will be passed to `BatchTaskDispather` where
            # `on_rollout_submitted` will be called upon dispatching
            task_id = pending_task.task_id
            manager = self.staleness_manager
            rank: int | None = None
            workflow_finished = False

            try:
                # Reserve one whole workflow on the selected physical replica.
                worker, rank = self._choose_worker(reserve_workflow=True)
                with self._stream_lock:
                    if self._stream_collecting:
                        self._stream_task_workers[task_id] = rank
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
                engine_task_id = await self.scheduler.async_call_engine(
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
                    reward_normalization_use_std=pending_task.reward_normalization_use_std,
                    drop_incomplete_group=pending_task.drop_incomplete_group,
                )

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
                workflow_finished = True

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
            finally:
                if rank is not None:
                    with self._stream_lock:
                        self._stream_active[rank] -= 1
                        if (
                            not workflow_finished
                            and self._stream_collecting
                            and self._stream_failure is None
                        ):
                            # A timed-out RPC may still be running remotely. Never
                            # infer safe memory ownership from its local coroutine.
                            self._stream_failure = RuntimeError(
                                f"Workflow {task_id} on replica {rank} has ambiguous completion"
                            )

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
                stream_results=self._stream_collecting,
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
        # Choose worker and delegate
        worker, rank = self._choose_worker()

        # Call agenerate on engine via scheduler
        return await self.scheduler.async_call_engine(
            worker_id=worker.id,
            method="agenerate",
            engine_name=self._engine_name(rank),
            req=req,
        )

    async def init_weights_update_group(self, meta: WeightUpdateMeta) -> None:
        tasks = [
            self.scheduler.async_call_engine(
                worker_id=worker.id,
                method="init_weights_update_group",
                engine_name=self._engine_name(rank),
                meta=meta,
                xccl_group_ranks=[rank],
            )
            for rank, worker in enumerate(self.workers)
        ]
        await asyncio.gather(*tasks)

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
