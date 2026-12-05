# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import concurrent.futures
import sys
import threading
import time
import traceback
from collections.abc import Callable
from contextlib import contextmanager
from threading import Lock
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import aiohttp

from areal.api.cli_args import is_colocation_strategy
from areal.infra.utils.concurrent import get_executor, run_async_task
from areal.infra.utils.http import create_httpx_client
from areal.utils import logging
from areal.utils.network import format_hostport, gethostip

if TYPE_CHECKING:
    from areal.api import ParallelStrategy, TrainEngine
    from areal.api.cli_args import TrainEngineConfig
    from areal.api.io_struct import FinetuneSpec
    from areal.api.scheduler_api import Scheduler, Worker

logger = logging.getLogger("GatewayTrainController")

_MAX_CLEAR_STEP_FAILURES = 2


async def _gather_initialization(*tasks):
    # Sibling forks must finish registering their resources before rollback.
    results = await asyncio.gather(*tasks, return_exceptions=True)
    errors = [result for result in results if isinstance(result, BaseException)]
    if errors:
        raise BaseExceptionGroup("Training worker initialization failed", errors)
    return results


class GatewayTrainController:
    _GUARD_SUFFIX = "-guard"

    def __init__(
        self,
        train_engine: type[TrainEngine] | str,
        config: TrainEngineConfig,
        scheduler: Scheduler,
    ) -> None:
        from areal.api.alloc_mode import ModelAllocation

        self.train_engine = train_engine
        self.scheduler = scheduler
        self.config = config
        self.train_alloc = ModelAllocation.from_str(config.backend)
        self.api_key: str | None = None
        self._gateway_addr: str = ""
        self._router_addr: str = ""
        self._model_addr: str = ""
        self._worker_addrs: list[str] = []
        self._guard_addrs: list[str] = []
        self._forked_services: list[tuple[str, str, int]] = []
        self._service_roles: list[str] = []
        self._role: str = ""
        self._parallel_strategy = self.train_alloc.parallel
        self._own_process_group = False
        self._async_checkpoint_pending = False
        self.rollout: Any | None = None
        self._weight_update_ctrl: Any | None = None
        self._colocate = False
        self._colocate_update_started = False
        self._colocate_transfer_succeeded = False
        self._colocate_update_succeeded = False

        # Version management
        self._version_lock = Lock()
        self._version = 0

        # Shared HTTP client (lazy, per-event-loop)
        self._async_client: Any | None = None
        self._async_client_loop: asyncio.AbstractEventLoop | None = None
        self._pending_clear_shards: dict[str, dict[Any, int]] = {}
        self._clear_shards_lock = Lock()
        self._clear_batches_lock = Lock()

        # Pipelined initialization state
        self._init_future: concurrent.futures.Future | None = None
        self._init_lock = threading.Lock()
        self._workers_ready = threading.Event()
        self._shutdown_requested = threading.Event()

    # -- Initialize --------------------------------------------------------

    def initialize(
        self,
        role: str,
        ft_spec: FinetuneSpec | None = None,
        *,
        wait: bool = False,
        **kwargs: Any,
    ) -> concurrent.futures.Future | None:
        with self._init_lock:
            if self._init_future is not None:
                raise RuntimeError(
                    "initialize() called while a previous initialization is in progress"
                )

            self._role = role
            self._workers_ready.clear()
            self._shutdown_requested.clear()
            future = get_executor("ctrl_init").submit(
                self._guarded_bg_initialize, role, ft_spec, **kwargs
            )
            self._init_future = future

        if is_colocation_strategy(self.config.scheduling_strategy):
            # Colocated train guards fork from the target role's allocation,
            # which the trainer only initializes after this call returns.
            # Blocking here would deadlock; callers must _ensure_initialized()
            # once the target stack is up.
            return future

        ready_timeout = self.config.workers_ready_timeout
        if not self._workers_ready.wait(timeout=ready_timeout):
            raise TimeoutError(f"Worker creation timed out after {ready_timeout}s")
        if future.done():
            future.result()

        if wait:
            self._ensure_initialized()
            return None
        return future

    def _guarded_bg_initialize(self, *args: Any, **kwargs: Any) -> None:
        """Ensure _workers_ready is signaled even if _bg_initialize fails."""
        try:
            self._bg_initialize(*args, **kwargs)
        finally:
            self._workers_ready.set()

    def _bg_initialize(
        self, role: str, ft_spec: FinetuneSpec | None = None, **kwargs: Any
    ) -> None:
        run_async_task(self._async_initialize, role, ft_spec, **kwargs)
        if self._shutdown_requested.is_set():
            return
        logger.info(
            "GatewayTrainController initialized (role=%s, api_key=%s, gateway=%s)",
            role,
            self.api_key,
            self._gateway_addr,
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

    async def _get_async_client(self):
        current_loop = asyncio.get_running_loop()
        if self._async_client is None or self._async_client_loop is not current_loop:
            old = self._async_client
            self._async_client = create_httpx_client(timeout=self.config.setup_timeout)
            self._async_client_loop = current_loop
            if old is not None:
                try:
                    await old.aclose()
                except Exception:
                    pass
        return self._async_client

    async def _async_initialize(
        self,
        role: str,
        ft_spec: FinetuneSpec | None = None,
        **kwargs: Any,
    ) -> None:
        from dataclasses import asdict

        from areal.api.cli_args import SchedulingSpec
        from areal.api.scheduler_api import Job

        cfg = self.config

        world_size = self.train_alloc.parallel.world_size

        try:
            # ==============================================================
            # Step 0: Create world_size guards via scheduler (one per GPU rank)
            # ==============================================================
            # Each guard is allocated a GPU by the scheduler (like TrainController
            # workers). Forked workers inherit the guard's GPU environment.
            if len(cfg.scheduling_spec) != 1:
                raise ValueError(
                    "GatewayTrainController (controller v2) requires exactly "
                    "one scheduling_spec. Legacy 2-spec worker/engine layouts "
                    "are only supported by TrainController (controller v1)."
                )

            guard_spec = SchedulingSpec(**asdict(cfg.scheduling_spec[0]))
            guard_spec.cmd = "python -m areal.v2.training_service.guard"

            guard_role = f"{role}{self._GUARD_SUFFIX}"
            guard_job = Job(
                replicas=world_size,
                tasks=[guard_spec],
                scheduling_strategy=cfg.scheduling_strategy,
                role=guard_role,
            )
            await asyncio.to_thread(self.scheduler.create_workers, job=guard_job)
            self._service_roles.append(guard_role)
            if self._shutdown_requested.is_set():
                return
            guard_workers = await asyncio.to_thread(
                self.scheduler.get_workers,
                role=guard_role,
                timeout=int(self.config.setup_timeout),
            )
            logger.info("Guards ready: %s", [w.id for w in guard_workers])

            self._workers_ready.set()

            if self._shutdown_requested.is_set():
                return

            # ==============================================================
            # Step 1: Allocate master addr/port for NCCL rendezvous
            # ==============================================================
            guard_addr_0 = f"http://{format_hostport(guard_workers[0].ip, int(guard_workers[0].worker_ports[0]))}"
            master_addr = guard_workers[0].ip

            # Persist guard addresses so connect_engine() can allocate
            # ports later (e.g. for the weight-update NCCL group).
            def _guard_addr(worker: Worker) -> str:
                return (
                    f"http://{format_hostport(worker.ip, int(worker.worker_ports[0]))}"
                )

            self._guard_addrs = [_guard_addr(w) for w in guard_workers]

            client = await self._get_async_client()
            resp = await client.post(
                f"{guard_addr_0}/alloc_ports", json={"count": 1}, timeout=30.0
            )
            resp.raise_for_status()
            master_port = resp.json()["ports"][0]

            # ==============================================================
            # Step 1.5: Set NCCL env on each guard so forked workers inherit it
            # ==============================================================

            await self._async_set_guards_env(
                guard_workers,
                _guard_addr,
                world_size=world_size,
                master_addr=master_addr,
                master_port=master_port,
            )

            # ==============================================================
            # Step 2: Fork one train worker per guard
            # ==============================================================
            async def _fork_worker(rank: int) -> str:
                guard = _guard_addr(guard_workers[rank])
                worker_cmd = [
                    sys.executable,
                    "-m",
                    "areal.v2.training_service.worker",
                    "--admin-api-key",
                    cfg.admin_api_key,
                    "--log-level",
                    cfg.log_level,
                ]
                # Colocated guards are created pinned to a single GPU
                # (CUDA_VISIBLE_DEVICES set at guard-fork time by the
                # scheduler); the worker simply inherits it.
                host, port = await self._async_fork_on_guard(
                    guard_addr=guard,
                    role="train-worker",
                    worker_index=rank,
                    raw_cmd=worker_cmd,
                )
                return f"http://{format_hostport(host, port)}"

            self._worker_addrs = list(
                await _gather_initialization(
                    *[_fork_worker(rank) for rank in range(world_size)]
                )
            )
            logger.info("Workers: %s", self._worker_addrs)

            # ==============================================================
            # Step 3: Create engines on all workers (coordinated NCCL init)
            # ==============================================================
            if isinstance(self.train_engine, str):
                engine_class = self.train_engine
            else:
                engine_class = (
                    f"{self.train_engine.__module__}.{self.train_engine.__name__}"
                )
            await _gather_initialization(
                *[
                    self._create_engine_on_worker(
                        worker_addr=addr,
                        engine_class=engine_class,
                        init_args=[],
                        init_kwargs={"config": self.config},
                    )
                    for addr in self._worker_addrs
                ]
            )
            logger.info("Engines created on all workers")

            pg_kwargs = {"parallel_strategy": self._parallel_strategy}
            await _gather_initialization(
                *[
                    self._call_worker_engine_endpoint(
                        addr,
                        "/create_process_group",
                        args=[],
                        kwargs=pg_kwargs,
                        timeout=self.config.setup_timeout,
                    )
                    for addr in self._worker_addrs
                ]
            )

            await _gather_initialization(
                *[
                    self._call_worker_engine_endpoint(
                        addr,
                        "/initialize",
                        args=[],
                        kwargs={
                            "addr": kwargs.get("addr"),
                            "ft_spec": ft_spec,
                        },
                        timeout=self.config.setup_timeout,
                    )
                    for addr in self._worker_addrs
                ]
            )
            logger.info("Engines initialized on all workers")

            if self._shutdown_requested.is_set():
                return

            # ==============================================================
            # Step 4: Fork Router on guard 0
            # ==============================================================
            router_cmd = [
                sys.executable,
                "-m",
                "areal.v2.training_service.router",
                "--admin-api-key",
                cfg.admin_api_key,
                "--log-level",
                cfg.log_level,
            ]
            router_host, router_port = await self._async_fork_on_guard(
                guard_addr=guard_addr_0,
                role="router",
                worker_index=0,
                raw_cmd=router_cmd,
            )
            self._router_addr = f"http://{format_hostport(router_host, router_port)}"
            logger.info("Router: %s", self._router_addr)

            if self._shutdown_requested.is_set():
                return

            # ==============================================================
            # Step 5: Fork Data Proxy on a guard
            # ==============================================================
            data_proxy_cmd = [
                sys.executable,
                "-m",
                "areal.v2.training_service.data_proxy",
                "--worker-addrs",
                ",".join(self._worker_addrs),
                "--request-timeout",
                str(cfg.request_timeout),
                "--admin-api-key",
                cfg.admin_api_key,
                "--log-level",
                cfg.log_level,
            ]
            dp_host, dp_port = await self._async_fork_on_guard(
                guard_addr=guard_addr_0,
                role="data-proxy",
                worker_index=0,
                raw_cmd=data_proxy_cmd,
            )
            self._model_addr = f"http://{format_hostport(dp_host, dp_port)}"
            logger.info("Model endpoint: %s", self._model_addr)

            if self._shutdown_requested.is_set():
                return

            # ==============================================================
            # Step 6: Fork Gateway on guard 0
            # ==============================================================
            gw_cmd = [
                sys.executable,
                "-m",
                "areal.v2.training_service.gateway",
                "--admin-api-key",
                cfg.admin_api_key,
                "--router-addr",
                self._router_addr,
                "--forward-timeout",
                str(cfg.request_timeout),
                "--log-level",
                cfg.log_level,
            ]
            gw_host, gw_port = await self._async_fork_on_guard(
                guard_addr=guard_addr_0,
                role="gateway",
                worker_index=0,
                raw_cmd=gw_cmd,
            )
            self._gateway_addr = f"http://{format_hostport(gw_host, gw_port)}"
            logger.info("Gateway: %s", self._gateway_addr)

            # ==============================================================
            # Step 7: Register data proxy with API key in router
            # ==============================================================
            self.api_key = f"ak-{role}-{uuid4().hex[:12]}"
            await self._register_in_router(
                self._router_addr, self._model_addr, self.api_key
            )
            logger.info("Model registered with api_key=%s", self.api_key)
        except BaseException:
            logger.error(
                "GatewayTrainController initialization failed, rolling back",
                exc_info=True,
            )
            if not self._shutdown_requested.is_set():
                self._cleanup_runtime_state()
            raise
        finally:
            if self._shutdown_requested.is_set():
                self._cleanup_runtime_state()

    # -- Engine creation ---------------------------------------------------

    async def _async_set_guards_env(
        self,
        guard_workers: list[Worker],
        guard_addr_fn: Any,
        *,
        world_size: int,
        master_addr: str,
        master_port: int,
    ) -> None:
        client = await self._get_async_client()

        async def _set_env(rank: int) -> None:
            addr = guard_addr_fn(guard_workers[rank])
            env = {
                "RANK": str(rank),
                "LOCAL_RANK": "0",
                "WORLD_SIZE": str(world_size),
                "MASTER_ADDR": master_addr,
                "MASTER_PORT": str(master_port),
            }
            resp = await client.post(f"{addr}/set_env", json={"env": env}, timeout=30.0)
            resp.raise_for_status()

        await _gather_initialization(
            *[_set_env(rank) for rank in range(len(guard_workers))]
        )
        logger.info("NCCL env set on %d guards", len(guard_workers))

    async def _create_engine_on_worker(
        self,
        worker_addr: str,
        engine_class: str,
        init_args: list[Any],
        init_kwargs: dict[str, Any],
    ) -> None:
        from areal.infra.rpc.serialization import serialize_value

        payload = {
            "engine_class": engine_class,
            "init_args": serialize_value(init_args),
            "init_kwargs": serialize_value(init_kwargs),
        }
        client = await self._get_async_client()
        resp = await client.post(
            f"{worker_addr}/create_engine",
            json=payload,
            timeout=self.config.setup_timeout,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"Engine creation failed on {worker_addr}: {resp.text}")

    async def _call_worker_engine_endpoint(
        self,
        worker_addr: str,
        path: str,
        *,
        args: list[Any] | None = None,
        kwargs: dict[str, Any] | None = None,
        timeout: float,
    ) -> Any:
        from areal.infra.rpc.serialization import deserialize_value, serialize_value

        payload = {
            "args": serialize_value(args or []),
            "kwargs": serialize_value(kwargs or {}),
        }
        client = await self._get_async_client()
        resp = await client.post(f"{worker_addr}{path}", json=payload, timeout=timeout)
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Worker endpoint call failed on {worker_addr}{path}: {resp.text}"
            )
        data = resp.json()
        return deserialize_value(data.get("result"))

    # -- Router registration -----------------------------------------------

    async def _register_in_router(
        self, router_addr: str, model_addr: str, api_key: str
    ) -> None:
        client = await self._get_async_client()
        resp = await client.post(
            f"{router_addr}/register",
            json={
                "model_addr": model_addr,
                "api_key": api_key,
                "name": self._role,
            },
            headers={"Authorization": f"Bearer {self.config.admin_api_key}"},
            timeout=10.0,
        )
        resp.raise_for_status()

    # -- Guard fork helpers ------------------------------------------------

    def _fork_on_guard(
        self,
        guard_addr: str,
        role: str,
        worker_index: int,
        raw_cmd: list[str],
        env: dict[str, str] | None = None,
        health_path: str = "/health",
    ) -> tuple[str, int]:
        import requests

        resp = requests.post(
            f"{guard_addr}/alloc_ports",
            json={"count": 1, "role": role, "worker_index": worker_index},
            timeout=30,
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
        }
        if env:
            fork_payload["env"] = env

        try:
            resp = requests.post(f"{guard_addr}/fork", json=fork_payload, timeout=30)
            resp.raise_for_status()
            self._forked_services.append((guard_addr, role, worker_index))
            addr = f"http://{format_hostport(host, port)}"
            self._wait_for_service(f"{addr}{health_path}", role)
        except BaseException:
            for endpoint in ("kill_forked_worker", "release_ports"):
                try:
                    requests.post(
                        f"{guard_addr}/{endpoint}",
                        json={"role": role, "worker_index": worker_index},
                        timeout=10,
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
        env: dict[str, str] | None = None,
        health_path: str = "/health",
    ) -> tuple[str, int]:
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
        }
        if env:
            fork_payload["env"] = env

        try:
            resp = await client.post(
                f"{guard_addr}/fork", json=fork_payload, timeout=30.0
            )
            resp.raise_for_status()
            self._forked_services.append((guard_addr, role, worker_index))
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
        import requests

        try:
            resp = requests.post(
                f"{guard_addr}/kill_forked_worker",
                json={"role": role, "worker_index": worker_index},
                timeout=10,
            )
            if resp.status_code == 200:
                logger.info("Killed forked service %s/%d", role, worker_index)
            else:
                logger.warning(
                    "Failed to kill %s/%d: %s", role, worker_index, resp.text
                )
        except Exception as exc:
            logger.error("Error killing %s/%d: %s", role, worker_index, exc)

    # -- Health checks -----------------------------------------------------

    def _wait_for_service(
        self, url: str, name: str, timeout: float | None = None
    ) -> None:
        import requests as _requests

        timeout = timeout or self.config.setup_timeout
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                resp = _requests.get(url, timeout=2)
                if resp.status_code == 200:
                    logger.info("%s is ready at %s", name, url)
                    return
            except _requests.RequestException:
                pass
            time.sleep(0.1)
        raise TimeoutError(f"{name} not healthy at {url} within {timeout}s")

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
            except Exception:
                pass
            await asyncio.sleep(0.1)
        raise TimeoutError(f"{name} not healthy at {url} within {timeout}s")

    # -- Gateway HTTP helpers (duck-type TrainController interface) ---------

    def _gateway_post(self, path: str, payload: Any = None) -> Any:
        import requests

        self._ensure_initialized()
        url = f"{self._gateway_addr}{path}"
        resp = requests.post(
            url,
            json=payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.config.request_timeout,
        )
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Gateway {path} returned {resp.status_code}: {resp.text}"
            )
        return resp.json()

    def _gateway_get(self, path: str) -> Any:
        import requests

        self._ensure_initialized()
        url = f"{self._gateway_addr}{path}"
        resp = requests.get(
            url,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.config.request_timeout,
        )
        if resp.status_code >= 400:
            raise RuntimeError(
                f"Gateway {path} returned {resp.status_code}: {resp.text}"
            )
        return resp.json()

    def _gateway_post_result(self, path: str, payload: Any = None) -> Any:
        from areal.infra.rpc.serialization import deserialize_value

        data = self._gateway_post(path, payload)
        if not isinstance(data, dict) or "result" not in data:
            raise RuntimeError(f"Gateway {path} response missing 'result': {data!r}")
        return deserialize_value(data["result"])

    def _gateway_get_result(self, path: str) -> Any:
        from areal.infra.rpc.serialization import deserialize_value

        data = self._gateway_get(path)
        if not isinstance(data, dict) or "result" not in data:
            raise RuntimeError(f"Gateway {path} response missing 'result': {data!r}")
        return deserialize_value(data["result"])

    # -- TrainController duck-type interface --------------------------------

    @staticmethod
    def _require_list_batch(input_: Any, method_name: str) -> list[dict[str, Any]]:
        if not isinstance(input_, list):
            raise TypeError(
                f"{method_name} expects `input_` as list[dict[str, Any]] for training-service dispatch; "
                f"got {type(input_).__name__}."
            )
        return input_

    def train_batch(
        self,
        input_: list[dict[str, Any]] | None = None,
        loss_fn: Any = None,
        loss_weight_fn: Any = None,
    ) -> Any:
        from areal.infra.rpc.serialization import serialize_value

        if input_ is None:
            raise TypeError("train_batch expects non-None list[dict[str, Any]] input.")
        batch = self._require_list_batch(input_, "train_batch")

        payload = {
            "args": serialize_value([batch]),
            "kwargs": serialize_value(
                {"loss_fn": loss_fn, "loss_weight_fn": loss_weight_fn}
            ),
        }
        return self._gateway_post_result("/train_batch", payload)

    def forward_batch(
        self, input_: list[dict[str, Any]] | None = None, **kwargs: Any
    ) -> Any:
        from areal.infra.rpc.serialization import serialize_value

        if input_ is None:
            raise TypeError(
                "forward_batch expects non-None list[dict[str, Any]] input."
            )
        batch = self._require_list_batch(input_, "forward_batch")

        payload = {
            "args": serialize_value([batch]),
            "kwargs": serialize_value(kwargs),
        }
        return self._gateway_post_result("/forward_batch", payload)

    def eval_batch(
        self,
        input_: list[dict[str, Any]] | None = None,
        loss_fn: Any = None,
        loss_weight_fn: Any = None,
    ) -> Any:
        from areal.infra.rpc.serialization import serialize_value

        if input_ is None:
            raise TypeError("eval_batch expects non-None list[dict[str, Any]] input.")
        batch = self._require_list_batch(input_, "eval_batch")

        payload = {
            "args": serialize_value([batch]),
            "kwargs": serialize_value(
                {"loss_fn": loss_fn, "loss_weight_fn": loss_weight_fn}
            ),
        }
        return self._gateway_post_result("/eval_batch", payload)

    def train(self, mode: bool = True) -> GatewayTrainController:
        from areal.infra.rpc.serialization import serialize_value

        self._gateway_post(
            "/train",
            {
                "args": serialize_value([mode]),
                "kwargs": serialize_value({}),
            },
        )
        return self

    def eval(self) -> GatewayTrainController:
        self._gateway_post("/eval")
        return self

    def set_version(self, version: int) -> None:
        from areal.infra.rpc.serialization import serialize_value

        with self._version_lock:
            self._version = version

        self._gateway_post(
            "/set_version",
            {
                "args": serialize_value([version]),
                "kwargs": serialize_value({}),
            },
        )

    def get_version(self) -> int:
        with self._version_lock:
            return self._version

    def save(self, meta: Any) -> None:
        from areal.infra.rpc.serialization import serialize_value

        if (
            meta.weight_format == "dcp"
            and self.config.backend.split(":", 1)[0] == "megatron"
            and self.config.megatron.async_save
        ):
            # A failed response may still have scheduled saves on some ranks.
            self._async_checkpoint_pending = True
        self._gateway_post(
            "/save",
            {
                "args": serialize_value([meta]),
                "kwargs": serialize_value({}),
            },
        )

    def load(self, meta: Any) -> None:
        from areal.infra.rpc.serialization import serialize_value

        self._gateway_post(
            "/load",
            {
                "args": serialize_value([meta]),
                "kwargs": serialize_value({}),
            },
        )

    def init_weight_residency_adapter(self) -> None:
        """Enable explicit Megatron memory residency without weight publication."""
        self._ensure_initialized()

        async def initialize():
            await asyncio.gather(
                *[
                    self._call_worker_engine_endpoint(
                        addr,
                        "/init_weight_residency_adapter",
                        timeout=self.config.request_timeout,
                    )
                    for addr in self._worker_addrs
                ]
            )

        run_async_task(initialize)

    def offload(self) -> None:
        self._gateway_post("/offload")

    def onload(self) -> None:
        self._gateway_post("/onload")

    def step_lr_scheduler(self) -> None:
        self._gateway_post("/step_lr_scheduler")

    def optimizer_zero_grad(self) -> None:
        self._gateway_post("/optimizer_zero_grad")

    def optimizer_step(self) -> Any:
        return self._gateway_post_result("/optimizer_step")

    def export_stats(self) -> dict[str, Any]:
        from areal.utils import stats_tracker

        stats = stats_tracker.export_all()
        stats.update(self._gateway_get_result("/export_stats"))
        return stats

    def get_device_stats(self) -> Any:
        from areal.infra.rpc.serialization import serialize_value

        payload = {
            "args": serialize_value([]),
            "kwargs": serialize_value({}),
        }
        return self._gateway_post_result("/get_device_stats", payload)

    def config_perf_tracer(self, config: Any, role: str) -> None:
        self._ensure_initialized()

        async def _call() -> None:
            tasks = [
                self._call_worker_engine_endpoint(
                    addr,
                    "/config_perf_tracer",
                    args=[],
                    kwargs={"config": config, "rank": rank, "role": role},
                    timeout=self.config.request_timeout,
                )
                for rank, addr in enumerate(self._worker_addrs)
            ]
            await asyncio.gather(*tasks)

        run_async_task(_call)

    def save_perf_tracer(self, step: int | None = None, force: bool = False) -> None:
        from areal.infra.rpc.serialization import serialize_value

        payload = {
            "args": serialize_value([]),
            "kwargs": serialize_value({"step": step, "force": force}),
        }
        self._gateway_post("/save_perf_tracer", payload)

    def clear_batches(self, *targets: Any) -> None:
        """Clear worker buffers and retry failed storage deletes across one step."""
        with self._clear_batches_lock:
            self._clear_batches_locked(*targets)

    def _clear_batches_locked(self, *targets: Any) -> None:
        from areal.infra.rpc.rtensor import RTensor
        from areal.infra.rpc.serialization import serialize_value

        # Step 1: HTTP DELETE to storage nodes to evict _storage entries
        # (mirrors TrainController._async_clear_batches)
        shards_by_node = RTensor.collect_shards(targets)
        with self._clear_shards_lock:
            for addr, sids in shards_by_node.items():
                pending = self._pending_clear_shards.setdefault(addr, {})
                for sid in sids:
                    pending.setdefault(sid, 0)
            clear_requests = [
                (addr, list(pending))
                for addr, pending in self._pending_clear_shards.items()
                if pending
            ]
        exhausted: dict[str, list[Any]] = {}
        if clear_requests:

            async def _clear_storage():
                results = await asyncio.gather(
                    *[RTensor.clear_node(addr, sids) for addr, sids in clear_requests],
                    return_exceptions=True,
                )
                fatal_error = next(
                    (
                        result
                        for result in results
                        if isinstance(result, BaseException)
                        and not isinstance(result, Exception)
                    ),
                    None,
                )
                if fatal_error is not None:
                    raise fatal_error

                for (addr, sids), result in zip(clear_requests, results, strict=True):
                    if isinstance(result, Exception):
                        with self._clear_shards_lock:
                            pending = self._pending_clear_shards.get(addr, {})
                            exhausted_sids = []
                            for sid in sids:
                                if sid not in pending:
                                    continue
                                failures = min(
                                    pending[sid] + 1, _MAX_CLEAR_STEP_FAILURES
                                )
                                pending[sid] = failures
                                if failures >= _MAX_CLEAR_STEP_FAILURES:
                                    exhausted_sids.append(sid)
                            pending_count = sum(
                                failures < _MAX_CLEAR_STEP_FAILURES
                                for failures in pending.values()
                            )
                        if exhausted_sids:
                            exhausted[addr] = exhausted_sids
                        logger.warning(
                            "Failed to clear %d RTensor shards on storage node "
                            "%s: %s: %s (%d pending, %d retries exhausted)",
                            len(sids),
                            addr,
                            type(result).__name__,
                            result,
                            pending_count,
                            len(exhausted_sids),
                        )
                        continue
                    with self._clear_shards_lock:
                        pending = self._pending_clear_shards.get(addr)
                        if pending is not None:
                            for sid in sids:
                                pending.pop(sid, None)
                            if not pending:
                                self._pending_clear_shards.pop(addr, None)
                    if isinstance(result, dict):
                        logger.debug(
                            "Cleared RTensor shards on storage node %s "
                            "(requested=%d, cleared=%s, remaining_tensors=%s, "
                            "remaining_bytes=%s)",
                            addr,
                            len(sids),
                            result.get("cleared_count", "unknown"),
                            result.get("num_tensors", "unknown"),
                            result.get("total_bytes", "unknown"),
                        )

            run_async_task(_clear_storage)

        # Step 2: Drain _fetch_buffer on workers via engine.clear_batches(shard_ids)
        shard_ids = [sid for _, sids in clear_requests for sid in sids]
        if not shard_ids:
            return
        payload = {
            "args": serialize_value([shard_ids]),
            "kwargs": serialize_value({}),
        }
        self._gateway_post("/clear_batches", payload)

        # Keep retry exhaustion pending until every worker has accepted the
        # buffer drain. A gateway failure then leaves enough state for the next
        # call to retry or report the remote storage leak.
        with self._clear_shards_lock:
            for addr, sids in exhausted.items():
                pending = self._pending_clear_shards.get(addr)
                if pending is None:
                    continue
                for sid in sids:
                    pending.pop(sid, None)
                if not pending:
                    self._pending_clear_shards.pop(addr, None)

        if exhausted:
            summary = ", ".join(
                f"{addr}: {len(sids)}" for addr, sids in sorted(exhausted.items())
            )
            raise RuntimeError(
                "RTensor storage cleanup failed across two clear_batches calls "
                f"({summary})"
            )

    def current_data_parallel_head(self) -> int:
        return 0

    @property
    def context_and_model_parallel_group(self):
        return self.cpu_group

    @property
    def parallel_strategy(self):
        return self._parallel_strategy

    @property
    def data_parallel_world_size(self) -> int:
        return 1

    @property
    def data_parallel_rank(self) -> int:
        return 0

    # -- Properties (duck-type compat) -------------------------------------

    @property
    def cpu_group(self):
        return None

    @property
    def train_worker_urls(self) -> list[str]:
        return list(self._worker_addrs)

    def enable_colocation(self) -> None:
        """Enable the actor/rollout shared-memory lifecycle before connect."""
        self._colocate = True

    # -- RL parity methods (connect_engine / update_weights / batch) --------

    def connect_engine(self, rollout: Any, meta: Any) -> None:
        self._ensure_initialized()

        from areal.v2.inference_service.controller.controller import (
            RolloutControllerV2,
        )
        from areal.v2.weight_update.controller.config import (
            WeightUpdateControllerConfig,
        )
        from areal.v2.weight_update.controller.controller import (
            WeightUpdateController,
        )

        if not isinstance(rollout, RolloutControllerV2):
            raise TypeError(
                f"GatewayTrainController requires RolloutControllerV2, "
                f"got {type(rollout).__name__}. "
                f"Ensure _version='v2' is set on InferenceEngineConfig."
            )

        self.rollout = rollout

        if meta.type not in ("awex", "disk"):
            raise ValueError(
                f"GatewayTrainController supports 'awex' or 'disk' weight "
                f"updates, got '{meta.type}'"
            )

        ctrl = WeightUpdateController(
            WeightUpdateControllerConfig(
                # Bind gateway to this node's outbound IP so cross-host
                # train/inf workers can reach the kv_store_url the gateway
                # publishes. Default "127.0.0.1" only works single-machine.
                host=gethostip(),
                admin_api_key=self.config.admin_api_key,
                log_level=self.config.log_level,
                request_timeout=self.config.request_timeout,
                init_timeout_s=self.config.request_timeout,
                update_timeout_s=self.config.request_timeout,
            )
        )
        ctrl.initialize()

        inference_urls: list[str] = rollout.inference_worker_urls
        pair_name = f"{self._role}-rollout"

        if meta.type == "awex":
            colocate = getattr(meta, "colocate", False)
            self._colocate = colocate
            if colocate and len(self._worker_addrs) % max(1, len(inference_urls)):
                raise ValueError(
                    "awex colocate requires inference servers to evenly cover "
                    f"the train GPUs, got train={len(self._worker_addrs)} "
                    f"workers vs inference={len(inference_urls)} servers"
                )
            nccl_master_addr = ""
            nccl_master_port = 0
            if not colocate:
                import requests

                # AWEX rank 0 belongs to the first inference instance.
                resp = requests.post(
                    f"{rollout.inference_guard_addrs[0]}/alloc_ports",
                    json={"count": 1},
                    timeout=30,
                )
                resp.raise_for_status()
                port_data = resp.json()
                nccl_master_addr = port_data["host"]
                nccl_master_port = port_data["ports"][0]
            ctrl.connect(
                pair_name=pair_name,
                train_worker_urls=self._worker_addrs,
                inference_worker_urls=inference_urls,
                mode="awex",
                colocate=colocate,
                nccl_master_addr=nccl_master_addr,
                nccl_master_port=nccl_master_port,
            )
        else:  # disk
            ctrl.connect(
                pair_name=pair_name,
                train_worker_urls=self._worker_addrs,
                inference_worker_urls=inference_urls,
                mode="disk",
                save_path=meta.path or "",
                use_lora=meta.use_lora,
                lora_name=meta.lora_name,
                lora_keep_versions=meta.lora_keep_versions,
            )
        self._weight_update_ctrl = ctrl
        logger.info(
            "WeightUpdateController connected (pair=%s, train=%d, inf=%d)",
            pair_name,
            len(self._worker_addrs),
            len(inference_urls),
        )

    def _broadcast_awex_memory_op(self, op: str, tags: list[str]) -> None:
        import requests

        def _post(addr: str) -> None:
            url = f"{addr}/awex/{op}"
            resp = requests.post(
                url,
                json={"tags": tags},
                timeout=self.config.request_timeout,
            )
            if resp.status_code != 200:
                raise RuntimeError(
                    f"AWEX memory operation failed on {url}: "
                    f"HTTP {resp.status_code}: {resp.text}"
                )

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, len(self._worker_addrs))
        ) as executor:
            futures = [executor.submit(_post, addr) for addr in self._worker_addrs]
            for future in concurrent.futures.as_completed(futures):
                future.result()

    def enter_train_phase(
        self, *, before_actor_onload: Callable[[], None] | None = None
    ) -> None:
        if not self._colocate:
            return
        assert self.rollout is not None
        self._colocate_update_started = False
        self._colocate_transfer_succeeded = False
        self._colocate_update_succeeded = False
        workflow_paused = False
        generation_paused = False
        released_tags: list[str] = []
        train_memory_resumed = False
        auxiliary_in_progress = False
        try:
            logger.info("[train-phase] enter: pausing rollout")
            self.rollout.pause()
            workflow_paused = True
            generation_paused = True
            self.rollout.pause_generation_sync()
            logger.info("[train-phase] enter: rollout drained; offloading kv_cache")
            released_tags.append("kv_cache")
            self.rollout.offload(tags=["kv_cache"])
            logger.info("[train-phase] enter: offloading inference cuda_graph")
            released_tags.append("cuda_graph")
            self.rollout.offload(tags=["cuda_graph"])
            logger.info("[train-phase] enter: offloading inference weights")
            released_tags.append("weights")
            self.rollout.offload(tags=["weights"])
            if before_actor_onload is not None:
                auxiliary_in_progress = True
                before_actor_onload()
                auxiliary_in_progress = False
            logger.info(
                "[train-phase] enter: resuming train memory (weights+optimizer)"
            )
            train_memory_resumed = True
            self._broadcast_awex_memory_op("resume_memory", ["weights", "optimizer"])
            logger.info("[train-phase] enter complete: GPUs handed to training")
        except Exception as phase_error:
            if auxiliary_in_progress:
                logger.error(
                    "[train-phase] auxiliary scoring failed; keeping rollout paused "
                    "because auxiliary model memory may still be resident"
                )
                raise
            release_train_steps: list[tuple[str, Any]] = []
            if train_memory_resumed:
                release_train_steps.append(
                    (
                        "release train memory",
                        lambda: self._broadcast_awex_memory_op(
                            "release_memory", ["weights", "optimizer"]
                        ),
                    )
                )
            restore_inference_steps: list[tuple[str, Any]] = []
            for tag in reversed(released_tags):
                restore_inference_steps.append(
                    (
                        f"restore inference {tag}",
                        lambda tag=tag: self.rollout.onload(tags=[tag]),
                    )
                )
            try:
                self._run_phase_cleanup(release_train_steps)
                self._run_phase_cleanup(restore_inference_steps)
                if generation_paused:
                    self.rollout.continue_generation()
                if workflow_paused:
                    self.rollout.resume()
            except Exception as cleanup_error:
                raise ExceptionGroup(
                    "Failed to enter and roll back the colocated train phase",
                    [phase_error, cleanup_error],
                ) from phase_error
            raise

    def exit_train_phase(
        self, *, resume_rollout: bool = True, resume_generation: bool = True
    ) -> None:
        if not self._colocate:
            return
        assert self.rollout is not None
        release_train_steps: list[tuple[str, Any]] = [
            (
                "release train memory",
                lambda: self._broadcast_awex_memory_op(
                    "release_memory", ["weights", "optimizer"]
                ),
            )
        ]
        if self._colocate_update_started and not self._colocate_update_succeeded:
            logger.error(
                "[train-phase] weight update failed after starting; keeping "
                "generation paused because inference weight residency is uncertain"
            )
            self._run_phase_cleanup(release_train_steps)
            return

        # Before update starts (for example, checkpoint load failure), weights
        # are still released and need explicit restoration. A successful
        # transfer restores weights inside the inference adapter.
        self._run_phase_cleanup(release_train_steps)
        restore_inference_steps: list[tuple[str, Any]] = []
        if not self._colocate_update_started:
            restore_inference_steps.append(
                (
                    "restore inference weights",
                    lambda: self.rollout.onload(tags=["weights"]),
                )
            )
        restore_inference_steps.extend(
            [
                (
                    "restore inference cuda_graph",
                    lambda: self.rollout.onload(tags=["cuda_graph"]),
                ),
                (
                    "restore inference kv_cache",
                    lambda: self.rollout.onload(tags=["kv_cache"]),
                ),
            ]
        )
        self._run_phase_cleanup(restore_inference_steps)
        if resume_generation:
            self.rollout.continue_generation()
        if resume_rollout:
            self.rollout.resume()
        logger.info("[train-phase] exit complete: resume_rollout=%s", resume_rollout)

    @staticmethod
    def _run_phase_cleanup(steps: list[tuple[str, Any]]) -> None:
        errors: list[Exception] = []
        for description, action in steps:
            try:
                action()
            except Exception as exc:
                logger.exception("[train-phase] cleanup failed: %s", description)
                errors.append(exc)
        if errors:
            raise ExceptionGroup("Colocated train-phase cleanup failed", errors)

    @contextmanager
    def train_phase(
        self,
        *,
        before_actor_onload: Callable[[], None] | None = None,
        resume_rollout: bool = True,
    ):
        """Run a train phase; update_weights() must be called inside the phase.

        Under colocation, before_actor_onload runs with rollout and actor memory
        released. If it fails, rollout stays paused until caller teardown because
        auxiliary residency is unknown. Separation does not invoke the callback.
        """
        self.enter_train_phase(before_actor_onload=before_actor_onload)
        try:
            yield
        except Exception as phase_error:
            try:
                self.exit_train_phase(resume_rollout=False, resume_generation=False)
            except Exception as cleanup_error:
                raise ExceptionGroup(
                    "Colocated train phase and cleanup both failed",
                    [phase_error, cleanup_error],
                ) from phase_error
            raise
        else:
            self.exit_train_phase(resume_rollout=resume_rollout)

    def release_train_memory_for_colocate(self) -> None:
        if not self._colocate:
            return
        self._ensure_initialized()
        # Rollout guards already exist (the actor forks from them), but request
        # serving has not started yet. Free actor memory so SGLang can finish
        # model initialization on the shared GPUs.
        logger.info(
            "[train-phase] initial release: freeing train memory on %d workers "
            "before SGLang model initialization",
            len(self._worker_addrs),
        )
        self._broadcast_awex_memory_op("release_memory", ["weights", "optimizer"])
        logger.info("[train-phase] initial release complete")

    def update_weights(self, meta: Any) -> None:
        if self._weight_update_ctrl is None or self.rollout is None:
            raise RuntimeError(
                "connect_engine() must be called before update_weights()"
            )
        self.rollout.pause_generation()
        assert meta.version is not None and meta.version > 0, (
            f"meta.version must be a positive integer, got {meta.version}"
        )
        if self._colocate:
            self._colocate_update_started = True
        result = self._weight_update_ctrl.update_weights(version=meta.version)
        if result.status != "ok":
            raise RuntimeError(
                f"Weight update v{meta.version} failed: {result.error or result.status}"
            )
        if self._colocate:
            self._colocate_transfer_succeeded = True
        if not self._colocate:
            # Publish policy metadata before unblocking requests on new weights.
            # Colocation publishes through the surrounding train phase, which
            # must also restore inference memory before generation can resume.
            try:
                self.rollout.set_version(meta.version)
            finally:
                self.rollout.continue_generation()
        logger.info(
            "Weight update v%d completed (%s, %.0fms)",
            meta.version,
            result.status,
            result.duration_ms,
        )

    def mark_colocate_update_committed(self) -> None:
        """Allow generation only after transfer and version metadata both commit."""
        if not self._colocate:
            return
        if not self._colocate_update_started:
            raise RuntimeError("Cannot commit a colocate update before it starts")
        if not self._colocate_transfer_succeeded:
            raise RuntimeError(
                "Cannot commit a colocate update before transfer succeeds"
            )
        self._colocate_update_succeeded = True

    def prepare_batch(
        self,
        dataloader: Any,
        workflow: Any,
        workflow_kwargs: dict[str, Any],
        should_accept_fn: str | None = None,
        group_size: int = 1,
        dynamic_bs: bool = False,
        reward_normalization: bool = False,
        drop_incomplete_group: bool = False,
        min_usable_group_size: int = 1,
        should_accept_kwargs: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if self.rollout is None:
            raise RuntimeError("connect_engine() must be called before prepare_batch()")
        return self.rollout.prepare_batch(
            dataloader=dataloader,
            workflow=workflow,
            workflow_kwargs=workflow_kwargs,
            should_accept_fn=should_accept_fn,
            should_accept_kwargs=should_accept_kwargs,
            group_size=group_size,
            dynamic_bs=dynamic_bs,
            reward_normalization=reward_normalization,
            drop_incomplete_group=drop_incomplete_group,
            min_usable_group_size=min_usable_group_size,
        )

    def rollout_batch(
        self,
        data: list[dict[str, Any]],
        workflow: Any,
        workflow_kwargs: dict[str, Any],
        should_accept_fn: str | None = None,
        group_size: int = 1,
        reward_normalization: bool = False,
        drop_incomplete_group: bool = False,
        min_usable_group_size: int = 1,
        should_accept_kwargs: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if self.rollout is None:
            raise RuntimeError("connect_engine() must be called before rollout_batch()")
        return self.rollout.rollout_batch(
            data=data,
            workflow=workflow,
            workflow_kwargs=workflow_kwargs,
            should_accept_fn=should_accept_fn,
            should_accept_kwargs=should_accept_kwargs,
            group_size=group_size,
            reward_normalization=reward_normalization,
            drop_incomplete_group=drop_incomplete_group,
            min_usable_group_size=min_usable_group_size,
        )

    def create_process_group(self, parallel_strategy: ParallelStrategy | None = None):
        self._parallel_strategy = parallel_strategy
        import torch.distributed as dist

        from areal.utils.network import find_free_ports

        if not dist.is_initialized():
            port = find_free_ports(1)[0]
            dist.init_process_group(
                backend="gloo",
                init_method=f"tcp://localhost:{port}",
                rank=0,
                world_size=1,
            )
            self._own_process_group = True

    def is_data_parallel_head(self) -> bool:
        return True

    # -- Destroy -----------------------------------------------------------

    def wait_async_saves(self) -> None:
        """Drain every rank before any worker or its parent guard can exit."""
        if not getattr(self, "_async_checkpoint_pending", False):
            return

        if not self._worker_addrs:
            raise RuntimeError(
                "Cannot drain pending checkpoints without training workers"
            )

        async def drain() -> None:
            # Use the configurable training RPC budget, not the short teardown
            # timeout. Bound the wait if a peer cannot enter the collective.
            timeout = aiohttp.ClientTimeout(
                total=self.config.request_timeout, sock_connect=30
            )
            async with aiohttp.ClientSession(timeout=timeout) as session:

                async def wait_one(addr: str) -> None:
                    async with session.post(
                        f"{addr}/wait_async_saves", json={}
                    ) as response:
                        response.raise_for_status()

                results = await asyncio.gather(
                    *(wait_one(addr) for addr in self._worker_addrs),
                    return_exceptions=True,
                )
                errors = [result for result in results if isinstance(result, Exception)]
                if errors:
                    raise ExceptionGroup("Asynchronous checkpoint drain failed", errors)

        run_async_task(drain)
        self._async_checkpoint_pending = False
        logger.info("All training workers finalized asynchronous checkpoints")

    def _graceful_shutdown_workers(self) -> None:
        """Destroy engines on all training workers before killing processes.

        ``dist.destroy_process_group()`` is a local operation
        (``ncclCommAbort`` + HeartbeatMonitor join), but rank-0 hosts the
        TCPStore server.  All workers must stop their HeartbeatMonitor
        before any process exits, otherwise surviving ranks get a
        ``recvValue failed`` warning from the now-dead TCPStore.
        """
        if not self._worker_addrs:
            return

        async def _shutdown_all() -> None:
            timeout = aiohttp.ClientTimeout(total=30)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                tasks = []
                for addr in self._worker_addrs:
                    tasks.append(_shutdown_one(session, addr))
                await asyncio.gather(*tasks, return_exceptions=True)

        async def _shutdown_one(session: aiohttp.ClientSession, addr: str) -> None:
            try:
                async with session.post(f"{addr}/awex/teardown") as resp:
                    resp.raise_for_status()
            except Exception as e:
                logger.warning(
                    "Graceful shutdown: failed to call /awex/teardown on %s: %s",
                    addr,
                    e,
                )
            try:
                async with session.post(f"{addr}/destroy_engine", json={}) as resp:
                    resp.raise_for_status()
            except Exception as e:
                logger.warning(
                    "Graceful shutdown: failed to call /destroy_engine on %s: %s",
                    addr,
                    e,
                )

        run_async_task(_shutdown_all)
        logger.info("All training worker engines destroyed gracefully")

    def _cleanup_runtime_state(self) -> None:
        self.wait_async_saves()
        if self._router_addr and self._model_addr:
            try:
                import requests

                requests.post(
                    f"{self._router_addr}/unregister",
                    json={"model_addr": self._model_addr},
                    headers={"Authorization": f"Bearer {self.config.admin_api_key}"},
                    timeout=10,
                )
            except Exception:
                logger.error("Failed to unregister model: %s", traceback.format_exc())

        self._graceful_shutdown_workers()

        for guard_addr, role, worker_index in reversed(self._forked_services):
            try:
                self._kill_forked_service(guard_addr, role, worker_index)
            except Exception:
                logger.error(
                    "Error killing %s/%d: %s",
                    role,
                    worker_index,
                    traceback.format_exc(),
                )
        self._forked_services.clear()

        for role in reversed(self._service_roles):
            try:
                self.scheduler.delete_workers(role=role)
                logger.info("Workers deleted for role: %s", role)
            except Exception:
                logger.error(
                    "Error deleting workers for %s: %s", role, traceback.format_exc()
                )
        self._service_roles.clear()
        self._worker_addrs.clear()
        self._router_addr = ""
        self._gateway_addr = ""
        self._model_addr = ""
        self.api_key = None

        if self._async_client is not None:
            try:
                run_async_task(self._async_client.aclose)
            except Exception:
                pass
            self._async_client = None
            self._async_client_loop = None

        import torch.distributed as dist

        if self._own_process_group:
            try:
                if dist.is_initialized():
                    dist.destroy_process_group()
            except Exception:
                logger.error(
                    "Failed to destroy process group: %s", traceback.format_exc()
                )
            finally:
                self._own_process_group = False

    def destroy(self) -> None:
        self._shutdown_requested.set()
        # Initializer rollback does not acquire this lock. Wait for it before
        # cleanup, while excluding another initialization or destruction.
        with self._init_lock:
            self._shutdown_requested.set()
            future = self._init_future
            if future is not None:
                if future.cancel():
                    self._workers_ready.set()
                else:
                    try:
                        future.result()
                    except Exception:
                        logger.warning(
                            "Initialization failed while shutting down", exc_info=True
                        )
                self._init_future = None
            self._cleanup_runtime_state()
