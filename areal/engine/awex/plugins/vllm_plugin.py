# SPDX-License-Identifier: Apache-2.0
"""AWEX v1 colocate receiver for the vLLM rollout server.

The SGLang plugin binds a receiver into the scheduler loop. vLLM keeps its
workers in EngineCore processes behind ``collective_rpc``, so the same v1
MetaServer protocol is split in two:

* ``AwexVLLMColocateDriver`` runs in the vLLM API server. A background thread
  does every blocking MetaServer wait on the CPU and drives the workers through
  the ``awex_execute`` hook that AWEX's own vLLM plugin installs in every vLLM
  process.
* ``init_reader_in_worker`` runs in each vLLM worker and builds the same
  device-bound ``NCCLWorkerWeightsReader`` the SGLang adapter uses.

The reader is built on the first weight update: its initialization waits for
the training side to register its devices, which the Megatron adapter only does
when it publishes its first weights.
"""

from __future__ import annotations

import asyncio
import os
import pickle
import threading
import time
from typing import Any

from areal.engine.awex.utils import awex_colocate_timeout_s, resolve_physical_gpu_id
from areal.utils import logging

logger = logging.getLogger("AwexVLLMPlugin")

# vLLM names these models' parameters exactly like SGLang (fused ``qkv_proj``
# and ``gate_up_proj``, per-head ``q_norm``/``k_norm``, ``experts.w13_weight``).
# AWEX registers only a SGLang converter for them, so vLLM would fall back to the
# generic converter, whose Ling-style attention names never match Megatron's.
# No other model has a vLLM converter, so the trainer rejects them at startup.
AWEX_VLLM_ARCHITECTURES = ("Qwen3ForCausalLM", "Qwen3MoeForCausalLM")


def load_awex_vllm_plugin() -> None:
    """Load and register AWEX's vLLM plugin, which provides ``awex_execute``.

    vLLM loads it as a general plugin, but logs and skips it when the import
    fails. awex 0.9.0 imports ``OpenAIBaseModel`` from
    ``vllm.entrypoints.openai.engine.protocol``, which vLLM 0.32 moved to
    ``vllm.entrypoints.serve.engine.protocol``.
    """
    import sys

    try:
        import awex.vllm_plugin as plugin
    except ImportError:
        import vllm.entrypoints.serve.engine.protocol as protocol

        sys.modules.setdefault("vllm.entrypoints.openai.engine.protocol", protocol)
        import awex.vllm_plugin as plugin
    plugin.register_awex_plugin()


def register_vllm_converters() -> None:
    """Give AWEX a vLLM converter for models whose SGLang converter fits vLLM."""
    from awex.models.registry import ModelRegistry

    for name in AWEX_VLLM_ARCHITECTURES:
        config = ModelRegistry.models.get(name)
        if isinstance(config, dict) and config.get("vllm_converter") is None:
            if config.get("sglang_converter") is not None:
                config["vllm_converter"] = config["sglang_converter"]


def _unwrap_model_for_awex_execute() -> None:
    """Hand AWEX tasks the raw model instead of vLLM's CUDA graph wrapper.

    AWEX looks converters up by ``type(model).__name__``; with CUDA graphs on,
    ``model_runner.model`` is a ``CUDAGraphWrapper`` and every model falls back
    to the generic converter.
    """
    from vllm.v1.worker.worker_base import WorkerBase

    original = WorkerBase.awex_execute
    if getattr(original, "_areal_unwrapped", False):
        return

    def awex_execute(self, *args: Any, **kwargs: Any) -> Any:
        runner = self.model_runner
        wrapped = runner.model
        raw = runner.get_model()
        if raw is wrapped:
            return original(self, *args, **kwargs)
        runner.model = raw
        try:
            return original(self, *args, **kwargs)
        finally:
            runner.model = wrapped

    awex_execute._areal_unwrapped = True
    WorkerBase.awex_execute = awex_execute


def prepare_awex_worker(**kwargs: Any) -> None:
    """Prepare a vLLM worker for AWEX tasks; called via ``awex_execute``."""
    del kwargs
    register_vllm_converters()
    _unwrap_model_for_awex_execute()


def tie_embeddings_flag_in_worker(model: Any, **kwargs: Any) -> bool:
    """Set ``tie_word_embeddings`` when vLLM tied ``lm_head`` to the embedding.

    vLLM >= 0.33 ties them for e.g. Qwen3-0.6B while its ``hf_config`` reports
    ``tie_word_embeddings=False``. AWEX adds the ``lm_head.weight`` alias the
    trainer publishes only when that flag is set, so without this the meta
    check fails with ``missing_on_infer=['lm_head.weight']``.
    """
    del kwargs
    lm_head = getattr(getattr(model, "lm_head", None), "weight", None)
    embed_tokens = getattr(getattr(model, "model", None), "embed_tokens", None)
    tied = lm_head is not None and lm_head is getattr(embed_tokens, "weight", None)
    if tied:
        model.config.tie_word_embeddings = True
    return tied


def init_reader_in_worker(
    infer_conf_bytes: bytes,
    parameters_meta_bytes: bytes,
    training_params_meta_bytes: bytes,
    engine_rank: int,
    num_engines: int,
    meta_server_addr: str,
    **kwargs: Any,
) -> int:
    """Build the colocate reader in one vLLM worker; called via ``awex_execute``."""
    import torch

    from areal.engine.awex.adapters.sglang_adapter import (
        _DeviceBoundWeightsReader,
        _PhysicalDeviceMetaServerClient,
    )

    physical_gpu_id = resolve_physical_gpu_id(torch.cuda.current_device())
    reader = _DeviceBoundWeightsReader(
        engine_name="vllm",
        model=kwargs["model"],
        model_context=kwargs["model_context"],
        infer_conf=pickle.loads(infer_conf_bytes),
        engine_rank=engine_rank,
        num_engines=num_engines,
        meta_server_addr=meta_server_addr,
        parameters_meta=pickle.loads(parameters_meta_bytes),
        training_params_meta=pickle.loads(training_params_meta_bytes),
        enable_colocate_mode=True,
        ipc_backend="cuda",
        enable_debug_mode=False,
    )
    reader.meta_server_client = _PhysicalDeviceMetaServerClient(
        reader.meta_server_client, physical_gpu_id
    )
    reader.initialize()
    # AWEX's ``WeightsReader._update_parameters_in_tp_worker`` looks it up here.
    kwargs["model_context"]["scheduler"].awes_weights_reader = reader
    logger.info(
        "AWEX vLLM reader ready: engine_rank=%d, physical_gpu_id=%d",
        engine_rank,
        physical_gpu_id,
    )
    return physical_gpu_id


class AwexVLLMColocateDriver:
    """Drive v1 AWEX colocate receive for one vLLM server."""

    def __init__(self, engine_client: Any, loop: asyncio.AbstractEventLoop):
        from awex.meta.meta_server import MetaServerClient
        from awex.util.common import get_ip_address

        register_vllm_converters()
        self._meta_server_addr = os.environ["AWEX_META_SERVER_ADDR"]
        self._engine_client = engine_client
        self._loop = loop
        self._timeout_s = awex_colocate_timeout_s()
        parallel_config = engine_client.vllm_config.parallel_config
        self._instance_world_size = (
            parallel_config.tensor_parallel_size
            * parallel_config.pipeline_parallel_size
        )
        transfer_rank_base = int(os.environ["AWEX_TRANSFER_RANK_BASE"])
        if transfer_rank_base < 0 or transfer_rank_base % self._instance_world_size:
            raise ValueError(
                f"Invalid AWEX transfer rank base {transfer_rank_base} for "
                f"instance size {self._instance_world_size}"
            )
        self._engine_rank = transfer_rank_base // self._instance_world_size
        host, port = self._meta_server_addr.rsplit(":", 1)
        self._client = MetaServerClient(host, int(port))
        self._writer_version_key = (
            f"awex_writer_version_{get_ip_address()}_{resolve_physical_gpu_id(0)}"
        )
        self._adapter: Any = None
        self._infer_conf: dict | None = None
        self._parameters_meta: list | None = None
        self._num_engines: int | None = None
        self._train_world_size: int | None = None
        self._reader_ready = False
        self._version = 0
        self._thread = threading.Thread(
            target=self._run, name="awex-vllm-colocate", daemon=True
        )

    def start(self) -> None:
        self._thread.start()
        logger.info(
            "AWEX vLLM colocate driver started: meta_server=%s, engine_rank=%d",
            self._meta_server_addr,
            self._engine_rank,
        )

    def _await(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    def _publish_infer_conf(self) -> None:
        """Publish what the Megatron adapter needs before its first write."""
        from awex.meta.infer_meta_resolver import InferParamMetaResolver
        from awex.reader.weights_reader import derive_expected_pp_ranks
        from awex.util import device as device_util
        from awex.util.common import simple_hf_config
        from awex.vllm_awex_adapter import AwexVLLMServerAdapter

        train_info = self._client.get_object("awex_train_info", timeout=self._timeout_s)
        # Colocated: the inference ranks are the same physical GPUs.
        infer_world_size = int(train_info["train_world_size"])
        if infer_world_size % self._instance_world_size != 0:
            raise ValueError(
                f"infer_world_size {infer_world_size} is not a multiple of the "
                f"vLLM instance size {self._instance_world_size}"
            )
        self._num_engines = infer_world_size // self._instance_world_size
        self._adapter = AwexVLLMServerAdapter(
            self._engine_client,
            meta_server_addr=self._meta_server_addr,
            engine_rank=self._engine_rank,
            num_engines=self._num_engines,
            comm_backend="nccl",
            enable_colocate_mode=True,
            weights_exchange_ipc_backend="cuda",
            loop=self._loop,
        )
        # Lets ``execute_task_in_model_worker`` run without AWEX's own reader
        # lifecycle, which would put the engine to sleep at startup. awex 0.9.0
        # exposes no public switch for this.
        self._adapter._initializing = True
        self._await(self._engine_client.collective_rpc("areal_load_awex_plugin"))
        self._adapter.execute_task_in_model_worker(prepare_awex_worker)
        tied = self._adapter.execute_task_in_model_worker(tie_embeddings_flag_in_worker)

        resolver = InferParamMetaResolver(
            self._adapter,
            num_engines=self._num_engines,
            engine_rank=self._engine_rank,
            convert_params=True,
        )
        self._parameters_meta = resolver.get_parameters_meta()
        hf_config = simple_hf_config(self._adapter.hf_config)
        if any(tied if isinstance(tied, list) else [tied]):
            # The reader takes hf_config from infer_conf, not from the worker.
            hf_config["tie_word_embeddings"] = True
        self._infer_conf = {
            "engine_name": "vllm",
            "infer_atten_tp_size": resolver.rank0_info.attn_tp_size,
            "router_dtype": getattr(self._adapter.hf_config, "router_dtype", "bf16"),
            "infer_engine_config": self._adapter.config,
            "hf_config": hf_config,
            "infer_world_size": infer_world_size,
            "expected_pp_ranks": derive_expected_pp_ranks(
                self._parameters_meta, self._engine_rank
            ),
            "device_backend": device_util.get_device_type(),
        }
        if self._engine_rank == 0:
            self._client.put_object("num_infer_engines", self._num_engines)
            self._client.put_object("infer_params_meta", self._parameters_meta)
            # Last: the writer waits for it first, so a failure above can still be
            # reported under this key.
            self._client.put_object("infer_conf", self._infer_conf)
        logger.info(
            "AWEX vLLM published infer_conf: infer_world_size=%d, num_engines=%d, "
            "params=%d",
            infer_world_size,
            self._num_engines,
            len(self._parameters_meta),
        )

    def _init_readers(self) -> None:
        from awex.util.common import check_train_infer_params_meta

        training_params_meta = self._client.get_object(
            "training_params_meta", timeout=self._timeout_s
        )
        check_train_infer_params_meta(
            training_params_meta, self._parameters_meta, raise_exception=True
        )
        self._train_world_size = training_params_meta[0].shards[0].world_size
        self._adapter.execute_task_in_model_worker(
            init_reader_in_worker,
            infer_conf_bytes=pickle.dumps(self._infer_conf),
            parameters_meta_bytes=pickle.dumps(self._parameters_meta),
            training_params_meta_bytes=pickle.dumps(training_params_meta),
            engine_rank=self._engine_rank,
            num_engines=self._num_engines,
            meta_server_addr=self._meta_server_addr,
        )
        self._reader_ready = True

    def _next_version(self) -> int:
        """Block until the writer on this server's first GPU publishes a new version."""
        while True:
            try:
                version = int(
                    self._client.get_object(self._writer_version_key, timeout=5.0)
                )
            except Exception:
                continue
            if version > self._version:
                return version
            time.sleep(0.05)

    def _receive(self, version: int) -> None:
        from awex.reader.weights_reader import WeightsReader

        t0 = time.monotonic()
        if not self._reader_ready:
            self._init_readers()
        self._client.wait_set_until_size(
            "all_training_offloaded_weights",
            self._train_world_size,
            timeout=self._timeout_s,
        )
        # Only the weight pool: the trainer restores the KV cache itself after
        # exporting stats (``PPOTrainer._restore_awex_rollout_after_stats``).
        self._await(self._engine_client.wake_up(tags=["weights"]))
        self._adapter.execute_task_in_model_worker(
            WeightsReader._update_parameters_in_tp_worker, step_id=version
        )
        self._await(self._engine_client.reset_prefix_cache())
        self._client.add_object_to_set(
            "finished_weights_update_engines", self._engine_rank
        )
        self._version = version
        logger.info(
            "AWEX vLLM weight update done: version=%d, engine_rank=%d, %.2fs",
            version,
            self._engine_rank,
            time.monotonic() - t0,
        )

    def _fail_writers(self, exc: BaseException, version: int | None) -> None:
        """Reject the update on every GPU of this server so training raises.

        The Megatron writer waits on ``weights_update_finished_*`` and raises on
        ``{"ok": False}``; without it a failed reader costs the whole AWEX
        timeout before anything surfaces. If startup fails, engine 0 reports the
        error under ``infer_conf`` instead.
        """
        from awex.util.common import get_ip_address

        error = f"{type(exc).__name__}: {exc}"
        if version is None:
            if self._engine_rank == 0:
                # Startup failed. The writer needs infer_conf before it can
                # publish a version, so report the error there.
                self._client.put_object("infer_conf", {"ok": False, "error": error})
                return
            version = self._next_version()
        ip_address = get_ip_address()
        for local_rank in range(self._instance_world_size):
            gpu = resolve_physical_gpu_id(local_rank)
            self._client.put_object(
                f"weights_update_finished_{ip_address}_{gpu}_{version}",
                {"ok": False, "error": error},
            )

    def _run(self) -> None:
        version = None
        try:
            self._publish_infer_conf()
            while True:
                version = self._next_version()
                self._receive(version)
        except BaseException as exc:
            logger.exception("AWEX vLLM colocate driver failed")
            try:
                self._fail_writers(exc, version)
            except Exception:
                logger.exception("Could not report the AWEX failure to the writers")


def maybe_start_awex_colocate_driver(app_state: Any) -> None:
    """Start the driver once the engine client exists, if AWEX colocate is on."""
    if not os.environ.get("AWEX_META_SERVER_ADDR"):
        return
    if getattr(app_state, "awex_vllm_driver", None) is not None:
        return
    driver = AwexVLLMColocateDriver(app_state.engine_client, asyncio.get_running_loop())
    app_state.awex_vllm_driver = driver
    driver.start()
