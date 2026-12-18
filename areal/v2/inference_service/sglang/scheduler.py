# SPDX-License-Identifier: Apache-2.0
"""AwexSchedulerBridge + PPSchedulerBridge: compose weight-update methods onto SGLang Scheduler."""

from __future__ import annotations

import logging
import os
import tempfile
from typing import Any

import torch.distributed as dist
import zmq
from sglang.srt.server_args import PortArgs, ServerArgs

RESULT_IPC_ENV = "AREAL_AWEX_RESULT_IPC"


class AwexSchedulerBridge:
    """Compose AWEX weight-update capabilities onto a Scheduler instance.

    Lifecycle:
      1. Created after ``Scheduler.__init__()`` in the worker startup path
      2. :meth:`bind` attaches ``awex_*`` methods to the scheduler via ``setattr``
      3. ``handle_rpc_request`` dispatches via ``getattr(self, method)`` and finds them
      4. Methods delegate to :class:`AwexSGLangAdapter` for actual work
      5. Data-returning methods push results via ZMQ PUSH (tp_rank 0, dp_rank 0 only)
    """

    def __init__(self, scheduler: Any) -> None:
        self._scheduler = scheduler
        self._adapter: Any | None = None
        self._result_push: zmq.Socket | None = None

        result_ipc = os.environ.get(RESULT_IPC_ENV)
        # All ranks participate in the commands. One rank replies per replica.
        if (
            result_ipc
            and scheduler.pp_rank == 0
            and scheduler.tp_rank == 0
            and (getattr(scheduler, "dp_rank", None) is None or scheduler.dp_rank == 0)
        ):
            ctx = zmq.Context(1)
            self._result_push = ctx.socket(zmq.PUSH)
            self._result_push.connect(result_ipc)

    def bind(self) -> None:
        """Attach ``awex_*`` methods to the scheduler instance.

        After this call, ``handle_rpc_request`` can dispatch to them via
        ``getattr(scheduler, 'awex_report_weight_meta')`` etc.
        """
        methods = [
            "awex_peer_copy",
            "awex_arm_graphs",
            "awex_inflight_tokens",
            "awex_report_weight_meta",
            "awex_report_parallelism",
            "awex_init_weights_update_group",
            "awex_execute_weight_update",
            "awex_teardown",
            "awex_batch_isend_irecv",
            "awex_get_parameters",
            "awex_randomize_parameters",
            "awex_init_colocate_weight_update",
            "awex_execute_colocate_weight_update",
            "awex_release_memory",
            "awex_resume_memory",
        ]
        for name in methods:
            setattr(self._scheduler, name, getattr(self, name))

        if self._scheduler.pp_size > 1 and not self._scheduler.pp_group.is_last_rank:
            self._forward_before_awex()

    def _forward_before_awex(self) -> None:
        """Let downstream stages receive AWEX RPCs before entering collectives."""
        from sglang.srt.managers.io_struct import RpcReqInput

        scheduler = self._scheduler
        process = scheduler.process_input_requests
        send = scheduler._pp_send_pyobj_to_next_stage
        # SGLang passes the same request list to process_input_requests and
        # then to the asynchronous PP send. Dispatch AWEX after that send.
        deferred = None

        def process_requests(requests: list[Any]) -> None:
            nonlocal deferred
            if any(
                isinstance(req, RpcReqInput) and req.method.startswith("awex_")
                for req in requests
            ):
                deferred = requests
            else:
                process(requests)

        def forward(data: Any, async_send: bool = False):
            nonlocal deferred
            work = send(data, async_send=async_send)
            if deferred is not None and data is deferred:
                deferred = None
                process(data)
            return work

        scheduler.process_input_requests = process_requests
        scheduler._pp_send_pyobj_to_next_stage = forward

    def _require_adapter(self) -> Any:
        if self._adapter is None:
            from areal.engine.awex.adapters.sglang_adapter import (
                AwexSGLangAdapter,
            )

            self._adapter = AwexSGLangAdapter(self._scheduler)
        return self._adapter

    def _push_result(self, result: Any) -> None:
        if self._result_push is not None:
            self._result_push.send_pyobj(result)

    def awex_inflight_tokens(self) -> None:
        """Report committed output IDs once per lease, including pipeline microbatches."""
        if self._result_push is None:
            return
        from areal.v2.inference_service.sglang.progress import scheduler_output_lengths

        self._push_result(scheduler_output_lengths(self._scheduler))

    def awex_arm_graphs(self) -> None:
        from areal.v2.inference_service.sglang.elastic_startup import arm_graphs

        arm_graphs()

    def awex_peer_copy(self, ticket: str, participant: int) -> None:
        from areal.v2.inference_service.sglang.peer_copy import copy_shard

        copy_shard(self._scheduler, ticket, participant)

    def awex_report_weight_meta(self, parameter_layout: str = "hf") -> None:
        from areal.infra.rpc.serialization import serialize_value

        adapter = self._require_adapter()
        local_meta = adapter.get_weight_metadata(parameter_layout=parameter_layout)
        s = self._scheduler

        if s.pp_size > 1 or s.tp_size > 1:
            group = s.world_group.cpu_group if s.pp_size > 1 else s.tp_cpu_group
            gathered = [[] for _ in range(dist.get_world_size(group))]
            dist.all_gather_object(gathered, local_meta, group=group)
            all_meta: list = []
            for rank_meta in gathered:
                all_meta.extend(rank_meta)
            self._push_result(serialize_value(all_meta))
        else:
            self._push_result(serialize_value(local_meta))

    def awex_report_parallelism(self) -> None:
        self._push_result(self._require_adapter().parallelism_strategy)

    def awex_init_weights_update_group(self, **kwargs: Any) -> None:
        self._require_adapter().init_weight_update_group(**kwargs)

    def awex_execute_weight_update(self, version: int = 0) -> None:
        self._require_adapter().execute_weight_update(version)

    def awex_teardown(self) -> None:
        if self._adapter is not None:
            self._adapter.teardown_weight_update_group()
            self._adapter = None

    def awex_batch_isend_irecv(self, **kwargs: Any) -> None:
        self._require_adapter().batch_isend_irecv(**kwargs)

    def awex_get_parameters(
        self, save_path: str, names: list[str] | None = None
    ) -> None:
        adapter = self._require_adapter()
        if self._scheduler.tp_rank == 0:
            adapter.save_parameters(save_path, names)

    def awex_randomize_parameters(self) -> None:
        self._require_adapter().randomize_parameters()

    def awex_init_colocate_weight_update(self, **kwargs: Any) -> None:
        self._require_adapter().init_colocate_weight_update(**kwargs)

    def awex_execute_colocate_weight_update(self, version: int = 0) -> None:
        self._require_adapter().execute_colocate_weight_update(version)

    def awex_release_memory(self, tags: list[str] | None = None) -> None:
        self._require_adapter().release_memory(tags)

    def awex_resume_memory(self, tags: list[str] | None = None) -> None:
        self._require_adapter().resume_memory(tags)


# ---------------------------------------------------------------------------
# Duplicated from sglang.srt.managers.scheduler.run_scheduler_process
# (SGLang commit pinned in this repo).
#
# AReaL additions are between # ---- BEGIN AREAL ---- / # ---- END AREAL ----
# markers.  Deltas vs upstream:
#   1. AwexSchedulerBridge(scheduler).bind()   -- awex weight update service
#   2. MTPDistributedWeightUpdateBridge(...).bind() -- NEXTN draft weight routing
#   3. PPSchedulerBridge(scheduler, server_args).bind()  -- per-PP-rank NCCL groups
# ---------------------------------------------------------------------------


def areal_run_scheduler_process_0520(server_args, *args, **kwargs):
    """Attach AReaL's RPCs after SGLang 0.5.20 creates the scheduler."""
    from sglang.srt.arg_groups.overrides import resolved_view

    from areal.v2.inference_service.sglang.elastic_startup import install_worker_hooks

    effective_args = resolved_view(server_args)
    install_worker_hooks(effective_args)
    if os.environ.get("AREAL_USE_FRONT_CHANNELS") and server_args.node_rank == 0:
        from areal.v2.inference_service.sglang.shared_transport import connect_scheduler

        connect_scheduler(args[0])
    from areal.v2.inference_service.sglang.tp_startup import overlap_tp

    overlap_tp(effective_args, args[1], args[2], args[6])
    from sglang.srt.managers import scheduler as upstream

    from areal.v2.inference_service.sglang.mtp_weight_update_bridge import (
        MTPDistributedWeightUpdateBridge,
    )
    from areal.v2.inference_service.sglang.pp_bridge import PPSchedulerBridge
    from areal.v2.inference_service.sglang.routed_experts_compat import (
        apply_sglang_routed_experts_token_cache_patch,
    )

    if server_args.enable_return_routed_experts:
        apply_sglang_routed_experts_token_cache_patch()
    upstream.load_plugins()
    original = upstream.Scheduler

    class SchedulerWithAReaLRPCs(original):
        def __init__(self, *init_args, **init_kwargs):
            super().__init__(*init_args, **init_kwargs)
            for name in ("pp_rank", "pp_size", "tp_rank", "tp_size", "dp_rank"):
                if not hasattr(self, name):
                    setattr(self, name, getattr(self.ps, name))
            AwexSchedulerBridge(self).bind()
            MTPDistributedWeightUpdateBridge(self, server_args).bind()
            PPSchedulerBridge(self, server_args).bind()

    upstream.Scheduler = SchedulerWithAReaLRPCs
    try:
        return upstream.run_scheduler_process(server_args, *args, **kwargs)
    finally:
        upstream.Scheduler = original


def areal_run_scheduler_process(
    server_args: ServerArgs,
    port_args: PortArgs,
    gpu_id: int,
    tp_rank: int,
    attn_cp_rank: int,
    moe_dp_rank: int,
    moe_ep_rank: int,
    pp_rank: int,
    dp_rank: int | None,
    pipe_writer,
) -> None:
    """Drop-in for ``sglang.srt.managers.scheduler.run_scheduler_process``.

    Duplicated from SGLang source.  AReaL additions are between
    ``# ---- BEGIN AREAL ----`` / ``# ---- END AREAL ----`` markers.

    Deltas vs upstream:
      1. After ``Scheduler()`` creation -> ``AwexSchedulerBridge(scheduler).bind()``
      2. After ``Scheduler()`` creation ->
         ``MTPDistributedWeightUpdateBridge(scheduler, server_args).bind()``
      3. After ``Scheduler()`` creation ->
         ``PPSchedulerBridge(scheduler, server_args).bind()``
    """
    import signal

    import psutil
    from sglang.srt.environ import envs
    from sglang.srt.managers.scheduler import Scheduler, configure_scheduler
    from sglang.srt.observability.trace import (
        process_tracing_init,
        trace_set_thread_info,
    )
    from sglang.srt.utils import (
        get_bool_env_var,
        kill_itself_when_parent_died,
        set_gpu_proc_affinity,
    )
    from sglang.srt.utils.numa_utils import (
        get_numa_node_if_available,
        numa_bind_to_node,
    )
    from sglang.utils import get_exception_traceback

    from areal.v2.inference_service.sglang.mtp_weight_update_bridge import (
        MTPDistributedWeightUpdateBridge,
    )
    from areal.v2.inference_service.sglang.pp_bridge import (
        PPSchedulerBridge,
    )
    from areal.v2.inference_service.sglang.routed_experts_compat import (
        apply_sglang_routed_experts_token_cache_patch,
    )

    logger = logging.getLogger(__name__)
    dp_rank = configure_scheduler(
        server_args, tp_rank, attn_cp_rank, moe_dp_rank, moe_ep_rank, pp_rank, dp_rank
    )

    kill_itself_when_parent_died()
    parent_process = psutil.Process().parent()

    # Set cpu affinity to this gpu process
    if get_bool_env_var("SGLANG_SET_CPU_AFFINITY"):
        set_gpu_proc_affinity(
            server_args.pp_size, server_args.tp_size, server_args.nnodes, gpu_id
        )
    numa_node = get_numa_node_if_available(server_args, gpu_id)
    if numa_node is not None and not envs.SGLANG_NUMA_BIND_V2.get():
        numa_bind_to_node(numa_node)

    # Set up tracing
    if server_args.enable_trace:
        process_tracing_init(server_args.otlp_traces_endpoint, "sglang")
        thread_label = "Scheduler"
        if server_args.disaggregation_mode == "prefill":
            thread_label = "Prefill Scheduler"
        elif server_args.disaggregation_mode == "decode":
            thread_label = "Decode Scheduler"
        trace_set_thread_info(thread_label, tp_rank, dp_rank)

    # Create a scheduler and run the event loop
    try:
        # ---- BEGIN AREAL ----
        if server_args.enable_return_routed_experts:
            apply_sglang_routed_experts_token_cache_patch()
        # ---- END AREAL ----

        scheduler = Scheduler(
            server_args,
            port_args,
            gpu_id,
            tp_rank,
            moe_ep_rank,
            pp_rank,
            attn_cp_rank,
            moe_dp_rank,
            dp_rank,
        )

        # ---- BEGIN AREAL ----
        AwexSchedulerBridge(scheduler).bind()
        MTPDistributedWeightUpdateBridge(scheduler, server_args).bind()
        PPSchedulerBridge(scheduler, server_args).bind()
        # ---- END AREAL ----

        pipe_writer.send(scheduler.get_init_info())
        scheduler.run_event_loop()

    except Exception:
        traceback = get_exception_traceback()
        logger.error(f"Scheduler hit an exception: {traceback}")
        parent_process.send_signal(signal.SIGQUIT)


def create_result_ipc() -> str:
    path = f"ipc://{tempfile.mktemp(prefix='areal_result_')}"
    os.environ[RESULT_IPC_ENV] = path
    return path
