# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import sys
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from typing import Any

import torch
from torchdata.stateful_dataloader import StatefulDataLoader

from areal.api import (
    InferenceEngine,
    LocalInfServerInfo,
    ModelAllocation,
    ModelRequest,
    ModelResponse,
    ParamSpec,
    Scheduler,
    WeightUpdateMeta,
    WorkflowLike,
)
from areal.api.cli_args import InferenceEngineConfig, PerfTracerConfig, SGLangConfig
from areal.api.io_struct import (
    HttpGenerationResult,
    HttpRequest,
    WeightUpdateRequests,
    get_versioned_lora_name,
)
from areal.engine.r3.preprocess import decode_sglang_routed_experts
from areal.infra import RemoteInfEngine, RolloutController, WorkflowExecutor
from areal.infra.platforms import current_platform
from areal.infra.utils.launcher import TRITON_CACHE_PATH
from areal.infra.workflow_executor import WorkflowTaskResult
from areal.utils import perf_tracer, stats_tracker
from areal.utils.errors import ModelExecutionTimeoutError
from areal.utils.logging import getLogger
from areal.utils.network import find_free_ports, format_host_for_url
from areal.utils.sglang_image import image_request_kwargs

logger = getLogger("SGLangRemote")


def _dspark_server_args(args: dict[str, Any]) -> dict[str, Any]:
    """Translate AReaL options to the SGLang 0.5.20 CLI."""
    result = dict(args)
    for old, new in (
        ("cuda_graph_max_bs", "cuda_graph_max_bs_decode"),
        ("cuda_graph_bs", "cuda_graph_bs_decode"),
        ("mamba_scheduler_strategy", "mamba_radix_cache_strategy"),
    ):
        if old in result:
            value = result.pop(old)
            if value is not None:
                if new in result and result[new] != value:
                    raise ValueError(f"Conflicting SGLang options: {old} and {new}")
                result[new] = value
    for removed in (
        "enable_ep_moe",
        "torchao_config",
        "enable_nan_detection",
    ):
        if result.pop(removed, None):
            raise ValueError(f"SGLang 0.5.20 no longer supports {removed}")
    return result


def _has_isolated_device_namespace(
    env: Mapping[str, str], gpus_per_server: int
) -> bool:
    visible_devices = env.get(current_platform.device_control_env_var, "")
    return (
        len([device for device in visible_devices.split(",") if device.strip()])
        == gpus_per_server
    )


def _resolve_colocated_base_gpu_id(
    env: Mapping[str, str],
    gpus_per_server: int,
    fallback_base_gpu_id: int,
) -> tuple[int, str]:
    """Resolve SGLang's logical base GPU for a colocated worker.

    Schedulers normally isolate each worker with their device visibility
    variable. In that namespace the first assigned device is always logical
    device 0, regardless of its node-local or physical ID. An explicit AReaL
    override supports launchers without device isolation, while
    ``SLURM_LOCALID`` remains a compatibility fallback for older Slurm setups.
    """
    if gpus_per_server <= 0:
        raise ValueError(f"gpus_per_server must be positive, got {gpus_per_server}")

    def _nonnegative_int(value: str | int, source: str) -> int:
        parsed = int(value)
        if parsed < 0:
            raise ValueError(f"{source} must be non-negative, got {parsed}")
        return parsed

    device_control_env_var = current_platform.device_control_env_var
    isolated_devices = _has_isolated_device_namespace(env, gpus_per_server)

    explicit_base_gpu_id = env.get("AREAL_SGLANG_BASE_GPU_ID")
    if explicit_base_gpu_id is not None:
        resolved = _nonnegative_int(explicit_base_gpu_id, "AREAL_SGLANG_BASE_GPU_ID")
        if isolated_devices and resolved != 0:
            raise ValueError(
                "AREAL_SGLANG_BASE_GPU_ID must be 0 when the worker has an "
                f"isolated {device_control_env_var} namespace"
            )
        return resolved, "AREAL_SGLANG_BASE_GPU_ID"

    if isolated_devices:
        return 0, device_control_env_var

    slurm_local_id = env.get("SLURM_LOCALID")
    if slurm_local_id is not None:
        local_id = _nonnegative_int(slurm_local_id, "SLURM_LOCALID")
        return local_id * gpus_per_server, "SLURM_LOCALID"

    return (
        _nonnegative_int(fallback_base_gpu_id, "fallback_base_gpu_id"),
        "controller fallback",
    )


class SGLangBackend:
    """SGLang-specific backend implementation for remote inference."""

    request_id_field = "rid"

    def __init__(self) -> None:
        self._readiness_endpoint = "/health"

    @staticmethod
    def generation_error(status: int, error_body: str) -> Exception | None:
        """Recognize SGLang's running deadline, never generic HTTP 503 errors."""
        if status != 503:
            return None
        try:
            error = json.loads(error_body)
        except (TypeError, ValueError):
            return None
        if (
            isinstance(error, dict)
            and error.get("object") == "error"
            and error.get("message") == "Request running timeout reached."
            and error.get("type") == "503"
            and type(error.get("code")) is int
            and error["code"] == 503
        ):
            return ModelExecutionTimeoutError()
        return None

    @staticmethod
    def is_generation_rejection(status: int, error_body: str) -> bool:
        """Recognize context validation before SGLang sends to its scheduler.

        Other 400s can originate after scheduling and remain uncertain. A
        truncated or malformed error body cannot establish terminal rejection.
        """
        if status != 400:
            return False
        try:
            payload = json.loads(error_body)
        except (ValueError, TypeError):
            return False
        error = payload.get("error") if isinstance(payload, dict) else None
        message = error.get("message") if isinstance(error, dict) else None
        return isinstance(message, str) and (
            message.startswith(
                "Requested token count exceeds the model's maximum context length"
            )
            or message.startswith(
                "Multimodal prompt is too long after expanding multimodal tokens. "
                "After expanding len(req.origin_input_ids_unpadded)="
            )
            or (
                message.startswith("The input (")
                and "is longer than the model's context length (" in message
            )
        )

    @staticmethod
    def build_server_env(env: Mapping[str, str]) -> dict[str, str]:
        _env = dict(env)
        triton_cache_path = _env.get("TRITON_CACHE_PATH", TRITON_CACHE_PATH)
        _env["TRITON_CACHE_PATH"] = os.path.join(triton_cache_path, str(uuid.uuid4()))
        return _env

    def build_generation_request(
        self, req: ModelRequest, with_lora: bool, version: int
    ) -> HttpRequest:
        """Build SGLang generation request."""
        gconfig = req.gconfig
        stop_token_ids = gconfig.stop_token_ids
        stop = gconfig.stop

        if gconfig.use_beam_search:
            raise NotImplementedError(
                "Currently Beam search is not supported in SGLang backend."
            )

        sample_params = {
            "top_p": gconfig.top_p,
            "top_k": gconfig.top_k,
            "max_new_tokens": gconfig.max_new_tokens,
            "temperature": 0.0 if gconfig.greedy else gconfig.temperature,
            "stop_token_ids": stop_token_ids,
            "ignore_eos": gconfig.ignore_eos,
            "skip_special_tokens": gconfig.skip_special_tokens,
            "frequency_penalty": gconfig.frequency_penalty,
        }
        if gconfig._sampling_mask_transfer:
            from areal.infra.sampling_mask.lifetime import LEASE_KEY, validate_lease

            sample_params["custom_params"] = {
                "areal_sampling_mask_version": version,
                LEASE_KEY: validate_lease(req.metadata.get(LEASE_KEY)),
            }
        if stop:
            sample_params["stop"] = stop
        if gconfig.seed is not None:
            sample_params["sampling_seed"] = gconfig.seed

        payload = {
            **image_request_kwargs(req),
            "image_data": req.image_data,  # ImageObject or str
            "sampling_params": sample_params,
            "return_logprob": True,
            "stream": False,
        }

        if req.video_data is not None:
            payload["video_data"] = req.video_data
            # Video timestamp/frame expansion starts from the compact template,
            # while req.input_ids retains the actor's expanded training context.
            wire_ids = req.metadata.get("sglang_video_input_ids")
            if wire_ids is not None:
                if (
                    not isinstance(wire_ids, list)
                    or not wire_ids
                    or any(type(token) is not int or token < 0 for token in wire_ids)
                ):
                    raise ValueError(
                        "sglang_video_input_ids must be nonempty token IDs"
                    )
                prompt_length = req.metadata.get("sglang_video_prompt_length")
                if type(prompt_length) is not int or not 0 < prompt_length <= len(
                    req.input_ids
                ):
                    raise ValueError(
                        "sglang_video_prompt_length must identify the expanded prompt"
                    )
                # Partial rollout appends accepted output to req.input_ids before
                # resubmitting. Preserve that suffix across the wire conversion.
                payload["input_ids"] = wire_ids + req.input_ids[prompt_length:]

        if gconfig.score_centering_top_k:
            from areal.utils.score_centering import validate_sampling

            validate_sampling(gconfig)
            payload["top_logprobs_num"] = gconfig.score_centering_top_k

        # Add return_routed_experts to payload if set
        if req.metadata.get("return_routed_experts", False):
            payload["return_routed_experts"] = True
        # Add LoRA if initialized
        if with_lora:
            lora_name = gconfig.lora_name
            if not lora_name:
                raise ValueError(
                    "LoRA name (gconfig.lora_name) is required when use_lora is enabled."
                )
            payload["lora_path"] = get_versioned_lora_name(lora_name, version)

        return HttpRequest(endpoint="/generate", payload=payload)

    def parse_generation_response(
        self, response: dict[str, Any]
    ) -> HttpGenerationResult:
        """Parse SGLang generation response."""
        meta_info = response["meta_info"]
        finish_reason = meta_info["finish_reason"]
        stop_reason = finish_reason["type"]
        stop_message = finish_reason.get("message", "")
        if (
            stop_reason == "abort"
            and finish_reason.get("status_code") == 503
            and stop_message == "Request running timeout reached."
        ):
            raise ModelExecutionTimeoutError()

        # Extract routed_experts information if available
        routed_experts = meta_info.get("routed_experts", None)
        if routed_experts is not None:
            routed_experts = decode_sglang_routed_experts(
                routed_experts,
                prompt_tokens=meta_info["prompt_tokens"],
                completion_tokens=meta_info["completion_tokens"],
                source="v1 SGLangBackend",
            )

        # Speculative-decoding acceptance metrics (present only when SGLang is
        # launched with a speculative_algorithm; None otherwise).
        spec_accept_rate = meta_info.get("spec_accept_rate")
        spec_accept_length = meta_info.get("spec_accept_length")

        if stop_reason == "abort" and stop_message.startswith("Abort before prefill"):
            return HttpGenerationResult(
                output_tokens=[],
                output_logprobs=[],
                stop_reason=stop_reason,
                routed_experts=routed_experts,
                spec_accept_rate=spec_accept_rate,
                spec_accept_length=spec_accept_length,
            )

        output_tokens = [x[1] for x in meta_info["output_token_logprobs"]]
        output_logprobs = [x[0] for x in meta_info["output_token_logprobs"]]

        from areal.utils.score_centering import parse_sampler_heads

        head_ids, head_logprobs = parse_sampler_heads(meta_info, output_tokens)
        return HttpGenerationResult(
            sampling_mask_refs=meta_info.get("sampling_mask_refs"),
            sampler_head_ids=head_ids,
            sampler_head_logprobs=head_logprobs,
            output_tokens=output_tokens,
            output_logprobs=output_logprobs,
            stop_reason=stop_reason,
            routed_experts=routed_experts,
            spec_accept_rate=spec_accept_rate,
            spec_accept_length=spec_accept_length,
        )

    def build_score_request(
        self, input_ids: list[int], target_len: int, with_lora: bool, version: int
    ) -> HttpRequest:
        payload: dict[str, Any] = {
            "input_ids": input_ids,
            "sampling_params": {
                "max_new_tokens": 1,
                "temperature": 0.0,
            },
            "return_logprob": True,
            "logprob_start_len": max(0, len(input_ids) - target_len - 1),
            "top_logprobs_num": 0,
            "stream": False,
        }
        if with_lora:
            raise NotImplementedError(
                "LoRA scoring request is not supported in SGLang teacher compute_logp yet."
            )
        return HttpRequest(endpoint="/generate", payload=payload)

    def parse_score_response(
        self, response: dict[str, Any], target_len: int
    ) -> list[float]:
        meta_info = response.get("meta_info")
        if meta_info is None:
            raise ValueError("SGLang response missing meta_info for score request")
        # SGLang returns [logprob, token_id, ...]
        all_logprobs = [float(x[0]) for x in meta_info.get("input_token_logprobs", [])]
        if len(all_logprobs) < target_len:
            raise ValueError(
                f"SGLang returned insufficient input_token_logprobs: {len(all_logprobs)} < {target_len}"
            )
        return all_logprobs[-target_len:]

    def build_disk_weight_update_requests(
        self, meta: WeightUpdateMeta
    ) -> WeightUpdateRequests:
        """Build SGLang disk weight update requests."""
        if meta.use_lora:
            if not meta.lora_name:
                raise ValueError("LoRA name is required for LoRA update.")
            if meta.version is None:
                raise ValueError("Version is required for LoRA update.")
            lora_name = get_versioned_lora_name(meta.lora_name, meta.version)
            # Load new LoRA (best_effort: if already registered, SGLang
            # returns 400 which is silently ignored).
            requests = [
                HttpRequest(
                    endpoint="/load_lora_adapter",
                    payload={"lora_name": lora_name, "lora_path": str(meta.path)},
                    best_effort=True,
                ),
            ]
            # Unload the version that has fallen outside the retention window so
            # sglang does not accumulate one adapter per train step (which leaks
            # VRAM and eventually hangs). Kept versions cover off-policy rollouts
            # (max_head_offpolicyness). Best-effort: the stale adapter may have
            # already been evicted or never loaded.
            keep = meta.lora_keep_versions
            if keep > 0 and meta.version - keep >= 0:
                stale_name = get_versioned_lora_name(
                    meta.lora_name, meta.version - keep
                )
                requests.append(
                    HttpRequest(
                        endpoint="/unload_lora_adapter",
                        payload={"lora_name": stale_name},
                        best_effort=True,
                    )
                )
            return WeightUpdateRequests(requests=requests)
        else:
            # Full model update
            return WeightUpdateRequests(
                requests=[
                    HttpRequest(
                        endpoint="/update_weights_from_disk",
                        payload={
                            "model_path": str(meta.path),
                            "abort_all_requests": True,
                        },
                    )
                ]
            )

    def build_distributed_weight_update_requests(
        self, meta: WeightUpdateMeta, param_specs: list[ParamSpec]
    ) -> WeightUpdateRequests:
        """Build SGLang distributed weight update requests.

        Note: SGLang distributed weight update (NCCL-based) does not support LoRA.
        For LoRA weight updates with SGLang, use disk-based update mode instead.
        """
        if meta.use_lora:
            raise ValueError(
                "SGLang distributed (XCCL/NCCL) weight update does not support LoRA. "
                "Use weight_update_mode='disk' for LoRA weight updates with SGLang."
            )
        return WeightUpdateRequests(
            requests=[
                HttpRequest(
                    endpoint="/update_weights_from_distributed",
                    payload={
                        "names": [pspec.name for pspec in param_specs],
                        "dtypes": [pspec.dtype for pspec in param_specs],
                        "shapes": [pspec.shape for pspec in param_specs],
                        "group_name": meta.nccl_group_name,
                        "abort_all_requests": True,
                    },
                )
            ]
        )

    def build_init_weights_group_request(
        self, addr: str, server_idx: int, meta: WeightUpdateMeta
    ) -> HttpRequest:
        """Build SGLang init weights group request.

        Supports two scenarios:

        1. **PP=1** (original): Single NCCL group spanning all TP workers across
           all DP instances. ``rank_offset`` is based on ``tp_size``.

        2. **PP>1, per-PP-rank groups**: The training engine creates a separate
           NCCL group per PP stage. The group name encodes the PP rank
           (e.g., ``update_weight_group_0``). Only sglang workers at that PP
           rank participate, so ``rank_offset`` is based on ``tp_size`` only,
           ``world_size = n_servers * tp_size + 1``, and ``pp_rank`` is
           included in the payload.

        All three training engines (Megatron, FSDP, Archon) use per-PP-rank
        group naming (``update_weight_group_{pp_rank}``) when PP>1, so the
        per-PP-rank path is always taken for PP>1.
        """
        assert meta.gen_allocation is not None
        gen_parallel = meta.gen_allocation.parallel
        group_name = meta.nccl_group_name
        theta_native = (
            os.environ.get("AREAL_SGLANG_FORK", "").strip().lower() == "theta"
        )
        if theta_native and gen_parallel.pp_size != 1:
            # Theta's native update group identifies workers by TP rank only;
            # it has no pp_rank request field or per-PP-stage dispatch.
            raise ValueError(
                "Theta SGLang native NCCL weight updates require rollout pp_size=1. "
                "Training pipeline parallelism can still be used."
            )

        # Determine if training side uses per-PP-rank groups.
        # Per-PP-rank groups are identified by group names ending with _{digit}
        # and pp_size > 1. All engines use this pattern when PP>1.
        per_pp_groups = False
        if gen_parallel.pp_size > 1:
            try:
                _suffix = group_name.rsplit("_", 1)[-1]
                int(_suffix)
                per_pp_groups = True
            except (ValueError, IndexError):
                per_pp_groups = False

        if per_pp_groups:
            # Scenario 2: PP>1 with per-PP-rank groups.
            # Extract pp_rank from the group name suffix.
            pp_rank = int(group_name.rsplit("_", 1)[-1])

            tp_size = gen_parallel.tp_size
            pp_size = gen_parallel.pp_size
            # gen_parallel.world_size = dp_size * tp_size * pp_size on the
            # inference side. n_servers (number of sglang server replicas)
            # therefore equals dp_size whether or not DP-attention is
            # configured: the AReaL allocation always materialises one server
            # replica per DP shard, each running ``tp_size * pp_size`` workers.
            n_servers = gen_parallel.world_size // (tp_size * pp_size)

            # Each server contributes exactly ``tp_size`` workers per PP stage.
            # Across all replicas this PP stage has ``n_servers * tp_size``
            # inference workers (= dp_size * tp_size), all of which join the
            # per-PP NCCL group together with the trainer.
            rank_offset = 1 + server_idx * tp_size

            # world_size for this group: TP workers across all DP replicas at
            # this PP rank + 1 (trainer).
            world_size = n_servers * tp_size + 1

            payload = {
                "master_address": format_host_for_url(meta.nccl_master_address),
                "master_port": str(meta.nccl_master_port),
                "rank_offset": rank_offset,
                "world_size": world_size,
                "backend": current_platform.communication_backend,
                "group_name": group_name,
                "pp_rank": pp_rank,
            }
        else:
            instance_size = gen_parallel.tp_size * gen_parallel.pp_size
            rank_offset = 1 + server_idx * instance_size
            payload = {
                "master_address": format_host_for_url(meta.nccl_master_address),
                "master_port": str(meta.nccl_master_port),
                "rank_offset": rank_offset,
                "world_size": gen_parallel.world_size + 1,
                "backend": current_platform.communication_backend,
                "group_name": group_name,
            }

        if theta_native:
            # Native Theta validates this field as an integer with msgspec.
            payload["master_port"] = int(meta.nccl_master_port)

        return HttpRequest(endpoint="/init_weights_update_group", payload=payload)

    def get_pause_request(self, mode: str | None = None) -> HttpRequest:
        """Get SGLang pause request."""
        payload = {} if mode is None else {"mode": mode}
        return HttpRequest(endpoint="/pause_generation", payload=payload)

    def get_pause_requests(self) -> list[HttpRequest]:
        """Pause in two steps so memory can be released safely.

        The first request keeps SGLang's default mode, which aborts in-flight
        requests and returns their partial output so the client resumes them by
        extending the prompt. That also leaves the scheduler fully idle, which
        SGLang requires before releasing memory.

        The second request looks redundant because Scheduler.pause_generation
        sets its paused flag unconditionally, but the abort path never reaches
        the scheduler: TokenizerManager forwards the request only for non-abort
        modes, and otherwise just drains via abort_request(). Abort therefore
        raises the tokenizer's own gate while the scheduler keeps scheduling.
        Only an in-place pause raises the scheduler flag that the colocate loop
        watches before it services awex work, and by then the abort has already
        left nothing for that mode to retain.
        """
        return [
            self.get_pause_request(),
            self.get_pause_request(mode="in_place"),
        ]

    def get_resume_request(self) -> HttpRequest:
        """Get SGLang resume request."""
        return HttpRequest(endpoint="/continue_generation", payload={})

    def get_abort_all_request(self) -> HttpRequest:
        """Get SGLang abort all requests."""
        return HttpRequest(endpoint="/abort_request", payload={"abort_all": True})

    def get_health_check_request(self) -> HttpRequest:
        """Get SGLang readiness check request."""
        return HttpRequest(endpoint=self._readiness_endpoint, payload={}, method="GET")

    def get_offload_request(self, tags: list[str] | None = None) -> HttpRequest:
        """Get SGLang offload request."""
        payload = {"tags": tags} if tags is not None else {}
        return HttpRequest(endpoint="/release_memory_occupation", payload=payload)

    def get_onload_request(self, tags: list[str] | None = None) -> HttpRequest:
        """Get SGLang onload request.

        Parameters:
        ----------
        tags: list[str], optional
            Available tags for multi-stage resume: weights, kv_cache, cuda_graph
        """
        payload = {"tags": tags} if tags is not None else {}
        return HttpRequest(endpoint="/resume_memory_occupation", payload=payload)

    def launch_server(self, server_args: dict[str, Any]) -> subprocess.Popen:
        """Launch SGLang server subprocess."""
        if server_args.get("nccl_port") is None and not server_args.get(
            "dist_init_addr"
        ):
            # SGLang's automatic port is in the OS ephemeral range and can be
            # claimed by an outgoing connection before its TCPStore starts.
            server_args["nccl_port"] = find_free_ports(
                1,
                exclude_ports={server_args["port"]} if "port" in server_args else None,
            )[0]
        if server_args.get("enable_multimodal") and not server_args.get(
            "skip_tokenizer_init", False
        ):
            logger.warning(
                "SGLang multimodal rollout is running with "
                "skip_tokenizer_init=False. Requests that send processor-expanded "
                "input IDs together with image data may be processed again by the "
                "server. Set skip_tokenizer_init=True for VLM rollout recipes."
            )
        awex_meta_addr = server_args.pop(
            "awex_meta_server_addr", None
        ) or os.environ.get("AWEX_META_SERVER_ADDR")
        awex_colocate = server_args.pop("awex_colocate_mode", False)
        theta_native = os.environ.get(
            "AREAL_SGLANG_FORK", ""
        ).strip().lower() == "theta" and not (awex_colocate or awex_meta_addr)
        if theta_native:
            if server_args.get("pp_size", 1) != 1:
                raise ValueError(
                    "Theta SGLang native NCCL weight updates require rollout pp_size=1."
                )
            if server_args.get("dp_size", 1) != 1 and not server_args.get(
                "enable_dp_attention", False
            ):
                raise ValueError(
                    "Theta SGLang native NCCL weight updates require server dp_size=1 "
                    "unless enable_dp_attention=True. Use separate rollout replicas "
                    "for data parallelism."
                )
            if server_args.get("speculative_algorithm"):
                raise ValueError(
                    "Theta SGLang native NCCL weight updates do not update the draft "
                    "model. Disable speculative decoding for this rollout path."
                )
        self._readiness_endpoint = (
            "/model_info" if awex_colocate or awex_meta_addr else "/health"
        )
        # `_awex_gpus_per_server` is injected by the controller exclusively for
        # real colocation. Resolve base_gpu_id in the worker because scheduler
        # device isolation is only observable here, after Local/Slurm/Ray launch.
        awex_gpus_per_server = server_args.pop("_awex_gpus_per_server", None)
        awex_transfer_rank_base = server_args.pop("_awex_transfer_rank_base", None)
        if awex_gpus_per_server is not None:
            fallback_base_gpu_id = int(server_args.get("base_gpu_id", 0))
            base_gpu_id, source = _resolve_colocated_base_gpu_id(
                os.environ,
                int(awex_gpus_per_server),
                fallback_base_gpu_id,
            )
            server_args["base_gpu_id"] = base_gpu_id
            if awex_transfer_rank_base is None:
                # Isolated devices start at logical zero but retain a dense
                # transfer offset. Otherwise follow actual worker placement:
                # controller enumeration need not match Slurm's local order.
                awex_transfer_rank_base = (
                    fallback_base_gpu_id
                    if _has_isolated_device_namespace(
                        os.environ, int(awex_gpus_per_server)
                    )
                    else base_gpu_id
                )
            logger.info(
                "AWEX colocate base_gpu_id=%s resolved from %s "
                "(gpus_per_server=%s, requested=%s, transfer_rank_base=%s)",
                base_gpu_id,
                source,
                awex_gpus_per_server,
                fallback_base_gpu_id,
                awex_transfer_rank_base,
            )
        sampling_mask_top_k = server_args.pop("_sampling_mask_top_k", None)
        sampling_mask_receivers = server_args.pop("_sampling_mask_receivers", 0)
        # Accept historical configs; workflow leases now own mask lifetime.
        server_args.pop("_sampling_mask_retained_versions", None)
        if sampling_mask_top_k is not None:
            server_args["skip_server_warmup"] = True
        dspark = server_args.get("speculative_algorithm") == "DSPARK"
        if dspark and server_args.get("enable_memory_saver"):
            # The actor refreshes target weights only. Preserve the frozen draft
            # when SGLang releases its weight allocations between rollouts.
            server_args["enable_draft_weights_cpu_backup"] = True
        joint_dspark = sampling_mask_top_k is not None and dspark
        if joint_dspark:
            from areal.engine.sglang_sampling_mask_plugin import (
                JOINT_DSPARK,
                integration_version,
            )

            if integration_version() != "0.5.20":
                raise ValueError(
                    "DSpark sampling-mask verification requires SGLang 0.5.20"
                )
            server_args = _dspark_server_args(server_args)
            server_args["speculative_algorithm"] = JOINT_DSPARK
            if (
                server_args.get("enable_dp_attention")
                and server_args.get("dp_size", 1) > 1
            ):
                server_args["enable_dp_lm_head"] = True
        cmd = SGLangConfig.build_cmd_from_args(server_args)
        _env = self.build_server_env(os.environ)
        _env.setdefault("PYTHONFAULTHANDLER", "1")
        if sampling_mask_top_k is not None:
            _env["NCCL_CUMEM_ENABLE"] = "1"
            _env["AREAL_SAMPLING_MASK_TRANSFER"] = "1"
            _env["AREAL_SAMPLING_MASK_TOP_K"] = str(sampling_mask_top_k)
            _env["AREAL_SAMPLING_MASK_RECEIVERS"] = str(sampling_mask_receivers)
        if joint_dspark:
            _env["SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"] = "0"
        if awex_transfer_rank_base is not None:
            _env["AWEX_TRANSFER_RANK_BASE"] = str(awex_transfer_rank_base)

        awex_graph_memory_saver = bool(
            (awex_colocate or awex_meta_addr)
            and server_args.get("enable_memory_saver", False)
        )
        if awex_graph_memory_saver:
            # SGLang 0.5.10 gates CUDA-graph region registration separately
            # from --enable-memory-saver. This must be set before graph capture.
            _env.setdefault("SGLANG_MEMORY_SAVER_CUDA_GRAPH", "1")

        drop_ld_preload_default = "1" if (awex_colocate or awex_meta_addr) else "0"
        if _env.get(
            "AREAL_SGLANG_DROP_LD_PRELOAD", drop_ld_preload_default
        ).strip().lower() in {
            "1",
            "true",
            "yes",
            "y",
            "on",
        }:
            dropped = _env.pop("LD_PRELOAD", "")
            dropped_tms = {
                key: _env.pop(key)
                for key in ("TMS_INIT_ENABLE", "TMS_INIT_ENABLE_CPU_BACKUP")
                if key in _env
            }
            logger.info(
                "Dropping training TMS environment for SGLang child: "
                "LD_PRELOAD=%s, TMS=%s",
                dropped,
                dropped_tms,
            )

        if awex_colocate or awex_meta_addr:
            sglang_entrypoints = (
                "sglang.launch_server",
                "areal.v2.inference_service.sglang.launch_server",
            )
            cmd = [
                "areal.engine.awex.plugins.sglang_plugin"
                if c in sglang_entrypoints
                else c
                for c in cmd
            ]
            if awex_meta_addr:
                _env["AWEX_META_SERVER_ADDR"] = awex_meta_addr
            logger.info("AWEX mode: using awex_sglang_plugin entry, cmd=%s", cmd[:4])
        elif theta_native or joint_dspark:
            # The pinned Theta fork exposes the native distributed-update API.
            # AReaL's v2 scheduler wrapper targets a different SGLang API and
            # must not be imported for this opt-in, non-AWEX rollout path.
            cmd = [
                "sglang.launch_server"
                if c == "areal.v2.inference_service.sglang.launch_server"
                else c
                for c in cmd
            ]
            logger.info("Using native SGLang entry, cmd=%s", cmd[:4])

        from areal.engine.sglang_model_patches import wrap_server_command

        return subprocess.Popen(
            wrap_server_command(cmd),
            env=_env,
            stdout=sys.stdout,
            stderr=sys.stdout,
        )


class RemoteSGLangEngine(InferenceEngine):
    """SGLang remote inference engine.

    This class delegates all functionality to RemoteInfEngine with
    an SGLangBackend implementation. It maintains the same public API.

    Parameters
    ----------
    config : InferenceEngineConfig
        Configuration for the inference engine
    """

    def __init__(self, config: InferenceEngineConfig):
        self.config = config
        # Pure composition - create internal engine with SGLang backend
        self._engine = RemoteInfEngine(config, SGLangBackend())

    @classmethod
    def from_pretrained(
        cls,
        tokenizer_path: str | None = None,
        dp_size: int = 1,
        max_concurrent_rollouts: int | None = None,
        **kwargs,
    ) -> "RemoteInfEngine":
        """Create a RemoteInfEngine without kwargs instead of InferenceEngineConfig.

        Parameters
        ----------
        tokenizer_path: str | None = None
            Path to the tokenizer
        dp_size : int
            Data parallelism size
        max_concurrent_rollouts : int | None
            Maximum concurrent rollouts
        **kwargs : dict
            Additional config parameters passed to InferenceEngineConfig

        Returns
        -------
        RemoteInfEngine
        """

        backend_str = f"sglang:d{dp_size}"

        config = InferenceEngineConfig(
            backend=backend_str,
            max_concurrent_rollouts=max_concurrent_rollouts,
            tokenizer_path=tokenizer_path,
            **kwargs,
        )

        engine = cls(config)

        return engine

    def initialize(
        self,
        engine_id: str | None = None,
        addr: str | list[str] | None = None,
        train_data_parallel_size: int | None = None,
    ):
        """Initialize the engine by discovering and connecting to servers."""
        if train_data_parallel_size is None:
            train_data_parallel_size = ModelAllocation.from_str(
                self.config.backend, name="rollout"
            ).parallel.data_parallel_size
        return self._engine.initialize(engine_id, addr, train_data_parallel_size)

    def destroy(self):
        """Destroy the engine and clean up resources."""
        return self._engine.destroy()

    @property
    def route_client(self):
        return self._engine.route_client

    def configure_backend_routing(self, **kwargs) -> None:
        self._engine.configure_backend_routing(**kwargs)

    def set_sender_state(self, paused: bool, control_seq: int) -> None:
        self._engine.set_sender_state(paused, control_seq)

    async def close_backend_session(self, session_id: str) -> None:
        await self._engine.close_backend_session(session_id)

    @property
    def initialized(self) -> bool:
        return self._engine.initialized

    @property
    def workflow_executor(self) -> WorkflowExecutor:
        """Get the workflow executor of the inference engine."""
        return self._engine.workflow_executor

    def set_version(self, version: int):
        """Set the current weight version."""
        return self._engine.set_version(version)

    def get_version(self) -> int:
        """Get the current weight version."""
        return self._engine.get_version()

    def set_proxy_gateway_addr(self, addr: str) -> None:
        return self._engine.set_proxy_gateway_addr(addr)

    async def agenerate(self, req: ModelRequest) -> ModelResponse:
        """Asynchronously generate a response for the given request."""
        return await self._engine.agenerate(req)

    def init_weights_update_group(
        self, meta: WeightUpdateMeta, xccl_group_ranks: list[int] | None = None
    ) -> Future[None]:
        """Initialize the weight update process group."""
        return self._engine.init_weights_update_group(
            meta, xccl_group_ranks=xccl_group_ranks
        )

    def update_weights_from_distributed(
        self, meta: WeightUpdateMeta, param_specs: list[ParamSpec]
    ) -> Future[None]:
        """Update weights from distributed memory."""
        return self._engine.update_weights_from_distributed(meta, param_specs)

    def update_weights_from_disk(self, meta: WeightUpdateMeta) -> Future[None]:
        """Update weights from disk."""
        return self._engine.update_weights_from_disk(meta)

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
        """Submit a request to the inference engine."""
        return self._engine.submit(
            data=data,
            workflow=workflow,
            workflow_kwargs=workflow_kwargs,
            should_accept_fn=should_accept_fn,
            should_accept_kwargs=should_accept_kwargs,
            group_size=group_size,
            min_usable_group_size=min_usable_group_size,
            task_id=task_id,
            callback_addr=callback_addr,
            is_eval=is_eval,
            proxy_addr=proxy_addr,
            reward_normalization=reward_normalization,
            reward_normalization_use_std=reward_normalization_use_std,
            drop_incomplete_group=drop_incomplete_group,
        )

    def wait(
        self, count: int, timeout: float | None = None, raise_timeout: bool = True
    ) -> list[dict[str, Any] | None]:
        """Wait for a specified number of requests to complete."""
        return self._engine.wait(count, timeout, raise_timeout)

    def get_rollout_result(
        self, task_id: int, timeout: float | None = None, raise_timeout: bool = True
    ) -> dict[str, Any] | None:
        """Transfer the trajectory and quality metrics to the rollout consumer."""
        return self._engine.get_rollout_result(task_id, timeout, raise_timeout)

    def wait_for_task(
        self, task_id: int, timeout: float | None = None, raise_timeout: bool = True
    ) -> dict[str, Any] | None:
        """Wait for a specific task to complete by task_id."""
        return self._engine.wait_for_task(task_id, timeout, raise_timeout)

    def _wait_for_task_result(
        self, task_id: int, timeout: float | None = None, raise_timeout: bool = True
    ) -> WorkflowTaskResult | None:
        return self._engine._wait_for_task_result(task_id, timeout, raise_timeout)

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
    ) -> dict[str, Any]:
        """Submit a batch of requests and wait for results.

        This method does not support asynchronous rollout and should be used for offline
        data collection or debugging, not in production experiments.
        """
        return self._engine.rollout_batch(
            data=data,
            workflow=workflow,
            workflow_kwargs=workflow_kwargs,
            group_size=group_size,
            min_usable_group_size=min_usable_group_size,
            reward_normalization=reward_normalization,
            reward_normalization_use_std=reward_normalization_use_std,
            drop_incomplete_group=drop_incomplete_group,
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
    ):
        """Asynchronously submit and wait until a full batch is ready."""
        return self._engine.prepare_batch(
            dataloader=dataloader,
            workflow=workflow,
            workflow_kwargs=workflow_kwargs,
            should_accept_fn=should_accept_fn,
            should_accept_kwargs=should_accept_kwargs,
            group_size=group_size,
            min_usable_group_size=min_usable_group_size,
            dynamic_bs=dynamic_bs,
            reward_normalization=reward_normalization,
            reward_normalization_use_std=reward_normalization_use_std,
            drop_incomplete_group=drop_incomplete_group,
        )

    def compute_logp(self, data: list[dict[str, Any]]) -> list[torch.Tensor]:
        return self._engine.compute_logp(data)

    def pause(self):
        return self._engine.pause()

    def resume(self):
        return self._engine.resume()

    def pause_generation(self):
        return self._engine.pause_generation()

    def continue_generation(self):
        return self._engine.continue_generation()

    def launch_server(self, server_args: dict[str, Any]) -> LocalInfServerInfo:
        return self._engine.launch_server(server_args)

    def teardown_server(self):
        return self._engine.teardown_server()

    def offload(self, tags: list[str] | None = None):
        logger.info("RemoteSGLangEngine.offload(tags=%s) called", tags)
        result = self._engine.offload(tags=tags)
        logger.info("RemoteSGLangEngine.offload(tags=%s) done", tags)
        return result

    def abort_all_requests(self):
        return self._engine.abort_all_requests()

    def onload(self, tags: list[str] | None = None):
        return self._engine.onload(tags=tags)

    def export_stats(self) -> dict[str, float]:
        result = stats_tracker.export_all(reduce_group=None)
        executor = self._engine._workflow_executor
        if executor is not None:
            result.update(executor.consumed_metrics.export())
        return result

    @classmethod
    def as_controller(cls, config: InferenceEngineConfig, scheduler: Scheduler):
        if config._version == "v2":
            from areal.v2.inference_service.controller.controller import (
                RolloutControllerV2,
            )

            return RolloutControllerV2(config=config, scheduler=scheduler)
        return RolloutController(cls, config=config, scheduler=scheduler)

    def clear_batches(self, shard_ids: list[str] | None = None) -> None:
        """Drain this worker's client-side RTensor fetch buffer.

        Called via RPC by ``TrainController.clear_batches`` at step end so
        cross-node consumer DP heads release cached tensors. See #1209.
        Non-DP-head ranks receive no positional args via
        ``_call_workers`` (see train_controller.py:575-577) — accept the
        no-args call and noop, since their ``_fetch_buffer`` is empty.
        """
        from areal.infra.rpc.rtensor import clear_fetch_buffer

        if shard_ids:
            clear_fetch_buffer(shard_ids)

    def fetch_buffer_stats(self) -> dict[str, int]:
        """Expose local fetch-buffer stats for post-step drain verification."""
        from areal.infra.rpc.rtensor import fetch_buffer_stats

        return fetch_buffer_stats()

    def save_perf_tracer(self, step: int | None = None, force: bool = False) -> None:
        perf_tracer.save(step=step, force=force)

    def config_perf_tracer(
        self, config: PerfTracerConfig, rank: int, role: str
    ) -> None:
        if perf_tracer.is_configured():
            return
        perf_tracer.configure(config, rank=rank, role=role)
