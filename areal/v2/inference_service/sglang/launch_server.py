# SPDX-License-Identifier: Apache-2.0

# ---------------------------------------------------------------------------
# Adapted from sglang.srt.entrypoints.http_server.launch_server
# (SGLang commit pinned in this repo).
#
# AReaL additions are between # ---- BEGIN AREAL ---- / # ---- END AREAL ----
# markers. Everything else mirrors the upstream launch_server flow.
# ---------------------------------------------------------------------------

from __future__ import annotations

import os
import sys


# ---- BEGIN AREAL ----
def normalize_rocm_attention_backend(server_args) -> bool:
    """Replace fa3, which sgl_kernel does not ship on ROCm, with a ROCm backend."""
    import torch

    from areal.utils import logging

    if (
        torch.version.hip is None
        or getattr(server_args, "attention_backend", None) != "fa3"
    ):
        return False
    # aiter is SGLang's own ROCm default, but deterministic inference only
    # accepts flashinfer, fa3 and triton.
    backend = (
        "triton"
        if getattr(server_args, "enable_deterministic_inference", False)
        else "aiter"
    )
    server_args.attention_backend = backend
    logging.getLogger("SGLangLaunchServer").info(
        "attention_backend='fa3' is unavailable on ROCm; using %r instead.", backend
    )
    return True


def normalize_sm8x_attention_backend(server_args) -> bool:
    """Replace fa3 with triton on CUDA SM8x GPUs with SGLang >= 0.5.20.

    SGLang 0.5.20 precomputes FA3 scheduler_metadata during decode CUDA graph
    capture with max_seqlen_k=1 (num_splits=1 -> no semaphore on arch < 90),
    whereas forward_decode infers seqlen_k from page_table (num_splits > 1 ->
    semaphore required), triggering a shape mismatch (sgl-project/sglang#22800).
    """
    import torch

    from areal.utils import logging, pkg_version

    if (
        torch.version.hip is not None
        or getattr(server_args, "attention_backend", None) != "fa3"
        or not pkg_version.is_version_greater_or_equal("sglang", "0.5.20")
        or not torch.cuda.is_available()
    ):
        return False

    device_id = getattr(server_args, "base_gpu_id", 0) or 0
    try:
        major, minor = torch.cuda.get_device_capability(device_id)
    except Exception:
        major, minor = torch.cuda.get_device_capability(0)

    if major != 8:
        return False

    server_args.attention_backend = "triton"
    logging.getLogger("SGLangLaunchServer").info(
        "attention_backend='fa3' hits a decode CUDA graph scheduler_metadata "
        "shape mismatch on SM%d%d with SGLang >= 0.5.20; using 'triton' instead.",
        major,
        minor,
    )
    return True


def normalize_attention_backend(server_args) -> bool:
    """Normalize SGLang attention backend defaults for the current device."""
    return normalize_rocm_attention_backend(
        server_args
    ) or normalize_sm8x_attention_backend(server_args)


def apply_admin_api_key_from_env(server_args) -> bool:
    """Populate SGLang >= 1.0 ``admin_api_key`` from ``SGLANG_ADMIN_API_KEY``."""
    if not hasattr(server_args, "admin_api_key") or getattr(
        server_args, "admin_api_key", None
    ):
        return False
    admin_api_key = os.environ.get("SGLANG_ADMIN_API_KEY")
    if not admin_api_key:
        return False
    server_args.admin_api_key = admin_api_key
    return True


# ---- END AREAL ----


def areal_launch_server(server_args) -> None:
    # ---- BEGIN AREAL ----
    from areal.engine.sglang_processors._token_counts import (
        install_qwen_vl_image_token_count_compat,
    )
    from areal.v2.inference_service.sglang.routed_experts_compat import (
        normalize_routed_experts_server_args,
    )
    # ---- END AREAL ----

    # ---- BEGIN AREAL ----
    install_qwen_vl_image_token_count_compat()
    normalize_routed_experts_server_args(server_args)
    normalize_attention_backend(server_args)
    apply_admin_api_key_from_env(server_args)
    if hasattr(server_args, "resolve_once"):
        server_args.resolve_once()
    # ---- END AREAL ----

    from sglang.srt.entrypoints.engine import Engine, init_tokenizer_manager
    from sglang.srt.entrypoints.http_server import (
        _execute_server_warmup,
        _setup_and_run_http_server,
        app,
    )
    from sglang.srt.environ import envs
    from sglang.srt.managers.detokenizer_manager import run_detokenizer_process

    # ---- BEGIN AREAL ----
    from areal.v2.inference_service.sglang.awex import (
        register_awex_endpoints,
    )
    from areal.v2.inference_service.sglang.rpc_proxy import RpcProxy
    from areal.v2.inference_service.sglang.scheduler import (
        areal_run_scheduler_process,
        create_result_ipc,
    )
    # ---- END AREAL ----

    # AReaL's AWEX endpoints are registered on the Python HTTP app. The Rust
    # server bypasses that app and cannot serve these endpoints.
    if envs.SGLANG_RUST_SERVER.get():
        raise RuntimeError(
            "AReaL's SGLang AWEX endpoints require the Python HTTP server"
        )

    # ---- BEGIN AREAL ----
    result_ipc = create_result_ipc()
    # ---- END AREAL ----

    (
        tokenizer_manager,
        template_manager,
        port_args,
        scheduler_init_result,
        subprocess_watchdog,
        *extra_launch_outputs,
    ) = Engine._launch_subprocesses(
        server_args=server_args,
        init_tokenizer_manager_func=init_tokenizer_manager,
        # ---- BEGIN AREAL ----
        run_scheduler_process_func=areal_run_scheduler_process,
        # ---- END AREAL ----
        run_detokenizer_process_func=run_detokenizer_process,
    )
    weight_cache_daemon_procs = extra_launch_outputs[0] if extra_launch_outputs else []

    if tokenizer_manager is None:
        if weight_cache_daemon_procs and hasattr(
            Engine, "_terminate_weight_cache_daemons"
        ):
            Engine._terminate_weight_cache_daemons(weight_cache_daemon_procs)
        raise RuntimeError("SGLang did not create a Python tokenizer manager")

    rpc_proxy = None
    try:
        # ---- BEGIN AREAL ----
        rpc_proxy = RpcProxy(port_args, result_ipc)
        register_awex_endpoints(app, rpc_proxy)
        # ---- END AREAL ----
        _setup_and_run_http_server(
            server_args,
            tokenizer_manager,
            template_manager,
            port_args,
            scheduler_init_result.scheduler_infos,
            subprocess_watchdog,
            execute_warmup_func=_execute_server_warmup,
        )
    finally:
        # ---- BEGIN AREAL ----
        if rpc_proxy is not None:
            rpc_proxy.close()
        if weight_cache_daemon_procs and hasattr(
            Engine, "_terminate_weight_cache_daemons"
        ):
            Engine._terminate_weight_cache_daemons(weight_cache_daemon_procs)
        # ---- END AREAL ----


if __name__ == "__main__":
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    try:
        from sglang.srt.utils.log_utils import suppress_noisy_warnings
    except ImportError:
        from sglang.srt.utils.common import suppress_noisy_warnings

    suppress_noisy_warnings()

    server_args = prepare_server_args(sys.argv[1:])

    try:
        areal_launch_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
