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
    normalize_rocm_attention_backend(server_args)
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

    # ---- BEGIN AREAL ----
    result_ipc = create_result_ipc()
    # ---- END AREAL ----

    (
        tokenizer_manager,
        template_manager,
        port_args,
        scheduler_init_result,
        subprocess_watchdog,
        *_,
    ) = Engine._launch_subprocesses(
        server_args=server_args,
        init_tokenizer_manager_func=init_tokenizer_manager,
        # ---- BEGIN AREAL ----
        run_scheduler_process_func=areal_run_scheduler_process,
        # ---- END AREAL ----
        run_detokenizer_process_func=run_detokenizer_process,
    )

    # ---- BEGIN AREAL ----
    if tokenizer_manager is None:
        return
    # ---- END AREAL ----

    # ---- BEGIN AREAL ----
    rpc_proxy = RpcProxy(port_args, result_ipc)
    register_awex_endpoints(app, rpc_proxy)
    # ---- END AREAL ----

    try:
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
        rpc_proxy.close()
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
