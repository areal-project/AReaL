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
from importlib.metadata import version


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


# ---- END AREAL ----


def areal_launch_server(server_args, ranks=()) -> None:
    # ---- BEGIN AREAL ----
    from areal.v2.inference_service.sglang.routed_experts_compat import (
        normalize_routed_experts_server_args,
    )
    # ---- END AREAL ----

    # ---- BEGIN AREAL ----
    normalize_routed_experts_server_args(server_args)
    normalize_rocm_attention_backend(server_args)
    # ---- END AREAL ----

    from areal.v2.inference_service.sglang.scheduler import (
        areal_run_scheduler_process,
        areal_run_scheduler_process_0520,
        create_result_ipc,
    )
    # ---- END AREAL ----

    # ---- BEGIN AREAL ----
    result_ipc = create_result_ipc()
    # ---- END AREAL ----

    sglang_0520 = version("sglang") == "0.5.20"
    if sglang_0520 and os.environ.get("AREAL_FRONT_GROUP"):
        from areal.v2.inference_service.sglang.shared_backend import run, supported

        # Resolve device and topology before selecting the shared text frontend.
        server_args.resolve_once()
        from sglang.srt.arg_groups.overrides import resolved_view

        if supported(resolved_view(server_args)):
            return run(server_args, areal_run_scheduler_process_0520, result_ipc, ranks)

    for _, command in ranks:
        command.close()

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
    # ---- END AREAL ----

    launched = Engine._launch_subprocesses(
        server_args=server_args,
        init_tokenizer_manager_func=init_tokenizer_manager,
        run_scheduler_process_func=(
            areal_run_scheduler_process_0520
            if sglang_0520
            else areal_run_scheduler_process
        ),
        run_detokenizer_process_func=run_detokenizer_process,
    )
    if sglang_0520:
        # The newer engine also returns handles for weight-cache daemons.
        *launched, _weight_cache_daemons = launched
    (
        tokenizer_manager,
        template_manager,
        port_args,
        scheduler_init_result,
        subprocess_watchdog,
    ) = launched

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


def main(ranks):
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree
    from sglang.srt.utils.common import suppress_noisy_warnings

    suppress_noisy_warnings()

    server_args = prepare_server_args(sys.argv[1:])

    try:
        areal_launch_server(server_args, ranks)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    from areal.v2.inference_service.sglang.rank_launch import start_ranks

    with start_ranks() as ranks:
        main(ranks)
