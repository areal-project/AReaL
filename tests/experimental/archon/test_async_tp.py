# SPDX-License-Identifier: Apache-2.0

"""Unit and distributed tests for Archon Async Tensor Parallelism.

Run CPU unit tests:
    pytest tests/experimental/archon/test_async_tp.py -v -m "not multi_gpu"

Run distributed multi-GPU tests:
    pytest tests/experimental/archon/test_async_tp.py -v -m multi_gpu
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch._inductor.custom_graph_pass import CustomGraphPass

from areal.api.cli_args import ArchonEngineConfig, TrainEngineConfig
from areal.experimental.engine.archon_utils import resolve_async_tp_config
from areal.experimental.models.archon.async_tp import (
    PackedAsyncTPCanonicalizePass,
    _register_packed_async_tp_pass,
    _unregister_packed_async_tp_pass,
    disable_async_tp,
)
from areal.infra.platforms import current_platform
from areal.utils.network import find_free_ports

# =============================================================================
# CPU unit tests (config validation, pass registration, FX canonicalization)
# =============================================================================


class _DummyPrePass(CustomGraphPass):
    def __call__(self, graph: torch.fx.Graph) -> None:
        return None

    def uuid(self) -> str:
        return "dummy_pre_pass"


def test_archon_engine_config_async_tp_defaults_and_validation():
    default_cfg = ArchonEngineConfig()
    assert default_cfg.enable_async_tp is False

    valid_cfg = ArchonEngineConfig(enable_compile=True, enable_async_tp=True)
    assert valid_cfg.enable_async_tp is True

    with pytest.raises(ValueError, match="enable_compile=True"):
        ArchonEngineConfig(enable_compile=False, enable_async_tp=True)


def test_resolve_async_tp_config():
    logger = logging.getLogger("test_resolve_async_tp")
    pdims = MagicMock(tp_enabled=True, tp=2, device_type="cuda")

    cfg_off = TrainEngineConfig()
    assert (
        resolve_async_tp_config(cfg_off, pdims, enable_compile=True, logger=logger)
        is False
    )

    cfg_on = TrainEngineConfig(
        archon=ArchonEngineConfig(enable_compile=True, enable_async_tp=True)
    )
    assert (
        resolve_async_tp_config(cfg_on, pdims, enable_compile=True, logger=logger)
        is True
    )

    # Disabled cleanly with warning when compile was turned off by FP8 / zero-bubble PP
    assert (
        resolve_async_tp_config(cfg_on, pdims, enable_compile=False, logger=logger)
        is False
    )

    # Fail closed on tp=1
    pdims_no_tp = MagicMock(tp_enabled=False, tp=1, device_type="cuda")
    with pytest.raises(ValueError, match="tp > 1"):
        resolve_async_tp_config(cfg_on, pdims_no_tp, enable_compile=True, logger=logger)

    # Fail closed on non-CUDA backend
    pdims_npu = MagicMock(tp_enabled=True, tp=2, device_type="npu")
    with pytest.raises(ValueError, match="CUDA"):
        resolve_async_tp_config(cfg_on, pdims_npu, enable_compile=True, logger=logger)


def test_packed_async_tp_pass_registration_preserves_existing():
    orig_pass = torch._inductor.config.post_grad_custom_pre_pass
    orig_flag = torch._inductor.config._micro_pipeline_tp
    try:
        # Start from None: register idempotently, then unregister back to None
        torch._inductor.config.post_grad_custom_pre_pass = None
        _register_packed_async_tp_pass()
        assert isinstance(
            torch._inductor.config.post_grad_custom_pre_pass,
            PackedAsyncTPCanonicalizePass,
        )
        _register_packed_async_tp_pass()
        assert isinstance(
            torch._inductor.config.post_grad_custom_pre_pass,
            PackedAsyncTPCanonicalizePass,
        )
        disable_async_tp()
        assert torch._inductor.config._micro_pipeline_tp is False
        assert torch._inductor.config.post_grad_custom_pre_pass is None

        # Compose with existing single pass and preserve it on unregister
        dummy = _DummyPrePass()
        torch._inductor.config.post_grad_custom_pre_pass = dummy
        _register_packed_async_tp_pass()
        _register_packed_async_tp_pass()
        passes = torch._inductor.config.post_grad_custom_pre_pass
        assert isinstance(passes, list)
        assert len(passes) == 2
        assert passes[0] is dummy
        assert isinstance(passes[1], PackedAsyncTPCanonicalizePass)

        _unregister_packed_async_tp_pass()
        assert torch._inductor.config.post_grad_custom_pre_pass is dummy
    finally:
        torch._inductor.config.post_grad_custom_pre_pass = orig_pass
        torch._inductor.config._micro_pipeline_tp = orig_flag


def _build_mock_ag_mm_graph(batch_size: int, s_local: int, tp_size: int, hidden: int):
    """Build a synthetic post-grad FX graph mirroring DTensor Shard(1) all-gather -> mm."""
    aten = torch.ops.aten
    c10d = torch.ops._c10d_functional
    g = torch.fx.Graph()

    x = g.placeholder("x")
    x.meta["val"] = torch.empty((batch_size, s_local, hidden), device="meta")
    w = g.placeholder("w")
    w.meta["val"] = torch.empty((hidden, hidden), device="meta")

    ag = g.call_function(c10d.all_gather_into_tensor.default, (x, tp_size, "tp_grp"))
    ag.meta["val"] = torch.empty((batch_size * tp_size, s_local, hidden), device="meta")

    wt = g.call_function(c10d.wait_tensor.default, (ag,))
    wt.meta["val"] = torch.empty((batch_size * tp_size, s_local, hidden), device="meta")

    v1 = g.call_function(
        aten.reshape.default, (wt, [batch_size, s_local * tp_size, hidden])
    )
    v1.meta["val"] = torch.empty((batch_size, s_local * tp_size, hidden), device="meta")

    v2 = g.call_function(
        aten.reshape.default, (v1, [batch_size * s_local * tp_size, hidden])
    )
    v2.meta["val"] = torch.empty(
        (batch_size * s_local * tp_size, hidden), device="meta"
    )

    mm = g.call_function(aten.mm.default, (v2, w))
    mm.meta["val"] = torch.empty(
        (batch_size * s_local * tp_size, hidden), device="meta"
    )

    g.output(mm)
    return g


def test_packed_canonicalize_pass_rewrites_bs1_and_skips_bs2():
    orig_flag = torch._inductor.config._micro_pipeline_tp
    try:
        torch._inductor.config._micro_pipeline_tp = True
        p = PackedAsyncTPCanonicalizePass()

        with patch(
            "torch.distributed._symmetric_memory.is_symm_mem_enabled_for_group",
            return_value=True,
        ):
            # bs=1 packed sequence: rewritten so mm directly consumes 2D wait_tensor
            g1 = _build_mock_ag_mm_graph(batch_size=1, s_local=16, tp_size=4, hidden=64)
            p(g1)
            g1.lint()
            mm_nodes = [n for n in g1.nodes if n.target is torch.ops.aten.mm.default]
            assert len(mm_nodes) == 1
            mm_lhs = mm_nodes[0].args[0]
            assert mm_lhs.target is torch.ops._c10d_functional.wait_tensor.default
            assert tuple(mm_lhs.meta["val"].shape) == (64, 64)

            # bs=2 non-packed sequence: left untouched for native pattern matcher
            g2 = _build_mock_ag_mm_graph(batch_size=2, s_local=16, tp_size=4, hidden=64)
            before_ops = [str(n.target) for n in g2.nodes]
            p(g2)
            g2.lint()
            after_ops = [str(n.target) for n in g2.nodes]
            assert before_ops == after_ops

        # Disabled flag: complete no-op
        torch._inductor.config._micro_pipeline_tp = False
        g3 = _build_mock_ag_mm_graph(batch_size=1, s_local=16, tp_size=4, hidden=64)
        before_ops = [str(n.target) for n in g3.nodes]
        with patch(
            "torch.distributed._symmetric_memory.is_symm_mem_enabled_for_group",
            return_value=True,
        ):
            p(g3)
        assert before_ops == [str(n.target) for n in g3.nodes]
    finally:
        torch._inductor.config._micro_pipeline_tp = orig_flag


# =============================================================================
# Multi-GPU distributed tests
# =============================================================================


def _run_async_tp_torchrun(n_gpus: int, mode: str):
    port = find_free_ports(1)[0]
    env = os.environ.copy()
    # Disable Inductor FX graph cache so fusion assertions observe fresh compilation
    env["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "0"
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--nproc_per_node={n_gpus}",
                "--nnodes=1",
                "--master-addr=localhost",
                f"--master_port={port}",
                "tests/experimental/archon/torchrun/run_async_tp.py",
                f"--mode={mode}",
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
    except subprocess.CalledProcessError as e:
        pytest.fail(
            f"Async TP test (mode={mode}, n_gpus={n_gpus}) failed:\n"
            f"STDOUT:\n{e.stdout}\nSTDERR:\n{e.stderr}"
        )


@pytest.mark.multi_gpu
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_archon_async_tp_qwen2_and_qwen3_2gpu():
    """Verify Qwen2, Qwen3 Dense (+ AC), and dynamic shapes with Async TP on 2 GPUs."""
    if current_platform.device_count() < 2:
        pytest.skip("Requires at least 2 GPUs")
    _run_async_tp_torchrun(2, "dense_2gpu")


@pytest.mark.multi_gpu
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_archon_async_tp_moe_4gpu():
    """Verify FSDP2+TP+AC and Qwen3 MoE+EP combinations with Async TP on 4 GPUs."""
    if current_platform.device_count() < 4:
        pytest.skip("Requires at least 4 GPUs")
    _run_async_tp_torchrun(4, "moe_4gpu")


@pytest.mark.multi_gpu
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_archon_async_tp_pp_4gpu():
    """Verify Pipeline Parallelism (PP=2, 1F1B) + Async TP (TP=2) on 4 GPUs."""
    if current_platform.device_count() < 4:
        pytest.skip("Requires at least 4 GPUs")
    _run_async_tp_torchrun(4, "pp_4gpu")
