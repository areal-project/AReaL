# SPDX-License-Identifier: Apache-2.0
"""Process-local FLA tuning for packed Ling SFT workers."""

from __future__ import annotations

import ast
import copy
import inspect
import os
import textwrap
import time
from importlib import import_module
from typing import Any

import torch

from areal.utils import logging

logger = logging.getLogger("KDAAttention")


def _unused_nb(kernel: Any) -> bool:
    """Only canonicalize the unused constexpr in the old FLA tiled kernels."""
    if getattr(kernel, "keys", None) != ["D", "NB"]:
        return False
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(kernel.base_fn)))
    except (OSError, TypeError, SyntaxError, AttributeError):
        return False
    fn = tree.body[0]
    if not isinstance(fn, ast.FunctionDef):
        return False
    return any(
        arg.arg == "NB"
        and arg.annotation
        and ast.unparse(arg.annotation) == "tl.constexpr"
        for arg in fn.args.args
    ) and not any(
        isinstance(node, ast.Name) and node.id == "NB"
        for stmt in fn.body
        for node in ast.walk(stmt)
    )


class _SingleBucket:
    """FLA #1795 for 0.4.2. Preserve T, grid, masks and the full candidate set."""

    def __init__(self, kernel: Any):
        self.kernel = kernel

    def __getitem__(self, grid: Any) -> Any:
        launch = self.kernel[grid]

        def run(*args: Any, **kwargs: Any) -> Any:
            if "NB" in kwargs:
                kwargs["NB"] = 1
            return launch(*args, **kwargs)

        return run


def _reuse_l2norm(module: Any) -> None:
    names = ("l2norm_fwd_kernel", "l2norm_bwd_kernel")
    kernels = [getattr(module, n) for n in names]
    if all(
        isinstance(k, _SingleBucket) or getattr(k, "keys", None) == ["D"]
        for k in kernels
    ):
        return
    if not all(_unused_nb(k) for k in kernels):
        raise RuntimeError(
            "Unrecognized FLA L2Norm kernels. Disable AREAL_LING_L2NORM_REUSE"
        )
    for name, kernel in zip(names, kernels, strict=True):
        setattr(module, name, _SingleBucket(kernel))


class _PackedSearch:
    """Keep separate tuners so FLA's short tuning key cannot leak to other shapes."""

    def __init__(self, kernel: Any, tiles: set[tuple[int, int, int]]):
        self.original = kernel
        self.packed = copy.copy(kernel)
        tuner = copy.copy(kernel.fn)
        if tuner.keys != ["BT", "TRANSPOSE_STATE"]:
            raise RuntimeError("Unsupported FLA tuning key")
        tuner.configs = [
            c
            for c in tuner.configs
            if (c.kwargs["BK"], c.kwargs["BV"], c.num_warps) in tiles
        ]
        if len(tuner.configs) != len(tiles) * 3:
            raise RuntimeError("Unexpected FLA search space for packed Ling")
        tuner.cache = {}
        self.packed.fn = tuner

    def __getitem__(self, grid: Any) -> Any:
        def run(*args: Any, **kw: Any) -> Any:
            if (
                kw.get("H") == 8
                and kw.get("K") == kw.get("V") == 128
                and kw.get("BT") == 64
                and kw.get("TRANSPOSE_STATE") is False
                and kw.get("cu_seqlens") is not None
                and kw["q"].dtype == kw["v"].dtype == torch.bfloat16
            ):
                return self.packed[grid](*args, **kw)
            return self.original[grid](*args, **kw)

        return run


def _prune_kda() -> None:
    # FLA #1109 excludes BK=32 with four or more warps on SM10x.
    # Retain two tiles per direction and let Triton choose the stage count.
    targets = (
        ("fla.ops.gla.chunk", "chunk_gla_fwd_kernel_o", {(32, 128, 2), (64, 128, 2)}),
        (
            "fla.ops.kda.chunk_bwd",
            "chunk_kda_bwd_kernel_wy_dqkg_fused",
            {(32, 64, 2), (64, 64, 4)},
        ),
    )
    updates = []
    for path, name, tiles in targets:
        module = import_module(path)
        kernel = getattr(module, name)
        if not isinstance(kernel, _PackedSearch):
            updates.append((module, name, _PackedSearch(kernel, tiles)))
    for module, name, kernel in updates:
        setattr(module, name, kernel)


def configure_stage_recompute(
    decoder: torch.nn.Module, rank: int, size: int, keep: str
) -> None:
    """Preserve the original policy on untouched stages and size uneven stages locally."""
    counts = [int(x) for x in keep.split(",")]
    if len(counts) != size or min(counts) < 0:
        raise ValueError(
            "AREAL_LING_KEEP_LAYERS needs one nonnegative count per PP stage"
        )
    if not counts[rank]:
        return
    # Only the decoder owns the block schedule. Individual layers retain their
    # single-layer config and only reuse KDA state inside an actual TE replay.
    config = copy.copy(decoder.config)
    n = len(decoder.layers)
    if (
        config.recompute_granularity != "full"
        or config.recompute_method != "uniform"
        or config.recompute_num_layers != 1
        or counts[rank] >= n
    ):
        raise ValueError(
            "Ling block recompute requires full/uniform/1 and at least one checkpointed layer"
        )
    config.recompute_method = "block"
    config.recompute_num_layers = n - counts[rank]
    decoder.config = config
    logger.info(
        "Ling PP %d checkpointing %d of %d layers", rank, config.recompute_num_layers, n
    )


def _warmup(
    op: Any,
    layer: Any,
    tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    replay: bool = False,
) -> None:
    """Run one independent varlen KDA forward and backward without any model state."""
    heads = layer.num_key_heads // (layer.tp_size * layer.cp_size)
    dim = layer.key_head_dim
    if not layer.use_gate_in_kernel or layer.value_head_dim != dim:
        raise ValueError(
            "Packed Ling warmup requires the in-kernel gate and equal Q/K/V widths"
        )
    with torch.inference_mode(False), torch.enable_grad():
        generator = torch.Generator(device=device).manual_seed(42)
        shape = (1, tokens, heads, dim)
        q, k, v, g = [
            torch.randn(
                shape,
                device=device,
                dtype=dtype,
                generator=generator,
                requires_grad=True,
            )
            for _ in range(4)
        ]
        fp = dict(dtype=torch.float32, device=device, requires_grad=True)
        beta = torch.full(shape[:-1], 0.5, **fp)
        a = torch.zeros(heads, **fp)
        bias = torch.zeros(heads * dim, **fp)
        cu = torch.tensor(
            [0, tokens // 2 - 16, tokens], dtype=torch.int32, device=device
        )
        args = dict(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=a,
            dt_bias=bias,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=layer.use_qk_l2norm,
            use_gate_in_kernel=True,
            safe_gate=layer.safe_gate,
            lower_bound=layer.lower_bound,
            cu_seqlens=cu,
        )
        if replay:
            # FLA specializes the WY projection on whether QG must be saved.
            with torch.no_grad():
                op(**args)
            args["disable_recompute"] = True
        out, _ = op(**args)
        torch.autograd.grad(out, (q, k, v, g, beta, a, bias), torch.ones_like(out))


def prepare_ling_kda(
    models: list[torch.nn.Module], device: torch.device, dtype: torch.dtype
) -> None:
    """Called once on each PP stage before entering the first training schedule."""
    reuse = os.environ.get("AREAL_LING_L2NORM_REUSE") == "1"
    prune = os.environ.get("AREAL_LING_KDA_PRUNE") == "1"
    tokens = int(os.environ.get("AREAL_LING_KDA_WARMUP_TOKENS", "0"))
    replay = os.environ.get("AREAL_LING_KDA_REPLAY") == "1"
    if not (reuse or prune or tokens or replay):
        return
    from areal.models.mcore.kda_attention import KimiDeltaAttention, chunk_kda

    layers = [
        m
        for model in models
        for m in model.modules()
        if isinstance(m, KimiDeltaAttention)
    ]
    if not layers:
        return
    import fla

    layer = layers[0]
    if replay:
        from transformer_engine.pytorch.distributed import (
            in_fp8_activation_recompute_phase,
        )

        if (
            not layer.config.fp8
            or layer.config.recompute_granularity != "full"
            or layer.config.recompute_method != "uniform"
            or layer.config.recompute_num_layers != 1
            or "disable_recompute" not in inspect.signature(chunk_kda).parameters
        ):
            raise ValueError(
                "AREAL_LING_KDA_REPLAY requires FP8 full/uniform/1 and FLA disable_recompute support"
            )
        for module in layers:
            module.ling_replay_phase = in_fp8_activation_recompute_phase
        logger.info("Ling KDA will reuse intermediates during TE checkpoint replay")
    if reuse:
        path = (
            "fla.modules.l2norm"
            if fla.__version__ == "0.4.2"
            else "fla.modules.norm.l2norm"
        )
        _reuse_l2norm(import_module(path))
        logger.info("Packed Ling L2Norm reuses tuning across row counts")
    if prune:
        if fla.__version__ != "0.4.2" or torch.cuda.get_device_capability(device) != (
            10,
            3,
        ):
            raise ValueError("AREAL_LING_KDA_PRUNE needs FLA 0.4.2 and a supported GPU")
        _prune_kda()
        logger.info("Packed Ling KDA reduced search enabled for BF16 H8 D128")
    if tokens:
        if tokens < 128 or tokens % 64:
            raise ValueError(
                "AREAL_LING_KDA_WARMUP_TOKENS must be a multiple of 64 >= 128"
            )
        start = time.perf_counter()
        _warmup(chunk_kda, layer, tokens, device, dtype, replay)
        torch.cuda.synchronize(device)
        logger.info(
            "Packed Ling KDA forward/backward warmup finished in %.2fs (%d tokens)",
            time.perf_counter() - start,
            tokens,
        )
