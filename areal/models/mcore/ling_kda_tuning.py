# SPDX-License-Identifier: Apache-2.0
"""Process-local FLA tuning for packed Ling SFT workers."""

from __future__ import annotations

import copy
import inspect
import time
from typing import TYPE_CHECKING, Any

import torch

from areal.models.mcore.ling_fla_compat import KernelUpdate, kernel_updates, use_kernels
from areal.utils import logging

if TYPE_CHECKING:
    from areal.models.mcore.ling_sft import LingSFTOptions

logger = logging.getLogger("KDAAttention")


def configure_stage_recompute(
    decoder: torch.nn.Module, rank: int, size: int, keep: str | tuple[int, ...]
) -> None:
    """Preserve the original policy on untouched stages and size uneven stages locally."""
    counts = tuple(map(int, keep.split(","))) if isinstance(keep, str) else keep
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
    models: list[torch.nn.Module],
    device: torch.device,
    dtype: torch.dtype,
    options: LingSFTOptions,
) -> list[KernelUpdate]:
    """Prepare each PP stage before it waits for the first activation."""
    tokens, replay = options.warmup_tokens, options.kda_replay
    if not (options.l2norm_reuse or options.kda_prune or tokens or replay):
        return []
    from areal.models.mcore.kda_attention import KimiDeltaAttention, chunk_kda

    layers = [
        m
        for model in models
        for m in model.modules()
        if isinstance(m, KimiDeltaAttention)
    ]
    if not layers:
        return []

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
            module.is_fp8_recompute_phase = in_fp8_activation_recompute_phase
        logger.info("Ling KDA will reuse intermediates during TE checkpoint replay")
    updates = kernel_updates(
        reuse=options.l2norm_reuse, prune=options.kda_prune, device=device
    )
    if tokens:
        start = time.perf_counter()
        with use_kernels(updates):
            _warmup(chunk_kda, layer, tokens, device, dtype, replay)
        torch.cuda.synchronize(device)
        logger.info(
            "Packed Ling KDA forward/backward warmup finished in %.2fs (%d tokens)",
            time.perf_counter() - start,
            tokens,
        )
    return updates
