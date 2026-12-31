# SPDX-License-Identifier: Apache-2.0

"""Grouped blockwise FP8 GEMM for Archon MoE experts.

Prototype for issue #2118: replaces the per-expert FP8 for-loop (which calls
``num_tokens_per_expert.tolist()`` and issues ``O(num_experts)`` launches) with a
single grouped kernel driven by on-device cumulative token offsets.

Scaling follows torchao blockwise FP8 training:
- activations: per-token ``1x128`` blocks,
- weights: ``128x128`` blocks,
- e4m3 operands with fp32 accumulation.

Assumption: per-expert token counts are aligned to ``BLOCK_M`` (128), so a
``BLOCK_M`` token tile never straddles two experts.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

try:
    from areal.utils.math import ceil_div
except ImportError:  # pragma: no cover - allows standalone loading

    def ceil_div(a: int, b: int) -> int:
        return (a + b - 1) // b


_BLOCK = 128


@triton.jit
def _grouped_fp8_gemm_kernel(
    A,
    AScale,
    W,
    WScale,
    C,
    offs,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_K_BLOCKS: tl.constexpr,
    NUM_N_BLOCKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    tile_start = pid_m * BLOCK_M

    # Map a token tile to its expert using inclusive cumulative offsets.
    expert = tl.zeros([], dtype=tl.int32)
    for e in range(NUM_EXPERTS):
        end_e = tl.load(offs + e)
        expert = tl.where(tile_start >= end_e, e + 1, expert)
    expert = tl.minimum(expert, NUM_EXPERTS - 1)

    offs_m = tile_start + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    w_base = expert * (N * K) + offs_n[:, None] * K
    for kb in range(NUM_K_BLOCKS):
        kk = kb * BLOCK_K + tl.arange(0, BLOCK_K)

        a = tl.load(
            A + offs_m[:, None] * K + kk[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(W + w_base + kk[None, :], mask=offs_n[:, None] < N, other=0.0)

        dot = tl.dot(a, tl.trans(w), out_dtype=tl.float32)

        a_s = tl.load(AScale + offs_m * NUM_K_BLOCKS + kb, mask=mask_m, other=0.0)
        w_s = tl.load(
            WScale + expert * (NUM_N_BLOCKS * NUM_K_BLOCKS) + pid_n * NUM_K_BLOCKS + kb
        )
        acc = acc + dot * a_s[:, None] * w_s

    tl.store(
        C + offs_m[:, None] * N + offs_n[None, :],
        acc.to(C.dtype.element_ty),
        mask=mask_m[:, None] & (offs_n[None, :] < N),
    )


def grouped_fp8_gemm(
    a_fp8: torch.Tensor,
    a_scale: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    offs: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Blockwise FP8 grouped GEMM.

    Args:
        a_fp8: ``(M, K)`` e4m3 activations, tokens sorted and aligned per expert.
        a_scale: ``(M, K // 128)`` fp32 per-token activation scales.
        w_fp8: ``(E, N, K)`` e4m3 per-expert weights.
        w_scale: ``(E, N // 128, K // 128)`` fp32 weight scales.
        offs: ``(E,)`` int32 inclusive cumulative token offsets.
        out_dtype: output dtype.

    Returns:
        ``(M, N)`` output.
    """
    assert a_fp8.dim() == 2 and w_fp8.dim() == 3
    M, K = a_fp8.shape
    E, N, Kw = w_fp8.shape
    assert Kw == K, f"weight K {Kw} != activation K {K}"
    assert K % _BLOCK == 0 and N % _BLOCK == 0
    assert a_scale.shape == (M, K // _BLOCK), (a_scale.shape, M, K)
    assert w_scale.shape == (E, N // _BLOCK, K // _BLOCK), w_scale.shape
    assert offs.shape == (E,) and offs.dtype == torch.int32

    out = torch.empty((M, N), device=a_fp8.device, dtype=out_dtype)

    num_k_blocks = K // _BLOCK
    num_n_blocks = N // _BLOCK
    grid = (ceil_div(M, _BLOCK), num_n_blocks)
    _grouped_fp8_gemm_kernel[grid](
        a_fp8,
        a_scale,
        w_fp8,
        w_scale,
        out,
        offs,
        M=M,
        N=N,
        K=K,
        NUM_EXPERTS=E,
        NUM_K_BLOCKS=num_k_blocks,
        NUM_N_BLOCKS=num_n_blocks,
        BLOCK_M=_BLOCK,
        BLOCK_N=_BLOCK,
        BLOCK_K=_BLOCK,
    )
    return out


def quantize_act_per_token_128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``(M, K)`` activations with per-token ``1x128`` blocks."""
    M, K = x.shape
    assert K % _BLOCK == 0
    xb = x.float().view(M, K // _BLOCK, _BLOCK)
    amax = xb.abs().amax(dim=-1).clamp(min=1e-12)
    scale = amax / 448.0
    q = (xb / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(M, K), scale


def quantize_weight_128(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``(E, N, K)`` weights with ``128x128`` blocks."""
    E, N, K = w.shape
    assert N % _BLOCK == 0 and K % _BLOCK == 0
    wb = w.float().view(E, N // _BLOCK, _BLOCK, K // _BLOCK, _BLOCK)
    amax = wb.abs().amax(dim=(2, 4)).clamp(min=1e-12)
    scale = amax / 448.0
    q = (
        (wb / scale.unsqueeze(2).unsqueeze(4))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
    )
    return q.view(E, N, K), scale
