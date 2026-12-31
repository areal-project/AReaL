# SPDX-License-Identifier: Apache-2.0

"""Grouped blockwise FP8 GEMM unit tests (issue #2118).

Note: requires CUDA with SM90+ (H100/H800).
"""

import pytest
import torch

from areal.experimental.models.archon.moe.grouped_fp8 import (
    grouped_fp8_gemm,
    quantize_act_per_token_128,
    quantize_weight_128,
)

CUDA_AVAILABLE = torch.cuda.is_available()
SM90_AVAILABLE = False
if CUDA_AVAILABLE:
    major, _ = torch.cuda.get_device_capability()
    SM90_AVAILABLE = major >= 9

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (CUDA_AVAILABLE and SM90_AVAILABLE),
        reason="FP8 grouped GEMM requires CUDA with SM90+ (H100/H800)",
    ),
]


def _reference_grouped_fp8(a_fp8, a_scale, w_fp8, w_scale, tokens):
    M, K = a_fp8.shape
    E, N, _ = w_fp8.shape
    a_deq = (a_fp8.float().view(M, K // 128, 128) * a_scale.unsqueeze(-1)).reshape(M, K)
    w_deq = (
        w_fp8.float().view(E, N // 128, 128, K // 128, 128)
        * w_scale.unsqueeze(2).unsqueeze(4)
    ).reshape(E, N, K)
    ref = torch.empty(M, N, device=a_fp8.device, dtype=torch.float32)
    row = 0
    for e, count in enumerate(tokens):
        if count > 0:
            ref[row : row + count] = a_deq[row : row + count] @ w_deq[e].t()
        row += count
    return ref


@pytest.mark.parametrize(
    "tokens, n, k",
    [
        ([128, 256, 128, 384], 256, 256),
        ([0, 128, 0, 128], 128, 128),
        ([128] * 8, 128, 512),
        ([128, 128], 128, 128),
    ],
)
def test_grouped_fp8_gemm_matches_dequant_reference(tokens, n, k):
    # Arrange
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    num_experts = len(tokens)
    total_tokens = sum(tokens)

    a = torch.randn(total_tokens, k, device=device) * 0.2
    w = torch.randn(num_experts, n, k, device=device) * 0.2
    a_fp8, a_scale = quantize_act_per_token_128(a)
    w_fp8, w_scale = quantize_weight_128(w)
    offs = (
        torch.tensor(tokens, dtype=torch.int32, device=device).cumsum(0).to(torch.int32)
    )

    # Act
    out = grouped_fp8_gemm(
        a_fp8, a_scale, w_fp8, w_scale, offs, out_dtype=torch.float32
    )
    ref = _reference_grouped_fp8(a_fp8, a_scale, w_fp8, w_scale, tokens)

    # Assert
    relative_l2 = (out - ref).norm() / ref.norm()
    assert relative_l2 < 5e-3, f"relative L2 {relative_l2.item():.6f} exceeds 0.005"
