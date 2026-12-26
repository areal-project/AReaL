# SPDX-License-Identifier: Apache-2.0

"""Grouped FP8 expert SwiGLU + lazy weight cache (issue #2118).

Requires CUDA with SM90+. The grouped path needs 128-token expert alignment,
provided by ``indices_padding_wrapper(..., alignment=128)`` in the real forward
path. Direct calls below pass aligned counts explicitly.
"""

import pytest
import torch
import torch.nn.functional as F

from areal.experimental.models.archon.moe.grouped_experts import (
    _run_experts_fp8_for_loop,
    _run_experts_fp8_grouped,
)
from areal.experimental.models.archon.moe.grouped_fp8 import (
    grouped_fp8_gemm,
    quantize_act_per_token_128,
    quantize_weight_128,
)
from areal.experimental.models.archon.moe.utils import indices_padding_wrapper

CUDA_AVAILABLE = torch.cuda.is_available()
SM90_AVAILABLE = False
if CUDA_AVAILABLE:
    major, _ = torch.cuda.get_device_capability()
    SM90_AVAILABLE = major >= 9

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (CUDA_AVAILABLE and SM90_AVAILABLE),
        reason="FP8 grouped experts require CUDA with SM90+ (H100/H800)",
    ),
]


def _per_expert_reference(x, w1, w2, w3, tokens):
    """Per-expert loop using the same FP8 primitives (isolates grouped mapping)."""
    device = x.device
    a_fp8, a_scale = quantize_act_per_token_128(x.contiguous())
    w1q = quantize_weight_128(w1)
    w2q = quantize_weight_128(w2)
    w3q = quantize_weight_128(w3)
    outputs = []
    row = 0
    for e, count in enumerate(tokens):
        one = torch.tensor([count], dtype=torch.int32, device=device)
        xs = a_fp8[row : row + count]
        a_s = a_scale[row : row + count]
        h1 = grouped_fp8_gemm(
            xs, a_s, w1q[0][e : e + 1], w1q[1][e : e + 1], one, out_dtype=x.dtype
        )
        h3 = grouped_fp8_gemm(
            xs, a_s, w3q[0][e : e + 1], w3q[1][e : e + 1], one, out_dtype=x.dtype
        )
        h = (F.silu(h1) * h3).contiguous()
        h_fp8, h_scale = quantize_act_per_token_128(h)
        outputs.append(
            grouped_fp8_gemm(
                h_fp8,
                h_scale,
                w2q[0][e : e + 1],
                w2q[1][e : e + 1],
                one,
                out_dtype=x.dtype,
            )
        )
        row += count
    return torch.cat(outputs, dim=0)


def test_grouped_fp8_experts_match_per_expert():
    # Arrange
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_experts, dim, hidden = 4, 256, 512
    tokens = [128, 256, 128, 384]
    total = sum(tokens)
    x = torch.randn(total, dim, device=device, dtype=dtype) * 0.1
    w1 = torch.randn(num_experts, hidden, dim, device=device, dtype=dtype) * 0.05
    w2 = torch.randn(num_experts, dim, hidden, device=device, dtype=dtype) * 0.05
    w3 = torch.randn(num_experts, hidden, dim, device=device, dtype=dtype) * 0.05
    counts = torch.tensor(tokens, dtype=torch.int32, device=device)

    # Act
    out = _run_experts_fp8_grouped(
        w1, w2, w3, x, counts, weight_cache={}, weight_version=0
    )
    ref = _per_expert_reference(x, w1, w2, w3, tokens)

    # Assert
    torch.testing.assert_close(out, ref, rtol=5e-3, atol=5e-3)


def test_grouped_fp8_experts_weight_cache_invalidation():
    # Arrange
    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_experts, dim, hidden = 4, 256, 512
    tokens = [128, 128, 128, 128]
    total = sum(tokens)
    x = torch.randn(total, dim, device=device, dtype=dtype) * 0.1
    w1 = torch.randn(num_experts, hidden, dim, device=device, dtype=dtype) * 0.05
    w2 = torch.randn(num_experts, dim, hidden, device=device, dtype=dtype) * 0.05
    w3 = torch.randn(num_experts, hidden, dim, device=device, dtype=dtype) * 0.05
    counts = torch.tensor(tokens, dtype=torch.int32, device=device)
    cache = {}

    # Act
    out0 = _run_experts_fp8_grouped(
        w1, w2, w3, x, counts, weight_cache=cache, weight_version=0
    )
    w1_new = w1 + 0.01
    stale = _run_experts_fp8_grouped(
        w1_new, w2, w3, x, counts, weight_cache=cache, weight_version=0
    )
    fresh = _run_experts_fp8_grouped(
        w1_new, w2, w3, x, counts, weight_cache=cache, weight_version=1
    )
    fresh_ref = _run_experts_fp8_grouped(
        w1_new, w2, w3, x, counts, weight_cache=None, weight_version=0
    )

    # Assert: same version reuses cache (stale); bumped version recomputes.
    assert torch.equal(stale, out0)
    torch.testing.assert_close(fresh, fresh_ref, rtol=0.0, atol=0.0)


def test_grouped_fp8_experts_padding_wrapper_aligns_to_128():
    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_experts, dim, hidden = 3, 256, 512
    tokens = [37, 64, 150]
    total = sum(tokens)
    x = torch.randn(total, dim, device=device, dtype=dtype) * 0.1
    w1 = torch.randn(num_experts, hidden, dim, device=device, dtype=dtype) * 0.05
    w2 = torch.randn(num_experts, dim, hidden, device=device, dtype=dtype) * 0.05
    w3 = torch.randn(num_experts, hidden, dim, device=device, dtype=dtype) * 0.05
    counts = torch.tensor(tokens, dtype=torch.int32, device=device)

    wrapped = indices_padding_wrapper(_run_experts_fp8_grouped, alignment=128)
    out = wrapped(w1, w2, w3, x, counts)
    ref = _per_expert_reference(x, w1, w2, w3, tokens)

    assert out.shape == (total, dim)
    torch.testing.assert_close(out, ref, rtol=5e-3, atol=5e-3)


def test_grouped_fp8_experts_trainable_falls_back_to_autograd():
    torchao_fp8 = pytest.importorskip("torchao.prototype.blockwise_fp8_training.linear")
    if not hasattr(getattr(torchao_fp8, "fp8_blockwise_mm", None), "apply"):
        pytest.skip("torchao blockwise FP8 prototype not available")
    torch.manual_seed(1)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_experts, dim, hidden = 2, 256, 512
    tokens = [128, 256]
    total = sum(tokens)
    x0 = torch.randn(total, dim, device=device, dtype=dtype) * 0.1
    w1_0 = torch.randn(num_experts, hidden, dim, device=device, dtype=dtype) * 0.05
    w2_0 = torch.randn(num_experts, dim, hidden, device=device, dtype=dtype) * 0.05
    w3_0 = torch.randn(num_experts, hidden, dim, device=device, dtype=dtype) * 0.05
    counts = torch.tensor(tokens, dtype=torch.int32, device=device)
    dout = torch.randn(total, dim, device=device, dtype=dtype)

    def _run(fn):
        x = x0.clone().requires_grad_(True)
        w1 = w1_0.clone().requires_grad_(True)
        w2 = w2_0.clone().requires_grad_(True)
        w3 = w3_0.clone().requires_grad_(True)
        out = fn(w1, w2, w3, x, counts)
        assert out.requires_grad
        loss = (out * dout).sum()
        grads = torch.autograd.grad(loss, (x, w1, w2, w3))
        return out.detach(), grads

    out_grouped, grads_grouped = _run(
        lambda w1, w2, w3, x, c: _run_experts_fp8_grouped(
            w1, w2, w3, x, c, weight_cache={}, weight_version=0
        )
    )
    out_loop, grads_loop = _run(_run_experts_fp8_for_loop)

    torch.testing.assert_close(out_grouped, out_loop, rtol=1e-5, atol=1e-5)
    for name, actual, expected in zip(
        ("dx", "dw1", "dw2", "dw3"), grads_grouped, grads_loop, strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5, msg=name)
