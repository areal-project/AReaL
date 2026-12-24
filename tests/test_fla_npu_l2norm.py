# SPDX-License-Identifier: Apache-2.0
"""Exercise the FLA-NPU kernel installed in the A2 and A3 images."""

from unittest.mock import patch

import pytest
import torch

pytest.importorskip("torch_npu")
pytest.importorskip("fla_npu")


@pytest.mark.npu
@pytest.mark.slow
@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an NPU")
@pytest.mark.parametrize("rows", [1, 15, 16, 17, 641])
def test_l2norm_backward_partial_blocks_write_all_rows(rows):
    """Unwritten rows stay NaN regardless of allocator reuse."""
    from fla_npu.ops.triton import l2norm

    x = torch.randn(rows, 128, dtype=torch.float32, device="npu", requires_grad=True)
    grad = torch.randn_like(x)
    ref = x.detach().clone().requires_grad_(True)
    (ref * torch.rsqrt(ref.square().sum(-1, keepdim=True) + 1e-6)).backward(grad)
    y = l2norm(x)
    empty_like = torch.empty_like

    def poison(*args, **kwargs):
        out = empty_like(*args, **kwargs)
        if out.is_floating_point():
            out.fill_(float("nan"))
        return out

    with patch("torch.empty_like", poison):
        y.backward(grad)
    torch.testing.assert_close(x.grad, ref.grad, rtol=1e-4, atol=1e-5)
