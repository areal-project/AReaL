"""Fused packed attention via flex_attention BlockMask (issue #2120)."""

import pytest
import torch
import torch.nn.functional as F

from areal.engine.fsdp_utils.attn_impl import packed_sdpa_attention_forward

CUDA_AVAILABLE = torch.cuda.is_available()

try:
    from torch.nn.attention.flex_attention import (  # noqa: F401
        create_block_mask,
        flex_attention,
    )

    FLEX_AVAILABLE = True
except Exception:
    FLEX_AVAILABLE = False

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (CUDA_AVAILABLE and FLEX_AVAILABLE),
        reason="flex_attention requires CUDA",
    ),
]


def _seq_lengths_to_bounds(seq_lens):
    bounds = [0]
    for length in seq_lens:
        bounds.append(bounds[-1] + length)
    return tuple(bounds)


def _per_sequence_sdpa(query, key, value, seq_lens, sliding_window):
    head_dim = query.shape[-1]
    outputs = torch.empty_like(query)
    offset = 0
    for length in seq_lens:
        q = query[:, :, offset : offset + length]
        k = key[:, :, offset : offset + length]
        v = value[:, :, offset : offset + length]
        if sliding_window is None:
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=query.shape[1] != key.shape[1]
            )
        else:
            idx = torch.arange(length, device=query.device)
            mask = torch.ones(length, length, device=query.device, dtype=torch.bool)
            mask = mask.tril() & ((idx[:, None] - idx[None, :]) < sliding_window)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, enable_gqa=query.shape[1] != key.shape[1]
            )
        outputs[:, :, offset : offset + length] = out
        offset += length
    assert head_dim > 0
    return outputs


@pytest.mark.parametrize(
    "seq_lens, sliding_window",
    [
        ([37, 64, 50], None),
        ([128, 1, 63, 64], None),
        ([37, 64, 50], 16),
    ],
)
def test_packed_flex_matches_per_sequence_sdpa(seq_lens, sliding_window, monkeypatch):
    # Arrange
    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads, num_kv_heads, head_dim = 4, 2, 32
    total = sum(seq_lens)
    query = torch.randn(1, num_heads, total, head_dim, device=device, dtype=dtype)
    key = torch.randn(1, num_kv_heads, total, head_dim, device=device, dtype=dtype)
    value = torch.randn(1, num_kv_heads, total, head_dim, device=device, dtype=dtype)
    module = torch.nn.Module()
    module.sliding_window = sliding_window
    bounds = _seq_lengths_to_bounds(seq_lens)

    # Act
    monkeypatch.setenv("AREAL_PACKED_ATTN_FUSED", "1")
    out, _ = packed_sdpa_attention_forward(
        module, query, key, value, None, packed_seq_bounds=bounds
    )
    torch.cuda.synchronize()
    ref = _per_sequence_sdpa(query, key, value, seq_lens, sliding_window)

    # Assert
    torch.testing.assert_close(out, ref, rtol=3e-2, atol=3e-2)
