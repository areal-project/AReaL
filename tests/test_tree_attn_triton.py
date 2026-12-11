import math

import pytest
import torch

from areal.models.tree_attn.triton_kernel import (
    TRITON_AVAILABLE,
    precompute_tree_attention_data,
    tree_attention,
    tree_attention_triton,
    tree_attention_triton_splitk,
)

CUDA_AVAILABLE = torch.cuda.is_available()


@pytest.mark.gpu
@pytest.mark.skipif(
    not CUDA_AVAILABLE or not TRITON_AVAILABLE,
    reason="CUDA and Triton are required",
)
def test_tree_attention_backward_bit63_tile_matches_dense_reference():
    """A non-empty tile containing bit 63 must contribute to dK and dV."""
    # Arrange
    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.float32
    head_dim = 16
    num_children = 2
    parent = torch.tensor(
        [[-1] + [0] * 127 + [127] * num_children],
        dtype=torch.long,
    )
    num_tokens = parent.shape[1]
    data = precompute_tree_attention_data(parent, BLOCK_M=128, BLOCK_N=64)

    # The rows in Q block 1 that attend to KV word 1 contain only bit 63.
    # Adding these signed int64 words wraps to zero, which is the regression
    # trigger for a sum-based non-empty check.
    trigger_words = data.packed_mask[0, 128:, 1]
    assert trigger_words.tolist() == [-(1 << 63), -(1 << 63)]
    assert int(trigger_words.sum()) == 0

    query = torch.randn(
        1,
        1,
        num_tokens,
        head_dim,
        device=device,
        dtype=dtype,
        requires_grad=True,
    )
    key = torch.randn_like(query, requires_grad=True)
    value = torch.randn_like(query, requires_grad=True)
    sm_scale = 1.0 / math.sqrt(head_dim)

    # Act
    output = tree_attention(
        query,
        key,
        value,
        data.packed_mask,
        data.kv_indices,
        data.kv_offsets,
        data.q_indices,
        data.q_offsets,
        sm_scale,
    )
    actual_grads = torch.autograd.grad(output.sum(), (query, key, value))

    query_ref = query.detach().double().requires_grad_(True)
    key_ref = key.detach().double().requires_grad_(True)
    value_ref = value.detach().double().requires_grad_(True)
    num_words = data.packed_mask.shape[-1]
    bit_indices = torch.arange(64, dtype=torch.long)
    dense_mask = ((data.packed_mask[0].unsqueeze(-1) >> bit_indices) & 1) != 0
    dense_mask = dense_mask.reshape(num_tokens, num_words * 64)[:, :num_tokens]
    dense_mask = dense_mask.to(device)

    scores = query_ref @ key_ref.transpose(-2, -1) * sm_scale
    probabilities = torch.softmax(
        scores.masked_fill(~dense_mask, float("-inf")),
        dim=-1,
    )
    reference_output = probabilities @ value_ref
    reference_grads = torch.autograd.grad(
        reference_output.sum(),
        (query_ref, key_ref, value_ref),
    )

    # Assert
    for name, actual, expected in zip(
        ("dq", "dk", "dv"),
        actual_grads,
        reference_grads,
        strict=True,
    ):
        expected = expected.float()
        relative_l2_error = (actual - expected).norm() / expected.norm()
        assert relative_l2_error < 5e-3, (
            f"{name} relative L2 error {relative_l2_error.item():.6f} exceeds 0.005"
        )


def _chain_tree_inputs(
    num_tokens: int, num_heads: int, num_kv_heads: int, head_dim: int
):
    device = torch.device("cuda")
    dtype = torch.float32
    parent = torch.tensor([[-1] + list(range(num_tokens - 1))], dtype=torch.long)
    data = precompute_tree_attention_data(parent, BLOCK_M=128, BLOCK_N=64)
    query = torch.randn(1, num_heads, num_tokens, head_dim, device=device, dtype=dtype)
    key = torch.randn(1, num_kv_heads, num_tokens, head_dim, device=device, dtype=dtype)
    value = torch.randn(
        1, num_kv_heads, num_tokens, head_dim, device=device, dtype=dtype
    )
    return data, query, key, value


@pytest.mark.gpu
@pytest.mark.skipif(
    not CUDA_AVAILABLE or not TRITON_AVAILABLE,
    reason="CUDA and Triton are required",
)
@pytest.mark.parametrize("num_splits", [1, 2, 4])
def test_tree_attention_splitk_forward_matches_fused(num_splits):
    """Split-K forward must reproduce the fused forward output and LSE."""
    # Arrange
    torch.manual_seed(0)
    data, query, key, value = _chain_tree_inputs(384, 4, 2, 64)

    # Act
    out_ref, lse_ref = tree_attention_triton(
        query, key, value, data.packed_mask, data.kv_indices, data.kv_offsets
    )
    out, lse = tree_attention_triton_splitk(
        query,
        key,
        value,
        data.packed_mask,
        data.kv_indices,
        data.kv_offsets,
        num_splits=num_splits,
    )
    torch.cuda.synchronize()

    # Assert
    torch.testing.assert_close(out, out_ref, rtol=2e-3, atol=2e-3)
    finite = torch.isfinite(lse_ref) & torch.isfinite(lse)
    torch.testing.assert_close(lse[finite], lse_ref[finite], rtol=2e-3, atol=2e-3)


@pytest.mark.gpu
@pytest.mark.skipif(
    not CUDA_AVAILABLE or not TRITON_AVAILABLE,
    reason="CUDA and Triton are required",
)
def test_tree_attention_splitk_backward_matches_fused(monkeypatch):
    """Autograd through ``tree_attention`` must match with split-K enabled."""
    # Arrange
    torch.manual_seed(0)
    data, query, key, value = _chain_tree_inputs(384, 4, 2, 64)
    dout = torch.randn_like(query)

    def _run(split_env: str | None):
        if split_env is None:
            monkeypatch.delenv("AREAL_TREE_ATTN_SPLITK", raising=False)
        else:
            monkeypatch.setenv("AREAL_TREE_ATTN_SPLITK", split_env)
        q = query.clone().requires_grad_(True)
        k = key.clone().requires_grad_(True)
        v = value.clone().requires_grad_(True)
        out = tree_attention(
            q,
            k,
            v,
            data.packed_mask,
            data.kv_indices,
            data.kv_offsets,
            data.q_indices,
            data.q_offsets,
        )
        out.backward(dout)
        return out.detach(), q.grad, k.grad, v.grad

    # Act
    out0, dq0, dk0, dv0 = _run(None)
    out1, dq1, dk1, dv1 = _run("4")
    torch.cuda.synchronize()

    # Assert
    torch.testing.assert_close(out1, out0, rtol=2e-3, atol=2e-3)
    for name, actual, expected in (
        ("dq", dq1, dq0),
        ("dk", dk1, dk0),
        ("dv", dv1, dv0),
    ):
        torch.testing.assert_close(actual, expected, rtol=5e-3, atol=5e-3, msg=name)
    monkeypatch.delenv("AREAL_TREE_ATTN_SPLITK", raising=False)
