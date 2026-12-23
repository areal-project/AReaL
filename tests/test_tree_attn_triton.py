# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

from areal.models.tree_attn.triton_kernel import (
    TRITON_AVAILABLE,
    compute_kv_indices_packed,
    compute_q_indices_packed,
    precompute_tree_attention_data,
    tree_attention,
)

if TRITON_AVAILABLE:
    from areal.models.tree_attn.triton_kernel import (
        _select_tree_attn_num_splits,
        tree_attention_triton,
    )

CUDA_AVAILABLE = torch.cuda.is_available()

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not CUDA_AVAILABLE or not TRITON_AVAILABLE,
        reason="CUDA and Triton are required",
    ),
]


def _pack_mask(mask: torch.Tensor) -> torch.Tensor:
    B, N_q, N_kv = mask.shape
    mask = torch.nn.functional.pad(mask, (0, -N_kv % 64))
    return (mask.reshape(B, N_q, -1, 64).long() << torch.arange(64)).sum(dim=-1)


def _dense_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor,
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    group_size = query.shape[1] // key.shape[1]
    key = key.double().repeat_interleave(group_size, dim=1)
    value = value.double().repeat_interleave(group_size, dim=1)
    scores = (query.double() @ key.transpose(-2, -1)) * sm_scale
    scores = scores.masked_fill(~mask[:, None].to(query.device), float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    safe_lse = lse.masked_fill(lse == float("-inf"), 0.0)
    probabilities = torch.exp(scores - safe_lse.unsqueeze(-1))
    return probabilities @ value, lse / math.log(2)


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


@pytest.mark.parametrize("num_q", [1, 16, 37, 128])
@pytest.mark.parametrize("num_kv", [512, 2048])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_tree_attention_splitk_rectangular_matches_dense_reference(
    num_q: int, num_kv: int, head_dim: int, dtype: torch.dtype
):
    torch.manual_seed(42)
    device = torch.device("cuda")
    query = torch.randn(1, 8, num_q, head_dim, device=device, dtype=dtype)
    key = torch.randn(1, 2, num_kv, head_dim, device=device, dtype=dtype)
    value = torch.randn_like(key)
    mask = torch.rand(1, num_q, num_kv) < 0.5
    mask[..., 0] = True
    packed_mask = _pack_mask(mask)
    kv_indices, kv_offsets = compute_kv_indices_packed(packed_mask, BLOCK_M=128)
    args = (query, key, value, packed_mask, kv_indices, kv_offsets)
    baseline = tree_attention_triton(*args, num_splits=1)
    reference = _dense_reference(query, key, value, mask, 1.0 / math.sqrt(head_dim))

    rtol, atol = (1e-2, 2e-3) if dtype == torch.bfloat16 else (5e-3, 1e-3)
    for num_splits in (1, None, 8, 16):
        output, lse = (
            baseline
            if num_splits == 1
            else tree_attention_triton(*args, num_splits=num_splits)
        )
        assert output.dtype == dtype
        assert lse.dtype == torch.float32
        for ref_output, _ in (baseline, reference):
            torch.testing.assert_close(
                output.double(), ref_output.double(), rtol=rtol, atol=atol
            )
        torch.testing.assert_close(lse, baseline[1], rtol=1e-5, atol=1e-5)
        # The single-pass FP32 kernel uses TF32 dot products, but the split
        # merge should agree with its LSE at FP32 precision.
        lse_rtol, lse_atol = (1e-5, 1e-5) if dtype == torch.bfloat16 else (5e-4, 1e-3)
        torch.testing.assert_close(
            lse.double(), reference[1], rtol=lse_rtol, atol=lse_atol
        )


def test_tree_attention_splitk_empty_splits_and_rows():
    torch.manual_seed(42)
    device = torch.device("cuda")
    B, H, N_q, N_kv, D = 2, 8, 130, 509, 64
    mask = torch.zeros(B, N_q, N_kv, dtype=torch.bool)
    # Five sparse KV blocks in batch 0's first Q block. With 3 splits, even
    # rows attend to the first and last splits but not the middle split.
    mask[0, :, 63] = True
    mask[0, :128:2, -1] = True
    mask[0, 1:128:2, [191, 192, 383]] = True
    mask[0, 128:, -1] = True
    # Batch 1 has an empty row, an empty split and an entirely empty Q block.
    mask[1, 1:128, [127, 319]] = True
    packed_mask = _pack_mask(mask)
    kv_indices, kv_offsets = compute_kv_indices_packed(packed_mask, BLOCK_M=128)

    # Uniform scores and small integer values make the expected output and LSE
    # exactly representable, including rows whose splits have no ancestors.
    query = torch.zeros(B, H, N_q, D, device=device)
    key = torch.zeros(B, 2, N_kv, D, device=device)
    value = torch.randint(-8, 8, key.shape, device=device).float()
    args = (query, key, value, packed_mask, kv_indices, kv_offsets)
    output, lse = tree_attention_triton(*args, num_splits=3)
    ref_output, ref_lse = _dense_reference(query, key, value, mask, 1.0 / math.sqrt(D))
    torch.testing.assert_close(output, ref_output.float(), rtol=0, atol=0)
    torch.testing.assert_close(lse, ref_lse.float(), rtol=0, atol=0)

    baseline_output, baseline_lse = tree_attention_triton(*args, num_splits=1)
    torch.testing.assert_close(output, baseline_output, rtol=0, atol=0)
    torch.testing.assert_close(lse, baseline_lse, rtol=0, atol=0)


def test_tree_attention_splitk_large_equal_scores_preserve_mass():
    device = torch.device("cuda")
    query = torch.full((1, 1, 1, 16), 4096.0, device=device)
    key = torch.full((1, 1, 65, 16), 4096.0, device=device)
    value = torch.ones_like(key)
    value[:, :, -1, :] = 0.0
    packed_mask = _pack_mask(torch.ones(1, 1, 65, dtype=torch.bool))
    kv_indices, kv_offsets = compute_kv_indices_packed(packed_mask, BLOCK_M=128)
    args = (query, key, value, packed_mask, kv_indices, kv_offsets)

    # The per-split log2 mass correction is smaller than the score's FP32 ULP.
    # Combining rounded LSEs would give the two splits equal weight.
    output, lse = tree_attention_triton(*args, sm_scale=1.0, num_splits=2)
    baseline_output, baseline_lse = tree_attention_triton(
        *args, sm_scale=1.0, num_splits=1
    )
    torch.testing.assert_close(
        output, torch.full_like(output, 64 / 65), rtol=1e-6, atol=0
    )
    torch.testing.assert_close(output, baseline_output, rtol=1e-6, atol=0)
    torch.testing.assert_close(lse, baseline_lse, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("dtype", "head_dim"), [(torch.float32, 32), (torch.bfloat16, 64)]
)
def test_tree_attention_splitk_square_backward_matches_dense_reference(
    dtype: torch.dtype, head_dim: int
):
    torch.manual_seed(42)
    device = torch.device("cuda")
    num_tokens = 512
    parent = (torch.arange(num_tokens) - 1).unsqueeze(0)
    parent[:, 256::64] = 127
    data = precompute_tree_attention_data(parent)
    query = torch.randn(
        1, 8, num_tokens, head_dim, device=device, dtype=dtype, requires_grad=True
    )
    key = torch.randn(
        1, 2, num_tokens, head_dim, device=device, dtype=dtype, requires_grad=True
    )
    value = torch.randn_like(key, requires_grad=True)
    dout = torch.randn_like(query)
    inputs = (query, key, value)
    sm_scale = 1.0 / math.sqrt(head_dim)

    results = []
    for num_splits in (1, 4):
        output = tree_attention(
            *inputs,
            data.packed_mask,
            data.kv_indices,
            data.kv_offsets,
            data.q_indices,
            data.q_offsets,
            sm_scale,
            num_splits=num_splits,
        )
        results.append((output, *torch.autograd.grad(output, inputs, dout)))

    mask = ((data.packed_mask.unsqueeze(-1) >> torch.arange(64)) & 1) != 0
    mask = mask.reshape(1, num_tokens, num_tokens)
    ref_inputs = tuple(t.detach().double().requires_grad_(True) for t in inputs)
    ref_output, _ = _dense_reference(*ref_inputs, mask, sm_scale)
    reference = (
        ref_output,
        *torch.autograd.grad(ref_output, ref_inputs, dout.double()),
    )

    baseline, splitk = results
    tolerance = 1e-2 if dtype == torch.bfloat16 else 5e-3
    for actual, expected in (
        (baseline, reference),
        (splitk, baseline),
        (splitk, reference),
    ):
        for name, actual_t, expected_t in zip(
            ("output", "dq", "dk", "dv"), actual, expected, strict=True
        ):
            actual_t, expected_t = actual_t.double(), expected_t.double()
            relative_error = (actual_t - expected_t).norm() / expected_t.norm()
            assert relative_error < tolerance, (
                f"{name} relative L2 error {relative_error.item():.6f} "
                f"exceeds {tolerance}"
            )


def test_tree_attention_num_splits_heuristic():
    device = torch.device("cuda")
    # Prefill: B=2, H=16, N_q=N_kv=2048.
    assert _select_tree_attn_num_splits(2 * 16 * 16, 32, device) == 1
    assert _select_tree_attn_num_splits(1, 7, device) == 1
    # Decode: B=1, H=8, N_q=16, N_kv=4096.
    assert 1 < _select_tree_attn_num_splits(8, 64, device) <= 32
    assert 1 < _select_tree_attn_num_splits(1, 8, device) <= 4


def test_tree_attention_rectangular_split_count_and_backward_validation():
    device = torch.device("cuda")
    query = torch.zeros(1, 8, 1, 64, device=device, requires_grad=True)
    key = torch.zeros(1, 2, 512, 64, device=device, requires_grad=True)
    value = torch.zeros_like(key, requires_grad=True)
    packed_mask = torch.full((1, 1, 8), -1, dtype=torch.int64)
    kv_indices, kv_offsets = compute_kv_indices_packed(packed_mask, BLOCK_M=128)
    q_indices, q_offsets = compute_q_indices_packed(packed_mask, BLOCK_M=128)
    args = (query, key, value, packed_mask, kv_indices, kv_offsets)

    for num_splits in (0, 65536):
        with pytest.raises(ValueError, match="num_splits"):
            tree_attention_triton(*args, num_splits=num_splits)
        with pytest.raises(ValueError, match="num_splits"):
            tree_attention(*args, q_indices, q_offsets, num_splits=num_splits)
    output = tree_attention(*args, q_indices, q_offsets, num_splits=4)
    with pytest.raises(NotImplementedError, match="N_q == N_kv"):
        output.sum().backward()


def test_tree_attention_splitk_many_splits_matches_single_split():
    """Merge distinct scores from both combine tiles, including an empty row."""
    device = torch.device("cuda")
    query = torch.ones(1, 1, 2, 64, device=device)
    key = torch.zeros(1, 1, 8192, 64, device=device)
    key[:, :, 4096:, 0] = 1.0
    value = torch.ones_like(key)
    value[:, :, 4096:] = 2.0
    packed_mask = torch.full((1, 2, 128), -1, dtype=torch.int64)
    packed_mask[:, 1] = 0
    kv_indices, kv_offsets = compute_kv_indices_packed(packed_mask, BLOCK_M=128)
    args = (query, key, value, packed_mask, kv_indices, kv_offsets)

    output, lse = tree_attention_triton(*args, sm_scale=1.0, num_splits=128)
    baseline_output, baseline_lse = tree_attention_triton(
        *args, sm_scale=1.0, num_splits=1
    )
    torch.testing.assert_close(output, baseline_output, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lse, baseline_lse, rtol=1e-5, atol=1e-5)
