# SPDX-License-Identifier: Apache-2.0

"""Equivalence tests for vectorized tree_attn precomputation helpers."""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import pytest
import torch

_MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "areal"
    / "models"
    / "tree_attn"
    / "triton_kernel.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "_areal_tree_attn_triton_kernel", _MODULE_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

compute_kv_indices_packed = _MOD.compute_kv_indices_packed
compute_packed_mask = _MOD.compute_packed_mask
compute_q_indices_packed = _MOD.compute_q_indices_packed
precompute_tree_attention_data = _MOD.precompute_tree_attention_data


def _ref_compute_packed_mask(fa: torch.Tensor) -> torch.Tensor:
    B, N = fa.shape
    num_words = (N + 63) >> 6
    packed = torch.zeros(B, N, num_words, dtype=torch.int64)
    for b in range(B):
        for i in range(N):
            parent = fa[b, i].item()
            if parent >= 0:
                parent_word = parent >> 6
                packed[b, i, : parent_word + 1] |= packed[b, parent, : parent_word + 1]
            bit_val = torch.tensor(1, dtype=torch.int64) << (i & 63)
            packed[b, i, i >> 6] |= bit_val
    return packed


def _ref_compute_kv_indices_packed(
    packed_mask: torch.Tensor,
    BLOCK_M: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, size_q, num_kv_blocks = packed_mask.shape
    num_q_blocks = (size_q + BLOCK_M - 1) // BLOCK_M
    all_indices = []
    offsets = torch.zeros(B, num_q_blocks + 1, dtype=torch.int32)
    for b in range(B):
        for qb in range(num_q_blocks):
            offsets[b, qb] = len(all_indices)
            q_start = qb * BLOCK_M
            q_end = min((qb + 1) * BLOCK_M, size_q)
            for kvb in range(num_kv_blocks):
                if packed_mask[b, q_start:q_end, kvb].any():
                    all_indices.append(kvb)
        offsets[b, num_q_blocks] = len(all_indices)
    return torch.tensor(all_indices, dtype=torch.int32), offsets


def _ref_compute_q_indices_packed(
    packed_mask: torch.Tensor,
    BLOCK_M: int,
    BLOCK_N: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    del BLOCK_N
    B, size_q, num_kv_blocks = packed_mask.shape
    num_q_blocks = (size_q + BLOCK_M - 1) // BLOCK_M
    all_indices = []
    offsets = torch.zeros(B, num_kv_blocks + 1, dtype=torch.int32)
    for b in range(B):
        for kvb in range(num_kv_blocks):
            offsets[b, kvb] = len(all_indices)
            for qb in range(num_q_blocks):
                q_start = qb * BLOCK_M
                q_end = min((qb + 1) * BLOCK_M, size_q)
                if packed_mask[b, q_start:q_end, kvb].any():
                    all_indices.append(qb)
        offsets[b, num_kv_blocks] = len(all_indices)
    return torch.tensor(all_indices, dtype=torch.int32), offsets


def _make_tree_fa(B: int, N: int, mode: str, seed: int) -> torch.Tensor:
    rng = random.Random(seed)
    fa = torch.full((B, N), -1, dtype=torch.int32)
    for b in range(B):
        for i in range(N):
            if mode == "roots":
                fa[b, i] = -1
            elif mode == "chain":
                fa[b, i] = i - 1
            elif mode == "shared_prefix":
                prefix_len = max(1, N // 3)
                if i == 0:
                    fa[b, i] = -1
                elif i < prefix_len:
                    fa[b, i] = i - 1
                else:
                    fa[b, i] = (
                        prefix_len - 1 if rng.random() < 0.25 else rng.randint(0, i - 1)
                    )
            else:
                fa[b, i] = (
                    -1 if (i == 0 or rng.random() < 0.1) else rng.randint(0, i - 1)
                )
    return fa


def _assert_same_tensor(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.device == expected.device
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("N", [0, 1, 2, 63, 64, 65, 127, 128, 129, 257])
@pytest.mark.parametrize("B", [0, 1, 2])
def test_compute_packed_mask_word_boundaries(B: int, N: int) -> None:
    fa = _make_tree_fa(B, N, mode="random", seed=1000 + B * 31 + N)
    ref_mask = _ref_compute_packed_mask(fa)
    _assert_same_tensor(compute_packed_mask(fa), ref_mask)
    data = precompute_tree_attention_data(fa, BLOCK_M=128, BLOCK_N=64)
    _assert_same_tensor(data.packed_mask, ref_mask)
    _assert_same_tensor(
        data.kv_indices, _ref_compute_kv_indices_packed(ref_mask, 128)[0]
    )
    _assert_same_tensor(
        data.kv_offsets, _ref_compute_kv_indices_packed(ref_mask, 128)[1]
    )
    _assert_same_tensor(
        data.q_indices, _ref_compute_q_indices_packed(ref_mask, 128, 64)[0]
    )
    _assert_same_tensor(
        data.q_offsets, _ref_compute_q_indices_packed(ref_mask, 128, 64)[1]
    )


@pytest.mark.parametrize("mode", ["roots", "chain", "shared_prefix", "random"])
@pytest.mark.parametrize("BLOCK_M", [32, 64, 128, 256])
def test_precompute_tree_attention_data_matches_reference(
    mode: str,
    BLOCK_M: int,
) -> None:
    fa = _make_tree_fa(B=4, N=300, mode=mode, seed=42 + BLOCK_M)
    ref_mask = _ref_compute_packed_mask(fa)
    ref_kv_idx, ref_kv_off = _ref_compute_kv_indices_packed(ref_mask, BLOCK_M)
    ref_q_idx, ref_q_off = _ref_compute_q_indices_packed(ref_mask, BLOCK_M, 64)

    data = precompute_tree_attention_data(fa, BLOCK_M=BLOCK_M, BLOCK_N=64)
    _assert_same_tensor(data.packed_mask, ref_mask)
    _assert_same_tensor(data.kv_indices, ref_kv_idx)
    _assert_same_tensor(data.kv_offsets, ref_kv_off)
    _assert_same_tensor(data.q_indices, ref_q_idx)
    _assert_same_tensor(data.q_offsets, ref_q_off)

    kv_idx, kv_off = compute_kv_indices_packed(data.packed_mask, BLOCK_M)
    q_idx, q_off = compute_q_indices_packed(data.packed_mask, BLOCK_M, 64)
    _assert_same_tensor(kv_idx, ref_kv_idx)
    _assert_same_tensor(kv_off, ref_kv_off)
    _assert_same_tensor(q_idx, ref_q_idx)
    _assert_same_tensor(q_off, ref_q_off)


def test_large_tree_and_empty_dummy_mask_batches() -> None:
    fa = _make_tree_fa(B=2, N=1024, mode="shared_prefix", seed=777)
    ref_mask = _ref_compute_packed_mask(fa)
    data = precompute_tree_attention_data(fa, BLOCK_M=128, BLOCK_N=64)
    _assert_same_tensor(data.packed_mask, ref_mask)
    ref_kv_idx, ref_kv_off = _ref_compute_kv_indices_packed(ref_mask, 128)
    ref_q_idx, ref_q_off = _ref_compute_q_indices_packed(ref_mask, 128, 64)
    _assert_same_tensor(data.kv_indices, ref_kv_idx)
    _assert_same_tensor(data.kv_offsets, ref_kv_off)
    _assert_same_tensor(data.q_indices, ref_q_idx)
    _assert_same_tensor(data.q_offsets, ref_q_off)

    # Zeroed / sparse mask including all-zero dummy batches and strided slices.
    backing = torch.zeros((3, 193 * 2, 4), dtype=torch.int64)
    strided = backing[:, ::2, :]
    strided[1, 10, 0] = 1
    strided[1, 150, 2] = -1  # Sign bit active (bit 63)
    assert not strided.is_contiguous()

    _assert_same_tensor(
        compute_kv_indices_packed(strided, 64)[0],
        _ref_compute_kv_indices_packed(strided, 64)[0],
    )
    _assert_same_tensor(
        compute_kv_indices_packed(strided, 64)[1],
        _ref_compute_kv_indices_packed(strided, 64)[1],
    )
    _assert_same_tensor(
        compute_q_indices_packed(strided, 64, 64)[0],
        _ref_compute_q_indices_packed(strided, 64, 64)[0],
    )
    _assert_same_tensor(
        compute_q_indices_packed(strided, 64, 64)[1],
        _ref_compute_q_indices_packed(strided, 64, 64)[1],
    )
