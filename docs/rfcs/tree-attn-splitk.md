# RFC: Split-K / flash-decoding for tree attention (issue #2119)

Status: prototype implemented, H100-validated
Branch: `feat/tree-attn-splitk`

## Background

`areal/models/tree_attn/triton_kernel.py` runs the Triton tree attention with a
grid of `(cdiv(N, BLOCK_M), B * H)`. Each program owns one query block for one
`(batch, head)` and walks its sparse KV block list (`kv_indices[kv_offsets[...] : ...]`)
serially, maintaining online-softmax `(m, l, acc)` accumulators.

The autotuned configs only vary `num_warps`/`num_stages`; `BLOCK_M=128` and
`BLOCK_N=64` are fixed. `BLOCK_N=64` is structural: the packed ancestor mask stores
one `int64` word per 64 KV positions.

When `n_q_blocks * B * H` is smaller than the SM count, the grid underfills the GPU
and the serial KV loop dominates. This RFC adds a KV-split (flash-decoding style)
forward that parallelizes that loop and merges the partials.

## Design

Two new Triton kernels plus a wrapper, all additive to the existing path:

1. `_tree_attn_fwd_splitk_partial_triton`
   - Grid `(n_q_blocks, B*H, SPLIT)`.
   - Each program handles `ceil(num_kv / SPLIT)` KV blocks of its query block and
     writes per-split `m`, `l`, `acc` partials to scratch buffers
     (`PM`, `PL`, `PACC`, fp32).
   - Same base-2 softmax math and mask unpack as the fused kernel.

2. `_tree_attn_fwd_splitk_combine_triton`
   - Grid `(n_q_blocks, B*H)`.
   - Loads the `SPLIT` partials, takes the global max, rescales and sums
     `l`/`acc`, writes `output` and `LSE = m + log2(l)`.
   - Produces exactly the same `(output, lse)` contract as the fused forward, so the
     existing backward (`_tree_attn_bwd_dq`, `_tree_attn_bwd_dkdv`) is reused unchanged.

3. `tree_attention_triton_splitk(query, key, value, ..., num_splits)`
   - Buffers: `pm/pl` shape `(B*H, n_q_blocks, SPLIT, BLOCK_M)`,
     `pacc` shape `(B*H, n_q_blocks, SPLIT, BLOCK_M, HEAD_DIM)`, all fp32.

### Gating and heuristic

The split path is **opt-in** via `AREAL_TREE_ATTN_SPLITK`:

- unset / `"0"`: fused path (default, behavior unchanged).
- `"auto"`: split factor from `tree_attn_splitk_num_splits(bh, n_tok)` — returns 1
  when the base grid already fills the SMs, otherwise `clamp(ceil(SMs/grid), 1, 8)`.
- integer `N`: force `N` splits.

Default-off keeps numerics and performance identical for existing users; a follow-up
can flip the default after end-to-end benchmarks.

## Validation (H100 PCIe, torch 2.13+cu130, triton 3.7.1)

Forward parity vs the fused kernel (`max|dO|`, `max|dLSE|`), chain tree, GQA:

| shape | split=1 | split=2 | split=4 |
|---|---|---|---|
| n=256, H=4, Hkv=4, D=64 | 0 / 0 | 1.5e-4 / 9.5e-7 | 1.5e-4 / 9.5e-7 |
| n=384, H=4, Hkv=2, D=64 | - | 1.5e-4 / 9.5e-7 | 1.5e-4 / 9.5e-7 |
| star n=256, H=2, Hkv=1, D=128 | - | 9e-4 / 0 | 1.1e-3 / 0 |

`split=1` is bit-identical. Larger splits differ only at tf32 `tl.dot` rounding.

Autograd parity (`AREAL_TREE_ATTN_SPLITK=4` vs fused): `|dout|=1.9e-4`,
`|dq|=4.2e-4`, `|dk|=2.1e-4`, `|dv|=3.8e-5`.

Tests added in `tests/test_tree_attn_triton.py`:
`test_tree_attention_splitk_forward_matches_fused` and
`test_tree_attention_splitk_backward_matches_fused`.

## Risks / follow-ups

- Memory: `pacc` is `B*H*n_q_blocks*SPLIT*BLOCK_M*HEAD_DIM*4` bytes. Only enabled
  when the grid underfills, and `SPLIT` is capped at 8.
- The heuristic uses the static grid only; a deeper heuristic could split only the
  heavy query blocks after profiling `num_kv` distribution.
- Needs an end-to-end benchmark (prefill vs decode workloads) to decide whether to
  change the default and to tune `SPLIT`.
