# RFC: Fused varlen/packed attention (issue #2120)

Status: flex_attention BlockMask path implemented (opt-in), H100-validated Branch:
`feat/packed-varlen-attn`

## Background

`areal/engine/fsdp_utils/attn_impl.py::packed_sdpa_attention_forward` handles packed
micro-batches for `sdpa`/`eager`. When `packed_seq_bounds` is provided it slices each
sequence and calls `sdpa_attention_forward` in a Python loop:

```python
for start, end in zip(bounds[:-1], bounds[1:]):
    out, _ = sdpa_attention_forward(module, query[:, :, start:end], ...)
    outputs.append(out)
```

Context:

- `PACKED_MASK_ATTN_IMPLS = ("sdpa", "eager")` need per-sequence handling.
- `flash_attention_3` is already in `BUILTIN_ATTN_IMPLS` but is not wired to the packed
  path.
- The loop avoids an `O(L^2)` dense block-diagonal mask (good for memory) but pays
  `O(num_sequences)` launches and Python overhead, plus a trailing-padding segment.

## Design

Provide one fused varlen attention over `cu_seqlens` / `packed_seq_bounds`:

1. Prefer routing packed inputs to FA3 varlen when the backend is available.
1. Otherwise add a Triton fused varlen kernel that processes all segments in a single
   launch, honoring per-sequence causal masking and an optional sliding window, without
   materializing an `O(L^2)` mask.

Selection stays in `attn_impl.py`; the per-sequence `sdpa` loop remains the fallback for
models/kernels that need it.

Interface (internal):

```
packed_varlen_attention(query, key, value, cu_seqlens, *, sm_scale, sliding_window=None)
    -> output
```

with `query/key/value` `(1, H, total_tokens, D)` (GQA supported), `cu_seqlens`
`(num_seq+1,)`, and the same dtype/device contract as the current sdpa path.

## Validation

- `tests/test_packed_attention_engine.py`, `tests/test_packed_attention_mask.py`,
  `tests/test_packed_vs_padded_consistency.py`.
- Compare against the existing per-sequence `sdpa` output with `allclose`.
- Cover: variable lengths, many short sequences, sliding window, GQA, trailing padding.

## Implemented approach (flex_attention BlockMask)

`areal/engine/fsdp_utils/attn_impl.py` gains `_packed_flex_attention`, used by
`packed_sdpa_attention_forward` when `AREAL_PACKED_ATTN_FUSED=1`:

- Builds a `create_block_mask` BlockMask whose `mask_mod` keeps tokens that (a) are in
  the same packed segment, (b) are causal, and (c) satisfy an optional sliding window.
  This is block-sparse — no dense `O(L^2)` mask.
- Calls (compiled) `flex_attention` with `enable_gqa` for GQA, in one launch.
- Caches BlockMasks by `(seq_len, bounds, sliding_window, device)`.
- Falls back to the existing per-sequence sdpa loop when flex is unavailable, dtype is
  not fp16/bf16, or the call fails.

Validation (H100, bf16, GQA H=4 / Hkv=2, D=32) vs per-sequence sdpa:

| seq_lens        | sliding | max abs diff | rel L2 |
| --------------- | ------- | ------------ | ------ |
| \[37,64,50\]    | None    | 2.0e-3       | 4.2e-4 |
| \[128,1,63,64\] | None    | 2.0e-3       | 3.5e-4 |
| \[37,64,50\]    | 16      | 7.8e-3       | 1.8e-3 |

Test: `tests/test_packed_attention_flex.py`.

Default remains the sdpa loop (`AREAL_PACKED_ATTN_FUSED` unset); flip after benchmarks.
A future revision may also add an opt-in FA3/FA2 varlen fast path.

### Microbenchmark (H100, bf16, H=8, D=64, L=2048)

| seq_lens    | per-seq sdpa loop | flex fused | speedup |
| ----------- | ----------------- | ---------- | ------- |
| \[64\]\*32  | 1.379 ms          | 0.102 ms   | 13.5x   |
| \[128\]\*16 | 0.695 ms          | 0.101 ms   | 6.9x    |
| \[32\]\*64  | 2.770 ms          | 0.105 ms   | 26.5x   |
| \[256\]\*8  | 0.352 ms          | 0.101 ms   | 3.5x    |

The fused path wins strongly for many short sequences (up to 26x) and is roughly flat in
total tokens (one fused call), while the loop scales with the sequence count. This
supports enabling `AREAL_PACKED_ATTN_FUSED` by default once the fallback is trusted; the
prototype keeps it opt-in.

## Risks / follow-ups

- Correct masking across segment boundaries is the main risk; the recent correctness
  fixes (#2005, #1557, #1442) show how easy it is to leak across sequences.
- GQA + sliding window edge cases.
- Benchmark many-short-sequence batches to justify the fusion.

## Relation to existing work

- Distinct from the closed correctness issues #2005 / #1557 / #1442. This is a
  performance/fusion request, not a mask-correctness fix.
