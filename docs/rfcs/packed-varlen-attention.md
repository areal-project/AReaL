# RFC: Fused varlen/packed attention (issue #2120)

Status: design / scaffolding
Branch: `feat/packed-varlen-attn`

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
2. Otherwise add a Triton fused varlen kernel that processes all segments in a single
   launch, honoring per-sequence causal masking and an optional sliding window,
   without materializing an `O(L^2)` mask.

Selection stays in `attn_impl.py`; the per-sequence `sdpa` loop remains the fallback
for models/kernels that need it.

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

## Risks / follow-ups

- Correct masking across segment boundaries is the main risk; the recent correctness
  fixes (#2005, #1557, #1442) show how easy it is to leak across sequences.
- GQA + sliding window edge cases.
- Benchmark many-short-sequence batches to justify the fusion.

## Relation to existing work

- Distinct from the closed correctness issues #2005 / #1557 / #1442. This is a
  performance/fusion request, not a mask-correctness fix.
