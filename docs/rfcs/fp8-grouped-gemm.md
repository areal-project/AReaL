# RFC: FP8 grouped GEMM for Archon MoE experts (issue #2118)

Status: implemented + integrated with lazy weight cache, H100-validated Branch:
`feat/fp8-grouped-gemm`

## Background

Archon's BF16 MoE path batches experts with `torch._grouped_mm`, driven by on-device
cumulative offsets:

- `areal/experimental/models/archon/moe/grouped_experts.py::_run_experts_grouped_mm`
  builds `offs = torch.cumsum(num_tokens_per_expert, dim=0, dtype=torch.int32)` and
  issues three grouped matmuls (`w1`, `w3`, `w2`).

The FP8 path has no grouped equivalent:

- `_run_experts_fp8_for_loop` calls `num_tokens_per_expert.tolist()` (a per-forward
  GPU→CPU sync, called out in its docstring), pads each expert to 128, and runs three
  `torchao.prototype.blockwise_fp8_training.fp8_blockwise_mm.apply` calls per expert.

Result: `O(num_experts)` launches plus one host sync per microbatch.

## Design

Add a grouped FP8 GEMM that keeps token counts on-device:

```
grouped_fp8_gemm(
    a_fp8,        # (T, K)  e4m3, tokens sorted by expert (+ alignment padding)
    a_scale,      # (T, K/128) fp32, per-token 1x128 activation scales
    w_fp8,        # (E, N, K) e4m3, per-expert weights
    w_scale,      # (E, N/128, K/128) fp32, 128x128 weight scales
    offs,         # (E,) int32 cumulative token offsets (inclusive)
    out_dtype,    # bf16/fp16 output
) -> (T, N)
```

Semantics mirror torchao blockwise FP8 training (mixed scaling):

- activation scale block `1x128`,
- weight scale block `128x128`,
- e4m3 operands, fp32 accumulation,
- for each expert, tokens `[offs[e-1], offs[e])`.

Implementation options:

1. Triton `grouped_fp8_gemm` kernel (grid over expert, M-tile, N-tile; loop K in 128
   chunks; accumulate `dot(a, b)` scaled by per-row `a_scale` and per-tile `w_scale`).
1. DeepGEMM grouped FP8 (SM90) when available, with the Triton kernel as fallback.

Integration in `GroupedExperts.forward`:

- when FP8 is enabled, build `offs` on device (no `.tolist()`),
- quantize activations once per forward (existing blockwise cast),
- quantize/cache weights per expert (128x128 blocks), invalidate on weight update,
- run `grouped_fp8_gemm` for `w1`, `w3`, then SwiGLU, then `w2`,
- fall back to the current per-expert loop when the kernel is unavailable or when
  autograd is needed (grouped kernel has no backward yet).

## Validation

- Reference: dequantize `a_fp8`/`w_fp8` with their block scales in fp32, then do a
  per-expert batched matmul; compare with `rtol/atol` appropriate for e4m3.
- Cover empty experts, uneven distributions, non-128-aligned token counts, and backward
  (weights `bf16` grads).
- Extend `tests/experimental/archon/fp8/test_moe_dispatch.py` (single SM90 GPU).
- Benchmark: current loop (with `.tolist()` sync) vs grouped path — launch count, sync
  stalls, and end-to-end MoE forward.

### Prototype results (H100 PCIe)

`areal/experimental/models/archon/moe/grouped_fp8.py` implements `grouped_fp8_gemm` plus
`quantize_act_per_token_128` / `quantize_weight_128`. A single Triton kernel maps each
128-token tile to its expert using on-device cumulative offsets (no `.tolist()`), loops
K in 128 chunks, and applies `a_scale * w_scale * dot(a_fp8, w_fp8)`.

Parity vs a dequantized fp32 per-expert matmul (relative L2):

| tokens              | E   | N   | K   | relL2  |
| ------------------- | --- | --- | --- | ------ |
| \[128,256,128,384\] | 4   | 256 | 256 | 1.3e-4 |
| \[0,128,0,128\]     | 4   | 128 | 128 | 1.3e-4 |
| \[128\]\*8          | 8   | 128 | 512 | 1.3e-4 |
| \[128,128\]         | 2   | 128 | 128 | 1.3e-4 |

Test: `tests/experimental/archon/fp8/test_grouped_fp8_gemm.py`.

### Integration

`_run_experts_fp8_grouped` (`grouped_experts.py`) runs
`quantize_act -> grouped(w1), grouped(w3) -> SwiGLU -> quantize_act -> grouped(w2)` with
`offs = cumsum(num_tokens_per_expert)` on-device (no `.tolist()`). It is wired into
`enable_fp8_experts` (`archon/fp8.py`), using
`indices_padding_wrapper(..., alignment=128)` for the non-EP case and 128-token
alignment in EP dispatch, since the kernel maps each 128-token tile to one expert.
Fallbacks: `AREAL_FP8_MOE_GROUPED=0`, missing Triton, or grad-enabled calls with
trainable inputs/weights (`requires_grad`) → per-expert loop. The autograd fallback
keeps training gradients connected through torchao's `fp8_blockwise_mm` until a grouped
backward is implemented.

### Weight cache (per optimizer-step, lazy)

Cached `(w_fp8, w_scale)` for `w1/w2/w3` are keyed by `_fp8_weight_version`:

- recomputed lazily on the first forward after the version changes,
- `ArchonEngine.optimizer_step` bumps the version after `optimizer.step()`,
- otherwise reads the cache (resident between microbatches within a step).

Validated on H100 (aligned tokens \[128,256,128,384\], E=4, dim=256, hidden=512):

- grouped vs per-expert loop using the **same FP8 ops**: max abs diff `0.0`.
- cache: same version reuses (stale by design); bumped version equals a fresh run.
- informational FP8-vs-BF16 relative L2 on random data: ~6% (two matmuls + two
  activation quantizations).

Tests: `tests/experimental/archon/fp8/test_grouped_fp8_gemm.py` and
`test_fp8_experts_grouped.py` (including 128-alignment through the padding wrapper and
autograd fallback gradient parity).

Still pending: grouped backward kernel (otherwise grad-enabled training uses the
per-expert loop), end-to-end sync/launch benchmark, and a checkpoint-load cache hook.

### Microbenchmark (H100, bf16, E=8, dim=1024, hidden=2048, 256 tok/expert)

| path                                     | latency  |
| ---------------------------------------- | -------- |
| grouped, weight cache warm               | 0.403 ms |
| grouped, weight cache cold (re-quantize) | 1.575 ms |
| per-expert loop (same FP8 ops)           | 3.773 ms |
| weight quantization alone                | 1.269 ms |

Grouped is **9.4x** faster than the per-expert loop when the weight cache is warm and
**2.4x** when cold. The lazy per-optimizer-step cache therefore matters a lot: it
amortizes the ~1.27 ms weight quantization across the forward(s) within a step, instead
of doing a host sync plus `O(num_experts)` launches every microbatch.

## Risks / follow-ups

- Numerical parity with torchao's mixed-mode scaling must be exact enough; the `1x128`
  activation scale makes the epilogue per-row, which is the tricky part.
- Weight-scale cache management across FSDP/optimizer updates.
- Dependency: torchao today; DeepGEMM optional.

## Relation to existing work

- Not the merged #1118 (FP8 blockwise hardening) or #836 (EP-aware padding).
- Not the open WeftMoE PR #1891.
