---
package: torchao
github: pytorch/ao
branch_template: v${VERSION}
upstream_paths:
  - torchao/prototype/blockwise_fp8_training/linear.py
  - torchao/prototype/blockwise_fp8_training/kernels.py
---

# torchao compatibility checklist

## Affected Files

Run `python .agents/skills/upgrade-deps/scripts/inspect_deps.py --imports torchao`.
Check both backend-specific torchao and Torch pairs. Inspect `ArchonFP8Config` in
`areal/api/cli_args.py` independently of SGLang server flags. Archon blockwise FP8
requires Triton for mixed activation and weight scaling even when the SGLang CLI rejects
`torchao_config`.

## API Usage Catalog

### 1. Autograd and kernels

Both locked variants use the prototype module
`torchao.prototype.blockwise_fp8_training.linear`. Match the positional
`fp8_blockwise_mm.apply(x, weight, block_size, out_dtype, use_triton)` contract
including the output dtype and backward gradients. Recheck every prototype import and
dispatch path when either Torch or torchao changes.

In the sibling `kernels` module check `triton_fp8_blockwise_act_quant_lhs` and
`triton_fp8_blockwise_weight_quant_transposed_rhs`. For inputs `(M, K)` and weights
`(N, K)`, verify column-major activation scales `(M, K_blocks)` and transposed weight
scales `(K_blocks, N_blocks)`. Check strides as well as shapes. See
`tests/experimental/archon/fp8/test_fp8_scale_layout.py`.

### 2. Conversion and sharding

- Follow `areal/experimental/engine/archon_engine.py` through BF16 master validation,
  conversion on the meta model, parallelization and local shard validation. Check
  optimizer and checkpoint dtypes after materialization.
- In `areal/experimental/models/archon/fp8.py` verify `enable_fp8_linear` eligibility,
  exclusions, weight and bias handling, flattening, token padding, trimming and
  restoration of leading dimensions. Check `enable_fp8_experts` separately for grouped
  experts.
- Inspect `areal/experimental/models/archon/moe/grouped_experts.py` for empty and uneven
  expert token counts, block padding and the three SwiGLU matrix multiplications. Verify
  output order, trimming and gradients.
- `validate_fp8_shard_alignment` checks local matrix dimensions after sharding. The
  token dimension can be padded. Core per-shard input and output dimensions must meet
  the configured block alignment. Include partitioned experts.

## Version-Guarded Code

Probe prototype availability and device capability. In
`tests/experimental/archon/conftest.py` an import failure can install stubs, and kernel
tests can skip on missing imports. Confirm real package imports in the selected image.
Run conversion, scale layout, forward/backward and MoE dispatch tests under
`tests/experimental/archon/fp8/` on supported SM90+ hardware. Compare with BF16
references under the same sharding and seeds.
