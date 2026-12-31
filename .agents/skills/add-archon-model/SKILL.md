---
name: add-archon-model
description: Add a Hugging Face model family to Archon, including configuration, packed forward, weight conversion, parallelization, registration and parity tests.
---

# Add an Archon model

Read the [Archon guide](../../references/archon.md). In
`areal/experimental/models/archon/`, use `base.py` and `model_spec.py` for the current
contracts. Compare the target's HF configuration, modeling code and checkpoint keys at
the intended revision. Include the critic path if supported.

## Select the closest implementation

| Family  | Reference and limits                                                                                                                                                                                                                                               |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Qwen2   | `areal/experimental/models/archon/qwen2/` for dense GQA with projection bias and no QK norm.                                                                                                                                                                       |
| Qwen3   | `areal/experimental/models/archon/qwen3/` for QK norm and dense or routed MoE layers. Check head layout, router weights and shared experts against the actual config.                                                                                              |
| Qwen3.5 | `areal/experimental/models/archon/qwen3_5/` for mixed full and linear attention, partial RoPE, gated projections and composite text checkpoints. Its parallelizer warns and ignores TP, CP and EP. Do not infer support from a shared spec or a successful launch. |

Qwen3.5 registers `qwen3_5`, `qwen3_5_text`, `qwen3_5_moe` and `qwen3_5_moe_text`.
Resolving a composite config's text backbone alone does not establish end-to-end
multimodal support. For new families confirm every alias against real configs before
advertising it.

## Implement the model

1. **Arguments.** In `model/args.py` implement `BaseModelArgs.from_hf_config`. Handle
   nested `text_config`, critic options, layer types, head counts, head dimensions,
   normalization, embedding tying and variant-specific MoE settings. Check
   `rope_parameters` and top-level fallbacks. Validate layer counts and unsupported
   combinations explicitly.
1. **Forward and initialization.** Match `BaseArchonModel.forward`, `init_weights` and
   `init_buffers`. Follow `model/model.py` and `model/rope.py` in the chosen family.
   Preserve token positions and packed boundaries through `cu_seqlens`, `max_seqlen` and
   supported tree metadata. Check first and last pipeline stages when embeddings or
   output heads are absent. For recurrent layers verify sequence state resets at each
   packed boundary. Inspect `areal/experimental/engine/archon_runner.py` for the actual
   caller.
1. **Conversion.** Implement `BaseStateDictAdapter.from_hf`, `to_hf` and
   `convert_single_to_hf` in `model/state_dict_adapter.py`. Account for embeddings,
   attention projections and their biases, norms, FFN, router, experts and output.
   Document ignored buffers and intentional tied aliases. Check packed vs per-expert
   weights, shard ordering and composite key prefixes. Compare both names and tensor
   values after a round trip, allowing only documented aliases and format conversions.
   Test streaming export separately from full conversion.
1. **Parallelism.** Implement `ParallelizeFn` in `infra/parallelize.py`. Use the active
   mesh definitions. Follow Qwen2's `apply_tp` or Qwen3's `apply_non_moe_tp` and
   `apply_moe_ep_tp` where appropriate. Check DTensor vs local outputs at QK norms,
   attention head divisibility, EP ownership and CP sequence boundaries. Apply
   activation checkpointing, compile and FSDP in the order supported by the reference.
   Inspect selective checkpoint behavior for custom ops and ensure requested unsupported
   layouts are visible to users.
1. **Registration.** In `spec.py` construct a `ModelSpec` with the model, args, adapter
   classes, parallelizer and `supported_model_types`. Supply a `pipelining_fn` only for
   supported pipelines. Call `register_model_spec` and import the spec module in
   `areal/experimental/models/archon/__init__.py`. Check `get_model_spec` for every
   alias, including that duplicates fail.

## Verify in stages

- Start with tiny configs and meta-device key coverage. Check config conversion, state
  dict parity and missing or unexpected keys. See
  `tests/experimental/archon/test_qwen3_args.py` and
  `tests/experimental/archon/test_state_dict_adapter.py`.
- For hybrid models compare attention types, sequence isolation and tied weights against
  `tests/experimental/archon/test_qwen3_5.py`. Check HF availability gates in
  `tests/experimental/archon/conftest.py`.
- Compare forward outputs against the matching HF implementation with explicit dtype and
  tolerances. For example see `tests/experimental/archon/test_hf_parity_qwen3_5_moe.py`.
  Validate gradients where training is supported.
- Select the relevant pytest wrappers under `tests/experimental/archon/` for sharded
  training, activation checkpointing, resume and rollout weight updates. Report the
  exact layouts exercised and any unavailable hardware or kernels.
