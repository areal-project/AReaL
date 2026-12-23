---
package: megatron-core
github: NVIDIA/Megatron-LM
branch_template: core_v${VERSION}
upstream_paths:
  - megatron/core/parallel_state.py
  - megatron/core/distributed/
  - megatron/core/optimizer/
  - megatron/core/optimizer_param_scheduler.py
  - megatron/core/pipeline_parallel/
  - megatron/core/tensor_parallel/
  - megatron/core/transformer/transformer_config.py
  - megatron/core/transformer/pipeline_parallel_layer_layout.py
  - megatron/core/transformer/multi_token_prediction.py
  - megatron/core/transformer/multi_latent_attention.py
  - megatron/core/transformer/spec_utils.py
  - megatron/core/transformer/transformer_block.py
  - megatron/core/transformer/transformer_layer.py
  - megatron/core/dist_checkpointing/
  - megatron/core/dist_checkpointing/mapping.py
  - megatron/core/dist_checkpointing/serialization.py
  - megatron/core/dist_checkpointing/strategies/async_utils.py
  - megatron/core/dist_checkpointing/strategies/fully_parallel.py
  - megatron/core/fp8_utils.py
  - megatron/core/models/gpt/
  - megatron/core/packed_seq_params.py
  - megatron/core/models/common/embeddings/rotary_pos_embedding.py
  - megatron/core/utils.py
  - megatron/core/transformer/moe/
  - megatron/core/transformer/module.py
  - megatron/core/transformer/custom_layers/
---

# Megatron Core compatibility checklist

## Affected Files

Run
`python .agents/skills/upgrade-deps/scripts/inspect_deps.py --imports megatron-core`.
Start in `areal/engine/megatron_engine.py` and `areal/engine/megatron_utils/`. Include
`areal/models/mcore/`, tree attention, AWEX, R3, workflow execution and the Qwen example
workers. Review [Megatron Bridge](megatron-bridge.md) and [mbridge](mbridge.md)
alongside the selected Core distribution.

## API Usage Catalog

### 1. Parallel state, pipeline layout and scheduling

- Match `parallel_state.initialize_model_parallel` arguments to configured TP, PP, CP,
  EP and expert TP sizes. Validate group membership, rank, world size and source rank
  for each getter. Distinguish DP groups with `with_context_parallel=True` from ordinary
  DP. Check initialization, teardown and reinitialization in workers.
- Inspect `PipelineParallelLayerLayout` construction in
  `areal/engine/megatron_utils/pipeline_parallel.py`. Compare first/last stage
  predicates with `ignore_virtual=False` and `vp_stage`, including interleaved chunks,
  embeddings, MTP and loss layers.
- Check `get_forward_backward_func` schedule selection, forward-step callback, loss
  reduction and microbatch counts in training and forward-only runs. Confirm every rank
  participates in each collective in the same order. Trace group getters into
  `areal/engine/awex/adapters/megatron_adapter.py` and
  `areal/engine/awex/dte/delta_detect.py` during weight updates.

### 2. Construction, wrappers and gradients

- Compare `TransformerConfig` fields in `areal/models/mcore/common.py`, including
  `num_query_groups`. Inspect `GPTModel`, `get_gpt_decoder_block_spec`, `ModuleSpec` and
  module builders. Check pre/post-process flags, stage ownership, tied embeddings and
  vocabulary-parallel head dimensions.
- Follow `Float16Module`, `DistributedDataParallelConfig` and `DistributedDataParallel`
  wrapping in `areal/models/mcore/registry.py`. Check unwrapping, parameter and gradient
  buffers, `no_sync` and overlap. Validate `finalize_model_grads` arguments and gradient
  scaling against a reference step with uneven token counts. Check TP gather/scatter
  backward and `tests/megatron/test_grad_norm_tp_invariance.py`.

### 3. Optimizer and learning rate

- Compare `OptimizerConfig` construction and `get_megatron_optimizer` keyword arguments
  including optional `config_overrides`. Check parameter grouping, weight decay,
  precision-aware state, clipping and skipped steps. In `OptimizerParamScheduler` the
  engine passes `init_lr=0.0` and `lr_decay_steps=total_train_steps`. Verify the
  absolute decay endpoint, zero warmup, warmup boundary and resumed step against
  `tests/test_megatron_optimizer_config.py`.
- Review `HybridDeviceOptimizer` state restoration and the separate staged AdamW
  implementation. Compare updates, state allocation and checkpoint restore across DP
  ranks. Use `tests/test_megatron_hybrid_optimizer_restore.py`,
  `tests/test_gpu_staged_optimizer.py` and `tests/megatron/test_gpu_staged_adamw_dp.py`.

### 4. Packed sequences, attention and MTP

- Check `PackedSeqParams` THD offsets, padded cumulative lengths and maximum lengths
  across CP ranks. In `areal/engine/megatron_utils/packed_context_parallel.py` verify
  the pair returned by `roll_tensor` and check shifted masks at sequence boundaries.
  Compare packed and unpacked losses.
- Check RoPE construction and application, MLA config, `AttnBackend`, layer offsets and
  TP projection shapes for Bailing models. Inspect custom attention and sharded tensor
  metadata in `areal/models/mcore/kda_attention.py`,
  `areal/models/mcore/lightning_attention.py` and
  `areal/models/tree_attn/module_megatron.py`. Validate global offsets and replica IDs
  after resharding.
- Trace `mtp_on_this_rank`, `process_mtp_loss` and `MTPLossLoggingHelper`. Compare
  ownership, target shift, loss scaling and metrics when the head is trained, frozen or
  dropped. Exercise `tests/test_mtp_only.py` and `tests/test_mtp_checkpoint.py`.

### 5. Distributed checkpointing

In `areal/engine/megatron_utils/checkpointer.py` check `dist_checkpointing.save` and
`load`, fully parallel strategies, `ShardedObject` keys and optimizer
`sharded_state_dict` with `is_loading` and
`metadata={"distrib_optim_sharding_type": "dp_reshardable"}`. Test a save, a topology
change and a resumed optimizer step.

For async saves check `async_strategy="mcore"`, `AsyncCallsQueue` scheduling and
finalization. Inspect `_inspect_retained_payload` against `AsyncRequest` internals,
including the three `async_fn_args` entries and write buckets at index 1. Verify buffer
lifetime through completion, error propagation and cleanup with
`tests/test_megatron_async_save.py`.

### 6. Precision, recomputation and replay

- Check `is_float8tensor` with the actual Transformer Engine tensor types, scale
  metadata and BF16 storage. Compare `finish_init` and `QuantizationConfig` in
  `areal/engine/megatron_utils/qwen3_5_fp8.py`. Exercise `tests/test_qwen35_fp8.py` on
  the matching runtime.
- Inspect `areal/engine/megatron_utils/activation_storage.py` for imported aliases and
  patched checkpoint backward logic. Check storage ownership, RNG restoration and
  gradient parity with `tests/test_megatron_activation_storage.py`.
- Check `TopKRouter` discovery, sequence-parallel scatter and the `RouterReplayAction`
  import fallback in `areal/engine/r3/orchestration.py`. Verify record, replay and reset
  across consecutive microbatches.

## Version-Guarded Code

- `areal/engine/megatron_utils/gpu_staged_optimizer.py` requires exactly Core 0.19.0.
  Before changing that check, revalidate unallocated Adam state, optimizer stubs,
  `opt_group_ranges`, `gbuf_ranges`, parameter maps and buffer ownership against the new
  distributed optimizer.
- `examples/swe/qwen38_flash_next/gdn_cp_compat.py` checks the legacy assertion's
  syntax. Without that guard the config patch accepts the imported Core 0.19.0 with
  callable `tensor_a2a_cp2hp` and `tensor_a2a_hp2cp`. Exercise both paths in
  `tests/test_qwen_gdn_cp_compat.py`.
- `areal/engine/core/model.py` requires Core >=0.18.2 and Bridge >=0.5.1 for model-owned
  packed sequences with `megatron-bridge` on Qwen3.5 dense/MoE, and on Qwen3-VL with CP
  \> 1. The registry probes whether `mtp_on_this_rank` accepts `config`.
- `areal/api/cli_args.py` requires Core >=0.19.0, Bridge >=0.6.0 and loaded cuDNN
  \>=91900 for `mtp_only`. Check `torch.backends.cudnn.version()` in the training
  runtime. Package metadata alone cannot verify this guard.
