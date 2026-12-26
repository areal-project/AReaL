# Megatron

Start with `MegatronEngine` in `areal/engine/megatron_engine.py`. Inspect
`TrainEngineConfig` and the effective Megatron configuration on each worker.

- **Pipeline mismatch.** Check layer splits in
  `areal/engine/megatron_utils/pipeline_parallel.py`. Trace a microbatch through the
  schedule selected by `get_forward_backward_func` in the engine. Check physical and
  virtual stage ownership, input order and which stage produces the loss. Check that
  transport padding does not add training tokens.
- **Gradient scale.** When the per-token path is active, inspect
  `_per_token_loss_multiplier` and `_finalize_model_grads`. Compare supported tokens,
  loss weights and reduction groups. Avoid counting full sequences on context-parallel
  replicas more than once. See `tests/test_megatron_grad_sync.py`.
- **Resume.** Trace shard ownership and checkpoint publication through
  `areal/engine/megatron_utils/checkpointer.py`. Check outstanding async saves and model
  residency before loading. See `tests/test_megatron_async_save.py`.
- **Export and rollout.** In `_update_weights_from_distributed` identify the selected
  bridge or registry path. Check stage-local and expert tensor names, shapes and
  conversion order through generation resume. Verify the actual path with LoRA or
  quantization enabled. For HF checkpoint export see `areal/models/mcore/hf_save.py` and
  `tests/test_megatron_critic_hf_export.py`.
