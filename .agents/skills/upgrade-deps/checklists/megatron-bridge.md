---
package: megatron-bridge
github: sitabulaixizawaluduo/Megatron-Bridge
upstream_paths:
  - megatron/bridge/__init__.py
  - megatron/bridge/models/conversion/auto_bridge.py
  - megatron/bridge/models/conversion/param_mapping.py
  - megatron/bridge/models/qwen_vl/modelling_qwen3_vl/text_model.py
  - megatron/bridge/peft/lora.py
  - megatron/bridge/models/qwen_vl/modelling_qwen3_vl/model.py
  - megatron/bridge/models/gpt_provider.py
---

# Megatron Bridge compatibility checklist

## Affected Files

Run
`python .agents/skills/upgrade-deps/scripts/inspect_deps.py --imports megatron-bridge`.
Follow the `megatron-bridge` branch in `areal/engine/megatron_engine.py` into
`areal/models/mcore/registry.py`. Inspect the patched wheel selected by
`tool.uv.sources` and its mirrored dependency metadata in both manifests. Compare the
fork's model mappings, including EXAONE, when changing sources.

## API Usage Catalog

### 1. Provider lifecycle

Trace `AutoBridge.from_hf_pretrained`, access to `hf_pretrained.config` and
`to_megatron_provider(load_weights=False)`. Verify that parallel, precision, MoE and
recomputation overrides survive `finalize()`. Check `register_pre_wrap_hook` ordering
for FP8, visual masks and MTP. Verify `provide_distributed_model` yields the expected
wrapped chunks on each virtual pipeline stage. Exercise rejection of incompatible DeepEP
dispatch.

### 2. Custom layers and vision

- Check `AutoMapping.register_module_type` in
  `areal/models/mcore/vocab_parallel_head.py`. Verify the registered head exports the
  correct vocabulary rows under TP.
- In `areal/engine/megatron_utils/qwen3_vl_token_mask.py`, `install_qwen3_vl_token_mask`
  reads the bound forward's function globals. Check `reorganize_inputs`,
  `get_rope_index` and `preprocess_packed_seqs`, including argument binding and return
  shapes. Test separate virtual chunks, text-only input, and packed images where
  placeholder IDs also occur in text. Check Qwen3.5 provider classes and Qwen3-VL model
  and text forwards together.

### 3. Model load, live sync and HF checkpoints

- Check `load_hf_weights(self.model, hf_path=path)` against the constructed chunks and
  test any specialized load paths independently.
- In `_update_weights_via_bridge` every PP rank iterates `export_hf_weights` with
  `cpu=False` and `show_progress=False`. Verify global collective order, inline expert
  export, handling of absent tensors and bucketing by PP heads. Include CPU-assembled
  tensors and a bucket boundary in the test.
- Check `save_hf_pretrained` with `source_path` and `strict=not self._mtp_head_dropped`.
  Round-trip a shard containing both MTP and ordinary keys. Dropping MTP must retain the
  other weights and protect the frozen source directory. Check the critic rejection
  paths.

### 4. LoRA

Inspect `megatron.bridge.peft.lora.LoRA` construction and application to the model.
Check target modules, scaling, trainable parameters and wrapper order. In
`areal/engine/megatron_utils/megatron_lora.py` compare the native `save_hf_adapter` with
`apply_megatron_bridge_lora_patch`. Check the fallback `export_adapter_weights` iterator
with progress disabled and `cpu=False`, participation across ranks, adapter keys, base
model path and the [PEFT configuration](peft.md). Reload the exported adapter.

## Version-Guarded Code

Review [Megatron Core guards](megatron-core.md#version-guarded-code) for model-owned
packed sequences and `mtp_only`. Check both signatures of `mtp_on_this_rank` in the
registry and the presence check for native `save_hf_adapter`. Compare wheel hashes even
across equal version strings. Run applicable cases in
`tests/test_megatron_bridge_deterministic.py`, `tests/test_megatron_lm_head.py`,
`tests/test_qwen3_vl_token_mask.py`, `tests/test_megatron_engine_vlm.py` and
`tests/test_mtp_checkpoint.py`. Exercise live sync on the corresponding parallel layout.
