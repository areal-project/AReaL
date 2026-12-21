---
package: mbridge
github: ISEEKYAN/mbridge
upstream_paths:
  - mbridge/__init__.py
  - mbridge/core/__init__.py
  - mbridge/core/auto_bridge.py
  - mbridge/core/bridge.py
  - mbridge/core/llm_bridge.py
  - mbridge/core/util.py
  - mbridge/core/safetensor_io.py
  - mbridge/core/parallel_states.py
---

# mbridge compatibility checklist

## Affected Files

Run `python .agents/skills/upgrade-deps/scripts/inspect_deps.py --imports mbridge`.
Follow `bridge_type="mbridge"` through `areal/engine/megatron_engine.py` and
`areal/models/mcore/registry.py`. The engine also supports separate `megatron-bridge`
and `mcore-bridge` branches. Check the selected branch before attributing a load or
export to this dependency.

## API Usage Catalog

### 1. Construction and configuration

- Check `AutoBridge.from_pretrained` model dispatch and the explicit Bailing V3
  constructor. Match the architecture as well as the model type so the KDA and gated MLA
  layers use the intended bridge.
- Trace assignments to `dtype` and calls to `set_extra_args`. Compare
  `TransformerConfigClass` dataclass fields, filtered MoE overrides and the error path
  for unsupported precision settings. Check that `hf_config` and `config` expose the
  expected HF and Megatron fields after overrides.
- Check `get_model` with DDP options, FSDP switches, precision flags and optimizer
  overlap. Verify the returned iterable of model chunks and that unwrapping each chunk
  reaches the intended actor or critic output layer.

### 2. Native model extensions

Check `LLMBridge` and `register_model` against
`areal/models/mcore/bailing_moe_bridge.py` and
`areal/models/mcore/bailing_v3_bridge.py`. Compare config construction, layer specs,
virtual pipeline stage arguments and attention mappings. Verify split sizes,
deinterleaving and TP merges with distinct values in each shard. Check
`areal/models/tree_attn/module_megatron.py` against the current
`_get_transformer_layer_spec` method and verify normal layers still work outside the
patch.

### 3. HF loading and shard mapping

In `areal/models/mcore/hf_load.py` follow `_get_actual_hf_path`,
`_weight_name_mapping_mcore_local_to_global` and `_weight_name_mapping_mcore_to_hf`.
Check local and global layer indices, EP offsets, names mapping to several HF keys, tied
heads, dtype and FP8 scales. Test first and last pipeline stages and a fused gate/up
tensor split across TP ranks.

### 4. Live export and native saves

- In `areal/models/mcore/hf_save.py` check `unwrap_model`, local-to-global mapping with
  `consider_ep=False`, `_weight_merge_across_tp` and `_weight_to_hf_format`. Match
  collective order and the rank that emits each converted tensor. For stacked experts
  inspect `_MLP_MAPPING` and preserve global expert order. A conversion can return
  `([], [])` until the last expert arrives. Verify the final tensor contains all experts
  once.
- In the engine follow the lazy `_get_safetensor_io` path and
  `save_weights(models=..., weights_path=...)`. Test a fresh save before any load and a
  round trip. Check the separate critic export path, index files and missing or
  duplicated keys.

## Version-Guarded Code

Compare both locks' full Git revisions even if the declared version matches. Inspect
private methods in that commit, the FP8 conversion conditions and the availability of
`safetensor_io`. Recheck [Megatron Core](megatron-core.md) for layout changes. Start
with `tests/test_megatron_critic_hf_export.py` and
`tests/test_megatron_hf_staged_load.py`. Use `tests/test_bailing_v3_nccl.py` with the
corresponding distributed environment.
