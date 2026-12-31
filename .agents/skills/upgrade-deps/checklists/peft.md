---
package: peft
github: huggingface/peft
branch_template: v${VERSION}
upstream_paths:
  - peft/peft_model.py
  - peft/tuners/lora/config.py
  - peft/utils/peft_types.py
  - peft/mapping_func.py
  - peft/utils/save_and_load.py
---

# PEFT compatibility checklist

## Affected Files

Run `python .agents/skills/upgrade-deps/scripts/inspect_deps.py --imports peft`. Only
direct imports appear there. Follow the disk JSON and distributed adapter contracts
through training, transport and inference. Compare both backend locks and the Megatron
Bridge wheel requirements.

## API Usage Catalog

### 1. FSDP wrapping and disk export

In `areal/engine/fsdp_engine.py` check `_apply_peft_wrapper` against `LoraConfig`,
`TaskType.CAUSAL_LM` and `get_peft_model`. Verify rank, alpha, `bias="none"`, the
`"all-linear"` shorthand vs a module list, input gradients,
`autocast_adapter_dtype=False` and trainable parameter reporting. Check adapter dtype
before wrapping and during FSDP mixed precision. Full-model optimizer dtype tests alone
do not cover LoRA with FP32 masters.

Follow HF save through trainable parameter gathering, adapter key normalization and
`peft_config["default"].save_pretrained`. Verify that the saved adapter configuration
and tensors reload on the intended base model. Check
`tests/test_fsdp_memory_efficient_lora.py` for the loader and memory path.

### 2. Megatron conversion and adapter JSON

In `areal/engine/megatron_utils/megatron_lora.py` check QKV, gate/up and expert
splitting, TP shard order, transposes, `lora_A` vs `lora_B` and the distinction between
runtime `.default.weight` names and exported names. Check both native and patched
`AutoBridge.save_hf_adapter` paths against [Megatron Bridge](megatron-bridge.md).

For the fallback verify `_build_adapter_config_dict` maps Bridge dim, alpha and dropout
to PEFT fields. Check base model path, target modules inferred from keys, task and PEFT
types, initialization and bias. Compare the emitted `adapter_config.json` with the
target PEFT loader.

### 3. Serving and transfer

- Inspect `WeightUpdateMeta` and `get_versioned_lora_name` in `areal/api/io_struct.py`.
  The vLLM XCCL path consumes `r`, `lora_alpha`, `target_modules` and `bias` from the
  PEFT dictionary, with name, ID and base model sent separately. This mapping is smaller
  than the disk JSON.
- Check `areal/engine/vllm_remote.py` and
  `areal/engine/vllm_ext/vllm_worker_extension.py` for PP group completion, normalized
  names, reconstruction with `PEFTHelper` and activation. Check SGLang's disk load and
  stale-adapter eviction in `areal/engine/sglang_remote.py` and
  `tests/test_sglang_lora_unload.py`.
- For V2 follow disk selection in `areal/trainer/rl_trainer.py` and versioned adapter
  lifecycle in `areal/v2/weight_update/gateway/app.py`. Preserve the rejection of
  unsupported AWEX LoRA updates.

## Version-Guarded Code

Check both manifest constraints independently. The fallback in
`apply_megatron_bridge_lora_patch` probes a Bridge method, not the PEFT version.
Validate both branches when Bridge changes and round-trip each affected producer with
its actual inference consumer.
