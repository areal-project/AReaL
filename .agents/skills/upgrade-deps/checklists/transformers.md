---
package: transformers
github: huggingface/transformers
branch_template: v${VERSION}
upstream_paths:
  - transformers/models/auto/auto_factory.py
  - transformers/models/auto/configuration_auto.py
  - transformers/configuration_utils.py
  - transformers/tokenization_utils_tokenizers.py
  - transformers/tokenization_utils_base.py
  - transformers/processing_utils.py
  - transformers/optimization.py
  - transformers/modeling_flash_attention_utils.py
  - transformers/integrations/flash_attention.py
  - transformers/models/qwen2_vl/modeling_qwen2_vl.py
  - transformers/models/qwen2_5_vl/
  - transformers/models/qwen3_vl/modeling_qwen3_vl.py
  - transformers/utils/import_utils.py
  - transformers/modeling_utils.py
  - transformers/integrations/hub_kernels.py
  - transformers/integrations/sdpa_attention.py
  - transformers/models/qwen3_5/
---

# Transformers compatibility checklist

## Affected Files

Run `python .agents/skills/upgrade-deps/scripts/inspect_deps.py --imports transformers`.
Match each backend and platform resolution to its consumers. Include model loaders,
processors, RPC serialization, V2 proxies, model-specific patches, Archon parity
fixtures and CLI examples. Look for imports by string and custom model distributions in
addition to the direct imports.

## API Usage Catalog

### 1. Models, configuration and export

- Inspect `AutoConfig`, `AutoModelForCausalLM`, `AutoModelForImageTextToText` and
  `AutoModelForTokenClassification` in `areal/engine/fsdp_engine.py`. Compare
  `from_config` and `from_pretrained` arguments including dtype, attention
  implementation and remote code. Check actor, critic and vision model selection and
  returned logits.
- Verify `PretrainedConfig` nested text/vision fields, `_no_split_modules`, embedding
  ties and initialization in `areal/engine/fsdp_utils/__init__.py`. Round-trip config,
  model assets and special tokens through `areal/utils/hf_utils.py`. Check
  `areal/infra/rpc/serialization.py` across worker boundaries. Include Qwen3.5 vision
  checkpoint conversion in `areal/models/mcore/vision_checkpoint.py`.

### 2. Tokenizers, processors and chat templates

- In `areal/utils/hf_utils.py` verify `AutoTokenizer` and `AutoProcessor` load options,
  `PreTrainedTokenizerFast` behavior, padding, EOS IDs and fallback to a tokenizer with
  no processor. Check `ProcessorMixin` handling in
  `areal/v2/inference_service/data_proxy/tokenizer_proxy.py`.
- Test `apply_chat_template` with both values of `tokenize`, generation prompts and
  special tokens. Compare exact token IDs and text. Check prompt boundaries used by
  reward masks and logprobs.
- In `areal/workflow/vision_rlvr.py` check processor output, response padding and
  multimodal fields. Compare image grids, placeholder counts and token order across
  `areal/utils/qwen_vl_image.py` and `areal/experimental/openai/vision_tokens.py` with
  `tests/test_qwen_vl_image_alignment.py`.

### 3. Attention dispatch and sequence parallelism

- Check `AttentionInterface` registration, `is_kernel` and forwarded
  `sdpa_attention_forward` arguments in `areal/engine/fsdp_utils/attn_impl.py`. Test
  causal masking, isolation across packed sequences, layout and gradients. Check invalid
  names with `tests/test_attn_impl_validation.py`.
- Compare `transformers.modeling_flash_attention_utils._flash_attention_forward` and the
  binding in `transformers.integrations.flash_attention` patched by
  `areal/models/transformers/ulyssess_patch.py`. Check where the integration resolves
  the function, Q/K/V layout, cumulative lengths, keyword forwarding and inverse
  all-to-all. Compare single-rank and sharded outputs.

### 4. Qwen vision implementations

- Inspect private Qwen2-VL and Qwen3-VL imports in
  `areal/models/transformers/qwen2_vl.py` and `areal/models/transformers/qwen3_vl.py`.
  Check flash attention, rotary positions, cache updates and Qwen3-VL
  `_deepstack_process`. Resolve dynamic modules including Qwen2.5-VL in
  `areal/models/transformers/vision_sp_shard.py`. Test tensor and DeepStack outputs,
  gather order and gradients with `tests/test_vision_sp_shard.py`.
- Check `FSDPEngine._mrope_takes_mm_token_type_ids` and
  `_isolate_vision_tower_from_text_packing_kwargs`. Verify 3D position axes before and
  after microbatching, text-only batches and packed vision input. Check that vision
  attention gets its own lengths exactly once.
- For custom Qwen4Exp builds inspect `require_qwen4_exp_vision_runtime` in
  `areal/engine/megatron_utils/qwen4_exp_mrope.py`. Verify required methods, context
  binding, visual token masks and position permutations in that runtime. A standard
  wheel may lack this model.

### 5. Training utilities and hardware detection

Compare constant and linear warmup schedulers in
`areal/experimental/engine/archon_utils.py` and the FSDP scheduler calls. Check step
counts, warmup and resume. Verify `transformers.set_seed` in `areal/utils/seeding.py`
across ranks. Test `is_torch_npu_available` and `is_torch_xpu_available` imports and
dispatch in `areal/infra/platforms/__init__.py` with and without the corresponding
optional runtime.

## Version-Guarded Code

- The HF helper converts tokenized Transformers >=5.0 template output via
  `list(result["input_ids"])`. Verify the earlier list path separately.
- FSDP probes the signature of `compute_3d_position_ids` for `mm_token_type_ids`. The
  vision pre-hook protects against text packing kwargs reaching vision forwards. Recheck
  both on every supported variant.
- Inspect `tests/experimental/archon/conftest.py` for the Qwen3.5 version gate and run
  applicable HF parity cases in `tests/experimental/archon/`. Review the [PEFT](peft.md)
  and [Bridge](megatron-bridge.md) constraints when moving between Transformers
  releases.
