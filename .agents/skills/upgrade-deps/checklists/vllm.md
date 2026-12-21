---
package: vllm
github: vllm-project/vllm
branch_template: v${VERSION}
upstream_paths:
  - vllm/entrypoints/openai/
  - vllm/entrypoints/launchers/
  - vllm/entrypoints/serve/
  - vllm/v1/engine/async_llm.py
  - vllm/lora/
  - vllm/model_executor/model_loader/
  - vllm/v1/worker/gpu_worker.py
  - vllm/reasoning/
  - vllm/tool_parsers/
  - vllm/distributed/parallel_state.py
  - vllm/utils/argparse_utils.py
  - vllm/entrypoints/cli/serve.py
  - vllm/entrypoints/common/
  - vllm/v1/worker/xpu_worker.py
  - vllm/config/
  - vllm/model_executor/layers/fused_moe/
---

# vLLM compatibility checklist

## Affected Files

Run `python .agents/skills/upgrade-deps/scripts/inspect_deps.py --imports vllm`. Review
the HTTP clients in `areal/engine/vllm_remote.py` and
`areal/v2/inference_service/vllm/bridge.py` alongside the server, worker and parser.
Recheck both the selected CUDA lock and the separate ROCm source build.

## API Usage Catalog

### 1. Requests and responses

- POST `/v1/completions` with prompt token IDs and `logprobs=0` vs
  `/v1/chat/completions` with image messages and `logprobs=true`. Check flat sampling
  fields, optional seed, versioned model selection and `return_tokens_as_token_ids`.
  Compare both paths in `tests/test_vllm_generation_request.py`.
- In `areal/utils/vllm_response.py` check the first choice's `finish_reason`,
  colon-delimited token IDs, `tokens` plus `token_logprobs` vs the chat `content` list.
  Verify token/logprob alignment, empty aborts and rejection of the ambiguous `-9999.0`
  sentinel. See `tests/test_generation_response_parsing.py`.
- V1 teacher scoring uses completions with `echo`, `prompt_logprobs=1` and
  `max_tokens=1`. Check trailing target positions and unsupported LoRA scoring
  separately from generation.
- Check GET `/health` and the `/v1/models` probe in
  `areal/infra/launcher/vllm_server.py`. POST `/sleep` ignores tags. POST `/wake_up`
  passes repeated `tags` query parameters. V1 does not expose a standalone abort-all
  request.

### 2. Server registration and lifecycle

In `areal/engine/vllm_ext/areal_vllm_server.py` compare each import and wrapper with the
corresponding module under `vllm/entrypoints/`.

- Verify `FlexibleArgumentParser`, `make_arg_parser`, `validate_parsed_serve_args`,
  `cli_env_setup`, `init_logger` and the config-generated command in
  `areal/api/cli_args.py`. Exercise `run_server` and `run_headless(args)`, including the
  headless default of zero API servers when unspecified.
- The patch replaces `build_app` in the OpenAI API server module. Forward
  `supported_tasks` and `model_config`, retain the upstream app and replace the
  completions route. Check `CompletionRequest`, `ErrorResponse`, `OpenAIBaseModel`,
  `Depends(validate_json_request)`, cancellation and load-aware decorators. Confirm the
  pause gate precedes the original handler.
- POST `/areal_pause_generation` clears the event, pauses in abort mode with cache
  clearing and resets multimodal cache. On `/areal_continue_generation` require all
  ranks to finalize reload before resuming and setting the event. Check each
  `collective_rpc` result pair and the aggregated status and message.
- In `areal/experimental/openai/tool_call_parser.py` verify `ReasoningParserManager` and
  `ToolParserManager` lookups, constructors, token handling and parsed output shapes for
  the configured parser names.

### 3. Weight transfer and worker extension

- In `areal/engine/vllm_ext/vllm_worker_extension.py` check disk reload
  (`/areal_update_weights`) via `get_model_loader(load_config)` and
  `load_weights(model, model_config=...)`. Check the unquantized AITER MoE detection
  branch, device and `set_current_vllm_config` contexts, and
  `reload_weights(weights_path=...)`. Confirm storage and post-load processing.
- For POST `/areal_init_weights_update_group` verify group membership, ranks and names.
  Follow `/areal_set_update_weight_meta` with ordered names, dtypes, shapes and group
  name, then `/areal_update_weights_xccl`. Where required, check a single
  `initialize_layerwise_reload(model)` session spans all buckets, then
  `finalize_layerwise_reload(model, model_config)` succeeds on every rank.
- For adapters verify disk `/v1/load_lora_adapter` and distributed
  `/areal_set_update_weight_meta_lora` then `/areal_update_weights_lora_xccl`. Check
  `LoRARequest`, name, integer ID, path and base model in
  `openai_serving_models.lora_requests`. Verify normalized keys and PP shard buffering
  per adapter and group before `PEFTHelper.from_dict` and `LoRAModel.from_lora_tensors`.
  Inspect dtype, vocabulary padding, module counts and private manager
  removal/add/activation. See [PEFT](peft.md) and `tests/test_vllm_pp_mismatch.py`.

## Version-Guarded Code

- Recheck CLI parser fallbacks between `common`, `launchers` and `openai` (0.33, 0.32
  and earlier layouts), startup utilities, protocol imports and decorator locations
  separately. Verify compatibility before removing a fallback. Check availability of the
  vLLM configuration context.
- CUDA, ROCm and unknown platform adapters in `areal/infra/platforms/` prefer the V1 GPU
  worker and retain a legacy import fallback. The legacy file need not exist in a modern
  release. Inspect XPU local rank handling in `areal/engine/vllm_ext/xpu_worker.py` and
  `tests/test_vllm_xpu_worker.py`.
- Check the deployed worker initialization, memory lifecycle and adapter reload with a
  live server. Record the image, device, backend and partition layout.
