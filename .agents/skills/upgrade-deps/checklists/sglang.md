---
package: sglang
github: sgl-project/sglang
branch_template: v${VERSION}
upstream_paths:
  - sglang/srt/entrypoints/engine.py
  - sglang/srt/entrypoints/http_server.py
  - sglang/srt/entrypoints/openai/protocol.py
  - sglang/srt/function_call/function_call_parser.py
  - sglang/srt/function_call/core_types.py
  - sglang/srt/managers/scheduler.py
  - sglang/srt/managers/mm_schedule.py
  - sglang/srt/managers/scheduler_components/flush_wrapper.py
  - sglang/srt/managers/io_struct.py
  - sglang/srt/managers/scheduler_components/weight_updater.py
  - sglang/srt/parser/reasoning_parser.py
  - sglang/srt/plugins/__init__.py
  - sglang/srt/runtime_context.py
  - sglang/srt/server_args.py
  - sglang/srt/state_capturer/base.py
  - sglang/srt/state_capturer/routed_experts.py
  - sglang/srt/multimodal/processors/executor.py
  - sglang/srt/multimodal/processors/qwen_vl.py
  - sglang/kernels/ops/communication/all_reduce.py
  - sglang/srt/weight_sync/tensor_bucket.py
  - sglang/srt/utils/__init__.py
  - sglang/srt/utils/common.py
  - sglang/srt/utils/network.py
  - sglang/srt/utils/numa_utils.py
  - sglang/launch_server.py
  - sglang/srt/managers/schedule_batch.py
  - sglang/srt/layers/quantization/fp8_utils.py
---

# SGLang compatibility checklist

## Affected Files

Run `python .agents/skills/upgrade-deps/scripts/inspect_deps.py --imports sglang`. Also
trace HTTP-only clients in `areal/engine/sglang_remote.py` (V1) and
`areal/v2/inference_service/sglang/bridge.py` (V2). Check
`areal/v2/inference_service/backend.py` and
`areal/v2/inference_service/data_proxy/app.py` for routing. Inspect the actual server
distribution, including AReaL's startup patches and plugin selection.

## API Usage Catalog

### 1. Generation and scoring

- Compare both clients with the server's `GenerateReqInput` and tokenizer manager. POST
  `/generate` uses `sampling_params`, optional `sampling_seed`, stop controls,
  `return_logprob` and non-streaming output. Check model/LoRA selection and
  routed-expert capture where enabled. Verify `rid`, response ID and latency propagation
  in `areal/infra/remote_inf_engine.py`.
- Inspect `areal/utils/sglang_image.py` for compact IDs vs expanded IDs with
  `mm_sampling_kwargs` and image spans. V1 video requests can carry `video_data` and a
  compact template followed by a resumed suffix. Preserve expanded training tokens.
  Check multimodal round trips and resumed requests.
- Parse `meta_info.finish_reason`, token IDs and logprobs in `output_token_logprobs`
  (probability logarithm first, ID second). Check empty output on abort before prefill,
  prompt and completion lengths, `routed_experts`, `spec_accept_rate` and
  `spec_accept_length`. Verify the V1 `top_logprobs_num` request and
  `output_top_logprobs` against `areal/utils/score_centering.py`. Check the V1 HTTP 400
  rejection matchers and both HTTP 503 and in-band abort handling for execution
  timeouts.
- V1 teacher scoring sets `logprob_start_len` and consumes the trailing `target_len`
  entries from `input_token_logprobs`. Test short results, off-by-one alignment and
  unsupported LoRA scoring.

### 2. Control and weight updates

- Check GET `/health`, AWEX readiness via `/model_info` and the launcher's `/v1/models`
  probe in `areal/infra/launcher/sglang_server.py`.
- Trace POST `/pause_generation`, `/continue_generation` and `/abort_request` with
  `abort_all`. For V1 offload check the empty pause request followed by `mode=in_place`.
  Exercise `/release_memory_occupation` and `/resume_memory_occupation` with and without
  supported tags, including graph memory. Check V2's bridge and AWEX paths separately.
- For disk updates check POST `/update_weights_from_disk` with `model_path` and abort
  semantics. For LoRA compare `/load_lora_adapter` with name and path, and best-effort
  `/unload_lora_adapter` by stale name. Verify the request keeps the correct version
  during retries.
- For POST `/init_weights_update_group` verify address, port type, group name, backend,
  rank offsets, topology and per-stage world sizes. Check PP rank handling and Theta's
  integer port and PP restriction. For `/update_weights_from_distributed` compare
  ordered names, dtypes, shapes, group selection, transfer format and abort behavior
  across all participants. Check `areal/v2/inference_service/sglang/pp_bridge.py` for
  group suffix parsing and nonparticipant handling.

### 3. Python server lifecycle and extensions

- Compare `SGLangConfig.build_args` and `build_cmd_from_args` in `areal/api/cli_args.py`
  with `ServerArgs` and the parser. Check FP8 flag spelling, decode vs prefill graph
  options, Mamba strategy, ports, TP/PP and speculative settings. Verify the final
  command through `areal/engine/sglang_model_patches.py`.
- In `areal/v2/inference_service/sglang/launch_server.py`, audit the positional return
  contract of `Engine._launch_subprocesses`. The 0.5.20 path receives tokenizer manager,
  template manager, port args, scheduler init result, subprocess watchdog and
  weight-cache daemon processes. Check tokenizer init, warmup,
  `_setup_and_run_http_server`, cleanup on missing manager and shutdown via
  `_terminate_weight_cache_daemons`. Preserve the Python HTTP server requirement for
  registration of AReaL routes and the SM8x attention fallback.
- Inspect `areal/v2/inference_service/sglang/scheduler.py` for
  `configure_scheduler_process`, Scheduler constructor arguments, TP/DP/MoE display
  ranks, tracing, runtime-context publication, plugin loading, event loop and shutdown.
  Verify split utility modules for networking and NUMA.
- Check `RpcReqInput`, `RpcReqOutput` and result IPC in
  `areal/v2/inference_service/sglang/rpc_proxy.py`. Follow JSON-encoded fields through
  the transport. In `areal/v2/inference_service/sglang/awex.py` verify the `/awex/`
  routes for metadata, parallelism, update groups, transfer, colocation, memory
  release/resume and debug requests.
- Check `areal/engine/awex/plugins/sglang_plugin.py` and
  `areal/engine/awex/adapters/sglang_adapter.py` against scheduler hooks, task
  execution, memory flush, transfer completion and embedding cache reset. In
  `areal/engine/awex/qwen3_5_fp8.py` verify DeepGEMM packing and UE8M0 scale conversion
  against the installed quantization utilities.
- Check `areal/v2/inference_service/sglang/mtp_weight_update_bridge.py`. Trace
  NEXTN/EAGLE normalization, PP restrictions, tensor bucket reconstruction and updates
  to draft then target via the worker weight updater. Verify
  `update_weights_from_tensor(named_tensors=..., load_format=None)` and error
  propagation. Check `areal/v2/inference_service/sglang/routed_experts_compat.py` for
  capturer selection and buffer sizing before graph capture.

### 4. Parsing, patches and runtime libraries

- Check OpenAI `Function` and `Tool` schemas, `FunctionCallParser`, `ReasoningParser`,
  constructor kwargs and streaming/non-streaming return formats in
  `areal/experimental/openai/tool_call_parser.py` and
  `areal/experimental/openai/client.py`.
- Verify Qwen processor registration and output types in
  `areal/engine/sglang_processors/qwen_vl.py`. Recheck patch targets and exact source
  fingerprints for multimodal execution, Qwen4, Qwen38, GDN and FlashInfer. Inspect the
  installed files before modifying any patch.
- For custom all-reduce JIT inspect `sglang/kernels/ops/communication/all_reduce.py` and
  the CUDA stages in `Dockerfile`. Check linker visibility of `libcuda.so`, the actual
  loaded driver and cuDNN library, and container-specific library paths.

## Version-Guarded Code

- `areal/api/cli_args.py` checks the 0.5.10.post1 minimum. At 0.5.20 it remaps decode
  graph and Mamba flags and rejects removed TorchAO and NaN detection options. Check any
  earlier version still built in `Dockerfile.rocm`.
- Audit the AWEX plugin's exact `SUPPORTED_SGLANG_VERSIONS`, the MTP bridge's separate
  0.5.20 guard (local build suffix stripped), and the 0.5.20 branches for device
  selection, routed capture and cache behavior independently.
- Start with `tests/test_generation_response_parsing.py`,
  `tests/test_sglang_pause_for_offload.py`, `tests/test_sglang_pp_unit.py`,
  `tests/test_sglang_mtp_weight_update_bridge.py`, `tests/test_sglang_model_patches.py`
  and `tests/test_awex_sglang_plugin.py`. Report live server, multi-rank and device
  coverage separately.
