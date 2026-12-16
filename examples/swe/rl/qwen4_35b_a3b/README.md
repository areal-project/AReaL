# Qwen4-35B-A3B Arena SWE on eight GPUs

Use [D2T4](D2T4.md) for long multimodal trajectories. The actor splits attention across
four tensor-parallel ranks in each of two data-parallel replicas. Each batch contains 16
prompt groups. The profile uses staged Adam offload and a static memory fraction of 0.70
for SGLang. Each rank receives one PPO update request with a 21,600-second timeout. The
original D8T1 actor in `train.yaml` can exhaust GPU memory on long updates.

Both configurations colocate v1 Megatron and SGLang with Ray and AWEX. Each samples 12
rollouts per prompt and retains the Arena reward filter. The actor applies group
mean-only normalization, turn-based GAE, token-mean policy loss, and `reuse_train_logp`.
The saver exports model weights every 20 steps.

The rollout uses eight TP1 SGLang replicas, native multimodal execution, BF16 KV and GDN
state, Radix Cache, a decode graph cap of 64, TRT-LLM MHA, FlashInfer GDN, and
FlashInfer CUTLASS MoE. The cap configures scheduling and graph capture. The number of
concurrent full-context requests depends on the available KV cache. The forked rollout
workers disable expandable segments for SGLang's memory saver.

## Arena Chat trajectories

The recipe uses `match_swe_tool_prefix` with `NormalizeOrderedToolArguments` for concat
export. Arena can omit assistant reasoning fields and reorder JSON object keys in tool
arguments. The matcher compares a temporary view of the messages. For reordered
arguments it requires a lossless JSON round trip and ordered tool results linked to
unique call IDs. The sampled tokens and previous tool results stay intact.

`econfig.arena_tool_call_limit` counts generated tool calls across a Chat session. The
recipe sets it to 480. The proxy serializes requests within that session and replays an
immediate retry of the same request, including across streaming and non-streaming
delivery. When a turn reaches or crosses the limit, the proxy withholds all tools in
that turn and returns a stop message to the harness. Later requests receive the same
stop. Training uses the actual sampled turn and its ancestors with zero reward. The
Arena audit preserves the external score and records generated, released and suppressed
calls. An absent score can be recovered only for a verified local stop with
`COLLECT_FAILED`, `NO_OUTPUT`, or a completed task missing its score. Omit the setting
to disable the limit and retry handling.

## Runtime

Use a one-node, eight-GPU Blackwell environment with CUDA 13, Qwen4-capable Transformers
(5.26.0 in the startup run), PyTorch 2.14.1+cu130, Transformer Engine 2.21.0, FlashInfer
0.7.4, and SGLang 1.0.1.dev554+gb69214f3 with SGLang Kernel 0.4.11. The compatible GPU
wheels and compiler toolchain need to be provisioned in that environment. Use an
isolated environment, since this profile's GPU runtime versions differ from the
repository's default dependency lock.

Each patch in `runtime/` targets one upstream revision.

| Patch                        | Runtime source                                                                                           | Purpose                                                                                    |
| ---------------------------- | -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| `sglang-b69214f3.patch`      | [SGLang b69214f3](https://github.com/sgl-project/sglang/commit/b69214f35e86050e9e7663fefb0836c2b630b323) | Accept AReaL's `--cuda-graph-max-bs` as the decode graph cap.                              |
| `awex-aeec8a8.patch`         | [AWEX aeec8a8](https://github.com/inclusionAI/awex/commit/aeec8a87c2ad113fa78cfadef22f33b0a0f5224f)      | Map canonical routed-expert gate and up weights to the `[up, gate]` CUTLASS storage views. |
| `mcore-bridge-1.7.2.patch`   | [MCore Bridge 1.7.2](https://pypi.org/project/mcore-bridge/1.7.2/)                                       | Use one compact QSA path for the packed CP1 actor and route packed GDN through FlashQLA.   |
| `megatron-core-0.19.0.patch` | [Megatron Core 0.19.0](https://pypi.org/project/megatron-core/0.19.0/)                                   | Keep the MoE dispatcher from retaining the routing-probability graph after dispatch.       |

Apply each patch from the referenced source root, or from the root where the matching
wheels were unpacked for the two training packages. Use `git apply --check` followed by
`git apply` and make the patched sources available to the controller and the Ray
workers. Install FlashQLA at `be1dd8e` with TileLang and FLA. The profile selects
Bridge's compact QSA and packed FlashQLA paths with `QWEN4_ACTOR_COMPACT_QSA` and
`QWEN4_ACTOR_PACKED_GDN_FLASHQLA` in the actor worker environment.
[FlashQLA source](https://github.com/QwenLM/FlashQLA/commit/be1dd8e6862cfd6b9a3b86a8de3d4fe380eaacb9)

For the AWEX weight update, the actor uses the native Qwen4 checkpoint's vision and
n-gram parameters. AWEX updates the trainable text parameters and preserves the frozen
state contract already implemented by AReaL.

## Optional runtime features

- For indexed cuDNN QSA, apply `mcore-bridge-1.7.2-tp4.patch` after the Bridge patch
  above. Follow the [TP4 installation and actor override](runtime/TP4.md). Keep compact
  QSA and packed GDN enabled.

- For prompts containing literal `<image>` text alongside real images, apply the
  independent image patch from the SGLang `b69214f3` source root. It works with or
  without the decode graph patch. The placeholder tests run on CPU against the installed
  patched SGLang.

  ```bash
  git apply /path/to/runtime/sglang-b69214f3-image.patch
  pytest -q /path/to/runtime/check_image_placeholders.py
  ```

- [Router replay (R3)](D2T4.md#optional-router-replay) defaults to off. Enable all three
  switches together for this Qwen4-35B-A3B concat profile on SGLang dev554. The rollout
  worker setting `AREAL_QWEN4_R3_COMPACT=1` selects suffix capture when routes are
  requested. The worker validates the int32 expert IDs from SGLang and stores one byte
  per ID for 40 layers with eight experts each. A 256K-token leaf requires 80 MiB for
  its assembled routes.

## Launch

Start or attach to a Ray cluster with eight visible GPUs and a worker Python environment
that includes the patched runtime. The standard SWE entry point reads the following
variables.

- `QWEN4_MODEL_PATH` for the Qwen4-35B-A3B checkpoint
- `AREAL_OUTPUT_ROOT` for training outputs and logs
- `AREAL_LOCAL_RECOVERY_ROOT` for the temporary Arena recovery clock, on a pod-local
  filesystem visible to the controller and every rollout worker
- `ARENA_OPENAPI_BASE` and `ARENA_STREAM_ID` for the Arena deployment and SWE task
  stream
- `ARENA_OPENAPI_TOKEN`, `ARENA_LLM_API_KEY`, and `SWE_RL_ADMIN_API_KEY` through the
  runtime's environment or secret provisioning
- `WANDB_API_KEY` for online logging, or `WANDB_MODE=disabled`

```bash
python -m examples.swe.train_swe_rl \
  --config examples/swe/rl/qwen4_35b_a3b/train_d2t4.yaml
```

For the D8T1 actor, pass `--config examples/swe/rl/qwen4_35b_a3b/train.yaml`.

Offline tests cover configuration, proxy behavior, route assembly and the optional image
patch. The combined public runtime still needs an end-to-end eight-GPU check of
optimizer updates, AWEX synchronization and the 20-step weight export.
