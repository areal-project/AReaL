# WeftMoE with AReaL

This v1 GRPO recipe colocates a Megatron actor and SGLang rollout on one eight-GPU B300
node. It uses [WeftMoE](https://github.com/yulangz/WeftMoE) for routed experts and AWEX
for weight updates. The default checkpoint is
[Qwen/Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) with its own
tokenizer.

## Requirements

- Prepare the AReaL SGLang environment with Ray, Megatron Bridge, Transformer Engine,
  FlashInfer, the pip `flash-attn-4` package and the OpenAI math workflow dependencies.
  FlashInfer's sampling JIT needs the cuRAND headers. If `curand.h` is missing, add a
  directory containing just the cuRAND headers to `CPATH` before starting Ray. Mixing
  CUDA runtime headers from different toolkits can break compilation. The reference BF16
  run used Python 3.12, PyTorch 2.13.0+cu130, Triton 3.7.1, Megatron-Core 0.19.0, SGLang
  0.5.20 and FLA 0.4.2. This branch pins AWEX 0.9.0.
- Install the [WeftMoE #24](https://github.com/yulangz/WeftMoE/pull/24) merge commit
  (revision `768b8a006fc67e28e0b0c04dca52342fe6b9fe30`) on all workers. Follow the
  [B300 build instructions](https://github.com/yulangz/WeftMoE/blob/768b8a006fc67e28e0b0c04dca52342fe6b9fe30/docs/blackwell.md).
  This revision fixes FP8 training on SM103 when each Ray worker sees one GPU and
  WeftMoE selects NCCL symmetric memory. It uses an expert-group collective to order
  peer reads without calling the unsupported NCCL symmetric-memory handle barrier. The
  JIT requires CUDA 13 NVCC, a C++20 host compiler, the matching CUTLASS submodule and
  writable caches. Leave `WEFTMOE_TENSOR_EXTENSION` unset for JIT. Backends that load a
  fixed extension validate it on the worker. Only set it to a matching binary visible to
  all workers.
- Use a Ray node with the same Python environment and access to the dataset, checkpoint
  and experiment directory. For a prestarted Ray instance, set the worker environment
  before startup. Check the workers' open-file limits for 512 concurrent completions.
  The native baseline also requires DeepEP.

## Prepare DAPO-Math

From the AReaL root, download the public
[YouJiacheng/DAPO-Math-17k-dedup](https://huggingface.co/datasets/YouJiacheng/DAPO-Math-17k-dedup)
train split into a clean directory. Keep `DAPO-Math-17k` in the directory name so the
dataset dispatcher selects the DAPO loader.

```bash
export DAPO_MATH_17K_PATH="$PWD/datasets/DAPO-Math-17k-dedup"
hf download YouJiacheng/DAPO-Math-17k-dedup \
  distinct-prompts-with-rewards.parquet --repo-type dataset \
  --revision 6e26a33abdabd3e6aaa1d742326b790758f7dbc5 \
  --local-dir "$DAPO_MATH_17K_PATH/data"
sha256sum "$DAPO_MATH_17K_PATH/data/distinct-prompts-with-rewards.parquet"
```

The expected SHA-256 is
`c65f47247b9b13cb62321462243c2d1fe8d4ede2d800644a7dda61fea76d4286`. The loader reads
every Parquet file under `data/`, maps `prompt` to `messages` and uses `label` or
`reward_model.ground_truth` as the string answer. All 17,398 records pass the
2,048-token limit with the Qwen3.5 tokenizer and generation prompt. The original
repeated export changes sampling frequencies and can time out during registration.

## Run

```bash
# Optional when the checkpoint is already available locally
export WEFTMOE_MODEL_PATH=/path/to/Qwen3.5-35B-A3B
export AREAL_FILEROOT=/path/to/experiments

# Default BF16 run, equivalent to passing bf16
bash examples/weftmoe/run.sh

# Separate short runs
bash examples/weftmoe/run.sh bf16 total_train_steps=2
bash examples/weftmoe/run.sh fp8 total_train_steps=2
bash examples/weftmoe/run.sh baseline total_train_steps=2
```

The default run shuffles 32 prompts per batch, drops the incomplete batch and draws 16
completions per prompt. Three epochs give 543 updates each (1,629 total), with no step
cap, validation set, checkpoint writes or recovery. W&B is disabled by default. The
shared DAPO entrypoint passes temperature 1.0, top-p 0.95 and top-k 50 to `MathAgent`.
The OpenAI SDK forwards top-k through `extra_body`. There is no sampling mask,
speculative decoding or MTP training.

| Component    | Default settings                                                                                                          |
| ------------ | ------------------------------------------------------------------------------------------------------------------------- |
| Megatron     | BF16, TP1 × DP8, EP8, ETP1, CP1, PP1, 65,536 tokens per microbatch, full uniform recomputation, native FLA Gated DeltaNet |
| Optimizer    | Distributed precision-aware CPU-staged AdamW, FP32 gradients and state, constant 1e-6, weight decay 0.1, betas 0.9/0.98   |
| Rollout      | One TP8 server with DP attention, DP8, EP8, FA4, FlashInfer linear prefill, Triton linear decode and FP32 SSM state       |
| Token limits | 8,192 new tokens, 8,191 total tokens including the prompt, 8,208 server context                                           |

SGLang 0.5.20 uses the pip FA4 implementation with `SGLANG_INKLING_FA4_USE_PIP=1`.
FlashInfer decode does not support the reference FP32 SSM configuration. WeftMoE workers
select the Triton MoE runner to preserve the standard `w2` layout and disable SGLang
shared-expert fusion. The baseline uses native SGLang MoE and explicitly selects
Megatron Flex with DeepEP.

On eligible Blackwell training layers, WeftMoE selects shared-expert fusion and direct
gradient accumulation. It also handles symmetric-memory backend selection for isolated
single-GPU actor workers. The wrapper forwards explicit `WEFTMOE_SHARED_EXPERT`,
`WEFTMOE_GRAD_ADD` and `WEFTMOE_SYMM_BACKEND` overrides to the actor. Set either
optimization to `0` to disable it. Explicit `WEFTMOE_ROOT`, `TORCH_EXTENSIONS_DIR` and
`CUTLASS_INCLUDE_DIR` values reach both roles.

The launcher generates a random `AREAL_PROXY_ADMIN_API_KEY` when it is unset, empty, or
still the public `areal-admin-key` default. An explicitly configured custom key is
preserved. The resolved configuration supplies the same key to the remote proxy and its
clients; do not pass credentials as command-line overrides. This avoids the proxy's
rejection of a default admin key on a non-localhost bind address.

The recipe sets `actor.megatron.attention_backend=flash` before model construction to
avoid the cuDNN fused THD/GQA backward issue observed with Qwen3.5 on the tested stack.
SFT and RL training share this setting; keep `use_deterministic_algorithms=false` for
packed Qwen3.5/GDN training. The backend setting also accepts `auto`, `fused`, or
`unfused`; its default `null` preserves the bridge's selection. Explicit non-Flash
backends conflict with AReaL's deterministic mode and are rejected. This setting does
not select a FlashAttention generation or change SGLang rollout's separate
`attention_backend` setting.

AdamW FP8 publication consumes complete expert matrices from its GPU staging slot. Each
matrix must fit in `actor.megatron.cpu_staged_offload.bucket_size_mb`; oversized
matrices fail at binding. Expert-only BF16 parameter buffers are released while FP32
gradient buffers remain available. Checkpoint operations restore the original buffer
storage. A terminal engine teardown can discard that view after pending saves finish.

For an optional 16K short run, adjust the generation and server budgets together.

```bash
bash examples/weftmoe/run.sh bf16 \
  gconfig.max_tokens=16383 gconfig.max_new_tokens=16384 \
  sglang.context_length=16400 actor.mb_spec.max_tokens_per_mb=16384 \
  total_train_steps=20
```

Resumed requests include the prompt and partial completion. The server context leaves
room for input-length checks on resubmission. It does not increase the total token
budget.

For
[Hopper](https://github.com/yulangz/WeftMoE/blob/768b8a006fc67e28e0b0c04dca52342fe6b9fe30/docs/usage.md),
select compatible attention kernels and the appropriate WeftMoE build. Earlier Hopper
adapter tests used PyTorch 2.9.1+cu129 and SGLang 0.5.10.post1. A 122B run requires the
matching checkpoint and expert dimensions. Never reuse a fixed 35B extension for 122B.

## Integration boundaries

Both BF16 and FP8 require v1 `PPOTrainer` with colocated AWEX and full weight updates.
WeftMoE rejects LoRA, v2 and delta updates. SGLang needs the AWEX metadata address, the
Triton MoE runner and disabled shared-expert fusion.

The Megatron adapter is installed before training, invalidated after optimizer updates,
suspended before memory offload, and closed at engine teardown. Checkpoint operations
materialize BF16 weights from FP32 masters when needed.

In FP8 mode, the staged optimizer publishes expert weights from its FP32 staging slot.
Both roles must use the same scale grid (32 × 32 on SM103, 128 × 128 on SM90). AWEX
sends W bytes and FP32 block scales using its existing canonical parameter mapping; it
does not send W-transpose. SGLang rebuilds its receive views after memory restoration
and drops temporary views immediately after the transfer. If training fails before the
update, BF16 can resume the previous weights. FP8 requires a fresh AWEX update because
offload discards the old weights.

## Verification

A two-layer Megatron test at AReaL
[51bcc0dd4](https://github.com/areal-project/AReaL/commit/51bcc0dd4eb768ae60d82fe596af22d21713fd0f)
ran two CPU-staged AdamW updates each for BF16 and FP8 on eight SM103 GPUs. In each
mode, all 16 rank-level CUDA IPC reads passed payload and matrix checks. After each
offload and restore, the actor reproduced its pre-offload forward output exactly. This
test used the v1 AWEX writer with a local metadata stand-in and identity name mapping.
The test reader emitted a CUDA IPC warning at shutdown. Explicitly releasing its views
before exit removed the warning in a separate IPC check.

The two-layer test did not launch SGLang. In a separate full Qwen3.5-35B-A3B run on
eight B300 GPUs, AReaL `6b4ba212b` completed two BF16 steps with the previous WeftMoE
pin. FP8 needed a local synchronization fix on that revision. Both successful runs
showed SGLang receiving and resuming at versions 1 and 2, generation after version 1,
and a rollout finalization timeout during shutdown. Training stopped after the second
update, so there was no generation check for version 2. See the
[PR validation results](https://github.com/areal-project/AReaL/pull/1891) for results by
revision.

CPU checks cover the launcher, configuration, dataset, sampling request and AWEX logic.
Full three-epoch training, reward quality and distributed checkpoint round trips remain
unverified.
