# WeftMoE with AReaL

This v1 GRPO recipe colocates a Megatron actor and SGLang rollout on one eight-GPU B300
node. It uses [WeftMoE](https://github.com/yulangz/WeftMoE) for routed experts and AWEX
for weight updates. The default checkpoint is
[Qwen/Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) with its own
tokenizer.

## Requirements

- Prepare the AReaL SGLang environment with Ray, Megatron Bridge, Transformer Engine,
  FlashInfer, the pip `flash-attn-4` package and the OpenAI math workflow dependencies.
  The reference BF16 run used Python 3.12, PyTorch 2.13.0+cu130, Triton 3.7.1,
  Megatron-Core 0.19.0, SGLang 0.5.20 and FLA 0.4.2. This branch pins AWEX 0.9.0.
- Install [WeftMoE #23](https://github.com/yulangz/WeftMoE/pull/23) (revision
  `53e3e76f0302e3e6f0b79c2108fde6d82acf9fa4`) on all workers. Follow the
  [B300 build instructions](https://github.com/yulangz/WeftMoE/blob/53e3e76f0302e3e6f0b79c2108fde6d82acf9fa4/docs/blackwell.md).
  The JIT requires CUDA 13 NVCC, a C++20 host compiler, the matching CUTLASS submodule
  and writable caches. Leave `WEFTMOE_TENSOR_EXTENSION` unset for JIT. Backends that
  load a fixed extension validate it on the worker. Only set it to a matching binary
  visible to all workers.
- Use a Ray node with the same Python environment and access to the dataset, checkpoint
  and experiment directory. For a prestarted Ray instance, set the worker environment
  before startup. The native baseline also requires DeepEP.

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
The archived plots below show earlier Muon experiments.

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
[Hopper](https://github.com/yulangz/WeftMoE/blob/53e3e76f0302e3e6f0b79c2108fde6d82acf9fa4/docs/usage.md),
select compatible attention kernels and the appropriate WeftMoE build. Earlier Hopper
adapter tests used PyTorch 2.9.1+cu129 and SGLang 0.5.10.post1. A 122B run requires the
matching checkpoint and expert dimensions. Never reuse a fixed 35B extension for 122B.

## Ray worker file-descriptor limits

The 32 × 16 rollout batch creates 512 completions and can exceed low process
file-descriptor limits (`Too many open files`). Check the actual AReaL RPC,
rollout/proxy, and relevant Ray worker processes on every node:

```bash
worker_pid=<actual-worker-pid>
prlimit --pid "$worker_pid" --nofile
cat "/proc/$worker_pid/limits"
```

Checking `ulimit -n` only in the submission shell is insufficient: an already-running
Ray service and its children retain their own limits. Set adequate soft and hard limits
in the service/container or shell that starts Ray on each node, and verify the new
workers after a planned restart. Raising the hard limit may require administrator
privileges. The tested workaround used 1048576 for both limits; this is not a measured
minimum requirement.

For the AReaL workers, the example can also be launched with an explicit limit:

```bash
bash examples/weftmoe/run.sh bf16 \
  'actor.scheduling_spec.0.cmd="prlimit --nofile=1048576:1048576 -- python3 -m areal.infra.rpc.rpc_server"' \
  'rollout.scheduling_spec.0.cmd="prlimit --nofile=1048576:1048576 -- python3 -m areal.infra.rpc.rpc_server"'
```

This requires `prlimit` and sufficient permissions on the worker hosts. The inner
`python3` must resolve to the intended AReaL environment on each worker; replace it with
that environment's absolute interpreter path if needed. Wrapping the command in
`prlimit` bypasses the scheduler's usual leading-Python interpreter replacement. The
limit applies to new RPC servers and their children, not existing Ray processes. Recheck
the actual worker limits after startup; increasing only the driver limit does not fix an
existing worker's limit.

## Integration boundaries

This recipe supports the v1 `PPOTrainer` colocated AWEX path. It does not enable WeftMoE
FP8 in the v2 service or DTE weight-update paths.

The Megatron adapter is installed before training, invalidated after optimizer updates,
suspended before memory offload, and closed at engine teardown. Checkpoint operations
materialize BF16 weights from FP32 masters when needed.

In FP8 mode, the staged optimizer publishes expert weights from its FP32 staging slot.
Both roles must use the same scale grid (32 × 32 on SM103, 128 × 128 on SM90). AWEX
sends W bytes and FP32 block scales using its existing canonical parameter mapping; it
does not send W-transpose. SGLang rebuilds its receive views after memory restoration
and commits the new version after the transfer. The AWEX package and transport protocol
are unchanged.

BF16 offload also handles expert parameters without DDP flat parameter buffers. An
optimizer can expose complete CPU FP32 masters through
`get_full_parameter_master(param)` to restore unaliased expert allocations after
`drain()`. Without this optional interface, non-flat allocations retain a
byte-preserving host copy. Optimizer work completes before storage is released. FP8
master publication waits for the quantization streams in WeftMoE.

## Verification

The reference BF16 run completed multiple training and rollout weight updates on eight
B300 GPUs using a precursor of this integration. CPU checks on this branch cover the
launcher, composed configurations, public dataset, sampling request and AWEX logic. A
full three-epoch run, GPU kernels, CUDA IPC and distributed checkpoint round trips
remain unverified on this revision.

## Attached experiment screenshots

The screenshots below were supplied from the recorded portions of the existing RL runs.
They are not new runs of the rebased PR branch. They show token counters, task reward,
update log-probability differences, and rollout/training/weight-update timers; the 16K
screenshots also show estimated training FLOPs/s.

All three comparisons use DAPO-Math-17k (train split), GRPO, 32 prompts × 16
completions, temperature 1.0, top-p 1.0, and Muon CPU offload with learning rate 1e-6.
Each run uses one node with 8× NVIDIA L20X (SM90, approximately 140 GiB/card). Training
topology is TP2 × DP4, EP8, ETP1, CP1, PP1, with full-layer recomputation. There is no
speculative decoding or MTP training. `baseline` uses native Megatron Flex/DeepEP and
native SGLang MoE; the other two curves use WeftMoE BF16 or FP8.

| Screenshot | Model                        | Generation total-token cap | Training microbatch token limit | Configured duration                 | Rollout attention / experts                                                     |
| ---------- | ---------------------------- | -------------------------- | ------------------------------- | ----------------------------------- | ------------------------------------------------------------------------------- |
| 35B, 8K    | Qwen3.5-35B-A3B-Base         | 8191                       | 65536                           | 3 epochs; stopped before completion | All three: DP8/EP8, DP attention on                                             |
| 35B, 16K   | Qwen3.5-35B-A3B-Base         | 16383                      | 16384                           | 20 steps                            | Baseline: TP8/EP8, DP attention off; WeftMoE BF16/FP8: DP8/EP8, DP attention on |
| 122B, 16K  | Qwen3.5-122B-A10B (non-Base) | 16383                      | 16384                           | 20 steps                            | All three: DP8/EP8, DP attention on                                             |

### Qwen3.5-35B-A3B-Base, 8K

Green: baseline; purple: WeftMoE BF16; pink: WeftMoE FP8. The three curves show 111,
124, and 67 completed steps, respectively; the configured three epochs did not finish.
SGLang context length was 8192 in these runs.

![Qwen3.5-35B-A3B-Base, DAPO-Math-17k, 8K](assets/qwen35b-8k.png)

### Qwen3.5-35B-A3B-Base, 16K

Pink: baseline; orange: WeftMoE BF16; green: WeftMoE FP8. SGLang context length was
16384\. Baseline uses TP attention; the two WeftMoE runs use DP attention.

![Qwen3.5-35B-A3B-Base, DAPO-Math-17k, 16K](assets/qwen35b-16k.png)

### Qwen3.5-122B-A10B, 16K

Blue: baseline; light yellow/orange: WeftMoE BF16; light blue: WeftMoE FP8. SGLang
context length was 16384, with DP attention enabled for all three runs.

![Qwen3.5-122B-A10B, DAPO-Math-17k, 16K](assets/qwen122b-16k.png)
