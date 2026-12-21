# Harbor on one GPU

Use the same [training entry point](train.py) as the eight-GPU CodeContests example.
[HarborBackend](../../areal/experimental/env/harbor.py) runs Terminus-2. Its
[TerminalBenchBackend](tbench_backend.py) subclass supplies the Camel host agent,
verifier and episode export policy for Terminal-Bench 1.0 (TB1).

| Run        | What it checks                                                                                                            |
| ---------- | ------------------------------------------------------------------------------------------------------------------------- |
| `baseline` | One Terminus-2 training step on a local marker task. Requires a passing grade.                                            |
| `control`  | A single Camel group with zero rewards, zero weight decay, positive learning rate and no change in the sampled weights.   |
| `smoke`    | A mixed-reward Camel group, one update, disk synchronization, changed weights and evaluation before and after the update. |
| `curve`    | Twenty-five updates, 41 training tasks and six evaluations on ten held-out tasks.                                         |

## H100 results

**This curve predates the reward, verifier and dataset routing fixes.** It shows the run
that exposed the grading problems. The revised recipe needs a fresh long run before
drawing conclusions about its learning performance.

On one H100 PCIe with 80 GB of memory, Qwen3.5-4B completed 25 updates in 10 hours 58
minutes. Held-out pass@1 rose from 13/30 to 17/30, with a peak of 21/30 at step 20. Each
checkpoint used three attempts on each of the same ten tasks. The end-to-end audit
failed, so this figure is **diagnostic only**.

![Held-out pass@1 at steps 0, 5, 10, 15, 20 and 25 was 43.3%, 43.3%, 50.0%, 56.7%, 70.0% and 56.7%.](figures/tb1-qwen35-4b.png)

All 180 held-out grades matched their raw verifier results. One of 1,929 exported
training samples disagreed with its verdict. At step 9 a prompt exceeded the
20,480-token limit by 44 tokens. The proxy assigned zero after the workspace had passed
all three checks. This changed the reward used for training and prevented the audit from
validating every admitted group. The runner withheld its official plot. The figure above
uses the held-out measurements from the evaluation CSV.

The trace recorded 100 accepted groups from 257 submissions. Only 22 of the 41 training
tasks contributed accepted groups. All 56 attempts on `multistep-definite-integral`
lacked a grade. In 54 attempts pytest could not find the migrated test file, and two
attempts were cancelled. Check verifier paths and test both a correct and an incorrect
solution before repeating the run. This single seed does not establish a reliable gain.

## Prepare a dedicated runtime

Run from the checkout root on Linux with Python 3.12, a configured AReaL SGLang runtime,
one 80 GB GPU and sufficient host memory for CPU parameter offload. Allow space for the
local model, Docker layers, rollout logs and at least five full checkpoints. Use a fresh
environment for these examples. Harbor 0.27 requires Rich 14.1 or newer. The root
SwanLab 0.6.12 pin requires Rich below 14. The following example-specific setup uses
SwanLab 0.10.7 with logging disabled. Keep the base AReaL installation isolated. Do not
run a project-wide `uv sync` inside this environment.

```bash
# Use this setup only if the base packages are installed in system site-packages.
python3.12 -m venv --system-site-packages /tmp/areal-harbor-env
source /tmp/areal-harbor-env/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install 'harbor==0.27.0' 'swanlab==0.10.7' 'matplotlib>=3.8'
python -m pip check
python -c 'import torch, sglang, harbor, swanlab; print(torch.cuda.get_device_name(0))'
docker info
docker compose version
```

If the GPU runtime already uses a virtual environment, a second virtual environment will
not inherit its packages. The H100 run installed the example dependencies into the
existing environment of a disposable AReaL SGLang container, then installed the checkout
with `uv pip install --no-deps -e .`. It used Python 3.12.3, PyTorch 2.13.0+cu130,
SGLang 0.5.20, Transformers 5.12.1 and Harbor 0.27.0. The package check reported
conflicts, including the root SwanLab pin. Keep these overrides isolated from shared
environments.

Use a disposable GPU host with access to a Docker daemon and outbound package and image
registries. Review the task images and scripts before running them. Access to the host
Docker socket gives broad host privileges. When training in a container, mount the task
and output directories at the same absolute paths on the Docker host. Do not mount the
Docker socket into task sandboxes.

Set a new directory on a persistent volume. Use one local model snapshot across all
runs. If the snapshot already exists, set `MODEL` directly to its directory.

```bash
export ROOT=/path/to/new/harbor-experiment
mkdir -p "$ROOT"
export MODEL="$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen3.5-4B", revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"))')"
export RUNNER=examples.harbor.scripts.run_experiment
```

The runner generates a fresh proxy admin key and refuses existing output directories.
`run.json` records the configuration arguments, package versions, model path and file
digests when a snapshot is supplied. Preserve the same snapshot and compare
`model_sha256` across runs.

## Test one update first

```bash
set -e
python -m "$RUNNER" baseline --model "$MODEL" --output "$ROOT/baseline"
python -m "$RUNNER" control --model "$MODEL" --output "$ROOT/control"
python -m "$RUNNER" smoke --model "$MODEL" --output "$ROOT/smoke"
```

The smoke task asks the agent to write a binary guess to a file. The verifier draws a
hidden random bit after the agent finishes. This synthetic score exercises the update
path without measuring ability. A flat group is resampled up to eight consecutive
rejections. The control gives zero for the same task and turns off mixed-group
selection. Both use four samples, disable warmup and weight decay, save after one step
and evaluate a separate marker task twice at policy versions 0 and 1. These overrides
apply only to the short runs.

Wait for `verified.json` in each run. The [runner](scripts/run_experiment.py) checks the
raw verdict, trial result, proxy session and exported reward. The
[update check](scripts/update_evidence.py) reads the optimizer log and compares bounded
slices of matching language-model projections in the base and saved safetensors. Version
tags and synchronization logs check the handoff to inference. They cannot prove bitwise
equality of the served model. A failure leaves the artifacts for diagnosis. Inspect
`console.log` and the trial directories before spending GPU time on the long run.

## Prepare the fixed 41/10 split

```bash
bash examples/harbor/scripts/prepare_tb1.sh "$ROOT/data"
python -m "$RUNNER" curve --data "$ROOT/data" --check-only --output "$ROOT/preflight"
```

The [preparation script](scripts/prepare_tb1.sh) retrieves exactly the
[41 training IDs](configs/train_noncore41_tasks.txt) and
[ten evaluation IDs](configs/eval_core10_tasks.txt) from a pinned
[Terminal-Bench revision](https://github.com/laude-institute/terminal-bench/tree/d28711d0da2675d0bb1d56de45ae5df6082438a3/original-tasks).
It migrates them with Harbor 0.27.0 and
[repairs the pinned integral verifier](scripts/patch_tb1_verifier.py) before freezing
the split. This task uses `/tests/test_outputs.py` inside Harbor. A passing pytest run
earns 1, a test failure earns 0 and a missing test file leaves the attempt ungraded. The
repair changes one task digest. Preparation checks IDs, paths and normalized
instructions for overlap and records file hashes in `data/inventory.json`. The run
checks this inventory before and after training.

To reuse the same pinned migration, copy its tasks into a new directory under
`data/split/train` and `data/split/eval`. Repair the copy and create a new inventory.
Keep the original inventory alongside its run. The helper refuses to rewrite
unrecognized scripts.

```bash
python -m examples.harbor.scripts.patch_tb1_verifier "$ROOT/data/split/train"
python -m examples.harbor.tasks --train "$ROOT/data/split/train" \
    --eval "$ROOT/data/split/eval" --output "$ROOT/data/inventory.json"
```

All four runner modes accept `--check-only` with a fresh output directory. This resolves
the YAML and datasets on CPU. It skips Docker, model loading and training.

## Run and audit the curve

```bash
python -m "$RUNNER" curve --model "$MODEL" --data "$ROOT/data" --output "$ROOT/curve"
```

The [long recipe](configs/tbench1_grpo_qwen35_4b_1gpu.yaml) starts fresh at seed 1. It
uses eight attempts per task, four accepted groups per update, five warmup steps,
group-mean centering, asymmetric clipping and a 20,480-token budget. The
[collection guards](collection.py) stop runs after 64 consecutive constant-reward
groups, 32 consecutive groups with fewer than two usable samples or 1,800 seconds
without a new accepted group during batch preparation.

```mermaid
flowchart TD
    T["PPOTrainer · one GPU"] --> P["AReaL proxy · per-session credentials"]
    P --> B["TerminalBenchBackend.run_episode"]
    B --> H["Harbor Trial · host-side Camel agent"]
    H -->|"model request"| P
    H -->|"environment.exec"| D["Docker workspace"]
    D -->|"tool result"| H
    D -->|"tests/test.sh"| V["TB1 verifier"]
    V -->|"missing or invalid grade"| X["Reject and record the attempt"]
    V -->|"binary workspace grade"| E["Proxy exports a concatenated episode"]
    E -->|"training"| F["Keep mixed groups"]
    F --> U["FSDP update and disk synchronization"]
    U --> T
    E -->|"held-out data"| A["Audit checkpoint, task, repeat and score"]
```

The verifier uses the binary workspace verdict. Per-test pass ratio is diagnostic. Camel
estimates the next prompt's size by counting new tool output conservatively in UTF-8
bytes. The proxy checks the exact token limit. For concatenated TB1 episodes, a verified
workspace retains its grade if a later request exceeds the context window and no other
failure occurred. The overflow is still recorded. A verified artifact can also receive
credit when the last assistant response is empty. Malformed tools still count as errors.
Missing grades never qualify as measured zeros.

The [audit](scripts/compare_tbench_alignment.py) requires 100 admitted groups and all
180 evaluation attempts. At updates 0, 5, 10, 15, 20 and 25, each task must have three
separately identified attempts at the expected policy version. Compare the first and
last equal-task pass@1 on those same tasks. The plotted standard error measures
variation across repeat slots. It does not measure variation across training seeds. A
flat curve is a valid outcome. A missing checkpoint or inconsistent verdict invalidates
the comparison.

Look in `$ROOT/curve/audit/` for `rollout_audit_summary.json`, `per_step_metrics.csv`
and `eval_metrics.csv`. Only a passing audit can produce `harbor_tbench_reward.png`.
Keep the raw logs and task inventory with the curve. Do not use the accepted training
group's reward as a held-out score.

## General Harbor and Cookbook tasks

The [general one-GPU configuration](configs/harbor_1gpu.yaml) uses the upstream backend,
individual-turn export and a batch size of one. Set `HARBOR_TASKS_DIR` to a local task,
a directory of tasks or a registry spec such as `terminal-bench-sample@2.0`. Use
`+registry_cache_dir=/path/to/cache` for a registry cache. A training
`+manifest=/path/to/tasks.jsonl` selects ordered task records using `task_name` with
optional `parser_name`. The loader also accepts JSON and Parquet. Set
`train_dataset.shuffle=false` to consume that order.

```bash
git clone https://github.com/harbor-framework/harbor-cookbook.git ../harbor-cookbook
export HARBOR_TASKS_DIR="$PWD/../harbor-cookbook/harbor_cookbook/recipes/multi-reward"
export AREAL_FILEROOT="$ROOT/weighted"
export AREAL_PROXY_ADMIN_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python -m examples.harbor.train --config examples/harbor/configs/harbor_1gpu.yaml \
    +reward_weights.correctness=0.7 +reward_weights.performance=0.3
```

Each configured metric must exist and be finite. Weights are used directly. Omitting
weights retains the existing Harbor reward selector. The TB1 backend requires
`all_passed` and rejects weighted objectives.

## CPU regression suite

```bash
python -m pytest -q tests/test_harbor*.py tests/experimental/test_harbor*.py \
    tests/experimental/test_env_rollout.py tests/experimental/openai/test_arena_episode_reward.py \
    tests/test_grouped_rollout_workflow.py tests/test_workflow_executor_filtering.py \
    tests/test_workflow_executor_dump.py
```
