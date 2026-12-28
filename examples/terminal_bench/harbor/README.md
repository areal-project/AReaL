# Terminal-Bench 1.0 with Harbor

Train Qwen3.5-4B on one 80 GB GPU. The [trainer](train.py) runs a host-side
[CAMEL agent](camel_harbor_agent.py) against tasks in isolated Docker workspaces.
[TerminalBenchBackend](tbench_backend.py) extends AReaL's
[HarborBackend](../../../areal/experimental/env/harbor.py) with a task verifier and a
policy for exporting graded episodes. For built-in agents such as Terminus-2, use the
[general Harbor example](../../harbor/README.md).

## Training curve

![Held-out pass@1 at steps 0, 5, 10, 15, 20 and 25 was 43.3%, 43.3%, 50.0%, 56.7%, 70.0% and 56.7%.](figures/tb1-qwen35-4b.png)

## Set up the runtime

Run from the repository root on a dedicated Linux host with Docker, Python 3.12 and an
AReaL SGLang environment. This recipe uses Harbor 0.27.0. It does not require the parent
example's CAMEL or Terminal-Bench packages.

The H100 run used PyTorch 2.13.0+cu130, SGLang 0.5.20 and Transformers 5.12.1. Harbor
requires Rich 14.1 or newer, which conflicts with AReaL's SwanLab 0.6.12 pin. The run
used SwanLab 0.10.7 with logging disabled in a disposable environment. Review package
conflicts before training and keep these overrides isolated.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install 'harbor==0.27.0' 'swanlab==0.10.7'
python -m pip check
docker info
docker compose version
```

Review the task images and scripts before running them. If the trainer runs inside a
container, mount task and output directories at the same absolute paths on the host.
Keep the host Docker socket out of the task sandboxes.

## Prepare the tasks

Create a fresh directory on a volume with room for the model, Docker images and
checkpoints. The [preparation script](scripts/prepare_tb1.sh) fetches
[41 training tasks](configs/train_noncore41_tasks.txt) and
[10 evaluation tasks](configs/eval_core10_tasks.txt) from a pinned
[Terminal-Bench revision](https://github.com/laude-institute/terminal-bench/tree/d28711d0da2675d0bb1d56de45ae5df6082438a3/original-tasks).
It migrates the tasks, [repairs the integral verifier](scripts/patch_tb1_verifier.py) to
use Harbor's mounted test directory, checks for split overlap and records the task
hashes in `inventory.json`.

```bash
export ROOT=/path/to/new/harbor-experiment
mkdir -p "$ROOT"
bash examples/terminal_bench/harbor/scripts/prepare_tb1.sh "$ROOT/data"
export HARBOR_TASKS_DIR="$ROOT/data/split/train"
export HARBOR_EVAL_TASKS_DIR="$ROOT/data/split/eval"
```

To verify an existing split against its saved inventory, run the following command
before reusing the tasks.

```bash
python -m examples.terminal_bench.harbor.tasks \
    --train "$HARBOR_TASKS_DIR" --eval "$HARBOR_EVAL_TASKS_DIR" \
    --output "$ROOT/data/inventory.json"
```

## Train and evaluate

Set `HARBOR_MODEL_PATH` to a local snapshot or use the command below to download the
tested revision. Use a fresh output directory for each run.

```bash
export HARBOR_MODEL_PATH="$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen3.5-4B", revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"))')"
export AREAL_FILEROOT="$ROOT/training"
export AREAL_PROXY_ADMIN_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"

python -m examples.terminal_bench.harbor.train \
    --config examples/terminal_bench/harbor/configs/tbench1_grpo_qwen35_4b_1gpu.yaml
```

For a one-step check, append
`total_train_steps=1 saver.freq_steps=1 evaluator.freq_steps=1 actor.optimizer.warmup_steps=0`
to the training command. The
[full configuration](configs/tbench1_grpo_qwen35_4b_1gpu.yaml) uses eight attempts per
task, four accepted groups per update, five warmup steps and a 20,480-token context
window. It evaluates three attempts per held-out task before training and every five
updates through step 25. Compare held-out pass@1 across the same ten tasks. Training
rewards are filtered for mixed outcomes.

```mermaid
flowchart TD
    T["PPOTrainer"] --> B["TerminalBenchBackend.run_episode"]
    B --> H["Harbor trial with a host-side CAMEL agent"]
    H <-->|"Model request and response"| P["AReaL proxy and SGLang"]
    H <-->|"Command and output"| D["Docker workspace"]
    D -->|"tests/test.sh"| V["TB1 verifier"]
    V -->|"Missing or invalid grade"| X["Reject the attempt"]
    V -->|"Binary workspace grade"| E["Export the episode"]
    E -->|"Training"| F["Keep mixed groups"]
    F --> U["FSDP update and disk synchronization"]
    U --> T
    E -->|"Evaluation"| A["Held-out pass@1"]
```

The [verifier](tb1_pass_ratio_verifier.py) uses the workspace's binary grade. A test
failure earns zero. A missing test file leaves the attempt ungraded. For concatenated
episodes, a valid grade survives a later context overflow when that is the only failure.
The proxy still records the overflow. Training and evaluation write separate trials
under `$AREAL_FILEROOT/<experiment>/<trial>/harbor_trials`.

[Collection limits](collection.py) stop training after 64 consecutive constant-reward
groups, 32 consecutive groups with fewer than two usable samples or 1,800 seconds
without a new accepted group during batch preparation.

## Use other splits

Set `require_tb1_split=false` to use other disjoint training and evaluation sets. The
[task loader](tasks.py) accepts local directories or Harbor registry identifiers. Use
`+registry_cache_dir=/path/to/cache` to choose the download directory. An optional
`+manifest=/path/to/tasks.jsonl` selects training tasks by `task_name` and can set
`parser_name` per row. Set `train_dataset.shuffle=false` to preserve order.
