# areal-cli

Lightweight, pure-CPU CLI and Python SDK for submitting and managing AReaL training jobs
on a Ray cluster via the Ray Dashboard Jobs API. Zero `torch`, `cuda`, or `ray` client
dependencies are required.

## Installation

Install on a pure-CPU laptop or login node that does **not** already have the full
`areal` package installed (the full `areal` package already exposes `areal train ...`
from an editable checkout and shares the `areal` console script name):

```bash
pip install ./packages/areal-cli
```

## Quick Start

Configure the Ray Dashboard address (defaults to `http://127.0.0.1:8265`):

```bash
export AREAL_RAY_ADDRESS=http://<ray-head-ip>:8265
# Optional: set if the cluster container username (e.g. root) differs from your local user
export AREAL_REMOTE_USER=root
```

Submit a training script with an AReaL YAML config and Hydra overrides. The script and
config paths must be accessible on the Ray head node (use absolute paths if the Ray head
working directory is not the AReaL repo root), and include `scheduler.type=ray` when the
YAML does not already set `scheduler.type`:

```bash
areal train submit examples/math/gsm8k_rl.py \
  --config examples/math/gsm8k_grpo.yaml \
  scheduler.type=ray \
  experiment_name=gsm8k_grpo \
  trial_name=t1
```

Inspect, monitor (`main.log` + log path), and stop runs (`submit` / `list` / `info` /
`stop` output JSON):

```bash
areal train list
areal train info <job_id>
areal train logs <job_id> -n 200 -f
areal train stop <job_id>
```

Evaluate any `EnvBackend` locally against `areal inf` or any OpenAI-compatible endpoint
via a TOML config (`-c`) or inline flags (`--dataset` accepts `.jsonl`/`.json` files or
a Python loader `file.py:fn` / `mod:fn`):

```bash
areal eval run -c examples/openenv/eval_browsergym.toml
```

Override any TOML field directly from the CLI:

```bash
areal eval run -c examples/openenv/eval_browsergym.toml \
  --base-url http://127.0.0.1:8080/v1 \
  --model default \
  --arg max_turns=10
```

## Python SDK

```python
from areal_cli import ArealClient

with ArealClient("http://<ray-head-ip>:8265") as client:
    res = client.submit_run(
        "examples/math/gsm8k_rl.py",
        config="examples/math/gsm8k_grpo.yaml",
        overrides=[
            "scheduler.type=ray",
            "experiment_name=gsm8k_grpo",
            "trial_name=t1",
        ],
    )
    info = client.get_run(res.job_id)
    print(info.status, info.log_dir, info.checkpoint_dir)
```
