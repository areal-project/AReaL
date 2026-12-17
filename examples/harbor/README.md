# Harbor RL training

Train agents on [Harbor](https://github.com/harbor-framework/harbor) tasks
(Terminal-Bench 2.0, CodeContests, SWE-bench Verified, etc.) through AReaL's unified
`EnvBackend` protocol (`areal.experimental.env.harbor:HarborBackend`).

Harbor manages the sandbox lifecycle (`docker`, `daytona`, `modal`, `e2b`,
`opensandbox`, `gke`, ...), agent harness execution (`terminus-2`, `codex`,
`claude-code`, `openhands`, `oracle`, ...), and task verification (`tests/test.sh`),
while AReaL injects its OpenAI-compatible proxy (`ProxyEndpoint`) for RL training
(`PPOTrainer` + `OpenAIProxyWorkflow`).

## Setup

### Training environment

Install `harbor` (or `harbor[daytona]`) into your existing AReaL training environment:

```bash
pip install harbor
# or: pip install "harbor[daytona]"
```

### Task directory

Prepare a local directory of valid Harbor tasks (each subdirectory must contain
`task.toml`, `instruction.md`, `environment/` or a configured `docker_image`, and
`tests/`), for example Terminal-Bench 2.0 or a Harbor-formatted RL task suite:

```bash
git clone --depth 1 https://github.com/laude-institute/terminal-bench-2.git /tmp/terminal-bench-2
export HARBOR_TASKS_DIR=/tmp/terminal-bench-2
```

## GRPO training

Use [`train.py`](./train.py) and
[`config_codecontest_qwen3_8b.yaml`](./config_codecontest_qwen3_8b.yaml) for a
cost-efficient 4-GPU Qwen3-8B + `terminus-2` GRPO run (defaults to local Docker; pass
`environment_type=daytona` for cloud sandboxes):

```bash
export HARBOR_TASKS_DIR=/path/to/harbor_codecontests
export AREAL_PROXY_ADMIN_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"

# Local single node
python -m examples.harbor.train \
  --config examples/harbor/config_codecontest_qwen3_8b.yaml
```

### Remote Ray cluster via `areal-cli`

`areal train submit` does not forward local shell exports automatically. Pass the shared
task directory explicitly via `--env`, and provision `AREAL_PROXY_ADMIN_KEY` (and
`DAYTONA_API_KEY` when using Daytona) through your cluster's secret/environment
mechanism (e.g. Ray worker environment or K8s secrets) rather than committing them to
config files:

```bash
areal train submit examples/harbor/train.py \
  --config examples/harbor/config_codecontest_qwen3_8b.yaml \
  --env HARBOR_TASKS_DIR=/shared/datasets/harbor_codecontests \
  scheduler.type=ray \
  environment_type=daytona
```

Override `agent_name=codex` or `agent_name=claude-code` to train black-box CLI harnesses
directly through AReaL's `OpenAIProxyWorkflow` proxy.
