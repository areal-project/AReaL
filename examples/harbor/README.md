# Harbor RL training

Train agents on [Harbor](https://github.com/harbor-framework/harbor) tasks
(CodeContests, Terminal-Bench 2.0, SWE-bench Verified, etc.) through AReaL's unified
`EnvBackend` protocol (`areal.experimental.env.harbor:HarborBackend`).

Harbor manages the sandbox lifecycle (`docker`, `daytona`, `modal`, `e2b`,
`opensandbox`, `gke`, ...), agent harness execution (`terminus-2`, `codex`,
`claude-code`, `openhands`, ...), and task verification (`tests/test.sh`), while AReaL
injects its OpenAI-compatible proxy (`ProxyEndpoint`) for RL training (`PPOTrainer` +
`OpenAIProxyWorkflow`).

## Setup

Install `harbor` into your AReaL training environment:

```bash
pip install harbor
# For cloud sandboxes, install the corresponding extra, e.g.:
# pip install "harbor[daytona]"   # or "harbor[opensandbox]"
```

Prepare a directory of Harbor tasks (each subdirectory containing `task.toml`,
`instruction.md`, `environment/`, and `tests/`), for example
[`open-thoughts/CodeContests`](https://huggingface.co/datasets/open-thoughts/CodeContests)
or [`terminal-bench-2`](https://github.com/laude-institute/terminal-bench-2), and export
`HARBOR_TASKS_DIR`:

```bash
export HARBOR_TASKS_DIR=/path/to/harbor_codecontests
export AREAL_PROXY_ADMIN_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
```

## GRPO training

Run the 4-GPU Qwen3-8B + `terminus-2` recipe (defaults to local Docker):

```bash
python3 examples/harbor/train.py \
  --config examples/harbor/config_codecontest_qwen3_8b.yaml
```

Override the sandbox backend or agent harness from the command line without editing the
config:

```bash
# Cloud sandbox (e.g. Daytona or OpenSandbox)
python3 examples/harbor/train.py \
  --config examples/harbor/config_codecontest_qwen3_8b.yaml \
  environment_type=daytona

# Remote Ray cluster via areal-cli
areal train submit examples/harbor/train.py \
  --config examples/harbor/config_codecontest_qwen3_8b.yaml \
  --env HARBOR_TASKS_DIR=/shared/datasets/harbor_codecontests \
  scheduler.type=ray \
  environment_type=daytona
```

To train in-sandbox CLI harnesses (`codex`, `claude-code`, etc.), override
`agent_name=codex` or `agent_name=claude-code`.
