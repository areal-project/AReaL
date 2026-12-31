# Harbor RL training

Train agents on [Harbor](https://github.com/harbor-framework/harbor) tasks
(CodeContests, Terminal-Bench 2.0, SWE-bench Verified, etc.) through AReaL's unified
`EnvBackend` protocol (`areal.experimental.env.harbor:HarborBackend`).

For a host-side CAMEL agent on Terminal-Bench 1.0, see the separate
[Harbor recipe](../terminal_bench/harbor/README.md).

## Setup

Install `harbor` into your AReaL training environment:

```bash
pip install harbor
```

Prepare a directory of Harbor tasks (each subdirectory containing `task.toml`,
`instruction.md`, `environment/`, and `tests/`), for example
[`open-thoughts/CodeContests`](https://huggingface.co/datasets/open-thoughts/CodeContests)
or [`terminal-bench-2`](https://github.com/laude-institute/terminal-bench-2), and export
the required environment variables:

```bash
export HARBOR_TASKS_DIR=/path/to/harbor_codecontests
export AREAL_PROXY_ADMIN_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
```

## GRPO training

For a single 80 GB GPU, use the [Qwen3.5-4B recipe](configs/harbor_1gpu.yaml) with
Harbor's built-in Terminus-2 agent. It runs two updates by default.

```bash
python -m examples.harbor.train --config examples/harbor/configs/harbor_1gpu.yaml
```

For tasks with multiple verifier metrics, select one with `+reward_key=correctness` or
supply a weighted sum such as
`+reward_weights.correctness=0.7 +reward_weights.performance=0.3`. Weights take
precedence over the key. Each selected metric must be present and finite.

Run the single-node 8-GPU Qwen3-8B colocated AWEX recipe:

```bash
python3 examples/harbor/train.py \
  --config examples/harbor/codecontests_grpo_awex_colocate.yaml
```

Or submit to a Ray cluster via `areal-cli`:

```bash
areal train submit examples/harbor/train.py \
  --config examples/harbor/codecontests_grpo_awex_colocate.yaml \
  --env HARBOR_TASKS_DIR=/shared/datasets/harbor_codecontests \
  scheduler.type=ray
```

To train other Harbor harnesses, override `agent_name` (e.g. `agent_name=codex` or
`agent_name=claude-code`).
