# OpenEnv rollouts

Run AReaL's agent training loop against live OpenEnv servers. Echo exercises the inline
and subprocess agent paths with zero rewards. GridWorld trains an agent to navigate a
5×5 grid using a reward on every turn.

## Setup

The training configs use one CUDA GPU, SGLang for inference, and FSDP for training.
Install the [AReaL CUDA environment](../../docs/en/tutorial/installation.md), then
install the OpenEnv package and both environment packages into that environment. Run
these commands from the AReaL repository root.

```bash
source .venv/bin/activate
git clone --depth 1 --branch v0.16.0 https://github.com/openenv/OpenEnv.git ../OpenEnv
uv pip install ../OpenEnv ../OpenEnv/envs/echo_env ../OpenEnv/envs/grid_world_env
export AREAL_PROXY_ADMIN_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
```

Both configs read `AREAL_PROXY_ADMIN_KEY` into `rollout.agent.admin_api_key`. The
rollout proxy requires a unique admin key when it binds to a non-loopback address,
including when the local scheduler launches it on such an address. Each agent uses the
proxy's per-session key for completions.

Start the environment server in a separate terminal with the same Python environment
activated. Set `MAX_CONCURRENT_ENVS=32` on the server to accommodate the GridWorld
config's 16 concurrent rollouts. If the server reaches its session limit, OpenEnv
rejects new sessions with `CAPACITY_REACHED`.
[Echo server](https://github.com/openenv/OpenEnv/blob/v0.16.0/envs/echo_env/server/app.py)
and
[GridWorld server](https://github.com/openenv/OpenEnv/blob/v0.16.0/envs/grid_world_env/server/app.py).

## Echo in inline and subprocess modes

Start the Echo server.

```bash
MAX_CONCURRENT_ENVS=32 python -m uvicorn echo_env.server.app:app --host 127.0.0.1 --port 8001
```

In the training terminal, check the server and optionally run one environment step
without model inference.

```bash
export OPENENV_BASE_URL=http://127.0.0.1:8001
curl --fail --silent --show-error "$OPENENV_BASE_URL/health"
python -m examples.openenv.echo_agent --env-url "$OPENENV_BASE_URL" --message 'hello'
```

Run two training steps inline and one in a subprocess with
[`config_echo.yaml`](./config_echo.yaml).

```bash
python -m examples.openenv.train --config examples/openenv/config_echo.yaml

python -m examples.openenv.train --config examples/openenv/config_echo.yaml \
    trial_name=echo_subproc rollout.agent.mode=subproc total_train_steps=1
```

`EchoAgent` turns each text completion into an `echo_message` action. The rollout
retains episodes that hit the two-turn limit with zero reward. Inline mode uses the
proxy's HTTP client. A subprocess opens and closes its own HTTP client for each episode.

## GridWorld dense-reward training

Start the GridWorld server.

```bash
MAX_CONCURRENT_ENVS=32 python -m uvicorn grid_world_env.server.app:app --host 127.0.0.1 --port 8002
```

In the training terminal, point `OPENENV_BASE_URL` at GridWorld and launch
[`config_gridworld.yaml`](./config_gridworld.yaml).

```bash
export OPENENV_BASE_URL=http://127.0.0.1:8002
curl --fail --silent --show-error "$OPENENV_BASE_URL/health"
python -m examples.openenv.train --config examples/openenv/config_gridworld.yaml
```

The agent starts at `(0, 0)` and has up to ten turns to reach `(4, 4)`. The server
returns −0.1 for each move before the goal and +1.0 on reaching it.
[OpenEnv GridWorld documentation](https://github.com/openenv/OpenEnv/blob/v0.16.0/docs/source/environments/grid_world.md).

The example uses `reward_mode="dense"` and `rollout.agent.export_style=individual` to
assign each completion its discounted return with `rollout.agent.turn_discount=0.95`.
The `retain_terminal` truncation policy keeps the last step's reward when the agent hits
the turn limit. Exported rollout metadata includes `env_terminated`, `env_truncated`,
and `env_stop_reason`.

## Verified end-to-end runs

These runs used live OpenEnv 0.16.0 servers and Qwen/Qwen2.5-0.5B-Instruct on one NVIDIA
L4 (23 GiB), with PyTorch 2.9.1+cu128, SGLang 0.5.10.post1, and Transformers 5.3.0.

| Run                    | PPO steps | Wall time (s) | Truncated rollouts               | Actor gradient norm |
| ---------------------- | --------: | ------------: | -------------------------------- | ------------------: |
| Echo inline            |         2 |        229.78 | 100%                             |                   0 |
| Echo subprocess        |         1 |        103.95 | 100%                             |                   0 |
| GridWorld dense reward |        10 |        332.38 | 93.75% at step 2, 100% elsewhere |          3.72–22.63 |

All three runs completed with zero rejected rollouts and zero proxy system errors. At
GridWorld step 2, one of 16 episodes reached the goal. Across the ten steps, the minimum
exported task reward was −0.80253, matching ten discounted −0.1 rewards.

## BrowserGym local evaluation (MiniWoB++)

`BrowserGymAgent` (`examples/openenv/browsergym_agent.py:BrowserGymAgent`) drives a
BrowserGym session through `StepEnvAdapter` with a pluggable `[env_backend]` (e.g.
`type = "openenv"`, `env = "browsergym"`, or a custom `path/to/env.py:make_env` factory)
and can be evaluated directly with `areal eval run` against `areal inf` or any
OpenAI-compatible endpoint.

1. Install pure-CPU client dependencies from the AReaL repository root (zero `torch`
   required; `browsergym_env` uses `--no-deps` because Playwright/Chromium run inside
   the Docker container):

```bash
uv pip install -e ./packages/areal-cli colorlog openai openenv
git clone --depth 1 --branch v0.16.0 https://github.com/openenv/OpenEnv.git ../OpenEnv
uv pip install --no-deps ../OpenEnv/envs/browsergym_env
```

2. Start an OpenEnv BrowserGym server (add `-e BROWSERGYM_INCLUDE_SCREENSHOT=true` if
   evaluating with `--arg include_screenshot=true`):

```bash
docker run --rm -p 8000:8000 \
  -e BROWSERGYM_BENCHMARK=miniwob \
  -e BROWSERGYM_TASK_NAME=click-test \
  ghcr.io/openenv/openenv-browsergym-env:latest
```

3. Ensure an OpenAI-compatible model endpoint is running (e.g. `areal inf run` +
   `areal inf register`, SGLang, vLLM, or a hosted OpenAI-compatible API). Export the
   gateway API key (`OPENAI_API_KEY` or `AREAL_INF_ADMIN_API_KEY`) and run using
   [`eval_browsergym.toml`](./eval_browsergym.toml) from the AReaL repository root:

```bash
export PYTHONPATH=.
export OPENAI_API_KEY="<your-gateway-or-api-key>"
areal eval run -c examples/openenv/eval_browsergym.toml \
  --base-url http://127.0.0.1:8080/v1 \
  --model default \
  -o ./browsergym_eval.jsonl
```

Any TOML setting can be overridden via CLI flags (e.g. `--dataset`,
`--arg max_turns=10`, `--arg include_screenshot=true`). `--dataset` accepts either a
`.jsonl`/`.json` file (each row in
[`browsergym_miniwob.jsonl`](./browsergym_miniwob.jsonl) passes `task_name` and optional
`seed` into `OpenEnvSession.reset(...)`) or a custom Python loader
(`path/to/data.py:load_dataset`).
