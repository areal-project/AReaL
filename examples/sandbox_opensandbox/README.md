# OpenSandbox sandbox example

This example shows how to use `OpenSandboxRunner` from plain Python code, such as a
reward function, evaluation script, or data-prep utility.

## Install

```bash
uv sync --extra sandbox
export OPEN_SANDBOX_DOMAIN=your-endpoint
export OPEN_SANDBOX_API_KEY=your-key   # omit when the endpoint needs no key
```

## Run

```bash
uv run python examples/sandbox_opensandbox/reward_example.py
```

## Run RL training (TIR)

`examples/tir/tir_math_opensandbox_config.yaml` is `examples/tir/tir_math_config.yaml`
with the Python executor swapped from the local `python` tool to `opensandbox_python`.
Model, dataset and training hyperparameters are unchanged, so the run mirrors the stock
TIR math recipe while every trajectory executes its model-written Python in an
OpenSandbox sandbox.

Install the optional backend and point it at your endpoint:

```bash
uv sync --extra sandbox
export OPEN_SANDBOX_DOMAIN=sandbox.example.com:8080  # management API host
export OPEN_SANDBOX_API_KEY=your-key  # omit when the endpoint needs no key
```

Launch from the repository root, same as the stock TIR example:

```bash
python3 examples/tir/train_tir.py \
  --config examples/tir/tir_math_opensandbox_config.yaml \
  scheduler.type=local
```

### Sandbox settings

The TIR config has no sandbox-specific section: `tir.enable_tools` selects the tool, and
the factory `_build_opensandbox_python_tool()` in `examples/tir/tool_manager.py` creates
the sandbox. Its defaults and where to change them:

- **Image**: `python:3.11`. `OpenSandboxConfig` uses `image=` unless you pass
  `snapshot_id=`, so edit the factory to pin a digest-tagged image or a prepared
  snapshot for reproducible tool environments.
- **TTL**: `OpenSandboxConfig.DEFAULT_TTL_SECONDS` (3600 seconds), renewed after each
  tool call. If the training process dies before cleanup, the platform deletes the
  sandbox at expiry instead of leaking it against the endpoint's concurrency budget.
  Keep the default for training; `ttl_seconds=None` disables server-side expiry and
  requires explicit cleanup.
- **Network isolation**: off by default. Set `network_block_all=True` in the factory to
  deny all outbound traffic from the sandbox (the SDK's
  `NetworkPolicy(default_action="deny", egress=[])`); recommended when model-generated
  code is untrusted.
- **Resources and cell timeout**: pass `cpu=` / `memory=` in the factory to size the
  sandbox; each tool call runs under `tir.tool_timeout` (30 seconds in this config).

Each rollout episode creates one sandbox and deletes it when the episode ends, so the
peak sandbox count is about `rollout.max_concurrent_rollouts` (128 in this config). Make
sure the endpoint's concurrency budget covers that.

## Notes

- `OpenSandboxRunner` is the synchronous entry point for non-async user code. It uses
  the SDK's blocking API, so no background event loop is involved.
- Each runner instance creates one sandbox and keeps it warm across multiple `run()`
  calls.
- Every sandbox is created with a server-side expiration (`ttl_seconds`, one hour by
  default). If the process dies before cleanup runs, the platform deletes the sandbox at
  expiry instead of leaking it; while the runner is alive, the lease is renewed after
  each `run()`.
- Pass `network_block_all=True` to deny all outbound network access from the sandbox,
  and `image=` / `snapshot_id=` to pin the environment the code runs in.
