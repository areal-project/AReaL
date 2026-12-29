# SWE-bench Multimodal: single-port evaluation and rollout

Run commands from the AReaL checkout with Python 3.12. SWE-agent runs on the worker
host, not in the testbed. Only the worker host needs access to the model. It makes
outbound calls to one OpenSandbox server port for lifecycle, SWE-ReX and native command
SSE. There is no callback from the sandbox host and no public port 8000.

## Sandbox host: prepare the Docker host

Use a dedicated x86-64 Docker host (64 cores, 256 GB RAM) with BuildKit, internet access
and space for the official images and derived layers. Keep Docker and the service
private: these workloads execute arbitrary code. Use an isolated Python environment, and
match `swebench` and `swe-rex` versions with the worker host.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
uv pip install colorlog swebench swe-rex datasets pillow httpx
python -m examples.agent_service.evaluation.prepare_swe_mm_dev16 -n 16
wc -l swemm_dev16.jsonl
scp swemm_dev16.jsonl "$WORKER_SSH:$WORKER_DATA_DIR/"
```

The script selects four dev issues each from marked, react-pdf, Chart.js and p5.js. It
embeds issue PNGs (`images_b64`, longest side at most 1024), builds local `image` tags
with SWE-ReX and Chrome wrappers, and applies the gold patch only inside a disposable
Oracle container. Only officially resolved rows are published; the gold patch is
omitted. If a quota cannot be filled, inspect `oracle-logs/` and the build output. The
prior JSONL is not replaced on failure. Keep the tagged images on the same Docker daemon
used by OpenSandbox.

```bash
uvx opensandbox-server init-config ~/.sandbox.toml --example docker
chmod 600 ~/.sandbox.toml
```

Set `[server].api_key` in that private config from your secret store, matching
`OPENSANDBOX_API_KEY` (or `OPEN_SANDBOX_API_KEY`) on the worker host. Verify
unauthenticated sandbox requests are denied.

```bash
uvx opensandbox-server
```

Restrict ingress to the authorized route. Forward the single service port (80 on the
private deployment) to the configured server listener. Use TLS for untrusted networks.
Preserve request headers, allow streaming without buffering, and set the upstream SSE
read timeout above the verifier budget. Check `/health` from the worker host. Do not
expose the Docker socket or give sandboxes host credentials.

## Worker host: evaluate against the VLM endpoint

Use an environment with AReaL and `areal-cli` installed. Set `SWEAGENT_ROOT` to the
SWE-agent 1.1.0 source checkout containing `config/default_mm_with_images.yaml` and
`tools/`. Install its requirements and the SDKs in the worker environment. Inject
`OPEN_SANDBOX_API_KEY` and `OPENAI_API_KEY` separately from a secret store.
`MODEL_BASE_URL` must include the OpenAI-compatible API prefix; `MODEL_HOST` is the
internal IP or hostname without port. Keep the outbound `HTTP_PROXY` and `HTTPS_PROXY`
for the remote sandbox host, **not** for the internal model or rollout proxy.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
uv pip install -e "$SWEAGENT_ROOT" opensandbox swebench aiohttp httpx litellm pyyaml
export OPENSANDBOX_DOMAIN="${SANDBOX_HOST}:80"
export OPENSANDBOX_PROTOCOL=http
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}${MODEL_HOST},localhost"
export no_proxy="$NO_PROXY"
areal eval run -c examples/agent_service/evaluation/eval_swe_mm.toml \
  --dataset "$WORKER_DATA_DIR/swemm_dev16.jsonl" \
  --base-url "$MODEL_BASE_URL" --model "$MODEL_NAME" -o "$EVAL_OUTPUT"
```

Use a fresh writable `EVAL_OUTPUT` JSONL path. The default is four simultaneous
episodes, 35 model calls and 50 seconds per tool. The final verifier runs on the edited
testbed via native SSE, not the short-lived SWE-ReX HTTP proxy. Inspect
`trajectories/<instance>-<session>-<uuid8>/eval.log` for nonempty submissions. Treat
trajectories as sensitive. An empty submission scores zero without tests; `env_error`
has no reward. Compare RTT, tool, LLM and verifier metrics separately.

## Synchronous colocated CI

Use the existing VLM recipe and tokenizer, not a text-only model config. Set
`rollout.max_head_offpolicyness: 0`, `rollout.scheduling_strategy` to
`{type: colocation, target: actor}`, and enable the recipe's colocated offload. Set
`rollout.agent.mode: inline`, `export_style: individual`, the model's tool parser, and
`rollout.agent.agent_cls_path` to the dotted backend path below. Provide the proxy admin
key via the cluster secret store. Propagate the worker host's SDKs, environment and
writable trajectory storage to every rollout worker; add each internal proxy host to
`NO_PROXY`. Start with four concurrent rollouts.

```python
from datasets import load_dataset

from areal import PPOTrainer

backend = "examples.agent_service.evaluation.swe_mm_backend.SWEAgentOpenSandboxBackend"
tasks = load_dataset("json", data_files=dataset_path, split="train")
with PPOTrainer(config, train_dataset=tasks, valid_dataset=None) as trainer:
    trainer.train(
        workflow=backend,
        workflow_kwargs={"model": "default", "max_steps": 35, "temperature": 0.7},
    )
```

Here `config` is the resolved training config and `dataset_path` is the copied JSONL.
`OpenAIProxyWorkflow` injects a fresh session endpoint and key on each `run_episode`; do
not substitute the direct evaluation URL or key. Use the dev set for CI only, not for
measuring generalization after training on it.
