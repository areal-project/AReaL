# BenchCAD 2.1 RL Training with Qwen4-35B-A3B and Harbor

End-to-end RL training recipes for **BenchCAD 2.1** using **AReaL**, **Harbor**
(`claude-code`), and **Docker** with isolated offline verification.

## Directory Layout

```text
examples/camel/BenchCAD/
├── README.md
├── qwen4_35b_a3b_harbor_grpo.yaml   # Primary 8-GPU Qwen4-35B-A3B (Megatron D2T4 + EP8, SGLang d8t1 AWEX)
├── qwen35_9b_harbor_smoke.yaml      # Smaller 8-GPU Qwen3.5-9B smoke / overfit recipe
├── prepare_tasks.py                 # Generate Harbor schema 1.3 BenchCAD tasks
├── launch.sh                        # Dry-run, oracle smoke, and training launcher
└── docker/
    ├── runtime.Dockerfile           # Incremental Qwen4-35B-A3B + Harbor runtime image
    ├── patches/                     # Four upstream Qwen4 runtime patches baked by runtime.Dockerfile
    ├── agent.Dockerfile             # Generic CadQuery + Claude Code agent image
    ├── verifier.Dockerfile          # Isolated offline BenchCAD 2.1 scorer image
    └── stage_case.sh                # Idempotent per-case /work + read-only /task stager
```

## Key Design Points

- **Harbor + Separate Offline Verifier**: Each task uses Harbor schema `1.3` with
  `environment_mode = "separate"` and `network_mode = "no-network"` for the verifier,
  handing off only `/work/answer.py` (and `/work/_oracle` for oracle checks) so ground
  truth and the locked BenchCAD 2.1 scorer are never exposed to the agent container.
- **Concat TITO & Prefix Stability**: Both configs enable `chat_template_type: concat`,
  `export_style: concat`, `swe_prefix_matcher`, and the SWE preprocessor chain starting
  with `MergeSystemMessages` (which merges only consecutive leading system messages and
  demotes mid-conversation agent reminders in place as `user`, preserving index-0 prefix
  matching and KV-cache reuse across long multi-turn CAD trajectories).
- **Multimodal Image Alignment**: Enables `AREAL_VLM_ALIGN_SGLANG=true`,
  `SGLANG_VLM_QWEN_LIMIT_PIXEL=false`, and `areal.engine.sglang_processors` so
  pre-rendered engineering drawings and tiles align identically between SGLang rollout
  and Megatron training.
- **Pluggable Sandbox & Proxy Bridges**: The configs default to local Docker
  (`environment_type: docker`) against AReaL's local Anthropic `/v1/messages` proxy. Any
  external Harbor `BaseEnvironment` or per-episode proxy bridge can be plugged in via
  CLI overrides without modifying the YAML.

## Prerequisites

1. **Docker** running on the training node (or an external Harbor sandbox backend).
1. **Harbor** (`harbor>=0.28.0`) installed in the AReaL Python environment.
1. **BenchCAD 2.1** upstream checkout (`BenchCAD-org/benchcad-2-main`, tag `v2.1`) and a
   training dataset split (for example, `BenchCAD/benchcad-2.0-public` or the dev
   examples; note that `BenchCAD/benchcad-2.0-core` is evaluation-only per its license).
1. **Qwen4-35B-A3B Runtime Stack** (for `qwen4_35b_a3b_harbor_grpo.yaml`):
   - Single-node 8-GPU environment with Python 3.12.
   - Qwen4-capable PyTorch / Transformer Engine / FlashInfer / Transformers
     (`>=5.26.0`), SGLang `1.0.1.dev554+gb69214f3`, AWEX, Megatron Core `0.19.0`, MCore
     Bridge `1.7.2`, and FlashQLA (`flash-linear-attention` / `fla-core`).
   - Actor workers enable `QWEN4_ACTOR_COMPACT_QSA=1`,
     `QWEN4_ACTOR_PACKED_GDN_FLASHQLA=1`, and `AREAL_DISABLE_QWEN4_KV_FP4_QUANT=1`;
     rollout workers disable expandable segments (`expandable_segments:False`) for
     SGLang's memory saver.

## 0. Build or Update the Qwen4-35B-A3B + Harbor Runtime Image

To build the updated Qwen4-35B-A3B + Harbor training image incrementally on top of the
public `ghcr.io/areal-project/areal-runtime:dev-sglang-v100-qwen4` base image (layers
SGLang `1.0.1.dev554+gb69214f3`, AWEX `aeec8a8`, MCore Bridge `1.7.2`, FlashQLA
`be1dd8e` + FLA `0.4.2`, the four upstream runtime patches, `harbor==0.28.0`, and this
AReaL checkout without recompiling C++ extensions):

```bash
docker build \
  -f examples/camel/BenchCAD/docker/runtime.Dockerfile \
  -t ghcr.io/areal-project/areal-runtime:dev-sglang-v100-qwen4 \
  .
```

## 1. Build BenchCAD Harbor Images

Prepare a Docker build context containing `upstream/` (BenchCAD 2.1 checkout),
`inputs/<tN-caseMMM>/` (staged inputs without ground truth), `gt/<tN-caseMMM>/`,
`verify_harbor.py`, and `examples/camel/BenchCAD/docker/stage_case.sh`, then build both
images:

```bash
docker build -f examples/camel/BenchCAD/docker/agent.Dockerfile \
  -t benchcad2-agent-harbor:v2.1 <build-context>

docker build -f examples/camel/BenchCAD/docker/verifier.Dockerfile \
  -t benchcad2-verifier-harbor:v2.1 <build-context>
```

For faster episode startup, pre-bake the standalone `claude` binary (`2.1.220`) into
`/usr/local/bin/claude` in `agent.Dockerfile` so Harbor skips online installation.

## 2. Generate Harbor Tasks

Convert staged BenchCAD 2.1 cases (`taskN_caseMMM/` directories) into Harbor tasks:

```bash
python3 examples/camel/BenchCAD/prepare_tasks.py \
  --staged-dir /path/to/staged-benchcad-public \
  --upstream-dir /path/to/benchcad-2-main \
  --out /path/to/benchcad-harbor-tasks \
  --agent-image benchcad2-agent-harbor:v2.1 \
  --verifier-image benchcad2-verifier-harbor:v2.1
```

Pass `--cases t1-case004,t1-case011,...` to build a small subset for smoke testing.

## 3. Dry-Run and Oracle Smoke Verification

Validate configuration loading, dataset discovery, and `HarborBackend` pickling without
allocating GPUs:

```bash
export QWEN4_MODEL_PATH=/path/to/Qwen4-35B-A3B
export BENCHCAD_TASKS_DIR=/path/to/benchcad-harbor-tasks
export AREAL_PROXY_ADMIN_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"

bash examples/camel/BenchCAD/launch.sh --dry-run
```

Run a single end-to-end oracle trial to verify container staging and offline scoring
(`reward == 1.0`):

```bash
bash examples/camel/BenchCAD/launch.sh --smoke-oracle
```

## 4. Launch RL Training

### Qwen4-35B-A3B (8-GPU Megatron D2T4 + EP8, SGLang d8t1 AWEX Colocate)

```bash
export QWEN4_MODEL_PATH=/path/to/Qwen4-35B-A3B
export BENCHCAD_TASKS_DIR=/path/to/benchcad-harbor-tasks
export AREAL_OUTPUT_ROOT=/path/to/outputs
export AREAL_PROXY_ADMIN_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"

bash examples/camel/BenchCAD/launch.sh --train \
  examples/camel/BenchCAD/qwen4_35b_a3b_harbor_grpo.yaml
```

Optional overrides:

- **Compact Router Replay (R3)**: Append
  `actor.megatron.enable_router_replay=true rollout.return_routed_experts=true sglang.enable_return_routed_experts=true`
  (the config already exports `AREAL_QWEN4_R3_COMPACT=1` on rollout workers).

- **Custom Processor View + Trusted HF Export**: Point `QWEN4_MODEL_PATH` at a 1 MP
  symlinked processor view and export `AREAL_QWEN4_HF_WEIGHTS_ROOT=/path/to/original-hf`
  on actor workers so HF exports preflight against the trusted sharded root.

- **Custom External Sandbox / Proxy Bridge**: Override via Hydra CLI without editing the
  YAML:

  ```bash
  bash examples/camel/BenchCAD/launch.sh --train \
    examples/camel/BenchCAD/qwen4_35b_a3b_harbor_grpo.yaml \
    environment_type=null \
    environment_import_path=my_pkg:CustomEnvironment \
    proxy_bridge_import_path=my_pkg:CustomProxyBridge \
    harbor_model=hosted_vllm/default \
    inject_proxy_env=false \
    inject_extra_allowed_hosts=false
  ```

### Qwen3.5-9B Smoke / Overfit Recipe (8 GPUs)

```bash
export QWEN35_MODEL_PATH=/path/to/Qwen3.5-9B
export BENCHCAD_TASKS_DIR=/path/to/benchcad-harbor-tasks-subset
export AREAL_PROXY_ADMIN_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"

bash examples/camel/BenchCAD/launch.sh --train \
  examples/camel/BenchCAD/qwen35_9b_harbor_smoke.yaml
```
