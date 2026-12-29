#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Launch helper for BenchCAD 2.1 Harbor RL training in AReaL.
#
# Usage:
#   bash examples/camel/BenchCAD/launch.sh --dry-run [config.yaml] [overrides...]
#   bash examples/camel/BenchCAD/launch.sh --smoke-oracle [config.yaml] [overrides...]
#   bash examples/camel/BenchCAD/launch.sh --train [config.yaml] [overrides...]
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/../../.." && pwd -P)

MODE="${1:-}"
if [[ "${MODE}" != "--dry-run" && "${MODE}" != "--smoke-oracle" && "${MODE}" != "--train" ]]; then
  echo "Usage: $0 --dry-run|--smoke-oracle|--train [config.yaml] [hydra overrides...]" >&2
  exit 2
fi
shift

CONFIG_FILE="${SCRIPT_DIR}/qwen4_35b_a3b_harbor_grpo.yaml"
if [[ $# -gt 0 && "${1}" != *=* && -f "${1}" ]]; then
  CONFIG_FILE="$1"
  shift
fi

PYTHON_BIN="${AREAL_PYTHON:-python3}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export AREAL_VLM_ALIGN_SGLANG=true
export SGLANG_VLM_QWEN_LIMIT_PIXEL=false
export SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE=areal.engine.sglang_processors
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

cd "${REPO_ROOT}"

if [[ "${MODE}" == "--dry-run" ]]; then
  exec "${PYTHON_BIN}" - "${CONFIG_FILE}" "$@" <<'PY'
import importlib.metadata
import pickle
import sys

import harbor

from areal.api.cli_args import load_expr_config
from areal.dataset import get_custom_dataset
from areal.experimental.env.harbor import HarborBackend
from examples.harbor.train import HarborTrainConfig

cfg, _ = load_expr_config(
    ["--config", sys.argv[1], *sys.argv[2:]],
    HarborTrainConfig,
)
ds = get_custom_dataset(split=cfg.train_dataset.split, dataset_config=cfg.train_dataset)
cfg.validate_dataset_size(len(ds))
wf_kwargs = cfg.build_workflow_kwargs()
backend = HarborBackend(**wf_kwargs)
pickle.loads(pickle.dumps(backend))

print("=== BENCHCAD HARBOR DRY-RUN OK ===")
print("  harbor          :", importlib.metadata.version("harbor"))
print("  config          :", sys.argv[1])
print("  agent           :", backend.agent_name or backend.agent_import_path)
print("  harbor_model    :", backend.model)
print("  environment     :", backend.environment_type or backend.environment_import_path)
print("  tasks           :", len(ds))
print("  batch x n       :", f"{cfg.train_dataset.batch_size} x {cfg.gconfig.n_samples}")
print("  actor.backend   :", cfg.actor.backend)
print("  rollout.backend :", cfg.rollout.backend)
PY
fi

if [[ "${MODE}" == "--smoke-oracle" ]]; then
  exec "${PYTHON_BIN}" - "${CONFIG_FILE}" "$@" <<'PY'
import asyncio
import sys

from areal.api.cli_args import load_expr_config
from areal.api.env_api import ProxyEndpoint
from areal.dataset import get_custom_dataset
from areal.experimental.env.harbor import HarborBackend
from examples.harbor.train import HarborTrainConfig

cfg, _ = load_expr_config(
    ["--config", sys.argv[1], *sys.argv[2:]],
    HarborTrainConfig,
)
ds = get_custom_dataset(split=cfg.train_dataset.split, dataset_config=cfg.train_dataset)
wf_kwargs = cfg.build_workflow_kwargs()
wf_kwargs["agent_name"] = "oracle"
wf_kwargs["agent_import_path"] = None
wf_kwargs["proxy_bridge_import_path"] = None
wf_kwargs["agent_kwargs"] = {}
backend = HarborBackend(**wf_kwargs)
proxy = ProxyEndpoint(
    base_url="http://127.0.0.1:1/v1",
    api_key="unused",
    session_id="benchcad-smoke-oracle",
)
outcome = asyncio.run(backend.run_episode(dict(ds[0]), proxy))
print("=== BENCHCAD HARBOR ORACLE SMOKE ===")
print("  task   :", ds[0]["task_id"])
print("  outcome:", outcome)
if outcome.status != "ok" or outcome.reward != 1.0:
    sys.exit(1)
PY
fi

exec "${PYTHON_BIN}" -m examples.harbor.train --config "${CONFIG_FILE}" "$@"
