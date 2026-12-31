#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

recipe_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${MODEL_PATH:?Set MODEL_PATH to the shared Qwen3.8-27B checkpoint}"
: "${SFT_DATASET_PATH:?Set SFT_DATASET_PATH to the prepared multimodal Arrow directory}"
: "${AREAL_FILEROOT:?Set AREAL_FILEROOT to a shared output directory}"
export PYTHONPATH="$(cd "$recipe_dir/../../../.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"
python - "$SFT_DATASET_PATH" <<'PYTHON'
import sys

from datasets import Dataset, load_from_disk

from areal.dataset import _is_swe_sft_artifact

path = sys.argv[1]
if not _is_swe_sft_artifact(path):
    sys.exit("Expected a version 1 pretokenized SWE SFT dataset")
dataset = load_from_disk(path)
columns = {"input_ids", "loss_mask", "mm_token_type_ids", "multi_modal_input"}
if not isinstance(dataset, Dataset) or not columns.issubset(dataset.column_names):
    sys.exit("Expected a multimodal SFT Dataset with token, mask and vision columns")
PYTHON

export TRIAL_NAME="${TRIAL_NAME:-$(python -c 'from uuid import uuid4; print(uuid4().hex[:12])')}"
export RAY_ADDRESS="${RAY_ADDRESS:-auto}"
export AREAL_SPMD_MODE=0
exec python -m examples.swe.train_sft --config "$recipe_dir/train.yaml" "$@"
