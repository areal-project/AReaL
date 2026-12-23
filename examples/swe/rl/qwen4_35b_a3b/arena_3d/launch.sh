#!/usr/bin/env bash
# Run on the controller of a prepared single-node Ray cluster.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
if [[ $# != 1 || ( $1 != --check && $1 != --train ) ]]; then
    echo "Usage: $0 --check|--train" >&2
    exit 2
fi
if [[ ${AREAL_RTENSOR_TRANSPORT:-} == rdma ]]; then
    echo 'This branch does not provide the RDMA tensor transport.' >&2
    exit 2
fi
for var in QWEN4_TRIAL_NAME AREAL_OUTPUT_ROOT AREAL_LOCAL_RECOVERY_ROOT ARENA_OPENAPI_BASE \
    ARENA_3D_HARNESS ARENA_STORYBOOK_STREAM ARENA_MODELING_STREAM; do
    [[ -n ${!var:-} ]] || { echo "Missing $var" >&2; exit 2; }
done
for var in ARENA_STORYBOOK_SNAPSHOT ARENA_MODELING_SNAPSHOT ARENA_STORYBOOK_REWARDS ARENA_MODELING_REWARDS; do
    [[ ${!var:-} == /* && -f ${!var} ]] || { echo "Missing pinned file for $var" >&2; exit 2; }
done
python "$here/model_view.py" "${AREAL_QWEN4_HF_WEIGHTS_ROOT:?}" "${QWEN4_MODEL_PATH:?}"
export CUDA_DEVICE_MAX_CONNECTIONS=1 PLE_CPU_OFFLOAD=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export AREAL_DISABLE_QWEN4_KV_FP4_QUANT=1 AREAL_VLM_ALIGN_SGLANG=true
unset AREAL_SPMD_MODE SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE SGLANG_VLM_QWEN_LIMIT_PIXEL SGLANG_PREPROCESS_USE_IMAGE_TENSOR
cd "$here/../../../../.."
python -c 'from cudnn.ops import qsa_indexed_forward, qsa_indexed_backward; import flash_qla, awex, mcore_bridge, sglang'
python -c 'from areal.utils.pkg_version import is_version_greater_or_equal as meets; import sys; sys.exit(0 if meets("sglang", "0.5.10.post1") else "Missing compatible SGLang package metadata")'
if [[ $1 == --check ]]; then exit 0; fi
for var in ARENA_OPENAPI_TOKEN ARENA_LLM_API_KEY SWE_RL_ADMIN_API_KEY; do
    [[ -n ${!var:-} ]] || { echo "Missing $var" >&2; exit 2; }
done
exec python -m examples.swe.rl.qwen4_35b_a3b.arena_3d.train --config "$here/../train_3d.yaml"
