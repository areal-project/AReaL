#!/usr/bin/env bash
set -euo pipefail

# Four-stage MTP draft-head training launcher (default: Stage 4 two-step chained TV x10).
# Override T41_MTP_LOSS_TYPE / T41_MTP_POS2 / T41_MTP_LR_MULT to run earlier stages:
#   Stage 1 (Soft-CE baseline): T41_MTP_LOSS_TYPE=softce T41_MTP_POS2=0 T41_MTP_LR_MULT=10
#   Stage 2 (Single-step TV):   T41_MTP_LOSS_TYPE=tv     T41_MTP_POS2=0 T41_MTP_LR_MULT=10
#   Stage 4 (Two-step chain):   T41_MTP_LOSS_TYPE=tv     T41_MTP_POS2=1 T41_MTP_LR_MULT=10

export AREAL_MTP_SKIP_SOFTCE="${AREAL_MTP_SKIP_SOFTCE:-0}"
export AREAL_MTP_SOFTCE_NATIVE="${AREAL_MTP_SOFTCE_NATIVE:-1}"
export AREAL_MTP_SOFTCE_NEED_GRAPH="${AREAL_MTP_SOFTCE_NEED_GRAPH:-1}"
export AREAL_MTP_DRAIN="${AREAL_MTP_DRAIN:-0}"
export AREAL_MTP_WEIGHT="${AREAL_MTP_WEIGHT:-0.1}"
export AREAL_MTP_WIRING="${AREAL_MTP_WIRING:-1}"
export AREAL_MTP_GRAD_CLIP="${AREAL_MTP_GRAD_CLIP:-grouped}"
export AREAL_MTP_PROJ_CHUNK="${AREAL_MTP_PROJ_CHUNK:-512}"
export T41_FULLVOCAB_TEACHER="${T41_FULLVOCAB_TEACHER:-1}"
export T41_USE_TEACHER_CACHE="${T41_USE_TEACHER_CACHE:-1}"
export T41_TVDIAG="${T41_TVDIAG:-0}"
export T41_MTP_LR_MULT="${T41_MTP_LR_MULT:-10}"
export T41_MTP_LOSS_TYPE="${T41_MTP_LOSS_TYPE:-tv}"
export T41_MTP_POS2="${T41_MTP_POS2:-1}"
export T41_MTP_TAU="${T41_MTP_TAU:-0}"
export T41_B1_GLOBAL_DENOM="${T41_B1_GLOBAL_DENOM:-1}"

CONFIG="${CONFIG:-examples/vlm_npu/qwen3_5_2b_geometry3k_grpo_mtp_tv.yaml}"

python3 -m areal.launcher.local examples/vlm/geometry3k_grpo.py \
  --config "${CONFIG}" \
  "$@"
