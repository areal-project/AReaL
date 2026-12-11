#!/usr/bin/env bash
# Run with the Python environment from lmsysorg/sglang:ling-3.2-flash.
set -euo pipefail
: "${MODEL_PATH:?Set MODEL_PATH to the Ling-3.2-flash checkpoint}"
exec "${SGLANG_PYTHON:-python3}" -m sglang.launch_server \
    --model-path "$MODEL_PATH" --trust-remote-code \
    --host "${HOST:-127.0.0.1}" --port "${PORT:-30000}" \
    --tp-size "${TP_SIZE:-4}" --bf16-gemm-backend torch \
    --reasoning-parser auto --tool-call-parser auto "$@"
