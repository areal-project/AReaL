#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copy into a native AIS bundle next to preview.json, native_launch.py and source/.
set -euo pipefail
umask 077

bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
python_bin=${QWEN_PYTHON:-python3}
log_dir=$("$python_bin" -c 'import json, sys; print(json.load(sys.stdin)["log_dir"])' < "$bundle/preview.json")
mkdir -p -- "$log_dir/pods"
exec > >(tee -a -- "$log_dir/pods/$(hostname).log") 2>&1

# Ray propagates the driver's cwd ahead of PYTHONPATH in worker sys.path.
cd -- "$bundle/source"
exec "$python_bin" -u "$bundle/native_launch.py" "$@"
