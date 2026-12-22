#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Fetch and migrate the 51 task names used by the one-GPU TB1 recipe.
set -euo pipefail

if [[ $# -ne 1 || -z ${1:-} ]]; then
    echo "Usage: $0 NEW_DESTINATION" >&2
    exit 2
fi

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd -P)
configs="$repo/examples/terminal_bench/harbor/configs"
revision=d28711d0da2675d0bb1d56de45ae5df6082438a3
command -v harbor >/dev/null || { echo "Activate the Harbor training environment first." >&2; exit 1; }

# Reserve a fresh directory. Preserve the checkout and migrated pool for inspection.
mkdir -p -- "$(dirname -- "$1")"
mkdir -- "$1"
dest=$(cd -- "$1" && pwd -P)
source_dir="$dest/terminal-bench"
git init --quiet "$source_dir"
git -C "$source_dir" remote add origin https://github.com/laude-institute/terminal-bench.git
git -C "$source_dir" fetch --no-tags --depth=1 --filter=blob:none origin "$revision"
sed 's|^|original-tasks/|' "$configs/train_noncore41_tasks.txt" "$configs/eval_core10_tasks.txt" |
    git -C "$source_dir" sparse-checkout set --cone --stdin
git -C "$source_dir" checkout --quiet --detach "$revision"

cd "$repo"
harbor tasks migrate -i "$source_dir/original-tasks" -o "$dest/pool"
python -m examples.terminal_bench.harbor.scripts.patch_tb1_verifier "$dest/pool"
# The migrator can finish with a partial dataset. Check all mapped IDs and contents.
python -m examples.terminal_bench.harbor.tasks --pool "$dest/pool" --split-dir "$dest/split" \
    --output "$dest/inventory.json"
echo "Training tasks: $dest/split/train"
echo "Evaluation tasks: $dest/split/eval"
