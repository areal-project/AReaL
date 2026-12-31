#!/bin/bash
# PostToolUse reminder. Only include a repository-owned guide in model context.
command -v jq >/dev/null 2>&1 || exit 0
file=$(jq -r '.tool_input.file_path // empty') || exit 0
[[ -n "$file" ]] || exit 0

# Git reports the physical worktree root even when Claude opened a symlink.
case "$file" in
    /*)
        dir=$(cd -P -- "${file%/*}" 2>/dev/null && pwd -P) || exit 0
        root=$(git rev-parse --show-toplevel 2>/dev/null) || exit 0
        file=${dir#"$root"/}/${file##*/}
        ;;
    ./*) file=${file#./} ;;
esac

case "$file" in
    areal/experimental/models/archon/*|areal/experimental/engine/archon*) guide=references/archon.md ;;
    areal/engine/fsdp_engine.py|areal/engine/fsdp_utils/*) guide=references/fsdp.md ;;
    areal/engine/megatron_engine.py|areal/engine/megatron_utils/*) guide=references/megatron.md ;;
    areal/engine/core/*) guide=references/training-backends.md ;;
    areal/infra/launcher/*|areal/infra/scheduler/*|areal/infra/utils/launcher.py) guide=references/launcher.md ;;
    areal/trainer/ppo/*|areal/workflow/*|areal/reward/*) guide=experts/algorithm-expert.md ;;
    *) exit 0 ;;
esac

jq -n --arg guide ".agents/$guide" '{
    hookSpecificOutput: {
        hookEventName: "PostToolUse",
        additionalContext: ("If this changes the documented behavior, review " + $guide)
    }
}'
