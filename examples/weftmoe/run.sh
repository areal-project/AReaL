#!/usr/bin/env bash
set -euo pipefail

variant=${1:-bf16}
if (( $# )); then shift; fi
export WEFTMOE_TRIAL="$variant"
case "$variant" in
  baseline) export AREAL_USE_WEFTMOE=0 WEFTMOE_FP8=0 ;;
  bf16) export AREAL_USE_WEFTMOE=1 WEFTMOE_FP8=0 ;;
  fp8) export AREAL_USE_WEFTMOE=1 WEFTMOE_FP8=1 ;;
  *) echo "Unknown variant: $variant" >&2; exit 2 ;;
esac

# Do not expose the admin credential when invoked with bash -x.
set +x
if [[ -z "${AREAL_PROXY_ADMIN_API_KEY:-}" ||
      "${AREAL_PROXY_ADMIN_API_KEY:-}" == areal-admin-key ]]; then
  AREAL_PROXY_ADMIN_API_KEY=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')
fi
export AREAL_PROXY_ADMIN_API_KEY

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo_dir"
args=(--config examples/weftmoe/dapo_math_grpo.yaml)
if [[ "$variant" == baseline ]]; then
  args+=(actor.megatron.moe_token_dispatcher_type=flex actor.megatron.moe_enable_deepep=true)
else
  # Let WeftMoE select its backend, JIT/extension and training defaults on the worker.
  for name in WEFTMOE_SHARED_EXPERT WEFTMOE_GRAD_ADD WEFTMOE_SYMM_BACKEND; do
    if [[ -n "${!name:-}" ]]; then
      args+=("++actor.scheduling_spec.0.env_vars.$name=\${oc.env:$name}")
    fi
  done
  for name in WEFTMOE_ROOT TORCH_EXTENSIONS_DIR CUTLASS_INCLUDE_DIR \
              WEFTMOE_STATIC_RING_TOKENS WEFTMOE_STATIC_RING_CONTRIBUTION_WINDOWS \
              WEFTMOE_PF_MIN_RING_DEPTH WEFTMOE_PF_CREDIT_WINDOWS; do
    if [[ -n "${!name:-}" ]]; then
      args+=("++actor.scheduling_spec.0.env_vars.$name=\${oc.env:$name}"
             "++rollout.scheduling_spec.0.env_vars.$name=\${oc.env:$name}")
    fi
  done
fi
exec python examples/cpu_staged_offload/dapo-math_rl_cpu_staged.py "${args[@]}" "$@"
