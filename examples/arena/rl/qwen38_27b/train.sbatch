#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:0
#SBATCH --time=UNLIMITED
#SBATCH --no-requeue
set -euo pipefail
umask 077

: "${QWEN_RUNTIME_SCRIPT:?Submit through submit.sh}"
source "$QWEN_RUNTIME_SCRIPT"
test -f "$EXPERIMENT_ROOT/train.yaml"
QWEN_SUBMITTED_RESERVATION=${QWEN_RESERVATION:-}
QWEN_SUBMITTED_NODELIST=${QWEN_NODELIST:-}
export QWEN_SUBMITTED_RESERVATION QWEN_SUBMITTED_NODELIST
export SBATCH_TIMELIMIT=168:00:00
export SBATCH_PARTITION="$QWEN_PARTITION" AREAL_APPTAINER_STAGGER_SECONDS=2
if [[ -n $QWEN_RESERVATION ]]; then
  export SBATCH_RESERVATION="$QWEN_RESERVATION"
else
  unset SBATCH_RESERVATION
fi
: "${WANDB_API_KEY:?WANDB_API_KEY missing from shared env}"
: "${ARENA_LLM_API_KEY:?ARENA_LLM_API_KEY missing from private env}"
: "${ARENA_OPENAPI_TOKEN:?ARENA_OPENAPI_TOKEN missing from private env}"
mkdir -p "$QWEN_OUTPUT_ROOT"

# Fail before allocating GPU workers if shared storage cannot durably write.
python3 - <<'VERIFY_STORAGE'
import os
import tempfile
from pathlib import Path

root = Path(os.environ["QWEN_ARENA_OUTPUT"])
fd, name = tempfile.mkstemp(prefix=".storage-preflight-", dir=root)
try:
    with os.fdopen(fd, "wb") as stream:
        stream.write(os.urandom(16 * 1024 * 1024))
        stream.flush()
        os.fsync(stream.fileno())
    if Path(name).stat().st_size != 16 * 1024 * 1024:
        raise OSError("Shared storage returned a short preflight write")
finally:
    if os.path.exists(name):
        os.unlink(name)
print("Shared storage preflight: 16 MiB fsync succeeded", flush=True)
VERIFY_STORAGE

# Validate the exact copied files, including uncommitted source and site profile.
# Compute hosts may have an old system Python; use the training image for scripts.
preflight_python() {
  singularity exec --no-eval --no-home --writable-tmpfs \
    --bind "$QWEN_CONTROLLER_MOUNTS" "$QWEN_ACTOR_IMAGE" python3 "$@"
}
preflight_python "$QWEN_RECIPE_DIR/source_snapshot.py" verify \
  --snapshot "$QWEN_SUBMITTED_SNAPSHOT" --revision "$QWEN_SOURCE_REVISION"
export SWE_RL_ADMIN_API_KEY
SWE_RL_ADMIN_API_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')
cleanup_controller_job_id=$SLURM_JOB_ID
if [[ ${QWEN_CLEANUP_ONLY:-0} == 1 ]]; then
  cleanup_controller_job_id=${QWEN_CLEANUP_CONTROLLER_JOB_ID:?Missing controller job ID}
fi
if [[ ! $cleanup_controller_job_id =~ ^[0-9]+$ ]]; then
  echo "Invalid controller job ID for Arena cleanup" >&2
  exit 1
fi
export QWEN_CLEANUP_STREAMS_MANIFEST="$EXPERIMENT_ROOT/arena-streams-${cleanup_controller_job_id}.json"

cancel_arena_children() {
  local log_path="$QWEN_ARENA_OUTPUT/logs/$QWEN_RUN_USER/$QWEN_EXPERIMENT_NAME/$QWEN_ARENA_TRIAL/rollout.log"
  [[ -n ${QWEN_BATCH_REPLAY_PATH:-} ]] && return 0
  [[ -s $log_path ]] || return 0
  ARENA_CANCEL_ROLLOUT_LOG="$log_path" python3 "$QWEN_RECIPE_DIR/cleanup_arena.py"
}
cancel_slurm_children() {
  local prefix="${QWEN_EXPERIMENT_NAME}_${QWEN_ARENA_TRIAL}"
  local child_ids child_id status=0
  child_ids=$(squeue -h -u "$(id -un)" -n "${prefix}:actor,${prefix}:rollout" -o '%i') || return $?
  while read -r child_id; do
    if [[ $child_id =~ ^[0-9]+$ ]]; then
      scancel "$child_id" || status=$?
    fi
  done <<< "$child_ids"
  return "$status"
}

if [[ ${QWEN_CLEANUP_ONLY:-0} == 1 ]]; then
  arena_status=0
  slurm_status=0
  cancel_arena_children || arena_status=$?
  cancel_slurm_children || slurm_status=$?
  if (( arena_status || slurm_status )); then
    echo "Cleanup failed (Arena status: $arena_status, Slurm status: $slurm_status)" >&2
    exit 1
  fi
  exit 0
fi

# Slurm tools are available on the host, not in the actor SIF.
# Require a same-trial checkpoint for an explicitly requested recovery.
if [[ ${QWEN_REQUIRE_RECOVER:-0} == 1 ]]; then
  : "${QWEN_PREVIOUS_SUBMISSION:?Previous attempt receipt is required}"
  export QWEN_RECOVERY_HOST_REPORT="$EXPERIMENT_ROOT/monitoring/recovery-host-${SLURM_JOB_ID}.json"
  preflight_python "$QWEN_RECIPE_DIR/validate_recover_preflight.py" \
    --submission "$QWEN_PREVIOUS_SUBMISSION" --previous-jobs-only \
    --report "$QWEN_RECOVERY_HOST_REPORT"
fi

# An afterany job survives scancel and can finish Arena's slow Stream scan.
# Wait for a previous controller's cleanup before reusing this trial's model log.
prefix="${QWEN_EXPERIMENT_NAME}_${QWEN_ARENA_TRIAL}"
for attempt in {1..120}; do
  if [[ -z $(squeue -h -n "${prefix}:cleanup" -o '%i') ]]; then
    break
  fi
  if [[ $attempt == 120 ]]; then
    echo "Previous Arena cleanup is still active for $prefix" >&2
    exit 1
  fi
  sleep 5
done
cleanup_job_id=$(sbatch --parsable \
  --job-name="${prefix}:cleanup" \
  --dependency="afterany:${SLURM_JOB_ID}" \
  --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=2G --gres=gpu:0 \
  --time=00:20:00 --partition="$QWEN_PARTITION" \
  --output="$QWEN_OUTPUT_ROOT/logs/${prefix}-cleanup-%j.out" \
  --error="$QWEN_OUTPUT_ROOT/logs/${prefix}-cleanup-%j.err" \
  --export=ALL,QWEN_CLEANUP_ONLY=1,QWEN_CLEANUP_CONTROLLER_JOB_ID="$SLURM_JOB_ID" \
  "$QWEN_RECIPE_DIR/train.sbatch")
echo "Registered afterany Arena cleanup job $cleanup_job_id" >&2

cleanup_slurm_children() {
  local exit_code=$1
  trap - EXIT TERM INT
  set +e
  # The TERM trap is best effort; the afterany job completes slow cleanup.
  cancel_arena_children
  cancel_slurm_children
  exit "$exit_code"
}
trap 'cleanup_slurm_children $?' EXIT
trap 'cleanup_slurm_children 143' TERM
trap 'cleanup_slurm_children 130' INT

srun --mpi=none --ntasks=1 --cpus-per-task=4 --mem=64G \
  singularity exec --no-eval --pid --writable-tmpfs \
  --bind "$QWEN_CONTROLLER_MOUNTS" \
  --env "PYTHONPATH=$QWEN_CONTROLLER_PYTHONPATH" \
  --env "QWEN_CLEANUP_STREAMS_MANIFEST=$QWEN_CLEANUP_STREAMS_MANIFEST" \
  "$QWEN_ACTOR_IMAGE" bash -c '
    set -euo pipefail
    source "$QWEN_RUNTIME_SCRIPT"
    # These describe the controller container, not paths on worker hosts.
    unset SINGULARITY_BIND SINGULARITY_BINDPATH APPTAINER_BIND APPTAINER_BINDPATH
    unset QWEN_QSA_STABLE_TOPK QWEN_ISOLATE_REQUEST_CACHE NCCL_ALGO NCCL_PROTO CUBLAS_WORKSPACE_CONFIG
    unset QWEN_BATCH_REPLAY_PATH QWEN_BATCH_REPLAY_PATHS QWEN_BATCH_SNAPSHOT_DIR
    cd "$QWEN_REPO"
    if [[ ${QWEN_REQUIRE_RECOVER:-0} == 1 ]]; then
      python3 "$QWEN_RECIPE_DIR/validate_recover_preflight.py" \
        --submission "$QWEN_PREVIOUS_SUBMISSION" \
        --previous-jobs-report "$QWEN_RECOVERY_HOST_REPORT" \
        --config "$QWEN_CONFIG" \
        --report "$EXPERIMENT_ROOT/monitoring/recovery-full-${SLURM_JOB_ID}.json"
    fi
    exec python3 -m qwen27_train_rl swe --config "$QWEN_CONFIG"
  ' &
train_step_pid=$!
wait "$train_step_pid"
