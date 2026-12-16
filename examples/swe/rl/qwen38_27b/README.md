# Qwen3.8-27B Arena RL

The default submission selects `train_fine_released64_bs16.yaml`, a bs16/gs12 training
preset. Vision encoder and projection are frozen, and SGLang's visual embedding cache
uses 100 MB. The cache setting is applied after the site profile so an inherited
`SGLANG_VLM_CACHE_SIZE_MB=0` cannot disable it. `train.yaml` retains the earlier preset
and can be selected explicitly with `QWEN_TRAIN_CONFIG=train.yaml` in the site profile.

The default Fine64 preset centers rewards within each group without dividing by the
group standard deviation (`reward_normalization_use_std: false`). `reward_normalization`
remains enabled; other presets retain their own settings.

The example profile uses experiment `qwen38-27b-arena-rl` and generates a dated trial
name. Choose a unique trial name for each new run. W&B, Slurm names, and log directories
use this same experiment/trial identity.

The recipe provides controller and actor entry points and Slurm submission preflights.

Actor/controller use **areal-dev-sglang-0821.sif**, with the historical dependency
overlay providing **Megatron-Core 0.18.2**, **megatron-bridge 0.5.1** and **AWEX
0.8.2**. Rollout uses **deepep-base-85b53914.sif**, containing **SGLang
0.5.18.dev10+g85b539146**; the proxy overlay supplies **litellm 1.83.7** and **fastuuid
0.14.0**. Keep the two images and their dependency paths separate. The recipe references
these installed packages; it does not vendor runtime wheels or private environment
files.

## Rollout settings

Both 27B presets use EAGLE with three steps, top-k one and four draft tokens. Set
`QWEN_DRAFT_MODEL` in the site profile when the target checkpoint lacks MTP weights. The
default is `QWEN_MODEL`. The server window is 262144 tokens. The proxy and generation
limits reserve four slots for this draft configuration. Update those limits if the
window or draft size changes.

Full attention uses `trtllm_mha`. The batch of 16 prompts with 12 samples and one
outstanding version gives 24 requests per replica across 16 replicas. Routing capacity
and CUDA graph size follow `sglang.max_running_requests`.

The proxy and SGLang use the same explicit image area bounds of 65536 and 1048576 pixels
per image. The 64-image cap includes all earlier turns.

Both presets use FP32 for SGLang recurrent state and set sampling top-k to 1,000,000 for
training and evaluation. Model weights remain in BF16.

## Launch

1. Copy `site.env.example` to `site.env` next to it, or set `QWEN_ENV_FILE` to an
   external profile. Keep the local profile Git-ignored because it contains credentials.
   Fill the site paths, URLs, mounts, and credentials from the working environment.
   `QWEN_REPO` identifies the local source checkout; it does not have to be clean.

1. Set a new experiment/trial and shared run directory. `QWEN_RUN_DIR` stores the
   config, reward mapping, and reports. Set `QWEN_OUTPUT_ROOT` to a shared directory
   visible to every role; logs and checkpoints use
   `logs/<user>/<experiment_name>/<trial_name>/` and
   `checkpoints/<user>/<experiment_name>/<trial_name>/`. The submitting user is
   preserved in these paths even when submission uses `sudo`.

1. Run from the local checkout:

   ```bash
   # Optional: sync and verify the snapshot without submitting any jobs.
   bash examples/swe/rl/qwen38_27b/submit.sh --sync-only

   # Sync (or reuse the identical snapshot), then submit the controller.
   bash examples/swe/rl/qwen38_27b/submit.sh
   ```

The launcher uses `sudo` when necessary to copy code and the selected profile into
`$QWEN_RUN_DIR/source/code`. `QWEN_SYNC_DIR` can override the snapshot directory; it
must be on shared storage visible to all containers. Source and destination must not
overlap. Tracked files include local edits and deletions; non-ignored new files under
`areal/`, `examples/`, `tests/`, and `scripts/` are also included. Git metadata, virtual
environments, Python/tool caches, unrelated `.env` files, and root-level scratch files
are excluded. The selected profile is copied explicitly to the snapshot's recipe
directory. Relative symlinks must resolve within the snapshot; profiles sourcing
additional files must use shared paths for those files.

The example profile generates a date/time trial name once per submission and passes it
to every role. To reuse a trial (including one staged with `--sync-only`), pass its name
explicitly:
`QWEN_ARENA_TRIAL=<existing-trial> bash examples/swe/rl/qwen38_27b/submit.sh`. The
timestamp has minute precision, so use an explicit distinct name for additional runs
submitted within the same minute.

A SHA-256 manifest records the actual copied source and profile; Git HEAD is retained
only as provenance. Submission and controller startup verify the manifest without
requiring Git in the snapshot. The shared repository, profile, and run paths are pinned
in every role. An existing trial snapshot is reused only if identical; changed code or
profile requires a new trial/run directory, so active workers' code is never
overwritten.

Before submitting, replace `your-stream-id` under `econfig.arena_streams` in the default
YAML with an active Arena Stream ID. The default preset uses the selected Stream's
harness, LLM protocol, and reward reference. Verify that the Stream has suitable
defaults for your tasks. If you explicitly configure a `reward_mapping_file`, keep that
file when recovering and make it readable by all roles.

The controller verifies the source snapshot and durable storage before starting the
training entrypoint. Configuration and dependencies follow normal AReaL initialization.
Arena and Slurm cleanup remain scoped to this trial. Native SGLang logs rotate under the
trial's `native/` log directory. Existing NUMA settings in `train.yaml` are preserved,
including `SGLANG_NUMA_BIND_V2=0`.

## Native AIStudio bundle

Copy [`arena_launch.sh`](arena_launch.sh) into the experiment bundle next to
`preview.json`, `native_launch.py`, and the frozen `source/` checkout. Launch it by
absolute path from each Pod. Set `QWEN_PYTHON` to the image's Python if it is not on
`PATH`. The entrypoint launches from `source/` before connecting to Ray. Ray puts the
driver's current directory ahead of `PYTHONPATH` in workers, so starting from the image
checkout can shadow the frozen source.

## Recovery

Reuse the same profile, trial, run directory and source snapshot. For an explicit
recovery, set `QWEN_REQUIRE_RECOVER=1` and `QWEN_PREVIOUS_SUBMISSION` to the previous
attempt's immutable JSON receipt containing `controller_job_id`, `actor_job_id`,
`rollout_job_id` and `cleanup_job_id`. All four jobs must be terminal. The host checks
Slurm state; the actor container checks the matching fresh report and the published
checkpoint manifest. These checks do not replace actual distributed optimizer loading.

The independent experiment observer and logp/GDN diagnostic candidates are outside this
recipe. FA3 adapters, forced stable top-k, cache isolation and tensor replay patches are
not added by these files.
