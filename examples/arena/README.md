# Arena single- and multi-Stream training

Arena supplies datasets, runs the external Harness, and returns terminal rewards. AReaL
serves the policy through its rollout proxy and trains on the recorded tokens. This
integration does not require AReaL-SWEAgent, PRM, or RewardSystem.

## Environment backend

The v1 training entry points use `examples.arena.arena_agent.ArenaBackend`. Importing
`examples.arena` registers the lazy `arena` entry in AReaL's environment registry. The
standard episode interface accepts a dataset row and a proxy endpoint.

```python
from dataclasses import asdict

import examples.arena
from areal.api import ENV_REGISTRY, EnvBackend, EpisodeOutcome, ProxyEndpoint
from examples.arena.utils import ArenaEnvConfig


async def run_one(
    row: dict, proxy: ProxyEndpoint, config: ArenaEnvConfig
) -> EpisodeOutcome:
    backend: EnvBackend = ENV_REGISTRY.create("arena", econfig=asdict(config))
    try:
        return await backend.run_episode(row, proxy)
    finally:
        await backend.aclose()
```

Use resolved Stream rows from `get_arena_mixture_dataset` and the corresponding resolved
`arena_streams` settings. The training entry point does this before dispatching work.
The inline proxy supplies the session credentials, HTTP client and worker lifetime
needed by `session_gateway`. For manual calls, use `direct` with a reachable proxy or
`gateway` with per-episode registration.

Successful episodes return the transformed reward. Model failures can contribute a zero
only with usable interactions and no proxy system error. Ambiguous receipts stay
unscored unless the completed proxy session confirms a model failure. Infrastructure
failures are excluded from training. Rollout dumps keep `arena_task_id`, `arena_status`
and any `harness_outcome_code` under `metadata`. The v2 agent runner still calls `run`
and uses the compatibility adapter. The provided recipes target v1.

Run the offline checks from the repository root with
`python -m pytest examples/arena/tests tests/test_env_api.py`.

## Configuration

`arena_grpo.yaml` is a two-node FSDP/SGLang smoke profile: eight training GPUs, eight
inference GPUs, two samples per prompt, and one training step. The request budget is
32767 tokens against a 32768-token SGLang context, leaving its required one-token
margin. Set these environment variables to your deployment's values:

```bash
export AREAL_DIR=/path/to/AReaL
export AREAL_IMAGE=/path/to/compatible-image.sif
export AREAL_PYTHON=/path/to/python/in/container
export AREAL_FILEROOT=/shared/path/to/experiments
export MODEL_PATH=/shared/path/to/Qwen3-4B-Instruct
export ARENA_CREDENTIALS_FILE=/shared/private/arena.env
```

Keep only credentials and the Arena API base in the private credentials file. It must
export `ARENA_OPENAPI_BASE`, `ARENA_OPENAPI_TOKEN`, `ARENA_LLM_API_KEY`, and
`SWE_RL_ADMIN_API_KEY`. Load it in the controller environment as well. Workers load the
same file; credentials are not embedded in worker commands or committed YAML.

`ARENA_LLM_API_KEY` must authenticate to Arena's model gateway. It is not an upstream
model-provider key. If your deployment uses the same Arena bearer token for both APIs,
set `export ARENA_LLM_API_KEY="$ARENA_OPENAPI_TOKEN"` in the credentials file.
Control-plane preflight success alone does not validate model-gateway authentication.

The example assumes a compatible container with Slurm available to the controller,
shared storage, and network reachability from Arena to rollout proxies. Use the included
submission script after setting the site-specific mounts:

```bash
# Comma-separated Apptainer binds supplied by your cluster setup.
# Workers need the shared checkout, model, credentials and output paths.
export AREAL_WORKER_MOUNTS="$SITE_SHARED_MOUNTS"
# Controller additionally needs working Slurm commands and authentication.
export AREAL_CONTROLLER_MOUNTS="$SITE_SHARED_MOUNTS,$SITE_SLURM_MOUNTS"
export AREAL_CONTAINER_BIN=apptainer  # or singularity, available on compute nodes
export SBATCH_PARTITION="$SITE_PARTITION"
export SBATCH_TIMELIMIT=01:00:00      # worker limit
export ARENA_CONTROLLER_TIME=01:30:00
export ARENA_STREAM_ID=your-stream

bash examples/arena/submit_arena.sh --check-arena
bash examples/arena/submit_arena.sh
```

The script prints the submitted Slurm job ID. It allocates a **CPU-only controller** (4
CPUs, 16 GB); config validation and Arena preflight run inside the container before
AReaL submits any GPU workers. `--check-arena` stops after preflight. Check
`$AREAL_FILEROOT/submissions/$TRIAL_NAME/controller-<job-id>.log` and `preflight.json`;
set `TRIAL_NAME` explicitly to identify a run, otherwise a unique name is generated and
used as the controller job name. Use `squeue` to find the job and its name.

`CONFIG_PATH` defaults to `examples/arena/arena_grpo.yaml`. For multi-stream training:

```bash
export CONFIG_PATH=examples/arena/arena_multi_stream.yaml
# Fill in the Stream/Harness/reward entries before submitting.
bash examples/arena/submit_arena.sh
```

Use a custom YAML to change the GPU topology or training settings. Both preflight and
training resolve that same file, including its Hydra defaults. The supplied profile uses
two GPU nodes; the controller does not reserve those nodes itself. Optional Slurm site
settings use the usual `SBATCH_ACCOUNT`, `SBATCH_RESERVATION`, and related environment
variables. The worker scheduler retains its existing default shared-storage bind;
`AREAL_WORKER_MOUNTS` adds the mounts required by your site.

Keep the checkout and configuration unchanged while the job is queued or running; use a
dedicated checkout for each revision. Scripts do not copy or snapshot code. All paths
must be visible at the same locations inside the containers. The credentials file is
sourced only in the controller container and workers, never printed or embedded in
generated commands. In the controller, explicit launch paths, Stream ID and API base
take precedence over older credential files that also contain deployment settings.
Workers source the file again, so remove unrelated deployment settings from it.

For one Stream, set `ARENA_STREAM_ID`. For multiple Streams, edit the literal
`econfig.arena_streams` entries in `arena_multi_stream.yaml` and select that config. Pin
each Stream's actual Harness and reward key/version. Every group of `n_samples` uses one
Stream. The base mixture interleaves all source rows; a positive
`arena_mixture_epoch_size` selects a weighted subset, must not exceed the union, and
must be divisible by the training batch size.

Multi-Stream training with the v1 single-controller rollout path automatically
compensates for rejected rollout groups at dispatch time. Each rejected group creates
one replacement debt in its Stream. The controller prioritizes the largest unreserved
debt, draws the next prompt from that Stream, and reserves the debt while the
replacement is queued or running. Successful replacements settle debt; rejected
replacements release the reservation for another attempt. Worker failures and timeouts
use the same replacement policy. For example, three rejected groups from A and one from
B trigger three A replacements and one B replacement, without advancing the base mixture
schedule for those extra draws.

After at most `train_dataset.batch_size` consecutive replacements, the controller admits
one normal base draw. This keeps healthy Streams reachable when another Stream
continually rejects. All unpaid debt is retained, and this dispatch counter persists
across training batches and checkpoints; it does not constrain training batch contents.

Base and replacement draws share an independent cursor per Stream. Exhausted Streams
cycle and reshuffle if `train_dataset.shuffle` is enabled. With replacements, a nominal
epoch may therefore revisit prompts; its configured training-step count and base Stream
proportions remain unchanged. The policy compensates the existing mixture, including
dataset sizes and `sampling_weight`; it does not redefine these weights as strict
per-batch quotas. Accepted results still enter training in arrival order (or the
configured deterministic order), so a fast Stream need not wait for a slow one and
individual batches may have different proportions.

The Qwen Flash Next training entrypoint uses the same compensation wrapper. For this
entrypoint, `QWEN_EQUAL_STREAM_SAMPLING=1` optionally assigns the same number of base
draws to every Stream, rounding the largest Stream size up to a multiple of
`train_dataset.batch_size`. This changes the nominal epoch length and cycles smaller
Streams without deleting source rows. It overrides the base mixture proportions;
replacement draws still follow each Stream's rejection debt, and accepted training
batches are not forced to be equal. The option is disabled by default and requires
multi-Stream v1 single-controller training; evaluation does not apply it.

Stream cursors, base schedule position, and unpaid debt are saved in the dataloader
checkpoint. Reservations are released on recovery because queued/running tasks are not
restored. As with existing asynchronous recovery, completed but unconsumed trajectories
are not replayed. Checkpoints from the old flat dataloader are not compatible with the
new Stream loader: start a new run or resume with the original unwrapped dataset. V2,
SPMD, single-Stream training, and validation retain their ordinary dataloaders and do
not enable this compensation.

Recovery validates the exact Stream source schedule and dataloader batch size, in
addition to Stream sizes, shuffle, and seed. Changing the mixture or enabling equal
sampling requires a new run. Checkpoints created before source-schedule fingerprints
were introduced are also rejected: resume them with their original implementation or
start a new run.

Before submission, extract the Stream list and validate it without launching tasks:

```bash
python -m examples.arena.arena_stream_config_projection \
  examples/arena/arena_multi_stream.yaml | base64 --decode > /tmp/arena-streams.yaml
python -m examples.arena.arena_preflight \
  --streams-file /tmp/arena-streams.yaml --base-url "$ARENA_OPENAPI_BASE"
```

The preflight checks Stream/Harness state, reward version, dataset availability, and
recent task health. A new Stream with no history can use `--min-terminal-tasks 0`; this
does not bypass the other checks.

## Routing and rewards

`session_gateway` reuses a registration for each rollout worker and binds every request
to an individual proxy session. The registered key only permits generation; it cannot
end sessions, assign rewards, or export trajectories. Registrations are probed while
tasks are active and cleaned up when the worker is destroyed. `gateway` retains the
older per-rollout registration mode; `direct` requires private network access from the
Harness to the proxy.

Only the result envelope's top-level `score` is used as reward. Per-Stream thresholds
and optional `reward_transform_fn` hooks can transform it. Heterogeneous `raw` payloads
are retained for audit, not parsed for training rewards. Model-attributed failures can
retain interactions with zero reward; system and ambiguous failures are rejected. Result
shards are written under `arena_result_dump_dir` when configured.

### Pending jobs during shutdown

An accepted Arena launch remains owned by its waiting workflow. If that wait is
cancelled, times out, or raises an error, the client attempts to cancel the exact
launched Job before releasing the workflow's proxy registration. This also runs when
normal trainer shutdown destroys pending workflows, including while unwinding Python
`MemoryError` or CUDA allocator OOM exceptions. Completed Arena results and their reward
receipts are preserved. No additional cleanup job is launched.

In V1, when the remaining group members cannot reach the configured minimum, AReaL
discards the group and cancels outstanding members. With 12 samples and a minimum of 8,
the fifth unusable result triggers cancellation. Four failures still allow the other
eight to finish. Reaching eight successes leaves outstanding members running. If a
launch POST is in flight, the client waits up to 10 seconds for its receipt and uses it
to cancel the owned job.

Cleanup uses the returned `job_id`, or resolves it from the exact `task_id` for older
launch responses. It never scans or cancels by shared model name. Lookup and
cancellation share a ten-second budget, capped by the client timeout; failures are
logged without replacing the original workflow or training exception. Transient lookup
and cancellation failures retry within that same budget, independently of the
task-creation retry setting.

This is in-process, best-effort cleanup. A lost launch response can leave an unknown
Job. `ray.kill`, SIGKILL, host OOM killing, and node loss cannot execute Python cleanup.
The RPC guard attempts cleanup on SIGTERM, but a platform kill deadline can interrupt
it. Ray worker-death and OOM errors enter the launcher's failure/post-exit path; that
does not prove that a dead worker's Arena jobs have been reclaimed. Guaranteed recovery
of these cases requires service-side expiry or reconciliation.

### Per-task reward metrics

Arena logs aggregate and per-Stream rewards by default. To also log
`debug/task/<data_id>/raw_reward`, add this to the training YAML.

```yaml
econfig:
  arena_log_per_task_reward: true
```

If the field is absent from the YAML, the equivalent CLI override is
`+econfig.arena_log_per_task_reward=true`. Each distinct dataset task adds a separate
metric series in W&B.

### Multimodal request limits

Configure SGLang's item-count limits through the training YAML:

```yaml
sglang:
  limit_mm_data_per_request:
    image: 64
    video: 1
    audio: 5
```

The values apply to each inference request, including images retained in conversation
history. Omit the field (or set it to `null`) to use the installed SGLang defaults. An
empty mapping `{}` disables item-count validation; a zero value disallows that modality.
Only the specified modalities are limited. Larger limits allow larger multimodal inputs
and can increase preprocessing memory use.

### Task failure metrics in W&B

A pruned group counts as a rejected group. Its fixed-size pass@k and slot yields are
omitted. Members that already reported a score retain that observation. Members
cancelled while waiting for a score contribute no reward observation.

Arena task outcomes are recorded once when each agent call finishes, before proxy
export, zero-reward recovery, or group filtering. Rejected attempts are included when
their rollout results are consumed to form a training batch; pending attempts belong to
a later batch's metric window.

- `rollout/task_attempt_count`: all finished agent calls, including local errors and
  cancellations during group pruning. `rollout/task_attempt/{success,error,cancelled}`
  are fractions of these calls. Success here means the Arena call returned a reward, not
  that the trajectory was accepted for training.
- `rollout/task_result_count`: calls with an observed Arena terminal status.
  `rollout/harness_success` counts `DONE`/`OK`; `rollout/harness_error` counts
  `HARNESS_FAILED`. `rollout/task_error` includes all failed terminal statuses, such as
  `EVAL_FAILED`, `COLLECT_FAILED`, and `SETUP_FAILED`. These fractions and
  `rollout/task_status/<status>` share the terminal-result denominator.
- `rollout/harness_error/<code>` also uses the terminal-result denominator, with `OTHER`
  for unrecognized or missing Harness outcome codes. A model failure recovered as zero
  reward still counts once as its original task failure.

Local timeouts and cancellations without a remote terminal result contribute only to the
call metrics. Reward metrics retain their valid-export denominator, exposed as
`rollout/reward_sample_count`; they must not be used as the task-failure denominator.

Verified model-attributed Harness failures additionally record
`rollout/harness_error/tool_call_argument_bytes_exceeded` and
`rollout/harness_error/empty_completion`. The compatibility metric
`rollout/harness_error/tool_call_budget_exceeded_rate` reports the same argument-budget
cause. Their denominator includes all terminal task results, including successful ones;
failures count even if no trainable trajectory can be exported. Unhealthy receipts and
system failures are excluded from these model-cause numerators. Episode metadata carries
`harness_failure_reason` when one of these causes is identified.

For single-controller Arena training, the same attempt and terminal-result metrics are
available under `rollout/stream/<name>/`, including `harness_error`, `task_error`,
outcome codes, `task_attempt_count`, and `task_result_count`. Each Arena stream uses its
own denominator. `<name>` is the dataset's `arena_stream_name`, falling back to
`stream_id` for rows without a configured name.

Per-Arena-stream `accepted_count`, `rejected_count`, and `group_attempt_count` count
prompt groups consumed while forming the current batch, including failed attempts.
`filter_rejected_count` counts only groups for which `should_accept_fn` returned false;
missing trajectories and workflow/predicate exceptions are rejected but are not filter
rejections. The corresponding `accepted`, `rejected`, and `filter_rejected` metrics are
fractions of all consumed group attempts. Prefetched results remain outside this window
until consumed. These counts also have aggregate `rollout/` counterparts.

After a successful actor update, `ppo_actor/stream/<name>/` reports the same input-count
metrics as the global `ppo_actor/` scope:

| Metric           | Definition                                                                                                             |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `n_groups`       | Input prompt groups, including fully masked groups.                                                                    |
| `n_seqs`         | Tensor rows; a multi-turn logical rollout can contain several rows.                                                    |
| `n_tokens`       | All padded tensor positions, including prompt/context and padding, matching the global denominator.                    |
| `n_valid_tokens` | Nonzero preprocessed `loss_mask` positions, excluding prompt/context, padding, and positions masked before the update. |

Use `n_valid_tokens` to compare training token volume across datasets. Zero-advantage
tokens still count; this does not measure nonzero gradient contributions or additional
filtering inside the loss function. When all inputs have stream provenance, per-stream
sums match the corresponding global counts. Counts sum over DP ranks once per successful
update, without multiplying by Megatron TP/PP/CP replicas or PPO minibatches. Rejected
or pending rollouts do not contribute. These are counts in the current metrics export
window, not lifetime totals. These names replace the earlier `groups/rollouts/tokens`;
logical rollout counts are not interchangeable with `n_seqs`.

### Filtering groups by accuracy

To reject groups with accuracy at or below 20%, as well as all-correct groups, set:

```yaml
should_accept_fn: examples.swe.filter_function.filter_by_accuracy
should_accept_kwargs:
  min_accuracy: 0.2
  max_accuracy: 1.0
  correct_reward_threshold: 0.999
```

This keeps only `0.2 < accuracy < 1.0`: one correct rollout out of five is rejected; two
out of five are kept. Each logical rollout contributes one vote, even when it exports
several turns. Accuracy uses `original_rewards` when present, otherwise `rewards`; a
reward at least `1 - 1e-3` is correct by default. This is a fraction of correct
rollouts, not the mean of fractional rewards. Rows within one logical rollout must agree
on correctness; ambiguous split rewards raise an error.

Both SWE training entrypoints, including the Qwen Arena recipe, forward
`should_accept_kwargs` to the rollout workers in controller and SPMD modes. Override
these YAML values directly or via CLI, for example
`should_accept_kwargs.min_accuracy=0.4 should_accept_kwargs.max_accuracy=0.8`. This
keeps only `0.4 < accuracy < 0.8`; both endpoints are rejected. Invalid bounds fail
during configuration loading. Omit `should_accept_kwargs` to retain the function's
defaults. Options require a non-null `should_accept_fn`.

Bounds are exclusive for acceptance; `min_accuracy=0, max_accuracy=1` keeps only groups
containing both correct and incorrect rollouts. The existing `filter_function` retains
its reward-variation behavior. Rejections from the new function contribute to the
per-stream `filter_rejected_count` described above; `filter_accuracy`,
`rejected_by_low_accuracy`, and `rejected_by_high_accuracy` expose its decisions
globally and per stream.

### Reward components in W&B

The client preserves the result envelope's `sub_scores`. Finite named entries are logged
as `rollout/stream/<stream>/reward_sub_score/<name>`. If the verifier supplies
`raw.reward_display.component_ids`, display labels (including Chinese labels) are
resolved to those stable component IDs. Without that mapping, bounded printable Unicode
names are preserved. Component IDs may contain `/` to describe nested metrics. Invalid
or duplicate names and non-finite values are counted in
`rollout/stream/<stream>/reward_sub_score/invalid_entries`.

The adapter also reads the generic `raw.reward_observation` contract when
`schema_version` is `1`. Component names are defined by the verifier; they are not
restricted to a particular reward formula. Supplied finite numeric fields are logged as:

| Source                           | W&B metric                                                                  |
| -------------------------------- | --------------------------------------------------------------------------- |
| `components.<name>.value`        | `rollout/stream/<stream>/reward_observation/components/<name>/value`        |
| `components.<name>.weight`       | `rollout/stream/<stream>/reward_observation/components/<name>/weight`       |
| `components.<name>.contribution` | `rollout/stream/<stream>/reward_observation/components/<name>/contribution` |
| `components.<name>.share`        | `rollout/stream/<stream>/reward_observation/components/<name>/share`        |
| `diagnostics.<name>`             | `rollout/stream/<stream>/reward_observation/diagnostics/<name>`             |

Grader-specific sub-scores, observations, and breakdowns are recorded only under
`rollout/stream/<stream>/` so unrelated reward formulas are not averaged together.
Global `arena_score` and `training_score` metrics remain available. `null` or missing
measurements are omitted, never replaced with zero or derived from other fields. For
example, a nonlinear component may have a measured `value` but no defined `weight` or
`contribution`. The `share` metric is the mean of the verifier's per-result shares, not
a ratio of batch-mean contribution and batch-mean score. `reward_observation/present`,
`valid`, and `invalid_entries` report observation coverage and malformed telemetry.
Unsupported schemas or invalid entries cannot reject an otherwise valid rollout.

These metrics describe the verifier score before any training reward transform. The
top-level `score` remains the reward source; observations do not change the reward used
by GRPO. Sub-scores are also included in private result audit shards. Both `raw` and
`sub_scores` are independently omitted from audit shards when their encoded size exceeds
`arena_result_dump_max_bytes`; presence, size, and truncation flags remain available for
each field.

For a complete decomposition, the verifier can return a private `raw.reward_breakdown`
object with schema `arena-reward-breakdown/v1`. Arena's existing opaque `raw` field
carries it without a control-plane schema change. Build it after the final aggregation,
before writing `reward_result.json`:

```python
from arena_reward_breakdown import build_fine64_reward_breakdown

# Bundle examples/arena/arena_reward_breakdown.py with the verifier runtime.
# result is the full measured verifier result, not the reduced task API reply.
result.setdefault("raw", {})["reward_breakdown"] = build_fine64_reward_breakdown(result)
```

The helper validates the current fine64 `mean80-min20-v1` measurements. Its tree
contains these operations:

```text
total = 0.9 * rule + 0.1 * vlm
  rule = quality * factor
    quality = 0.8 * mean + 0.2 * minimum
      mean = sum(normalized_part_weight * part_quality)
        part_quality = 0.25 * layout + 0.35 * surface + 0.40 * view
      minimum = min(part_quality); selected_part_ids records all exact ties
    factor = retention * scene_excess
      retention = 1 - 0.15 * anomaly_A - 0.20 * x / (0.20 + x)
      x = max(0, local_E - 0.25)
      scene_excess = 1 / (1 + full_scene_excess_ratio)
  vlm = 0.25 * sum(four majority-voted visual items)
```

Each node has `name`, `operator`, and `value`; aggregation nodes have `children`. Names
are bounded identifiers, unique among siblings. Operations are `weighted_sum`,
`product`, `leaf`, and `terminal`. The top-level object also declares `score_mode`. An
additive child additionally carries:

| Field                    | Meaning                                                      |
| ------------------------ | ------------------------------------------------------------ |
| `value`                  | Measured score of this component                             |
| `weight`                 | Effective coefficient relative to its immediate parent       |
| `declared_weight`        | Original coefficient, or original unnormalized part weight   |
| `contribution_to_parent` | `weight * value`                                             |
| `share_of_parent`        | Contribution divided by the parent score; null if it is zero |

Product children are factors, so they have no additive weight, contribution, or share.
The old `semantic_h` is retained as a sub-score diagnostic; it does not participate in
the current mean80/min20 score. Do not add parent contributions and their descendants
together.

For `RULE_ONLY_FALLBACK`, the effective top-level weights are rule=1 and VLM=0; the
declared weights remain 0.9 and 0.1. VLM `value` is null and `excluded` is true.
`HARD_INVALID` carries a valid terminal zero without invented component zeros;
`RULE_UNSCORABLE` carries a terminal null. The training adapter's model-failure zero
policy remains separate from these verifier outcomes.

The existing stats/W&B pipeline records the tree under these per-stream paths:

```text
rollout/stream/<stream>/reward_breakdown/present
rollout/stream/<stream>/reward_breakdown/valid
rollout/stream/<stream>/reward_breakdown/mode/MIXED_90_10
rollout/stream/<stream>/reward_breakdown/total/score
rollout/stream/<stream>/reward_breakdown/total/rule/weight
rollout/stream/<stream>/reward_breakdown/total/rule/contribution_to_parent
rollout/stream/<stream>/reward_breakdown/total/vlm/share_of_parent_mean
rollout/stream/<stream>/reward_breakdown/total/rule/quality/mean/<part>/surface/score
rollout/stream/<stream>/reward_breakdown/total/rule/quality/mean/<part>/surface/weight
rollout/stream/<stream>/reward_breakdown/total/rule/factor/score
```

Weights and shares use fractions, not percentages. Scalars are averaged over observed
episodes in the consumed-rollout metric window; each component's `computed` and
`share_computed` metrics expose missing measurements and undefined shares.
`share_of_parent_mean` is the mean of episode shares, not the ratio of batch
contribution sums. For aggregate contribution comparisons, compare the contribution and
parent score metrics over the same observations. Do not mix different score modes.
Malformed optional telemetry is omitted and counted with validity metrics; it does not
reject an otherwise valid reward. Missing older breakdowns are reported as `present=0`
and their existing sub-scores still log.

Keep the breakdown private to grading and training. A published verifier needs a new
immutable version to emit it; existing frozen experiments do not gain the field merely
by updating this checkout.

Structured `LLM_CONTEXT_WINDOW_EXCEEDED` agent failures are recognized by code across
producers, including `provider_stream` and `provider_http`, with a matching native
Harness receipt. Local context-budget outcomes additionally validate the legacy details
or current `estimatedTokens / inputLimit / reason` format. For
`whitebox-unified-b-areal`, the training adapter additionally reads
`whitebox-lifecycle.json`: an explicit `BRIDGE_EXECUTION_DEADLINE` with completed
cleanup and no existing terminal receipt or conflicting failure outcome retains valid
interactions with reward zero. External termination, incomplete cleanup, generic process
kills, and missing or invalid receipts remain rejected. Both recovery paths still
require usable interactions and are vetoed by proxy system errors; they do not turn
setup or evaluation failures into zero rewards.

## Per-task reward mappings

For a Stream whose tasks use different original graders, set `reward_mapping_file` in
its Stream entry instead of `expected_reward_ref`:

```yaml
arena_streams:
  - name: whitebox-b
    stream_id: whitebox-b-overfit64-20261013
    harness: whitebox-unified-b-areal@0.1.0
    llm_protocol: chat_completions
    reward_mapping_file: ${oc.env:EXPERIMENT_ROOT}/reward-mapping.json
```

The file must be on persistent storage visible at the same path to the controller and
rollout workers. During preflight or training dataset setup, AReaL creates it if absent:
it resolves each `env:<key>@<version>` using Stream `metadata.per_task_bindings` and
published Env metadata (`source_reward_ref` or `reward_ref`, plus optional
`harness_ref`). Conflicting sources fail before rollout. Each distinct reward and
Harness version must be published, and references must include an exact version.

When Harness bindings are present, they must cover every dataset row. An explicit
`arena_streams[].harness` (or `harness` in a Stream file) takes priority over the task's
pinned Harness. Without that override, the task's pinned Harness takes priority over the
common `arena_harness` fallback. Tasks using their pinned Harness infer the LLM protocol
from it; an explicit Stream Harness uses the Stream's `llm_protocol` when set, otherwise
its protocol is inferred from that Harness. Snapshots without Harness bindings retain
the Stream-level Harness and protocol behavior. Changing the explicit Stream Harness
takes effect without rewriting the snapshot.

Subsequent starts reuse the snapshot, check exact dataset coverage, verify the pinned
versions remain published, and check declared Stream bindings for drift. An invalid or
incomplete existing file is rejected, never regenerated automatically. Keep the same
file when recovering; use a new run file for a changed dataset or to add Harness pins to
an older reward-only snapshot. Each rollout validates its row against the snapshot and
sends the task-specific `reward` and `harness` to Arena. Result audit records contain
`expected_reward_ref` and `expected_harness`; terminal `score` processing is unchanged.
Without `reward_mapping_file`, the existing Stream-default behavior is unchanged.
Harness routing does not certify that a Harness forwards Session Gateway headers
correctly; that still requires Harness-specific validation.

## Port provenance and scope

This port applies selected changes from `swe-dev` commits `da1da65c7`, `1d0fc7ba0`,
`714f733a0`, `586d7cc06`, `84f7bb341`, `ddb7d7f3c`, `2b994c10c`, and `9ecbde97c`. It
preserves main's processor cache, sample identity, and cancellation cleanup. Training
engine APIs, mean-only reward normalization, internal Astra launch scripts, AWEX/Qwen3.8
changes, and PRM/RewardSystem are outside this port.

## Flash V3 Megatron profile

`arena_flash_v3.yaml` and `submit_arena_flash_v3.sh` adapt the model, resource and
sampling settings from `swe-dev@5478d6384`'s `submit_arena_astra_multi_stream.sh`. The
default is eight shared training/inference nodes, 128K context, batch 32, 12 samples per
prompt, 1500 concurrent rollouts and 500 training steps. Generation leaves one token of
context headroom. `N_NODES` selects the following 8-GPU-node profiles; the CPU
controller is additional:

| Nodes | Megatron actor                | SGLang rollout |
| ----- | ----------------------------- | -------------- |
| 2     | `(attn:d1p2t4c2\|ffn:d1p2e8)` | `d4t4p1`       |
| 4     | `(attn:d2p2t4c2\|ffn:d2p2e8)` | `d8t4p1`       |
| 8     | `(attn:d2p2t2c8\|ffn:d4p2e8)` | `d16t4p1`      |
| 16    | `(attn:d4p2t2c8\|ffn:d8p2e8)` | `d32t4p1`      |

Use a checkpoint with architecture `BailingMoeV3ForCausalLM`. The profile uses the
existing `mbridge` bridge, CP-capable KDA, Adam at `3e-6`, FP32 LM head, and AWEX weight
updates. MTP is disabled and virtual pipeline size is one. Supply the common submission
environment above, then set deployment-specific paths:

```bash
export MODEL_PATH="$FLASH_V3_CHECKPOINT"
export ROLLOUT_IMAGE="$FLASH_V3_SGLANG_IMAGE"
export AWEX_ROOT="$FLASH_V3_AWEX_SOURCE"
export FLASH_LINEAR_ATTENTION_ROOT="$FLASH_V3_FLA_SOURCE"
# Optional colon-separated module directories, visible inside worker containers:
export ACTOR_RUNTIME_PYTHONPATH="$FLASH_V3_ACTOR_MODULES"
export ROLLOUT_RUNTIME_PYTHONPATH="$FLASH_V3_ROLLOUT_MODULES"

N_NODES=2 bash examples/arena/submit_arena_flash_v3.sh --print-profile
N_NODES=2 bash examples/arena/submit_arena_flash_v3.sh --check-arena
N_NODES=2 TRAIN_BATCH_SIZE=4 N_SAMPLES=2 TOTAL_TRAIN_STEPS=1 \
  MAX_CONCURRENT_ROLLOUTS=4 bash examples/arena/submit_arena_flash_v3.sh
```

The small trial retains the 128K context. Set `CONTEXT_LENGTH` to change it together
with the default generation and microbatch budgets. Adjust worker/controller time limits
for long runs. This is a resource profile, not a guarantee that the selected checkpoint
and sequence lengths fit available GPU memory.

The default dataset file pins the two source streams, their Harnesses and reward
versions at equal sampling weights. Set `DATASET_CONFIG` to another shared streams YAML
when needed. Submission runs the existing Arena preflight before creating GPU workers;
`--print-profile` neither contacts Arena nor submits a job.

The runtime must supply Ling3 tool/reasoning parsers and Flash V3 inference support. The
current AWEX plugin accepts SGLang `0.5.9` or `0.5.10.post1`; the external AWEX checkout
must register the Flash V3 converter. FLA must support the checkpoint's KDA `safe_gate`
and `lower_bound` arguments. The script does not install dependencies. GPU workers
explicitly disable expandable-segment allocation for AWEX compatibility.

This profile keeps main's outcome-only GRPO: rollout group normalization includes
standard deviation, and incomplete groups are dropped. It does not reproduce `swe-dev`'s
PRM/RewardSystem rewards, mean-only group normalization, minimum-eight partial groups,
or adaptive thinking controls. Chat rendering uses the checkpoint's template defaults
and any Harness request overrides. These differences affect training semantics; the
profile is intended for Arena integration validation, not a claim of full recipe
equivalence.

### Externally scored artifacts

For Harnesses that score an artifact and finish with an empty auxiliary response, set
`econfig.arena_response_validation_policy: artifact_reward` explicitly. This policy
preserves the external episode reward only for successful concat exports with PRM
disabled. Malformed tool calls remain invalid. The default `final_response` policy still
requires usable final text or a tool call.

### Auxiliary model requests

Harnesses can issue model calls such as session-title generation after solving a task.
To keep these calls out of training trajectories, explicitly allowlist their complete
system prompts in the normal training YAML:

```yaml
econfig:
  arena_auxiliary_system_prompts:
    - "Generate a session title."
```

Replace the example with the exact prompt emitted by the Harness. The default empty list
disables exclusion. Chat Completions matches the leading system message; Responses
matches non-empty `instructions` or a leading system message in `input`. Empty
instructions are ignored, and additional non-empty system or developer instructions keep
the request in training. Matching uses the effective request after session defaults are
merged. Calls with tools, including inherited tools, remain in training; an explicit
empty tools list can disable inherited tools. Matched tool-free calls use isolated
interaction and failure state so they cannot replace the task's reward target.

### Multiple Harnesses for one Stream

Multiple `arena_streams` entries may share a `stream_id` to run the same dataset through
different Harnesses. Give every entry a unique `name`; sampling weights, Harness
selection, reward settings, and per-stream metrics use that logical name. Each entry
contributes its own sampling weight even when its Stream ID is shared.

## Rollout failures during training

For v1 single-controller Ray training, `ArenaBackend` coordinates recovery across the
workers of a training workflow using the shared run filesystem. The trainer creates and
removes its coordination directory. When supplying `recovery_directory`, use a separate
writable run directory and manage its lifetime. Local, SPMD, and v2 training do not opt
into this policy. It recovers an outage while the trainer is alive.

The Qwen 27B recipe requests 12 slots with a minimum of 8. With
`drop_incomplete_group: false`, only usable slots contribute to reward normalization. A
model-attributed failure with exportable interactions can contribute a zero; a missing
resource or empty export contributes no reward. With `drop_incomplete_group: true`, one
missing slot rejects the group. The configured dynamic filter still runs after group
admission.

An isolated resource 404 has a three-request budget including the first request. A
transient result read keeps the known task and polls it again while service probes are
healthy. A confirmed outage invalidates the attempt, drains owned sessions, and replays
all slots of the same reserved prompt after recovery. With deterministic sampling, each
replay uses fresh proxy sessions and the same derived seeds for the same task, slot and
request index. The controller suspends the callback deadline during the outage;
successful result reads and slot completions can renew it during replay. An idle healthy
replay still times out. Permission, probe configuration, and unrecoverable cleanup
errors propagate to the trainer. Gateway deployments that mask routing errors as bare
404s must support read-only method discovery on the affected route or expose a readable
reference result.
