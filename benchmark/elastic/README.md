# Elastic autoscaling replay

Run from the repository root with a workload JSON file.

```bash
python3 benchmark/elastic/run_sim.py --method v0 --workload spec.json --output results/v0
python3 benchmark/elastic/run_sim.py --method fixed_initial --workload spec.json --output results/fixed
```

Use `--rollout-capacity-workload {mean,poisson} --parallel-rollout-scale-out` with v0 to
replay uniform or deterministic-Poisson mean-length capacity probes and overlapping
same-shape Rollout scale-out. These options can also be set in `runtime` as
`rollout_capacity_workload: "mean"` (or `"poisson"`) and
`parallel_rollout_scale_out: true`.

## Workload and metrics

An episode can specify `input_tokens` and `output_tokens` for one call, or `turns` for a
multi-turn task. Each nonfinal turn includes the tool wait after that call, using
`tool_seconds: 0` for an immediate next call. Omit `tool_seconds` on the last turn.

```json
{
  "episode_id": "example",
  "available_at": 0,
  "turns": [
    {"input_tokens": 128, "output_tokens": 64, "tool_seconds": 2},
    {"input_tokens": 240, "output_tokens": 32}
  ]
}
```

Rollout routes each call separately. Actor collects one trajectory after the last turn
completes, using the oldest call version for staleness checks. PPO batch size counts
these trajectories. Whole-task SLO requires every call to meet both thresholds. The
replay also reports call-level SLO and counts the output tokens of passing calls.

## Planner and admission

Both runs use the workload's initial Actor and Rollout layouts. Set `cluster.pool_mode`
to `on_demand` to grow the simulated pool by whole nodes when a transition needs
additional slots. GPU hours include all occupied slots during overlap. Live deployments
use the devices allocated to the trainer.

- **Trigger.** The default polling interval is 10 seconds. Completed calls supply paired
  input and output lengths. A higher mean generated prefix length on in-flight calls
  raises the estimate. Two stable 30-second windows can trigger bidirectional Rollout
  sizing. Both must rise at least 15% or drop at least 20% against the Rollout reference
  and agree within 5%. A drop in output length requires completed samples in both
  windows. When this check misses, two consecutive 10-second windows at least 15% above
  the reference can trigger scale-out on rate, input length or output length. The
  short-window reference advances when the requested replica count is active. The
  regular input-length and Actor trigger uses the 15% stable-change test.
- **Planner.** Homogeneous sizing keeps Rollout TP/PP and Actor TP/PP/CP. Starting at
  the current replica count, double or halve to bracket the boundary, then bisect. Each
  candidate routes one arrival stream across the entire group at the observed rate with
  0% headroom. The default probe repeats observed arrival offsets and call lengths. The
  mean probe uses uniform arrivals and recent mean prompt and output lengths; the
  poisson probe uses deterministic-seed Poisson arrivals with recent mean lengths and a
  99% pass threshold over the 4C evaluation cohort. With a probe budget of C, discard
  the first C completions and evaluate the next 4C against TTFT and TPOT. Actor selects
  the smallest DP whose estimated PPO throughput meets the task arrival rate.
  Heterogeneous layout search is disabled by default.
- **Admission.** `runtime.rollout_concurrency_mode` defaults to `shared`, with
  `batch_size × max_staleness` active sessions across all replicas (retained across tool
  waits until the final turn completes). In `per_replica` each replica admits up to
  `runtime.max_batch_sequences` calls, independently of PPO batch size. The probe budget
  C is the shared session limit in `shared`, or `max_batch_sequences × max_staleness` in
  `per_replica`. Live SGLang uses `elastic.rollout_concurrency_mode` for admission.
- **Cutover.** During scale-out, a new Rollout replica receives weights from an active
  replica and enters routing when ready. Requests already running on the source finish
  there. During scale-in, unfinished requests from retired replicas resume with
  re-prefill. A replacement Actor prepares alongside the old Actor and takes over at a
  PPO step boundary with model and optimizer state. Completed trajectories stay in the
  training buffer until consumed or until their policy version falls more than
  `max_staleness` behind the Actor. With parallel scale-out enabled, the replay can add
  homogeneous Rollout replicas during an Actor-only DP change. Activation waits for the
  donor's published version.

The output includes summary metrics, per-episode records and the deployment timeline.
Search latency advances the simulation clock while the previous layout continues to
serve and train.

## Retained Actor workers

Run the Megatron benchmark on one node with eight visible GPUs and a dense BF16
checkpoint supported by Megatron-Bridge.

```bash
python -m benchmark.elastic.run_actor_resize --model "$MODEL_PATH" --output results/actor-resize
```

The benchmark loads a `DP2×TP2` Actor, then starts four additional workers on demand. It
preserves the original model objects and TP groups, creates the expanded DP groups, and
copies weights into the joining workers. Both directions repartition the distributed
Adam state over NCCL. Scale-in retains the original four workers and releases the four
added workers. Joining workers reuse compilation artifacts created by the source group.

`result.json` records launch and switch timings, bytes sent and copied locally, and the
duration of each first update after resizing. Per-rank receipts record optimizer
progress. The benchmark uses synthetic gradients with native Megatron optimizer
collectives. Its two bootstrap process groups stay separate. Online PPO, AWEX
publication, and checkpoint save/restore require integration with the online training
service's global ranks.

## Plotting

The plotting script uses Matplotlib and Pillow to render the Autoscaling dashboard from
the workload and replay receipts. Repeat `--run` to place panels side by side.

```bash
python3 benchmark/elastic/plot_timeline.py --run spec.json results/v0 --output timeline.png
```

To reproduce a panel set in manifest order, use `--directory` with an experiment that
has a `trace_labels` mapping in `manifest.json`, one `<trace>.json` per trace, and
matching `results/<trace>/v0/` receipts.

```bash
python3 benchmark/elastic/plot_timeline.py --directory experiment --output timelines-v0.png
```

## Live Rollout

On live SGLang 0.5.20 CUDA workers, compatible homogeneous replicas share a Guard-owned
CPU frontend. Each replica keeps its own HTTP address, scheduler channels, pending
requests, and AWEX endpoint. Removing a replica releases its GPUs and frontend session.
The last removal also releases the CPU service. Set `AREAL_SHARED_FRONTEND=0` in the
Rollout worker environment to use standalone SGLang frontends. The shared backend serves
the native AReaL generation, health, cache, pause/resume, memory and AWEX endpoints.

Elastic workers use the shared job directory for compiler and driver caches. Compatible
new replicas warm up eagerly, receive weights, pass a generation probe and then capture
prefill and decode CUDA graphs as each bucket is used. For a stage-local TP group in a
pipelined replica, the worker can start its TP communicator while initializing the
scheduler. Workers start at scale-out time. The simulated startup duration is a model
parameter.
