# Elastic autoscaling replay

Run from the repository root with a workload JSON file.

```bash
python3 benchmark/elastic/run_sim.py --method v0 --workload spec.json --output results/v0
python3 benchmark/elastic/run_sim.py --method fixed_initial --workload spec.json --output results/fixed
```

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
  the reference can trigger scale-out on rate or output length. The short-window
  reference advances when the requested replica count is active. The regular
  input-length and Actor trigger uses the 15% stable-change test.
- **Planner.** Homogeneous sizing keeps Rollout TP/PP and Actor TP/PP/CP. Starting at
  the current replica count, double or halve to bracket the boundary, then bisect. Each
  candidate routes one arrival stream across the entire group at the observed rate with
  0% headroom. For `C = batch_size × max_staleness > 0`, discard the first C completions
  and require all of the next 4C to satisfy both TTFT and TPOT. Actor selects the
  smallest DP whose estimated PPO batch throughput meets demand. Single-turn experiments
  use the task arrival rate. Heterogeneous layout search is disabled by default.
- **Admission.** `runtime.rollout_concurrency_mode` defaults to `shared`, with C calls
  across all replicas. `per_replica` gives each replica up to `batch_size` calls. Both
  the planner probe and the service replay use the selected mode. For live SGLang use
  `elastic.rollout_concurrency_mode` with the same values.
- **Cutover.** During scale-out, a new Rollout replica receives weights from an active
  replica and enters routing when ready. Requests already running on the source finish
  there. During scale-in, unfinished requests from retired replicas resume with
  re-prefill. A replacement Actor prepares alongside the old Actor and takes over at a
  PPO step boundary with model and optimizer state. Completed trajectories stay in the
  training buffer until consumed or until their policy version falls more than
  `max_staleness` behind the Actor.

The output includes summary metrics, per-episode records and the deployment timeline.
Search latency advances the simulation clock while the previous layout continues to
serve and train.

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
