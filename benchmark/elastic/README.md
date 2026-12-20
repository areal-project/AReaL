# Legato CPU replay

Run the simulator from the repository root. The replay uses measured cost models and
does not start GPU workers. Use a different output directory for each run.

```bash
python benchmark/elastic/run_sim.py --workload workload.json --output outputs/balanced \
    --routing balanced --serving S3 --training slo-driven
```

Supply the three axes together, or use `--fixed-initial` alone for a fixed layout.

| Option       | Choices and behavior                                                                                                                                |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--routing`  | `balanced` or `concentrated`. Concentrated routing requires S3.                                                                                     |
| `--serving`  | S2 uses a calibrated output token rate. S3 probes capacity for the observed workload.                                                               |
| `--training` | T2 keeps the Actor resident. T3 releases it between batches. `slo-driven` considers admission headroom and the time to complete the current update. |
| `--arrival`  | Use external episode arrivals for T2 or T3 sizing with the original trigger.                                                                        |
| `--resident` | Keep a positive Actor size while idle with `slo-driven`. DP can still change.                                                                       |

The eight baseline configurations use balanced routing, S2 or S3, T2 or T3, and each
choice of arrival signal. The other three use S3 with SLO-driven training, comparing
balanced resident, balanced elastic and concentrated elastic operation.

Pass a workload JSON or a directory containing `spec.json`. S2 reads `s2_capacity.json`
from the workload directory unless `--tps-output-capacity` is given. Multi-turn
workloads can supply a matching `<stem>.history.jsonl` for prefix reuse. For uncapped
replay set the workload's `cluster.pool_mode` to `on_demand` and omit `--gpu-limit`. A
positive limit caps the joint pool. Use `--no-cython` to run without compiled kernels.

Check `selection.json` for the axes and ablation flags. The original method keys in
`comparison.json` do not distinguish the two flags. The replay records metrics in
`result.json`, planner actions in `control.json`, layout changes in `timeline.json`, and
episodes in `episodes.jsonl.gz`. Axis-based runs also write `scale_in.json` with
admission times and rollout drain events.
