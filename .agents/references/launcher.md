# Launch and placement

Trace process startup in `areal/infra/launcher/` and worker allocation and cleanup in
`areal/infra/scheduler/`. Inspect the selected local, Ray or Slurm implementation and
the actual job's `ClusterSpecConfig` and `SchedulerConfig`.

- **Startup.** Follow `get_env_vars` and `get_thread_env_vars` in
  `areal/infra/utils/launcher.py`. Compare the allocation with worker-visible devices
  and local ranks. Check name resolution, port ownership and visibility of shared paths
  from each node. Avoid logging raw environment values.
- **Local.** Verify which process owns each device, socket and child process. Check
  startup failure and cleanup in `tests/test_local_scheduler.py`.
- **Ray.** Distinguish cluster bootstrap from placement group allocation and worker
  startup. Check pending bundles and whether child processes are reaped on launcher
  exit. See `tests/test_ray_bootstrap.py`, `tests/test_ray_launcher.py` and
  `tests/test_ray_scheduler.py`.
- **Slurm.** Compare requested resources with the generated job specification, assigned
  hosts and task ranks. Follow cancellation through scheduler cleanup. See
  `tests/test_slurm_scheduler.py`.
- **Inference.** Check the active server wrapper under `areal/infra/launcher/`, address
  publication and readiness. If workers started but stopped making progress, follow
  [debug-distributed](../skills/debug-distributed/SKILL.md).
