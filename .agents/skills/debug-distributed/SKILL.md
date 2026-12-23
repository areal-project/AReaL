---
name: debug-distributed
description: Investigate AReaL distributed hangs, wrong reductions, OOMs and launcher or collective failures.
---

# Debug distributed execution

Read `.agents/rules/distributed.md`. Use the
[backend guide](../../references/training-backends.md) for engine-specific issues or the
[launcher checklist](../../references/launcher.md) for startup and cleanup. Record
backend, revision, placement, actual rank-to-device map, world size, group membership
and the first failing rank. Use the failing job's topology. Compare timestamps and
preceding errors on other workers, including workers that exited before the timeout.

- **Hang**. Compare each rank's last completed stage and next collective, group,
  sequence, shape, dtype and source. Include empty batches and exception paths. Look for
  blocked input, reward or RPC work before blaming communication. Inspect only the
  affected, authorized processes. Avoid inserting a barrier or a new collective into
  divergent code.
- **Wrong results**. Check global vs local ranks, SUM vs MEAN, token or sample
  denominators, dtype and DTensor placements. Compare a small deterministic reference
  with the same padding, mask and reduction. Compare replicas only where the layout
  actually replicates values.
- **OOM**. Identify the first failing phase and rank. Compare peak allocated and
  reserved memory around initialization, forward/backward, optimizer, checkpoint and
  weight transfer. Inspect transient gathers, retained tensors, pending batches and
  offload overlap before changing parallelism.
- **Launch**. Compare assigned and visible devices, propagated environment, rendezvous
  settings, shared storage and worker exit status with the actual scheduler allocation.
  Check cleanup and port ownership before a retry.

To reproduce the issue, reduce inputs while retaining the failing group layout. Change
one variable per run. Scope `TORCH_DISTRIBUTED_DEBUG=DETAIL` and `NCCL_DEBUG=INFO` to
the relevant run. Use `CUDA_LAUNCH_BLOCKING=1` only to localize asynchronous CUDA
failures. These settings can change timing.

Report the earliest divergence, competing explanations and the smallest regression test.
Follow the pytest wrapper for required hardware and launch flags.
