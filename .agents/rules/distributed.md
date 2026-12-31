---
paths:
  - "areal/engine/**"
  - "areal/models/**"
  - "areal/experimental/**"
  - "areal/v2/**"
  - "areal/infra/**"
---

# Distributed execution

- Create process groups in the initialization lifecycle, never at import time. Pass
  groups explicitly. Use `dist.get_rank(group)` for a group-relative rank and check
  whether a collective expects a global or group-relative source. Specify the broadcast
  source. Clean up owned groups in a coordinated shutdown path.
- Match collective order, membership, shapes, dtypes and devices across participants,
  including empty batches, retries and early exits. Check SUM vs MEAN and which ranks
  contribute to the denominator.
- Use a barrier when a protocol requires all ranks in a group to finish a phase before
  any rank proceeds, for example before resuming generation after a weight update.
  Preserve that ordering when replacing or removing a barrier. Avoid adding barriers to
  mask races and remove temporary debugging barriers.
- Use the active backend's mesh definitions. For Archon inspect
  `areal/experimental/models/archon/parallel_dims.py`. Validate DTensor placements,
  sharding, replication and any full-parameter materialization.
- Follow updates from `WeightUpdateMeta` in `areal/api/io_struct.py` for V1 or
  `areal/v2/weight_update/` for V2 through the consumer. Check version publication,
  in-flight requests, partial failure, retry and resume. A worker must not serve a
  partially installed version.
- For hangs compare the last completed operation on each rank before adding probes. See
  the `debug-distributed` skill for targeted diagnostics.
