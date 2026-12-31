# FSDP2

Start in `areal/engine/fsdp_engine.py`. Check which subclass the trainer selects and
which ranks own the data, parameters and gradients.

- **Sharding or OOM.** Trace `ParallelHelper` and `parallelize_model` in
  `areal/engine/fsdp_utils/parallel.py`. Compare local vs global shapes and placements
  before and after TP and FSDP wrapping. Identify where full tensors are materialized
  and when they are released.
- **Sequence parallelism.** Follow `_prepare_mb_list` and
  `areal/models/fsdp/ulysses.py`. Check padding, token order and position IDs through
  split and gather. Compare against `tests/test_fsdp_ulysses_train_batch.py`.
- **Optimization and restore.** Inspect gradient handling in
  `areal/engine/fsdp_utils/grad.py` and `DCPState` in
  `areal/engine/fsdp_utils/checkpoint.py`. Check the next optimizer step after restore,
  including its learning rate. See `tests/test_fsdp_dcp.py` and
  `tests/test_fsdp_scheduler_checkpoint.py`.
- **Stale rollout weights.** Follow `update_weights` through the selected disk or
  distributed path. Check pending transfers and CPU group synchronization before
  generation resumes. See `tests/test_fsdp_engine_nccl.py`.
