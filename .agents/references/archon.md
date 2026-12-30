# Archon

Start in `areal/experimental/engine/archon_engine.py`. Follow model lookup in
`areal/experimental/models/archon/model_spec.py`. For new architectures use
[add-archon-model](../skills/add-archon-model/SKILL.md).

- **Layout.** Compare the requested parallel strategy with `ArchonParallelDims` in
  `areal/experimental/models/archon/parallel_dims.py`. Trace pipeline splits and the
  selected model's parallelization function. Start with
  `tests/experimental/archon/test_parallel_dims.py`.
- **MoE parity.** Track global expert IDs through local ownership, routing and
  reconstruction in `areal/experimental/models/archon/expert_parallel.py` and
  `areal/experimental/models/archon/moe_weight_converter.py`. Check shared experts
  separately and compare against the model-specific HF parity tests under
  `tests/experimental/archon/`.
- **Checkpoint vs live update.** Trace stored shards in
  `areal/experimental/engine/archon_checkpoint.py`. For rollout inspect
  `areal/experimental/engine/archon_weight_sync.py`, including single-group vs per-stage
  transfers. Verify each stage contributes the intended weights. See
  `tests/experimental/archon/test_weight_sync.py` and
  `tests/experimental/archon/test_async_checkpoint.py`.
