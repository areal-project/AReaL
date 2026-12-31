# Training backend guide

Resolve the active backend from the recipe and entry point. Follow its
`TrainEngineConfig` in `areal/api/cli_args.py` and parallel strategy in
`areal/api/alloc_mode.py`. Read the [distributed rules](../rules/distributed.md) and the
page for each affected backend.

| Backend                 | Start with                                                          |
| ----------------------- | ------------------------------------------------------------------- |
| [FSDP2](fsdp.md)        | DTensor placement, Ulysses, sharded checkpoints                     |
| [Megatron](megatron.md) | Pipeline stages, loss scaling, bridge and registry exports          |
| [Archon](archon.md)     | Model specs, expert and pipeline parallelism, MoE weight conversion |

## Trace a shared change

- Follow the actual engine subclass from construction through `create_process_group` and
  `initialize`. Keep training state and rollout requests separate. For example,
  `areal/workflow/rlvr.py` receives an inference engine at episode time.
- For loss changes, follow the mask and reduction from
  `areal/trainer/ppo/loss_reduction.py` into each backend's microbatch and gradient
  handling. Compare a single batch with unequal splits, padding and empty support. See
  `tests/test_named_loss_engines.py` and the
  [algorithm audit](../experts/algorithm-expert.md).
- For resume or weight updates, trace one parameter through restore, conversion,
  transfer and the first response served with the new version. Distinguish checkpoint
  publication from rollout readiness. For V2 inspect `areal/v2/weight_update/`.
- If a worker never enters the expected group, check [launch and placement](launcher.md)
  before investigating collectives. Inspect the pytest wrapper and fixtures for the
  required hardware before running a case.
