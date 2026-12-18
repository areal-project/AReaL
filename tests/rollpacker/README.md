# RollPacker offline unit tests

These tests cover the RollPacker long-tail batching plugin without requiring a GPU/NPU,
Ray, SGLang/vLLM servers or the full AReaL runtime.

```bash
# from the repository root
python -m pytest tests/rollpacker -v
```

`_bootstrap.py` imports the real AReaL package when its dependencies are installed (CI /
training images). On a minimal host it installs small stub modules for missing optional
dependencies (uvloop, ray, omegaconf, hydra, numba) so the pure-Python scheduling core
(`prompt_stream`, `cancel`, `sampler`, `workflows`, `RollPackerConfig`) can still be
imported and tested. `test_dataloader_resume.py` needs torchdata and
`test_controller_cancel_failure.py` the dependencies of the v1 controller (Flask,
Werkzeug, torchdata); both are skipped without them.

Coverage:

| File                               | Focus                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_prompt_stream.py`            | short/long/tail round state machine (strict-B long rounds at `B` deferred prompts, epoch-boundary fill-up, penultimate speculation cap, last step: the oldest `B` leftover prompts topped up to `B`, never speculative, a surplus stays deferred for a resumed run), replacements leave the speculation of a round unchanged, FIFO deferred queue, reserve/commit/rollback, multi-round transactions, `extend` across epoch restarts, `state_dict` round-trip, dataloader adapter, dataloader state read when the first transaction begins, resume of a checkpoint written without the plugin (the stream takes the restored position with its first round, after `RecoverHandler` set the sampler epoch), configured step limit kept on resume                                 |
| `test_dataloader_resume.py`        | resume and rollback against the real torchdata `StatefulDataLoader` over a shuffled `DistributedSampler` (skipped when torchdata is not installed): building the stream does not start the dataloader, the first round and its replay follow the epoch of the stream, a checkpoint written without the plugin continues in the saved sample order, a checkpoint written inside a step replays it from the epoch the step began in, a rolled-back round that started a new epoch is replayed with the same prompts, epochs restart in order                                                                                                                                                                                                                                      |
| `test_cancel.py`                   | session close fence, contextvar fence propagation, abort retry, quiescence confirm, request cancel fence                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `test_sampler.py`                  | control-plane `sample_packed_round`: first-B acceptance, loser cancellation + quiesce, metrics (`rollpacker/*` numeric export, also checked against AReaL's real stats tracker; replacements of rejected candidates are reported apart from speculative prompts), stream extend, rejection, rollback on error, deferred commit (`commit=False` / `commit_pending`), local vs. remote acceptance filters, long wait slices, stall guard (rejections, candidates that never report a result) and its defaults, rollback when the workflow cannot be built, cancelled-loser count of a rolled-back round, a failing quiesce wait is reported instead of a cleanup timeout, the last step delivers `B` groups from a larger deferred queue without speculation, workflow clone path |
| `test_workflows.py`                | worker-side `PackedWorkflow`: G+E racing, early-stop cancel, zero-staleness version validation, finite-reward validation, missing/malformed reward rejection, rollout-time interaction reward normalization, `PackedAgenticWorkflow` import-path spec, per-candidate context, backend session and processor-cache finalization, agent-like workflows through the OpenAI proxy, inner-workflow contract (group recovery policy, non-prunable and packed inner workflows are refused), `FencedEngine` cancel cleanup, failed loser drained after the group is full                                                                                                                                                                                                                |
| `test_trainer_integration.py`      | `build_packed_workflow_spec` (workflow kinds, v1 RPC serialization, reward-normalization forwarding, argument validation, a packed import path that only the worker can import is refused by the worker); trainer wiring contracts (commit after `compute_advantage`, `train()` rollback guard, v2 controller rejection, rollout flow-control sizing on the engine config copy) read from the module's syntax tree because the trainer needs the full training stack                                                                                                                                                                                                                                                                                                            |
| `test_flow_control.py`             | rollout flow-control sizing against the real `StalenessManager`: `B + E_p` slots per round, data-parallel division, explicit `max_concurrent_rollouts`, `deterministic_sampling` refusal                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `test_engine_abort.py`             | `RemoteInfEngine` per-request abort: the session fence is closed before the abort, only an acknowledged abort retires a fenced request, the abort capability of the backend is detected, a cancelled request aborts the requests it issued, the client request id is mapped to its backend request ids, minted request ids are registered, native requests stay unchanged                                                                                                                                                                                                                                                                                                                                                                                                       |
| `test_worker_cancel_tracker.py`    | v1 `RolloutController` quiescence across workers: polls workers until cancelled tasks are quiescent, resends unacknowledged cancels, retries unreachable workers, times out while a worker still cleans up, ends with the failure the dispatcher records while it polls; the worker-side cancel is sent only after the task's submit RPC settled (waits for it, reports a failed submit to the controller and still sends the cancel, survives a repeated cancellation; the controller call site is checked on the syntax tree)                                                                                                                                                                                                                                                 |
| `test_cancellation_infra.py`       | `AsyncTaskRunner` cancel/cleanup races (async cleanup, cancel grace and redelivery, unknown ids), `BatchTaskDispatcher` pending cancel quota release, cancel between pop and submit, `wait_quiesce` raising the recorded failure, `wait_for_any_task` unknown-id validation, `WorkflowExecutor` cancel during rejected-trajectory cleanup and failing shard cleanup releasing the quota exactly once                                                                                                                                                                                                                                                                                                                                                                            |
| `test_controller_cancel_failure.py | the real `RolloutController` submit path, `BatchTaskDispatcher`, `AsyncTaskRunner`, `WorkerCancelTracker` and `sample_packed_round` against a fake scheduler: a cancelled rollout whose submit RPC loses its worker fails the dispatcher and the round ends with that failure instead of a cleanup timeout, only a lost worker or launcher fails the dispatcher, a healthy rollout cancelled during its submit is cancelled once the submit returned; skipped where the dependencies of the v1 controller (Flask, Werkzeug, torchdata, ...) are not installed                                                                                                                                                                                                                   |
| `test_logging.py`                  | every RollPacker module logs through an AReaL logger, which keeps its handler and INFO level after another module reconfigures logging                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `test_config.py`                   | `RollPackerConfig` defaults/validation and `PPOConfig.rollpacker` wiring                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |

Full suite: `207 passed` on CPU without GPU/NPU/Ray.

## Dual-node reproduction (Atlas 800 A3, 2 nodes x 16 cards)

The unit tests need one machine only. The end-to-end comparison required by the task
(native synchronous RL against RollPacker on 32 NPUs) uses the configs in
`examples/rollpacker/` and does not need this test directory. Run it from a checkout on
a shared filesystem of the two nodes with an AReaL + SGLang/vLLM-Ascend image: start the
Ray cluster (`ray start --head` on the first node, `ray start --address=<head-node-ip>`
on the second), then launch the baseline and the RollPacker run on the head node with
the same seed and topology:

```bash
# Baseline (native synchronous rollout)
python3 examples/rollpacker/gsm8k_rollpacker.py \
  --config examples/rollpacker/gsm8k_grpo_baseline.yaml \
  scheduler.type=ray \
  experiment_name=gsm8k-baseline \
  trial_name=a3-32 \
  rollout.backend=sglang:d16p1t1 actor.backend=fsdp:d16p1t1 \
  cluster.n_nodes=2 cluster.n_gpus_per_node=16

# RollPacker: the same command with gsm8k_grpo_rollpacker.yaml
python3 examples/rollpacker/gsm8k_rollpacker.py \
  --config examples/rollpacker/gsm8k_grpo_rollpacker.yaml \
  scheduler.type=ray \
  experiment_name=gsm8k-rollpacker \
  trial_name=a3-32 \
  rollout.backend=sglang:d16p1t1 actor.backend=fsdp:d16p1t1 \
  cluster.n_nodes=2 cluster.n_gpus_per_node=16
```

The only difference between the two YAML files is `rollpacker.enable`. Compare
`rollpacker/kind_short`, `kind_long`, `kind_tail`, `rollpacker/cancelled_groups`,
`rollpacker/time_to_full_groups_s` and `rollpacker/loser_cleanup_s` with the rollout
throughput and the per-step `train` wall time of the two runs; see
`examples/rollpacker/README.md` for the full command lines and the GPU accounting of the
two backends.
