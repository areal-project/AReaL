# RollPacker examples

## Configs and entrypoint

| File                         | Description                                                                                  |
| ---------------------------- | -------------------------------------------------------------------------------------------- |
| `gsm8k_rollpacker.py`        | GSM8K RLVR training script; behavior is controlled entirely by the YAML `rollpacker` section |
| `gsm8k_grpo_rollpacker.yaml` | GSM8K GRPO with RollPacker enabled (`extra_prompts: 2`, `extra_samples: 1`)                  |
| `gsm8k_grpo_baseline.yaml`   | Same settings with `rollpacker.enable: false` (native synchronous rollout)                   |

## Offline verification (CPU laptop / CI, no GPU/Ray)

```bash
cd <repo-root>
python -m pytest tests/rollpacker -v
```

Expected: `207 passed` (see `tests/rollpacker/README.md` for coverage).

## Launch

`gsm8k_rollpacker.py` is a regular single-controller AReaL training script and
RollPacker is switched on by the YAML `rollpacker` section only, so both configs are
launched with the standard command of the AReaL quickstart. The two YAML files differ in
the `rollpacker` section only; run them with the same seed for the A/B comparison. On
one 8-GPU node (`rollout.backend: sglang:d4p1t1`, `actor.backend: fsdp:d4p1t1`):

```bash
# RollPacker enabled (rollpacker.enable: true)
python3 examples/rollpacker/gsm8k_rollpacker.py \
  --config examples/rollpacker/gsm8k_grpo_rollpacker.yaml \
  scheduler.type=local \
  experiment_name=gsm8k-rollpacker \
  trial_name=rollpacker

# Baseline (same seed, only rollpacker.enable differs)
python3 examples/rollpacker/gsm8k_rollpacker.py \
  --config examples/rollpacker/gsm8k_grpo_baseline.yaml \
  scheduler.type=local \
  experiment_name=gsm8k-baseline \
  trial_name=baseline
```

The legacy multi-controller launchers of the quickstart
(`python3 -m areal.infra.launcher.local` and its Ray / Slurm variants) run the same
script; RollPacker supports both rollout shapes (see `docs/rollpacker.md`).

With `rollpacker.enable: true` the trainer also relaxes the rollout flow control of the
training rollout so that all `batch_size + extra_prompts` prompts of a round run at the
same time: the per-version staleness quota is switched off on the engine's copy of
`config.rollout` and `max_concurrent_rollouts` is raised to
`(batch_size + extra_prompts) * data_parallel_size` when it is smaller (a warning is
logged). `config.rollout` itself is not modified, and `rollout.deterministic_sampling`
cannot be combined with RollPacker.

## Atlas 800 A3 dual-node 32-card reproduction

The task book asks for a performance comparison on an Atlas 800 A3 cluster (2 nodes x 16
cards = 32 NPUs) between native synchronous RL and RollPacker. The code does not depend
on hardware and the configs above are model/dataset scale agnostic. Start a Ray cluster
as described in the AReaL installation guide (`ray start --head` on the first node,
`ray start --address=<head-node-ip>` on the second), then launch both runs on the head
node with the same seed. The GPUs of `rollout.backend` and `actor.backend` must add up
to `cluster.n_nodes * cluster.n_gpus_per_node` and each must be a multiple of
`cluster.n_gpus_per_node`; the commands below give one node to generation and one node
to training:

```bash
# RollPacker: 16 NPUs for rollout + 16 NPUs for training on 2 nodes x 16 NPUs.
python3 examples/rollpacker/gsm8k_rollpacker.py \
  --config examples/rollpacker/gsm8k_grpo_rollpacker.yaml \
  scheduler.type=ray \
  experiment_name=gsm8k-rollpacker \
  trial_name=a3-32 \
  rollout.backend=sglang:d16p1t1 actor.backend=fsdp:d16p1t1 \
  cluster.n_nodes=2 cluster.n_gpus_per_node=16

# Baseline: the same command with the baseline config and another experiment name.
python3 examples/rollpacker/gsm8k_rollpacker.py \
  --config examples/rollpacker/gsm8k_grpo_baseline.yaml \
  scheduler.type=ray \
  experiment_name=gsm8k-baseline \
  trial_name=a3-32 \
  rollout.backend=sglang:d16p1t1 actor.backend=fsdp:d16p1t1 \
  cluster.n_nodes=2 cluster.n_gpus_per_node=16
```

Compare `rollpacker/kind_short` / `kind_long` / `kind_tail` (one 0/1 counter per round
kind), `rollpacker/cancelled_groups`, `rollpacker/time_to_full_groups_s`,
`rollpacker/loser_cleanup_s`, `rollpacker/deferred_after_commit` and the trainer's
per-step `train` wall time between the two runs. Note: this repository's
development/test host did not have access to an A3 32-card cluster, so end-to-end A3
numbers were not measured here; offline unit tests and the 2x910B2 queue-limited smoke
are the verification performed (see the task's self-test report).
