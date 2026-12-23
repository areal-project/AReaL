---
name: debug-training
description: Diagnose diverging PPO losses, flat rewards, zero advantages or suspicious training metrics in AReaL.
---

# Find the first incorrect training value

1. Pin the failing step, revision, effective recipe and last good checkpoint. Compare
   equivalent evaluation settings and sample populations. Inspect existing metrics
   before adding probes. Redact task inputs and credentials.
1. Trace a small batch through `areal/trainer/ppo/actor.py`. Use
   `.agents/experts/algorithm-expert.md` for the active estimator and loss. Compare
   accepted logical rollouts, exported rows and valid response tokens separately. Use
   `debug-rollout` if samples or versions already disagree at collection.
1. For flat rewards check decoded completions, label fields, stop reasons, reward
   timeouts and clipping. For zero advantages compare raw and normalized values, group
   size, within-group variance, truncation and padding. Singleton group centering can
   erase the reward signal.
1. For unstable ratios or loss compare the exact token positions and policy versions of
   rollout, recomputed and current logprobs. Check clipping, masks and the active loss
   reduction. Compare numerators and denominators across ranks before averaging. Trace
   the reported metric through `areal/trainer/ppo/stats.py` and
   `areal/utils/stats_tracker.py`.
1. Report the earliest mismatch and a minimal regression case. Change one variable at a
   time. Distinguish a reproduced implementation bug from an untested tuning hypothesis.
