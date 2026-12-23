---
name: add-algorithm
description: Extend AReaL PPO advantage stages or actor loss terms and verify masking, reduction and gradients.
---

# Extend an actor algorithm

First express the requested change as a small numerical example. Identify its inputs,
gradient path, token support, denominator and expected effect on the actor. Check
whether an existing configuration or importable callable covers it.

- **Advantage**. Read `docs/en/customization/advantage.md` and
  `areal/trainer/ppo/advantage.py`. Choose the narrowest matching stage in
  `actor.advantage`. Preserve the surrounding reward transforms, truncation, bootstrap
  and normalization order. For a full replacement inspect `validate_advantage_result`
  and all downstream consumers.
- **Actor objective**. Read `docs/en/customization/actor_losses.md`, `areal/api/loss.py`
  and `areal/trainer/ppo/loss.py`. A nonempty `actor.losses` replaces the implicit
  objective. Include the policy term if required. For custom token losses keep inputs
  read-only, accept the runtime keyword arguments and return a differentiable floating
  tensor with the same shape and device as the mask. Keep supported values finite. Leave
  reduction to the framework. Check both packed and padded layouts. Check the
  tree-packed reduction limits in `docs/en/customization/actor_losses.md` before
  choosing a reduction.
- **Validation**. Preserve the default recipe. Test the hand-computed result, masked
  positions, unequal lengths and empty support. Check gradients when applicable and
  compare split vs unsplit batches under the selected reduction. Start with
  `tests/test_advantage_algorithms.py`, `tests/test_actor_loss_plugins.py` or
  `tests/test_named_loss_contract.py`. Document any required backend features and
  distinguish local checks from multi-rank validation.
