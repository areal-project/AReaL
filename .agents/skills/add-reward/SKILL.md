---
name: add-reward
description: Add and test a reward function for AReaL workflows, including the dataset fields and async call boundary.
---

# Add a reward function

- Inspect the caller and dataset together. For RLVR read `_compute_rewards` in
  `areal/workflow/rlvr.py` and `areal/reward/gsm8k.py`. The first four positional
  arguments are decoded prompt, decoded completion, prompt IDs and completion IDs.
  Remaining task data arrives as keywords. Check the actual answer field and type.
- Implement a module-level `<name>_reward_fn` in `areal/reward/<name>.py`. Return a
  finite float per sample. Specify scoring for empty, malformed and ambiguous responses.
  Distinguish an invalid answer from an infrastructure failure.
- Pass a callable or dotted path as `reward_fn` where supported. See
  `examples/math/gsm8k_score_centering.py`. Only for a package-level export, add the
  name to `__all__` and `_LAZY_IMPORTS` in `areal/reward/__init__.py`.
- RLVR already wraps synchronous functions in `areal.api.reward_api.AsyncRewardWrapper`.
  Keep the function and arguments picklable for the process pool. Check timeout, retries
  and side effects before integrating a remote evaluator.
- Cover correct, incorrect, empty and malformed completions and extra task fields.
  Exercise the actual positional calling convention and dotted import. See
  `tests/test_clevr_reward.py` and `tests/test_async_reward_wrapper.py`.
