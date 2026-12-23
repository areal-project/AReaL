---
name: add-workflow
description: Implement or extend an AReaL rollout workflow, including trajectory export and trainer wiring.
---

# Add a rollout workflow

1. Identify the entry script and its consumer. For an OpenAI-style agent start with
   `examples/math/gsm8k_rl.py` and `areal/workflow/openai/math_agent.py`. For V1 tensor
   workflows read `areal/api/workflow_api.py` and the closest implementation in
   `areal/workflow/`. For V2 services follow the existing protocol and tests under
   `areal/v2/agent_service/` and `tests/v2/agent_service/`.
1. For `RolloutWorkflow.arun_episode`, follow `RLVRWorkflow` in `areal/workflow/rlvr.py`
   for chat formatting, request construction, `await engine.agenerate(req)` and
   non-blocking reward evaluation. Handle rejection (`None`) separately from an accepted
   trajectory with zero reward. Use async file I/O for optional dumps.
1. Return the tensor or interaction format expected by the caller. For tensor
   trajectories, concatenate prompt and completion in `input_ids`. Align
   `attention_mask`, `loss_mask`, `logprobs`, `versions` and applicable `turn_ids` with
   the same positions. Mask prompt tokens out of the loss. Preserve generated logprobs
   and versions, including across turns. Use a leading batch dimension even for one row,
   with per-row `rewards` and `is_truncated` when known.
1. A V1 episode is one logical rollout even if exported as multiple rows. With reward
   normalization and differing row rewards provide one finite `rollout_reward` reference
   per rollout. Follow the API's rules for interaction exports. Preserve any enabled R3
   or score-centering metadata.
1. Pass the dotted workflow path and constructor arguments as in
   `examples/math/gsm8k_score_centering.py`. Check evaluation too. Only for a public
   package export, update both `__all__` and `_LAZY_IMPORTS` in
   `areal/workflow/__init__.py`.
1. Test with a deterministic fake response. Check exact token order, mask boundaries,
   version alignment, reward shapes, length stops and rejection. For grouped outputs see
   `tests/test_grouped_rollout_workflow.py` and `tests/test_logical_rollout_groups.py`.
