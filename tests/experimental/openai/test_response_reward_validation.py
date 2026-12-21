# SPDX-License-Identifier: Apache-2.0

"""Invalid retained responses must not inherit a successful task score."""

import pytest
import torch

from areal.api import ModelResponse
from areal.experimental.openai.cache import InteractionCache
from areal.experimental.openai.finalization import (
    finalize_interactions,
)
from areal.experimental.openai.proxy.server import (
    deserialize_interactions,
    serialize_interactions,
)
from areal.experimental.openai.types import InteractionWithTokenLogpReward


def _interaction(
    name: str,
    *,
    messages: list[dict] | None = None,
    error: str | None = None,
) -> InteractionWithTokenLogpReward:
    messages = messages or [{"role": "user", "content": "task"}]
    return InteractionWithTokenLogpReward(
        _interaction_id=name,
        messages=messages,
        output_message_list=[{"role": "assistant", "content": name}],
        model_response=ModelResponse(
            input_tokens=[1] * (10 * len(messages)),
            output_tokens=[2, 3],
            output_logprobs=[-0.1, -0.2],
            output_versions=[0, 0],
        ),
        chat_template_type="concat",
        metadata={
            "response_parse": {
                "tool_call_parse_failed": error == "invalid_tool_call",
                "has_content": error != "empty_assistant_response",
                "has_tool_calls": False,
            }
        },
    )


def _child(
    name: str,
    parent: InteractionWithTokenLogpReward,
    *,
    error: str | None = None,
) -> InteractionWithTokenLogpReward:
    child = _interaction(
        name,
        messages=parent.messages
        + parent.output_message_list
        + [{"role": "user", "content": "continue"}],
        error=error,
    )
    # Concat inherits action metadata only for an unchanged sampled prefix.
    prefix = parent.model_response.input_tokens + parent.model_response.output_tokens
    child.model_response.input_tokens[: len(prefix)] = prefix
    return child


@pytest.mark.parametrize("reward", [1.0, 0.0, -0.5])
@pytest.mark.parametrize("materialize_first", [False, True])
def test_invalid_final_response_zeroes_full_chain_and_task_metrics(
    reward, materialize_first
):
    """Ship success followed by a broken final response is a zero-score sample."""
    cache = InteractionCache()
    root = _interaction("ship")
    leaf = _child("final", root, error="empty_assistant_response")
    cache["ship"] = root
    cache["final"] = leaf
    cache.set_last_reward(reward)
    leaf.original_reward = reward
    leaf.turn_reward = 0.25
    leaf.token_rewards = torch.tensor([0.1, 0.2])
    before = leaf.to_tensor_dict() if materialize_first else None

    exported = finalize_interactions(cache, style="concat", drop_retry_orphans=True)
    assert list(exported) == ["final"]
    assert leaf.reward == leaf.original_reward == cache.total_reward == 0.0
    assert leaf.metadata["reward_before_response_validation"] == reward
    tensors = leaf.to_tensor_dict()
    for key in ("rewards", "original_rewards"):
        torch.testing.assert_close(tensors[key], torch.tensor([0.0]), rtol=0, atol=0)
    assert tensors["loss_mask"].sum() == 4  # Both turns still train.
    assert leaf.turn_reward == 0.25
    torch.testing.assert_close(
        leaf.token_rewards, torch.tensor([0.1, 0.2]), rtol=0, atol=0
    )
    if before is not None:
        for key in (
            "input_ids",
            "loss_mask",
            "logprobs",
            "token_rewards",
        ):
            torch.testing.assert_close(tensors[key], before[key], rtol=0, atol=0)

    restored = deserialize_interactions(serialize_interactions(exported))["final"]
    assert restored.reward == 0.0
    assert restored.metadata["reward_before_response_validation"] == reward
    torch.testing.assert_close(
        restored.to_tensor_dict()["original_rewards"],
        torch.tensor([0.0]),
        rtol=0,
        atol=0,
    )
    finalize_interactions(cache, style="concat")
    assert leaf.metadata["reward_before_response_validation"] == reward


def test_invalid_response_preserves_cached_reward_rows():
    """Invalidation zeros every physical row and preserves tensor metadata."""
    leaf = _interaction("invalid", error="invalid_tool_call")
    cache = InteractionCache()
    cache["invalid"] = leaf
    cache.set_last_reward(0.75)
    leaf.original_reward = 0.75
    input_ids = torch.tensor([[1, 2, 3], [1, 4, 5]])
    leaf._cache = {
        "input_ids": input_ids,
        "rewards": torch.full((2,), 0.75, dtype=torch.float64),
        "original_rewards": torch.full((2,), 0.75, dtype=torch.float32),
    }

    exported = finalize_interactions(cache, style="concat")

    assert leaf.reward == leaf.original_reward == cache.total_reward == 0.0
    assert leaf.metadata["reward_validation_error"] == "invalid_tool_call"
    tensors = exported["invalid"].to_tensor_dict()
    assert tensors["input_ids"] is input_ids
    for key, dtype in (("rewards", torch.float64), ("original_rewards", torch.float32)):
        torch.testing.assert_close(
            tensors[key], torch.zeros(2, dtype=dtype), rtol=0, atol=0
        )


@pytest.mark.parametrize("dtype", [torch.int64, torch.bool])
def test_fractional_rewards_promote_non_floating_cache_rows(dtype):
    """Integer and boolean caches must represent fractional task rewards."""
    leaf = _interaction("leaf")
    leaf._cache = {
        "rewards": torch.zeros(2, dtype=dtype),
        "original_rewards": torch.zeros(2, dtype=dtype),
    }
    cache = InteractionCache.from_dict({"leaf": leaf})

    cache.set_reward("leaf", 0.75)

    for key in ("rewards", "original_rewards"):
        torch.testing.assert_close(
            leaf.to_tensor_dict()[key],
            torch.full((2,), 0.75, dtype=torch.float32),
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize(
    "template_dtype,expected_dtype",
    [(torch.float64, torch.float64), (torch.int64, torch.float32)],
)
def test_reward_discount_preserves_cached_rows_and_task_scores(
    template_dtype, expected_dtype
):
    """Discounted returns broadcast across rows without changing task scores."""
    start, end = _interaction("start"), _interaction("end")
    start.reward, end.reward = 0.25, 1.0
    scores = torch.tensor([0.25, 0.5], dtype=torch.float64)
    start._cache = {
        "rewards": torch.zeros(2, dtype=template_dtype),
        "original_rewards": scores,
    }
    cache = InteractionCache.from_dict({"start": start, "end": end})

    exported = finalize_interactions(cache, style="individual", reward_discount=0.5)

    tensors = exported["start"].to_tensor_dict()
    torch.testing.assert_close(
        tensors["rewards"], torch.full((2,), 0.75, dtype=expected_dtype), rtol=0, atol=0
    )
    assert tensors["original_rewards"] is scores
    torch.testing.assert_close(
        scores, torch.tensor([0.25, 0.5], dtype=torch.float64), rtol=0, atol=0
    )


@pytest.mark.parametrize("continued", [False, True])
def test_unused_invalid_retry_does_not_zero_successful_trajectory(continued):
    """Remove failed siblings before checking the retained final response."""
    cache = InteractionCache()
    orphan = _interaction("orphan", error="invalid_tool_call")
    retry = _interaction("retry")
    cache["orphan"] = orphan
    cache["retry"] = retry
    if continued:
        leaf = _child("final", retry)
        cache["final"] = leaf
    else:
        leaf = retry
    cache.set_last_reward(1.0)

    exported = finalize_interactions(cache, style="concat", drop_retry_orphans=True)

    assert list(exported) == [leaf.interaction_id]
    assert "orphan" not in cache
    assert leaf.reward == cache.total_reward == 1.0
    assert "reward_validation_error" not in orphan.metadata
