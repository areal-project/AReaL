"""Small CPU-only tests for process rewards on interaction token spans."""

from __future__ import annotations

import pytest
import torch

from areal.api import ModelResponse
from areal.experimental.openai.cache import InteractionCache
from areal.experimental.openai.types import InteractionWithTokenLogpReward


def _interaction(
    interaction_id: str,
    input_tokens: list[int],
    output_tokens: list[int],
    *,
    parent: InteractionWithTokenLogpReward | None = None,
):
    response = ModelResponse(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        output_logprobs=[0.0] * len(output_tokens),
        output_versions=[0] * len(output_tokens),
    )
    interaction = InteractionWithTokenLogpReward(
        model_response=response,
        chat_template_type="concat",
        parent=parent,
        messages=[{"role": "user", "content": "x"}],
        output_message_list=[{"role": "assistant", "content": "y"}],
    )
    interaction._interaction_id = interaction_id
    return interaction


def test_concat_stitches_each_turn_reward_into_its_output_span():
    parent = _interaction("parent", [1, 2], [3, 4])
    parent.token_rewards = torch.tensor([0.5, 0.0])
    leaf = _interaction("leaf", [1, 2, 3, 4, 5], [6, 7], parent=parent)
    leaf.token_rewards = torch.tensor([0.0, -1.0])

    actual = leaf.to_tensor_dict()["token_rewards"].squeeze(0)

    torch.testing.assert_close(
        actual,
        torch.tensor([0.0, 0.0, 0.5, 0.0, 0.0, 0.0, -1.0]),
        rtol=0.0,
        atol=0.0,
    )


def test_no_process_signal_preserves_original_tensor_schema():
    parent = _interaction("parent", [1, 2], [3])
    leaf = _interaction("leaf", [1, 2, 3, 4], [5], parent=parent)

    assert "token_rewards" not in leaf.to_tensor_dict()


def test_cache_accumulates_float32_detached_rewards_and_invalidates_tensor_cache():
    interaction = _interaction("turn", [1, 2], [3, 4])
    cache = InteractionCache.from_dict({"turn": interaction})
    first = interaction.to_tensor_dict()

    cache.add_token_rewards(
        "turn", torch.tensor([0.5, -0.5], dtype=torch.float64, requires_grad=True)
    )
    cache.add_token_rewards("turn", torch.tensor([0.25, 0.25]))

    assert interaction.token_rewards is not None
    assert interaction.token_rewards.dtype == torch.float32
    assert interaction.token_rewards.requires_grad is False
    assert interaction.to_tensor_dict() is not first
    torch.testing.assert_close(
        interaction.token_rewards,
        torch.tensor([0.75, -0.25]),
        rtol=0.0,
        atol=0.0,
    )


def test_parent_reward_update_invalidates_cached_descendant_tensorization():
    """A cached leaf must rebuild after an ancestor receives process rewards."""
    parent = _interaction("parent", [1, 2], [3, 4])
    leaf = _interaction("leaf", [1, 2, 3, 4, 5], [6], parent=parent)
    cache = InteractionCache.from_dict({"parent": parent, "leaf": leaf})
    first = leaf.to_tensor_dict()

    cache.add_token_rewards("parent", torch.tensor([0.25, -0.5]))
    second = leaf.to_tensor_dict()

    assert second is not first
    torch.testing.assert_close(
        second["token_rewards"].squeeze(0),
        torch.tensor([0.0, 0.0, 0.25, -0.5, 0.0, 0.0]),
        rtol=0.0,
        atol=0.0,
    )


def test_clone_chain_returns_root_first_isolated_cache():
    """Branch cloning must preserve chronology without sharing mutable rewards."""
    root = _interaction("root", [1], [2])
    middle = _interaction("middle", [1, 2, 3], [4], parent=root)
    leaf = _interaction("leaf", [1, 2, 3, 4, 5], [6], parent=middle)
    root.token_rewards = torch.tensor([0.5])
    root.to_tensor_dict()
    leaf.to_tensor_dict()

    cache, cloned_leaf = InteractionCache.clone_chain(leaf, session_id="session")

    assert list(cache) == ["root", "middle", "leaf"]
    assert cloned_leaf is cache["leaf"]
    assert cloned_leaf is not leaf
    assert cloned_leaf.parent is cache["middle"]
    assert cache["middle"].parent is cache["root"]
    assert cache["root"] is not root
    assert all(interaction._cache is None for interaction in cache.values())
    assert cache["root"].token_rewards is not root.token_rewards
    cache["root"].messages[0]["content"] = "changed"
    assert root.messages[0]["content"] == "x"

    cache.add_token_rewards("root", torch.tensor([0.5]))
    torch.testing.assert_close(
        cache["root"].token_rewards,
        torch.tensor([1.0]),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        root.token_rewards,
        torch.tensor([0.5]),
        rtol=0.0,
        atol=0.0,
    )


def test_tensorization_rejects_wrong_output_shape():
    interaction = _interaction("turn", [1, 2], [3, 4])
    interaction.token_rewards = torch.tensor([1.0])

    with pytest.raises(ValueError, match="token_rewards must be shape"):
        interaction.to_tensor_dict()


def test_v1_export_filters_incomplete_interaction():
    complete = _interaction("complete", [1], [2])
    incomplete = InteractionWithTokenLogpReward(
        model_response=ModelResponse(input_tokens=[1], output_tokens=[3]),
        chat_template_type="concat",
        messages=[{"role": "user", "content": "still running"}],
        output_message_list=None,
    )
    cache = InteractionCache.from_dict(
        {"complete": complete, "in-flight-key": incomplete}
    )

    exported = cache.export_interactions(style="concat")

    assert list(exported) == ["complete"]


@pytest.mark.parametrize("parent_reward,child_reward", [(None, 0.5), (0.25, None)])
def test_concat_with_one_rewarded_turn_zero_fills_other_spans(
    parent_reward, child_reward
):
    """Sparse turn rewards retain their token positions in the full chain."""
    parent = _interaction("parent", [1], [2])
    leaf = _interaction("leaf", [1, 2, 3], [4], parent=parent)
    if parent_reward is not None:
        parent.token_rewards = torch.tensor([parent_reward])
    if child_reward is not None:
        leaf.token_rewards = torch.tensor([child_reward], requires_grad=True)

    result = leaf.to_tensor_dict()["token_rewards"]

    assert not result.requires_grad
    torch.testing.assert_close(
        result,
        torch.tensor([[0.0, parent_reward or 0.0, 0.0, child_reward or 0.0]]),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("child_prompt", [[1, 2], [1, 2, 9], [1, 9, 3, 4]])
def test_concat_with_invalid_child_prefix_rejects_logprob_inheritance(child_prompt):
    """A shorter or changed prefix cannot inherit the parent's action metadata."""
    parent = _interaction("parent", [1, 2], [3])
    parent.token_rewards = torch.tensor([0.5])
    leaf = _interaction("leaf", child_prompt, [4], parent=parent)

    with pytest.raises(ValueError, match="does not preserve.*sampled token prefix"):
        leaf.to_tensor_dict()


def test_concat_with_equal_length_prompt_preserves_parent_metadata_and_rewards():
    """Continuation with no added context must retain the complete parent span."""
    parent = _interaction("parent", [1, 2], [3, 4])
    parent.model_response.output_logprobs = [-0.25, -0.5]
    parent.model_response.output_versions = [5, 6]
    parent.token_rewards = torch.tensor([0.5, -0.25])
    leaf = _interaction("leaf", [1, 2, 3, 4], [5], parent=parent)
    leaf.token_rewards = torch.tensor([0.75])

    actual = leaf.to_tensor_dict()

    for key in ("input_ids", "loss_mask", "logprobs", "versions", "turn_ids"):
        torch.testing.assert_close(
            actual[key][:, :4], parent.to_tensor_dict()[key], rtol=0.0, atol=0.0
        )
    assert actual["turn_ids"].tolist() == [[-1, -1, 0, 0, 1]]
    torch.testing.assert_close(
        actual["token_rewards"],
        torch.tensor([[0.0, 0.0, 0.5, -0.25, 0.75]]),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("middle_output", [[], [5]])
def test_uncached_concat_matches_cached_turns_without_materializing_prefixes(
    middle_output,
):
    root = _interaction("root", [1], [2, 3])
    middle = _interaction("middle", [1, 2, 3, 4], middle_output, parent=root)
    leaf_prompt = [1, 2, 3, 4, *middle_output, 6]
    leaf = _interaction("leaf", leaf_prompt, [7], parent=middle)
    root.model_response.output_logprobs = [-0.25, -0.5]
    root.model_response.output_versions = [7, 8]
    root.token_rewards = torch.tensor([0.25, 0.5])
    leaf.mm_token_type_ids = [1, *([0] * (len(leaf_prompt) - 1))]
    leaf.reward = 0.2

    uncached = leaf.to_tensor_dict()

    assert root._cache is None
    assert middle._cache is None
    leaf._cache = None
    root.to_tensor_dict()
    middle.to_tensor_dict()
    with_cache = leaf.to_tensor_dict()
    torch.testing.assert_close(uncached, with_cache, rtol=0, atol=0)


def test_uncached_concat_validates_an_intermediate_token_prefix():
    root = _interaction("root", [1], [2])
    middle = _interaction("middle", [1, 9], [3], parent=root)
    leaf = _interaction("leaf", [1, 9, 3], [4], parent=middle)

    with pytest.raises(ValueError, match="does not preserve.*sampled token prefix"):
        leaf.to_tensor_dict()
