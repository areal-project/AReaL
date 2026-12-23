# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
import torch
from fastapi import HTTPException
from pydantic import ValidationError

from examples.arena.arena_agent import ArenaStreamAgentWorkflow
from examples.arena.arena_client import ArenaTaskFailedError, ArenaTaskResult
from examples.swe.efficiency import REWARD_VALIDATION_FAILED

from areal.api import ModelResponse
from areal.experimental.openai.cache import InteractionCache
from areal.experimental.openai.finalization import finalize_interactions
from areal.experimental.openai.proxy import proxy_rollout_server as server_module
from areal.experimental.openai.proxy import workflow as workflow_module
from areal.experimental.openai.proxy.client_session import OpenAIProxyClient
from areal.experimental.openai.proxy.server import (
    ExportTrajectoriesRequest,
    SessionData,
    deserialize_interactions,
    serialize_interactions,
)
from areal.experimental.openai.proxy.workflow import OpenAIProxyWorkflow
from areal.experimental.openai.types import (
    InteractionWithTokenLogpReward,
    concat_tensor_interactions,
    normalize_logical_rollout_rewards,
)
from areal.infra import workflow_context
from areal.infra.remote_inf_engine import GroupedRolloutWorkflow
from areal.infra.workflow_context import WorkflowContext
from areal.utils import stats_tracker


def _compacted_session(chain_lengths=(71, 1, 15)) -> InteractionCache:
    """Observed topology, including a rejected Summary followed by another."""
    cache = InteractionCache()
    start = 1
    for chain_index, length in enumerate(chain_lengths):
        stop = start + length
        system = "solve" if chain_index in (0, len(chain_lengths) - 1) else "summary"
        messages = [{"role": "system", "content": system}]
        input_tokens = [1]
        for index in range(start, stop):
            messages = messages + [{"role": "user", "content": f"input-{index}"}]
            input_tokens = input_tokens + [2]
            output = [{"role": "assistant", "content": f"output-{index}"}]
            turn = InteractionWithTokenLogpReward(
                messages=messages,
                output_message_list=output,
                chat_template_type="concat",
                model_response=ModelResponse(
                    input_tokens=input_tokens,
                    output_tokens=[index + 10],
                    output_logprobs=[-0.1],
                    output_versions=[0],
                ),
            )
            turn.interaction_id = str(index)
            cache[str(index)] = turn
            messages = messages + output
            input_tokens = input_tokens + [index + 10]
        start = stop
    return cache


@pytest.fixture
def arena_agent(monkeypatch):
    monkeypatch.setenv("ARENA_OPENAPI_BASE", "https://arena.example")
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "test-token")
    agent = ArenaStreamAgentWorkflow(
        econfig={"arena_streams": [{"name": "test", "stream_id": "stream"}]}
    )
    agent.persist_episode_result = AsyncMock()
    agent.record_episode_metrics = Mock()
    return agent


@pytest.mark.asyncio
@pytest.mark.parametrize("reward", [0.0, 0.5275])
@pytest.mark.parametrize("chain_lengths", [(71, 1, 15), (18, 1, 1, 76)])
@pytest.mark.parametrize("context_overflow", [False, True])
@pytest.mark.parametrize("response_policy", ["final_response", "artifact_reward"])
async def test_arena_compacted_episode_scores_all_actions_once(
    monkeypatch, arena_agent, reward, chain_lengths, context_overflow, response_policy
):
    overflow = context_overflow
    if overflow:
        reward = 0.0
    cache = _compacted_session(chain_lengths)
    arena_agent.response_validation_policy = response_policy
    leaves = cache.export_interactions(style="concat")
    expected_leaf_ids = [
        str(sum(chain_lengths[: index + 1])) for index in range(len(chain_lengths))
    ]
    assert list(leaves) == expected_leaf_ids
    # The proxy may already have serialized tensors before episode finalization.
    for leaf in leaves.values():
        leaf.to_tensor_dict()

    class ProxyClient:
        context_overflow = overflow
        system_error = False
        interaction_count = len(cache)
        session_id = "watermill-session"
        session_api_key = "session-key"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def set_last_reward(self, value, *, final_task_reward):
            cache.set_last_reward(value, final_task_reward=final_task_reward)

        async def export_interactions(
            self, *, style, discount, drop_retry_orphans, **kwargs
        ):
            expected_policy = response_policy if not overflow else "final_response"
            assert (
                kwargs.get("response_validation_policy", "final_response")
                == expected_policy
            )
            session = SessionData(session_id=self.session_id)
            session._completions = cache
            session.finish()
            monkeypatch.setattr(
                server_module, "_session_cache", {self.session_id: session}
            )
            monkeypatch.setattr(server_module, "_prm_runner", None)
            response = await server_module.export_trajectories(
                ExportTrajectoriesRequest(
                    session_id=self.session_id,
                    style=style,
                    discount=discount,
                    drop_retry_orphans=drop_retry_orphans,
                    **kwargs,
                )
            )
            return deserialize_interactions(response.interactions)

    monkeypatch.setattr(
        workflow_module, "OpenAIProxyClient", lambda **kwargs: ProxyClient()
    )
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    workflow = OpenAIProxyWorkflow(
        mode="inline", agent=arena_agent, export_style="concat", drop_retry_orphans=True
    )
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    task_result = ArenaTaskResult(
        task_id="task",
        status="HARNESS_FAILED" if overflow else "OK",
        score=reward,
        raw={
            "error": "harness: running setup hook (timeout=10m0s)",
            "harness": {"phase": "agent", "exit_code": 1, "result_status": "ERROR"},
        },
    )
    arena_agent._task_result.set(task_result)
    error = (
        ArenaTaskFailedError(
            task_id="task", status="HARNESS_FAILED", result=task_result
        )
        if overflow
        else None
    )
    monkeypatch.setattr(
        workflow, "_run_agent", AsyncMock(return_value=reward, side_effect=error)
    )
    workflow_context.set(WorkflowContext(task_id=15, sample_idx=5, group_size=12))
    try:
        result = await workflow.arun_episode(None, {})
    finally:
        workflow_context.set(WorkflowContext())
        stats_tracker.export_all(reset=True)

    assert list(result) == expected_leaf_ids
    num_rows = len(chain_lengths)
    assert [leaf.reward for leaf in result.values()] == [reward] * num_rows
    assert [leaf.rollout_reward for leaf in result.values()] == [reward] * num_rows
    tensors = concat_tensor_interactions(result)
    assert tensors["rollout_group"].rewards == (reward,)
    assert tensors["loss_mask"].sum().item() == sum(chain_lengths)
    for key in ["rewards", "original_rewards"]:
        torch.testing.assert_close(tensors[key], torch.full((num_rows,), reward))
    # Multiple exported rows still represent only one sample in the GRPO mean.
    peer = {"peer": InteractionWithTokenLogpReward(reward=1.0)}
    assert normalize_logical_rollout_rewards([result, peer], use_std=False)
    torch.testing.assert_close(
        concat_tensor_interactions(result)["rewards"],
        torch.full((num_rows,), reward - (reward + 1.0) / 2),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_response", [None, "earlier", "terminal"])
@pytest.mark.parametrize("materialize_first", [False, True])
@pytest.mark.parametrize("use_std", [False, True])
async def test_scored_concat_segments_export_policy_adjusted_episode_reference(
    monkeypatch, invalid_response, materialize_first, use_std
):
    """RPC export preserves row returns and one validated episode reference."""
    cache = _compacted_session((2, 1, 2))
    cache.set_reward("2", 0.2)
    cache.set_reward("3", 0.6)
    cache.set_last_reward(0.8)
    if invalid_response is not None:
        invalid_id = "2" if invalid_response == "earlier" else "5"
        cache[invalid_id].metadata["response_parse"] = {
            "tool_call_parse_failed": False,
            "has_content": False,
            "has_tool_calls": False,
        }
    leaves = cache.export_interactions(style="concat")
    if materialize_first:
        for leaf in leaves.values():
            leaf.to_tensor_dict()
    session = SessionData(session_id="scored-episode")
    session._completions = cache
    session.finish()
    monkeypatch.setattr(server_module, "_session_cache", {session.session_id: session})
    monkeypatch.setattr(server_module, "_prm_runner", None)

    response = await server_module.export_trajectories(
        ExportTrajectoriesRequest(
            session_id=session.session_id, style="concat", episode_reward=0.8
        )
    )
    restored = deserialize_interactions(response.interactions)

    row_returns = [
        0.0 if invalid_response == "earlier" else 0.2,
        0.6,
        0.0 if invalid_response == "terminal" else 0.8,
    ]
    reference = 0.0 if invalid_response == "terminal" else 0.8
    assert [leaf.reward for leaf in restored.values()] == row_returns
    assert [leaf.rollout_reward for leaf in restored.values()] == [reference] * 3
    peer = {"peer": InteractionWithTokenLogpReward(reward=0.4)}
    assert normalize_logical_rollout_rewards([restored, peer], use_std=use_std)
    mean = (reference + 0.4) / 2
    scale = abs(reference - 0.4) / 2 + 1e-8 if use_std else 1.0
    tensors = concat_tensor_interactions(restored)
    torch.testing.assert_close(
        tensors["rewards"],
        (torch.tensor(row_returns) - mean) / scale,
        rtol=1e-6,
        atol=1e-6,
    )
    torch.testing.assert_close(
        tensors["original_rewards"], torch.tensor(row_returns), rtol=0, atol=0
    )
    assert tensors["rollout_group"].rewards == pytest.approx(
        ((reference - mean) / scale,)
    )
    assert peer["peer"].reward == pytest.approx((0.4 - mean) / scale)
    assert tensors["loss_mask"].sum().item() == 5
    stats_tracker.export_all(reset=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("materialize_first", [False, True])
@pytest.mark.parametrize("use_std", [False, True])
async def test_scored_retry_branches_share_episode_reference_across_rpc(
    monkeypatch, materialize_first, use_std
):
    """A failed retry and its successful sibling keep distinct training returns."""
    cache = _compacted_session((2,))
    retry = deepcopy(cache["2"])
    retry.interaction_id = "3"
    retry.output_message_list = [{"role": "assistant", "content": "success"}]
    retry.model_response.output_tokens = [13]
    cache["3"] = retry
    cache.set_reward("2", 0.0)
    cache.set_last_reward(0.8)
    cache["2"].metadata["response_parse"] = {
        "tool_call_parse_failed": True,
        "has_content": False,
        "has_tool_calls": False,
    }
    leaves = cache.export_interactions(style="concat")
    assert list(leaves) == ["2", "3"]
    assert leaves["2"].parent is leaves["3"].parent is cache["1"]
    if materialize_first:
        for leaf in leaves.values():
            leaf.to_tensor_dict()
    session = SessionData(session_id="retry-episode")
    session._completions = cache
    session.finish()
    monkeypatch.setattr(server_module, "_session_cache", {session.session_id: session})
    monkeypatch.setattr(server_module, "_prm_runner", None)

    response = await server_module.export_trajectories(
        ExportTrajectoriesRequest(
            session_id=session.session_id, style="concat", episode_reward=0.8
        )
    )
    restored = deserialize_interactions(response.interactions)

    assert [leaf.reward for leaf in restored.values()] == [0.0, 0.8]
    references = [leaf.rollout_reward for leaf in restored.values()]
    peer = {"peer": InteractionWithTokenLogpReward(reward=0.4)}
    assert normalize_logical_rollout_rewards([restored, peer], use_std=use_std)
    assert references == [0.8, 0.8]
    tensors = concat_tensor_interactions(restored)
    scale = 0.2 + 1e-8 if use_std else 1.0
    torch.testing.assert_close(
        tensors["rewards"],
        torch.tensor([-0.6, 0.2]) / scale,
        rtol=1e-6,
        atol=1e-6,
    )
    torch.testing.assert_close(
        tensors["original_rewards"], torch.tensor([0.0, 0.8]), rtol=0, atol=0
    )
    assert tensors["rollout_group"].rewards == pytest.approx((0.2 / scale,))
    stats_tracker.export_all(reset=True)


def test_episode_reference_preserves_differing_cached_rows_across_rpc():
    """A scalar leaf may already contain several physical rows with own returns."""
    cache = _compacted_session((1,))
    cache.set_last_reward(0.8)
    leaf = cache["1"]
    tensors = leaf.to_tensor_dict()
    leaf._cache = {
        key: value.repeat((2,) + (1,) * (value.ndim - 1))
        for key, value in tensors.items()
    }
    leaf._cache["rewards"] = torch.tensor([0.2, 0.8])
    leaf._cache["original_rewards"] = torch.tensor([0.2, 0.8])

    exported = finalize_interactions(cache, style="concat", episode_reward=0.8)
    restored = deserialize_interactions(serialize_interactions(exported))

    assert restored["1"].rollout_reward == 0.8
    peer = {"peer": InteractionWithTokenLogpReward(reward=0.4)}
    assert normalize_logical_rollout_rewards([restored, peer], use_std=False)
    tensors = concat_tensor_interactions(restored)
    assert tensors["rollout_group"].row_counts == (2,)
    torch.testing.assert_close(
        tensors["rewards"], torch.tensor([-0.4, 0.2]), rtol=1e-6, atol=1e-6
    )
    torch.testing.assert_close(
        tensors["original_rewards"], torch.tensor([0.2, 0.8]), rtol=0, atol=0
    )


@pytest.mark.parametrize("references", [(2.0, None, None), (2.0, 3.0, None)])
def test_episode_export_preserves_existing_references_and_conflicts(references):
    """An episode hook cannot silently replace a producer's explicit reference."""
    cache = _compacted_session((2, 1, 2))
    cache.set_reward("2", 0.2)
    cache.set_reward("3", 0.6)
    cache.set_last_reward(0.8)
    for leaf, reference in zip(
        cache.export_interactions(style="concat").values(), references
    ):
        leaf.rollout_reward = reference

    exported = finalize_interactions(cache, style="concat", episode_reward=0.8)

    assert [leaf.reward for leaf in exported.values()] == [0.2, 0.6, 0.8]
    assert tuple(leaf.rollout_reward for leaf in exported.values()) == references
    if references[1] is not None:
        with pytest.raises(ValueError, match="must share rollout_reward"):
            normalize_logical_rollout_rewards([exported])
    else:
        assert concat_tensor_interactions(exported)["rollout_group"].rewards == (2.0,)


@pytest.mark.parametrize(
    "invalid_terminal,validate_all_leaves",
    [(False, False), (True, False), (False, True)],
)
def test_equally_scored_segments_keep_episode_response_validation(
    invalid_terminal, validate_all_leaves
):
    """Already scored segments still share the true terminal response gate."""
    cache = _compacted_session((1, 1))
    cache.set_reward("1", 0.8)
    cache.set_last_reward(0.8)
    # A summary segment may end without user-facing content; the episode's
    # actual terminal response alone determines the shared validation result.
    for interaction_id in ["1", "2"] if invalid_terminal else ["1"]:
        cache[interaction_id].metadata["response_parse"] = {
            "tool_call_parse_failed": False,
            "has_content": False,
            "has_tool_calls": False,
        }
    cache.move_to_end("1")  # Export order must not determine the terminal ID.

    exported = finalize_interactions(
        cache,
        style="concat",
        episode_reward=0.8,
        validate_all_leaves=validate_all_leaves,
    )

    expected = 0.0 if invalid_terminal else 0.8
    assert exported["2"].reward == expected
    assert exported["1"].reward == (0.0 if validate_all_leaves else expected)
    assert [leaf.rollout_reward for leaf in exported.values()] == [expected, expected]


@pytest.mark.parametrize("all_scored", [False, True])
@pytest.mark.parametrize("shared_ancestor", [False, True])
def test_compacted_episode_checks_graph_once(monkeypatch, all_scored, shared_ancestor):
    """One graph check selects the validation scope even for pre-scored leaves."""
    cache = _compacted_session()
    if all_scored:
        cache.set_reward("71", 0.8)
        cache.set_reward("72", 0.8)
    if shared_ancestor:
        cache["72"].parent = cache["1"]
    cache["72"].metadata["response_parse"] = {
        "tool_call_parse_failed": False,
        "has_content": False,
        "has_tool_calls": False,
    }
    cache.set_last_reward(0.8)
    check = InteractionCache._episode_reward_rejection
    checked_rewards = []

    def track_check(self, reward):
        checked_rewards.append(reward)
        return check(self, reward)

    monkeypatch.setattr(InteractionCache, "_episode_reward_rejection", track_check)

    exported = finalize_interactions(cache, style="concat", episode_reward=0.8)

    assert checked_rewards == [0.8]
    assert exported["72"].reward == (0.0 if shared_ancestor else 0.8)
    assert exported["71"].reward == (
        None if shared_ancestor and not all_scored else 0.8
    )
    assert [leaf.rollout_reward for leaf in exported.values()] == [0.8] * 3


@pytest.mark.parametrize("token_rewards", [False, True])
def test_episode_reference_does_not_score_unscored_shared_branch(token_rewards):
    """A normalization reference does not admit an ambiguously unscored row."""
    cache = _compacted_session((2, 1))
    cache["3"].parent = cache["1"]
    if token_rewards:
        cache["1"].token_rewards = torch.tensor([0.25])
    cache.set_last_reward(0.8)

    exported = finalize_interactions(cache, style="concat", episode_reward=0.8)

    assert [leaf.reward for leaf in exported.values()] == [None, 0.8]
    assert [leaf.rollout_reward for leaf in exported.values()] == [0.8, 0.8]
    assert exported["2"].parent is exported["3"].parent is cache["1"]
    if token_rewards:
        torch.testing.assert_close(
            cache["1"].token_rewards, torch.tensor([0.25]), rtol=0, atol=0
        )
    assert not normalize_logical_rollout_rewards([exported])


def test_episode_reference_requires_identifiable_terminal_response():
    """Several scored leaves do not identify which response ended the episode."""
    cache = _compacted_session((1, 1))
    cache.set_reward("1", 0.2)
    cache.set_reward("2", 0.8)

    with pytest.raises(ValueError, match="requires a final response ID"):
        finalize_interactions(cache, style="concat", episode_reward=0.8)

    assert [leaf.reward for leaf in cache.values()] == [0.2, 0.8]
    assert all(leaf.rollout_reward is None for leaf in cache.values())


@pytest.mark.parametrize("reference", [None, 0.8])
def test_discounted_episode_export_does_not_reapply_policy_or_infer_reference(
    reference,
):
    """Late export preserves discounted returns or rejects a missing reference."""
    cache = _compacted_session((1, 1))
    cache.set_last_reward(0.8)
    cache["2"].rollout_reward = reference
    cache["2"].metadata["response_parse"] = {
        "tool_call_parse_failed": True,
        "has_content": False,
        "has_tool_calls": False,
    }
    cache.apply_reward_discount(turn_discount=0.5)
    before = [(leaf.reward, leaf.rollout_reward) for leaf in cache.values()]

    if reference is None:
        with pytest.raises(ValueError, match="before reward discounting"):
            finalize_interactions(cache, style="concat", episode_reward=0.8)
    else:
        exported = finalize_interactions(cache, style="concat", episode_reward=0.8)
        assert exported == dict(cache)

    assert [(leaf.reward, leaf.rollout_reward) for leaf in cache.values()] == before


@pytest.mark.parametrize("reward", [float("inf"), float("-inf"), float("nan")])
def test_finalize_rejects_nonfinite_episode_reward_before_export(reward):
    """Direct finalization validates the explicit reward even on an empty cache."""
    with pytest.raises(ValueError, match="Episode reward must be finite"):
        finalize_interactions(InteractionCache(), style="concat", episode_reward=reward)


@pytest.mark.parametrize(
    ("ambiguity", "reason"),
    [
        ("shared_ancestor", "shared_ancestor"),
        ("scalar_conflict", "reward_conflict"),
        ("reference_conflict", "rollout_reward_conflict"),
        ("original_reward_conflict", "original_reward_conflict"),
        ("token_rewards", "token_rewards"),
        ("ancestor_reward", "ancestor_reward"),
        ("matching_ancestor_reward", "ancestor_reward"),
        ("incomplete", "incomplete"),
        ("missing_id", "missing_id"),
        ("duplicate_id", "duplicate_id"),
        ("non_concat", "non_concat"),
        ("cycle", "cycle"),
    ],
)
def test_arena_episode_reward_leaves_ambiguous_exports_unchanged(
    monkeypatch, ambiguity, reason
):
    warning = Mock()
    monkeypatch.setattr("areal.experimental.openai.cache.logger.warning", warning)
    cache = _compacted_session()
    cache.set_last_reward(0.5)
    leaves = cache.export_interactions(style="concat")
    if ambiguity == "shared_ancestor":
        leaves["72"].parent = cache["1"]
    elif ambiguity == "scalar_conflict":
        leaves["72"].reward = 0.25
    elif ambiguity == "reference_conflict":
        leaves["72"].rollout_reward = 0.25
    elif ambiguity == "original_reward_conflict":
        leaves["72"].original_reward = 0.25
    elif ambiguity == "token_rewards":
        cache["1"].token_rewards = torch.tensor([0.25])
    elif ambiguity == "ancestor_reward":
        cache["1"].reward = 0.25
    elif ambiguity == "matching_ancestor_reward":
        cache["1"].reward = 0.5
    elif ambiguity == "incomplete":
        cache["1"].output_message_list = None
    elif ambiguity == "missing_id":
        cache["1"].interaction_id = None
    elif ambiguity == "duplicate_id":
        cache["1"].interaction_id = "2"
    elif ambiguity == "non_concat":
        cache["1"].chat_template_type = "individual"
    elif ambiguity == "cycle":
        cache["1"].parent = cache["71"]
    before = [(x.reward, x.rollout_reward, x.original_reward) for x in cache.values()]
    InteractionCache.from_dict(leaves).assign_episode_reward(0.5)

    assert [
        (x.reward, x.rollout_reward, x.original_reward) for x in cache.values()
    ] == before
    assert leaves["71"].reward is None
    warning.assert_called_once()
    assert warning.call_args.args[2] == reason
    assert warning.call_args.args[-1] == len(leaves)


def test_arena_episode_reward_rejection_log_bounds_ids_without_message_content(
    monkeypatch,
):
    warning = Mock()
    monkeypatch.setattr("areal.experimental.openai.cache.logger.warning", warning)
    cache = _compacted_session(chain_lengths=(1, 1))
    leaf = cache["1"]
    leaf.interaction_id = "x" * 1000
    leaf.messages = [{"role": "user", "content": "private-image-payload"}]
    leaf.token_rewards = torch.tensor([0.25])

    InteractionCache.from_dict({"leaf": leaf}).assign_episode_reward(0.5)

    warning.assert_called_once()
    fmt, *args = warning.call_args.args
    message = fmt % tuple(args)
    assert "reason=token_rewards" in message
    assert "x" * 80 in message
    assert "x" * 81 not in message
    assert "private-image-payload" not in message
    assert leaf.reward is None


@pytest.mark.parametrize("status", ["HARNESS_FAILED", "EVAL_FAILED", "RUNNING"])
def test_arena_non_success_does_not_fill_missing_scores(arena_agent, status):
    leaves = _compacted_session().export_interactions(style="concat")
    arena_agent._task_result.set(
        ArenaTaskResult(task_id="task", status=status, score=0.0)
    )
    assert (
        arena_agent.get_episode_reward_for_export({}, 0.0, export_style="concat")
        is None
    )
    assert all(x.reward is None and x.rollout_reward is None for x in leaves.values())


def test_arena_individual_export_retains_turn_rewards(arena_agent):
    cache = _compacted_session()
    cache.set_last_reward(0.5)
    turns = cache.export_interactions(style="individual", reward_discount=0.5)
    before = [(x.reward, x.rollout_reward) for x in turns.values()]
    arena_agent._task_result.set(
        ArenaTaskResult(task_id="task", status="OK", score=0.5)
    )
    assert (
        arena_agent.get_episode_reward_for_export({}, 0.5, export_style="individual")
        is None
    )
    assert [(x.reward, x.rollout_reward) for x in turns.values()] == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("episode_reward", "terminal_rejected", "invalid_segment"),
    [(None, False, False), (0.5, False, False), (0.5, True, False), (0.5, False, True)],
)
@pytest.mark.parametrize("prm_enabled", [False, True])
async def test_proxy_episode_return_requires_opt_in_and_preserves_prm(
    monkeypatch, episode_reward, terminal_rejected, invalid_segment, prm_enabled
):
    """Keep the logical episode reference and branch-local process rewards."""
    cache = _compacted_session((2, 1, 2))
    cache.set_last_reward(0.5)
    if episode_reward is not None:
        # A compacted summary may have no user-facing output.
        cache["3"].metadata["response_parse"] = {
            "tool_call_parse_failed": False,
            "has_content": False,
            "has_tool_calls": False,
        }
    if terminal_rejected:
        cache["5"].metadata["response_parse"] = {
            "tool_call_parse_failed": False,
            "has_content": False,
            "has_tool_calls": False,
        }
    if invalid_segment:
        cache["2"].metadata["response_parse"] = {
            "tool_call_parse_failed": True,
            "has_content": False,
            "has_tool_calls": False,
        }
    session = SessionData(session_id="episode")
    session._completions = cache
    session.finish()
    monkeypatch.setattr(server_module, "_session_cache", {"episode": session})

    async def score_branch(branch, **kwargs):
        branch.set_token_rewards(branch.last_interaction_id, torch.tensor([-0.125]))
        return []

    scorer = AsyncMock(side_effect=score_branch)
    monkeypatch.setattr(
        server_module, "_prm_runner", Mock(run=scorer) if prm_enabled else None
    )

    response = await server_module.export_trajectories(
        ExportTrajectoriesRequest(
            session_id="episode", style="concat", episode_reward=episode_reward
        )
    )
    restored = deserialize_interactions(response.interactions)
    tensors = concat_tensor_interactions(restored)

    terminal_reward = 0.0 if terminal_rejected else 0.5
    expected_rows = (
        [terminal_reward] * 3
        if episode_reward is not None
        else [None, None, terminal_reward]
    )
    if invalid_segment:
        expected_rows[0] = 0.0
        assert restored["2"].metadata["reward_validation_error"] == "invalid_tool_call"
    assert [leaf.reward for leaf in restored.values()] == expected_rows
    expected_original = [0.0 if reward is None else reward for reward in expected_rows]
    torch.testing.assert_close(
        tensors["original_rewards"], torch.tensor(expected_original), rtol=0, atol=0
    )
    assert [
        leaf.metadata.get("reward_validation_scope") for leaf in restored.values()
    ] == (["episode"] * 3 if terminal_rejected else [None] * 3)
    reference = terminal_reward if episode_reward is not None else None
    assert tensors["rollout_group"].row_counts == (3,)
    assert tensors["rollout_group"].rewards == (reference,)
    assert scorer.await_count == (3 if prm_enabled else 0)
    if prm_enabled:
        torch.testing.assert_close(
            tensors["token_rewards"].sum(dim=-1),
            torch.full((3,), -0.125),
            rtol=0,
            atol=0,
        )
    stats_tracker.export_all(reset=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("completed_segments", [1, 2])
async def test_filtered_episode_terminal_preserves_prm_and_healthy_sibling(
    monkeypatch, arena_agent, completed_segments
):
    """Score completed branches and reject only the sample without an episode return."""
    incomplete = _compacted_session((1,) * (completed_segments + 1))
    incomplete[str(completed_segments + 1)].output_message_list = None
    incomplete["1"].metadata["response_parse"] = {
        "tool_call_parse_failed": True,
        "has_content": False,
        "has_tool_calls": False,
    }
    healthy = _compacted_session((1, 1))
    healthy["1"].metadata["response_parse"] = dict(
        incomplete["1"].metadata["response_parse"]
    )
    sessions = {}
    for session_id, cache in (
        ("incomplete", incomplete),
        ("healthy", healthy),
    ):
        session = SessionData(session_id=session_id)
        session._completions = cache
        sessions[session_id] = session
    exported = {}

    class ProxyClient:
        context_overflow = False
        system_error = False
        session_api_key = "session-key"

        def __init__(self):
            self.session_id = ("incomplete", "healthy")[
                workflow_context.get().sample_idx
            ]
            self.session = sessions[self.session_id]
            self.interaction_count = len(self.session.completions)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            self.session.finish()

        async def set_last_reward(self, value, *, final_task_reward):
            self.session.completions.set_last_reward(
                value, final_task_reward=final_task_reward
            )

        async def export_interactions(self, **kwargs):
            request = ExportTrajectoriesRequest(session_id=self.session_id, **kwargs)
            assert request.episode_reward == 0.8
            response = await server_module.export_trajectories(request)
            exported[self.session_id] = deserialize_interactions(response.interactions)
            return exported[self.session_id]

    async def score_branch(branch, **kwargs):
        branch.set_token_rewards(branch.last_interaction_id, torch.tensor([-0.125]))
        return []

    scorer = AsyncMock(side_effect=score_branch)
    monkeypatch.setattr(server_module, "_session_cache", dict(sessions))
    monkeypatch.setattr(server_module, "_prm_runner", Mock(run=scorer))
    monkeypatch.setattr(
        workflow_module, "OpenAIProxyClient", lambda **kwargs: ProxyClient()
    )
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    workflow = OpenAIProxyWorkflow(
        mode="inline", agent=arena_agent, export_style="concat"
    )
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    monkeypatch.setattr(workflow, "_afinalize_processor_cache_group", AsyncMock())
    monkeypatch.setattr(workflow, "_run_agent", AsyncMock(return_value=0.8))
    arena_agent.export_reward_validation_mask = True
    arena_agent._task_result.set(
        ArenaTaskResult(task_id="task", status="OK", score=0.8)
    )
    group = GroupedRolloutWorkflow(workflow, group_size=2, logger=server_module.logger)
    workflow_context.set(WorkflowContext(task_id=15))
    try:
        result = await group.arun_episode(None, {})
    finally:
        workflow_context.set(WorkflowContext())
        stats_tracker.export_all(reset=True)

    branches = exported["incomplete"]
    assert [leaf.reward for leaf in branches.values()] == [
        0.0,
        *[None] * (completed_segments - 1),
    ]
    assert all(leaf.rollout_reward is None for leaf in branches.values())
    assert all(leaf.metadata["episode_terminal_filtered"] for leaf in branches.values())
    assert branches["1"].metadata["reward_validation_error"] == "invalid_tool_call"
    assert scorer.await_count == completed_segments + 2
    assert result == exported["healthy"]
    assert result["2"].reward == result["2"].rollout_reward == 0.8
    assert result["1"].metadata["reward_validation_error"] == "invalid_tool_call"
    torch.testing.assert_close(
        concat_tensor_interactions(result)[REWARD_VALIDATION_FAILED],
        torch.tensor([True, False]),
        rtol=0,
        atol=0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shared_ancestor,grouped,is_eval",
    [
        (True, True, False),
        (True, False, False),
        (False, True, False),
        (False, True, True),
    ],
)
async def test_episode_score_survives_branch_filtering(
    monkeypatch, arena_agent, shared_ancestor, grouped, is_eval
):
    """Keep the observed terminal score and admit only fully scored samples."""
    if shared_ancestor:
        cache = _compacted_session((2, 1))
        parent = cache["1"]
        cache["3"].parent = parent
        cache["3"].model_response.input_tokens = (
            parent.model_response.input_tokens
            + parent.model_response.output_tokens
            + [2]
        )
    else:
        cache = _compacted_session((1, 1, 1))
        cache.pop("1")
        cache["3"].metadata["response_parse"] = {"tool_call_parse_failed": True}

    sessions = {name: SessionData(session_id=name) for name in ("test", "peer")}
    sessions["test"]._completions = cache
    sessions["peer"]._completions = _compacted_session((1,))
    exported = {}

    class ProxyClient:
        context_overflow = False
        system_error = False
        session_api_key = "session-key"

        def __init__(self):
            self.session_id = (
                "peer" if workflow_context.get().sample_idx == 1 else "test"
            )
            self.session = sessions[self.session_id]
            self.interaction_count = len(self.session.completions)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            self.session.finish()

        async def set_last_reward(self, score, *, final_task_reward):
            completion_cache = self.session.completions
            if self.session_id == "test" and not shared_ancestor:
                # Both branches belong to the task, but export order may differ
                # from the order at the time of the terminal reward.
                completion_cache.move_to_end("2")
                completion_cache.set_last_reward(
                    score, final_task_reward=final_task_reward
                )
                completion_cache.move_to_end("3")
            else:
                completion_cache.set_last_reward(
                    score, final_task_reward=final_task_reward
                )

        async def export_interactions(self, **kwargs):
            request = ExportTrajectoriesRequest(session_id=self.session_id, **kwargs)
            result = await server_module.export_trajectories(request)
            exported[self.session_id] = deserialize_interactions(result.interactions)
            return exported[self.session_id]

    monkeypatch.setattr(server_module, "_session_cache", sessions)
    monkeypatch.setattr(server_module, "_prm_runner", None)
    monkeypatch.setattr(workflow_module, "OpenAIProxyClient", lambda **_: ProxyClient())
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    workflow = OpenAIProxyWorkflow(
        mode="inline", agent=arena_agent, export_style="concat"
    )
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    monkeypatch.setattr(workflow, "_afinalize_processor_cache_group", AsyncMock())
    monkeypatch.setattr(
        workflow,
        "_run_agent",
        AsyncMock(
            side_effect=lambda *_, session_id, **__: 0.0
            if session_id == "peer"
            else 1.0
        ),
    )
    arena_agent.record_group_metrics = Mock()
    arena_agent._task_result.set(
        ArenaTaskResult(task_id="task", status="OK", score=1.0)
    )
    runner = (
        GroupedRolloutWorkflow(workflow, group_size=2, logger=server_module.logger)
        if grouped
        else workflow
    )
    stats_tracker.export_all(reset=True)
    workflow_context.set(WorkflowContext(task_id=15, is_eval=is_eval))
    try:
        result = await runner.arun_episode(None, {})
    finally:
        workflow_context.set(WorkflowContext())
        metrics = stats_tracker.export_all(reset=True)

    assert 1.0 in [c.args[1] for c in arena_agent.persist_episode_result.call_args_list]
    assert 1.0 in [c.args[1] for c in arena_agent.record_episode_metrics.call_args_list]
    scope = "eval-rollout" if is_eval else "rollout"
    assert metrics[f"{scope}/reward"] == (0.5 if grouped else 1.0)
    if grouped:
        arena_agent.record_group_metrics.assert_called_once_with({}, [1.0, 0.0], 2)
    if shared_ancestor:
        assert exported["test"]["2"].reward is None
        assert result == (exported["peer"] if grouped else None)
    else:
        assert list(exported["test"]) == ["2", "3"]
        assert exported["test"]["3"].reward == 0.0
        assert concat_tensor_interactions(result)["rollout_group"].rewards == (1.0, 0.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("episode_reward", [None, 0.8])
async def test_prm_export_requires_terminal_id_for_explicit_episode_reward(
    monkeypatch, episode_reward
):
    """Apply branch-local PRM for branch requests and reject ambiguous episodes."""
    cache = _compacted_session((1, 1))
    cache.set_reward("1", 0.2)
    cache.set_reward("2", 0.8)
    cache["1"].metadata["response_parse"] = {
        "tool_call_parse_failed": True,
        "has_content": False,
        "has_tool_calls": False,
    }
    session = SessionData(session_id="episode")
    session._completions = cache
    session.finish()
    monkeypatch.setattr(server_module, "_session_cache", {"episode": session})

    async def score_branch(branch, **kwargs):
        branch.set_token_rewards(branch.last_interaction_id, torch.tensor([0.25]))
        return []

    scorer = AsyncMock(side_effect=score_branch)
    monkeypatch.setattr(server_module, "_prm_runner", Mock(run=scorer))

    request = ExportTrajectoriesRequest(
        session_id="episode", style="concat", episode_reward=episode_reward
    )
    if episode_reward is not None:
        with pytest.raises(HTTPException) as exc:
            await server_module.export_trajectories(request)
        assert exc.value.status_code == 400
        assert (
            exc.value.detail
            == "Episode response validation requires a final response ID"
        )
        scorer.assert_not_awaited()
        assert [leaf.reward for leaf in cache.values()] == [0.2, 0.8]
        assert all(leaf.rollout_reward is None for leaf in cache.values())
        # A malformed request must not claim this session permanently.
        request = ExportTrajectoriesRequest(session_id="episode", style="concat")

    response = await server_module.export_trajectories(request)
    restored = deserialize_interactions(response.interactions)
    assert scorer.await_count == 2
    assert [leaf.reward for leaf in restored.values()] == [0.0, 0.8]
    assert all(leaf.rollout_reward is None for leaf in restored.values())
    torch.testing.assert_close(
        concat_tensor_interactions(restored)["token_rewards"].sum(dim=-1),
        torch.tensor([0.25, 0.25]),
        rtol=0,
        atol=0,
    )
    stats_tracker.export_all(reset=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("episode_reward", [None, 0.0, 0.5])
@pytest.mark.parametrize("response_policy", ["final_response", "artifact_reward"])
async def test_proxy_client_sends_episode_reward_only_when_requested(
    episode_reward, response_policy
):
    response = MagicMock()
    response.__aenter__ = AsyncMock(return_value=response)
    response.json = AsyncMock(return_value={"interactions": {}})
    session = Mock()
    session.post.return_value = response
    client = OpenAIProxyClient(
        session=session,
        base_url="http://proxy.example",
        task_id="task",
        admin_api_key="key",
    )
    client.session_id = "episode"

    await client.export_interactions(
        style="concat",
        episode_reward=episode_reward,
        response_validation_policy=response_policy,
    )

    payload = session.post.call_args.kwargs["json"]
    if episode_reward is None:
        assert "episode_reward" not in payload
    else:
        assert payload["episode_reward"] == episode_reward
    if response_policy == "final_response":
        assert "response_validation_policy" not in payload
    else:
        assert payload["response_validation_policy"] == response_policy


@pytest.mark.asyncio
@pytest.mark.parametrize("response_policy", ["final_response", "artifact_reward"])
@pytest.mark.parametrize("invalid_tool_call", [False, True])
@pytest.mark.parametrize("reward", [0.0, 0.8])
@pytest.mark.parametrize("materialize_first", [False, True])
async def test_artifact_episode_with_empty_title_preserves_external_score_only_when_opted_in(
    monkeypatch, response_policy, invalid_tool_call, reward, materialize_first
):
    """A main task, compaction and empty auxiliary title share one artifact score."""
    cache = _compacted_session((2, 1, 1))
    title = cache["4"]
    title.messages = [{"role": "user", "content": "Generate a short session title"}]
    title.output_message_list = [{"role": "assistant", "content": None}]
    title.metadata["response_parse"] = {
        "has_content": False,
        "has_tool_calls": False,
        "tool_call_parse_failed": invalid_tool_call,
    }
    cache.set_last_reward(reward)
    if materialize_first:
        for leaf in cache.export_interactions(style="concat").values():
            leaf.to_tensor_dict()
    session = SessionData(session_id="artifact-episode")
    session._completions = cache
    session.finish()
    monkeypatch.setattr(server_module, "_session_cache", {session.session_id: session})
    monkeypatch.setattr(server_module, "_prm_runner", None)

    response = await server_module.export_trajectories(
        ExportTrajectoriesRequest(
            session_id=session.session_id,
            style="concat",
            episode_reward=reward,
            response_validation_policy=response_policy,
        )
    )
    restored = deserialize_interactions(response.interactions)

    accepted = response_policy == "artifact_reward" and not invalid_tool_call
    expected = reward if accepted else 0.0
    assert list(restored) == ["2", "3", "4"]
    assert [leaf.reward for leaf in restored.values()] == [expected] * 3
    assert [leaf.rollout_reward for leaf in restored.values()] == [expected] * 3
    for leaf in restored.values():
        if accepted:
            assert "reward_validation_error" not in leaf.metadata
        else:
            error = (
                "invalid_tool_call" if invalid_tool_call else "empty_assistant_response"
            )
            assert leaf.metadata["reward_validation_error"] == error
    tensors = concat_tensor_interactions(restored)
    assert tensors["loss_mask"].sum().item() == 4
    torch.testing.assert_close(tensors["original_rewards"], torch.full((3,), expected))
    peer = {"peer": InteractionWithTokenLogpReward(reward=0.4)}
    assert normalize_logical_rollout_rewards([restored, peer], use_std=False)
    normalized = (expected - 0.4) / 2
    assert concat_tensor_interactions(restored)[
        "rollout_group"
    ].rewards == pytest.approx((normalized,))
    stats_tracker.export_all(reset=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("episode_reward,prm_enabled", [(None, False), (0.8, True)])
async def test_artifact_policy_rejects_missing_external_reward_or_prm(
    monkeypatch, episode_reward, prm_enabled
):
    """Relaxed text validation cannot silently change process-reward semantics."""
    session = SessionData(session_id="artifact-episode")
    session.finish()
    monkeypatch.setattr(server_module, "_session_cache", {session.session_id: session})
    monkeypatch.setattr(server_module, "_prm_runner", Mock() if prm_enabled else None)
    with pytest.raises(HTTPException) as error:
        await server_module.export_trajectories(
            ExportTrajectoriesRequest(
                session_id=session.session_id,
                style="concat",
                episode_reward=episode_reward,
                response_validation_policy="artifact_reward",
            )
        )
    assert error.value.status_code == 400


def test_response_policy_defaults_to_strict_and_rejects_unknown_values():
    """An older caller or typo must never disable final-response validation."""
    assert (
        ExportTrajectoriesRequest(session_id="episode").response_validation_policy
        == "final_response"
    )
    with pytest.raises(ValidationError):
        ExportTrajectoriesRequest(
            session_id="episode", response_validation_policy="off"
        )


@pytest.mark.parametrize(
    "status,style", [("OK", "individual"), ("EVAL_FAILED", "concat")]
)
def test_artifact_policy_requires_successful_concat_arena_episode(
    arena_agent, status, style
):
    """Only a successful external task opts into artifact-based validation."""
    arena_agent.response_validation_policy = "artifact_reward"
    arena_agent._task_result.set(
        ArenaTaskResult(task_id="task", status=status, score=0.8)
    )
    assert (
        arena_agent.get_response_validation_policy_for_export(
            {}, 0.8, export_style=style
        )
        == "final_response"
    )


def test_arena_response_policy_is_explicit_and_validated(monkeypatch):
    """The econfig opt-in is local to an Arena agent, with strict defaults."""
    monkeypatch.setenv("ARENA_OPENAPI_BASE", "https://arena.example")
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "test-token")
    econfig = {"arena_streams": [{"name": "test", "stream_id": "stream"}]}
    for policy in [None, "artifact_reward", "unknown"]:
        settings = dict(econfig)
        if policy is not None:
            settings["arena_response_validation_policy"] = policy
        if policy == "unknown":
            with pytest.raises(ValueError, match="Unknown response validation policy"):
                ArenaStreamAgentWorkflow(econfig=settings)
        else:
            agent = ArenaStreamAgentWorkflow(econfig=settings)
            assert agent.response_validation_policy == (policy or "final_response")
