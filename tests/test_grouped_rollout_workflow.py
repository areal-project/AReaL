# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import torch

from areal.api import RolloutWorkflow
from areal.experimental.openai import InteractionWithTokenLogpReward
from areal.infra import dist_rollout, workflow_context
from areal.infra.dist_rollout import DistRolloutCoordinator
from areal.infra.remote_inf_engine import GroupedRolloutWorkflow
from areal.utils import perf_tracer, stats_tracker
from areal.utils.session_request_ids import SessionRequestIds


class _ListWorkflow(RolloutWorkflow):
    def __init__(self, results):
        self.results = list(results)
        self.index = 0

    async def arun_episode(self, engine, data):
        result = self.results[self.index]
        self.index += 1
        return result


class _Logger:
    def __init__(self):
        self.messages: list[str] = []

    def warning(self, message: str):
        self.messages.append(message)


class _TrainEngine:
    def is_data_parallel_head(self):
        return True


class _RolloutEngine:
    def __init__(self):
        self.prepare_kwargs = None
        self.rollout_kwargs = None

    def prepare_batch(self, *args, **kwargs):
        self.prepare_kwargs = kwargs
        return [{"trajectory": True}]

    def rollout_batch(self, *args, **kwargs):
        self.rollout_kwargs = kwargs
        return [{"trajectory": True}]


def _interaction(reward: float) -> InteractionWithTokenLogpReward:
    return InteractionWithTokenLogpReward(
        reward=reward,
        _cache={
            "input_ids": torch.tensor([[1, 2]]),
            "loss_mask": torch.tensor([[0, 1]]),
            "logprobs": torch.tensor([[0.0, -0.1]]),
            "versions": torch.tensor([[-1, 0]]),
            "attention_mask": torch.tensor([[True, True]]),
            "rewards": torch.tensor([reward]),
        },
    )


@pytest.mark.asyncio
async def test_grouped_rollout_assigns_distinct_request_namespace_per_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sibling samples share a group but never share an SGLang RID prefix."""
    monkeypatch.setattr(perf_tracer, "get_session_tracer", lambda: object())

    class Engine:
        config = SimpleNamespace(_version="v1")

        def __init__(self):
            self.started: list[str] = []
            self.ended: list[str] = []

        def start_sglang_timing_session(self, session_uuid: str, started_at: float):
            self.started.append(session_uuid)

        def end_sglang_timing_session(self, session_uuid: str, ended_at: float):
            self.ended.append(session_uuid)

    class Workflow(RolloutWorkflow):
        async def arun_episode(self, engine, data):
            request_ids = SessionRequestIds.current()
            rid = request_ids.request_rid(request_ids.next_call_index(), 1)
            return {rid: _interaction(1.0)}

    engine = Engine()
    result = await GroupedRolloutWorkflow(
        Workflow(), group_size=2, logger=_Logger()
    ).arun_episode(engine, {})

    prefixes = {rid.rsplit(":", 1)[0] for rid in result}
    assert len(prefixes) == 2
    assert set(engine.started) == prefixes
    assert set(engine.ended) == prefixes


@pytest.mark.asyncio
async def test_grouped_rollout_workflow_normalizes_rewards_and_updates_cache():
    first = _interaction(1.0)
    second = _interaction(3.0)
    workflow = GroupedRolloutWorkflow(
        _ListWorkflow([{"a": first}, {"b": second}]),
        group_size=2,
        logger=_Logger(),
        reward_normalization=True,
    )

    result = await workflow.arun_episode(engine=None, data={})

    assert result == {"a": first, "b": second}
    assert first.reward == pytest.approx(-1.0)
    assert second.reward == pytest.approx(1.0)
    assert first.original_reward == pytest.approx(1.0)
    assert second.original_reward == pytest.approx(3.0)
    assert first._cache is not None
    assert second._cache is not None
    assert first._cache["rewards"].item() == pytest.approx(-1.0)
    assert second._cache["rewards"].item() == pytest.approx(1.0)
    assert first._cache["original_rewards"].item() == pytest.approx(1.0)
    assert second._cache["original_rewards"].item() == pytest.approx(3.0)


@pytest.mark.asyncio
async def test_grouped_rollout_mean_only_normalization_preserves_scale_and_cache():
    first = _interaction(0.0)
    second = _interaction(0.4)
    workflow = GroupedRolloutWorkflow(
        _ListWorkflow([{"a": first}, {"b": second}]),
        group_size=2,
        logger=_Logger(),
        reward_normalization=True,
        reward_normalization_use_std=False,
    )
    await workflow.arun_episode(engine=None, data={})
    assert first.reward == pytest.approx(-0.2)
    assert second.reward == pytest.approx(0.2)
    assert first.original_reward == 0.0
    assert second.original_reward == 0.4
    assert first._cache["rewards"].item() == pytest.approx(-0.2)
    assert second._cache["rewards"].item() == pytest.approx(0.2)
    assert second.rollout_reward == pytest.approx(0.2)


@pytest.mark.asyncio
async def test_grouped_rollout_workflow_drops_incomplete_group():
    logger = _Logger()
    workflow = GroupedRolloutWorkflow(
        _ListWorkflow([{"a": _interaction(1.0)}, None]),
        group_size=2,
        logger=logger,
        drop_incomplete_group=True,
    )

    result = await workflow.arun_episode(engine=None, data={})

    assert result is None
    assert any("dropping entire group" in message for message in logger.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_slot", [0, 1, 2])
async def test_grouped_rollout_workflow_normalizes_usable_slots(failed_slot):
    first = _interaction(1.0)
    second = _interaction(3.0)
    results = [{"a": first}, {"b": second}]
    results.insert(failed_slot, None)
    workflow = GroupedRolloutWorkflow(
        _ListWorkflow(results),
        group_size=3,
        min_usable_group_size=2,
        logger=_Logger(),
        reward_normalization=True,
    )

    result = await workflow.arun_episode(engine=None, data={})

    assert result == {"a": first, "b": second}
    assert first.reward == pytest.approx(-1.0)
    assert second.reward == pytest.approx(1.0)
    assert first.original_reward == pytest.approx(1.0)
    assert second.original_reward == pytest.approx(3.0)
    assert first._cache["rewards"].item() == pytest.approx(-1.0)
    assert second._cache["rewards"].item() == pytest.approx(1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize(("minimum", "drop_incomplete"), [(3, False), (2, True)])
async def test_grouped_rollout_reward_normalization_preserves_group_filters(
    minimum, drop_incomplete
):
    first = _interaction(1.0)
    second = _interaction(3.0)
    workflow = GroupedRolloutWorkflow(
        _ListWorkflow([{"a": first}, None, {"b": second}]),
        group_size=3,
        min_usable_group_size=minimum,
        drop_incomplete_group=drop_incomplete,
        logger=_Logger(),
        reward_normalization=True,
    )

    assert await workflow.arun_episode(engine=None, data={}) is None
    assert first.reward == 1.0
    assert second.reward == 3.0


@pytest.mark.asyncio
async def test_grouped_rollout_reward_normalization_rejects_missing_reward():
    logger = _Logger()
    missing_reward = _interaction(3.0)
    missing_reward.reward = None
    workflow = GroupedRolloutWorkflow(
        _ListWorkflow([{"a": _interaction(1.0)}, {"b": missing_reward}]),
        group_size=2,
        min_usable_group_size=2,
        logger=logger,
        reward_normalization=True,
    )

    result = await workflow.arun_episode(engine=None, data={})

    assert result is None
    assert any("reward_normalization: rejecting rollout" in m for m in logger.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("unscored_slots", "drop_incomplete", "accepted"),
    [(1, False, True), (4, False, True), (5, False, False), (1, True, False)],
)
async def test_grouped_rollout_unscored_branches_preserve_healthy_slots_and_metrics(
    monkeypatch, unscored_slots, drop_incomplete, accepted
):
    # Each episode has a valid terminal Arena score; some also export an
    # unscored branch, as can happen after context compaction.
    episodes = [{f"terminal-{i}": _interaction(float(i))} for i in range(12)]
    for i in range(12 - unscored_slots, 12):
        orphan = _interaction(99.0)
        orphan.reward = None
        episodes[i] = {f"unscored-{i}": orphan, **episodes[i]}
    inner = _ListWorkflow(episodes)
    recorded_metrics = []
    inner.record_group_metrics = lambda data, rewards, size: recorded_metrics.append(
        (rewards, size)
    )
    workflow = GroupedRolloutWorkflow(
        inner,
        group_size=12,
        min_usable_group_size=8,
        drop_incomplete_group=drop_incomplete,
        reward_normalization=True,
        reward_normalization_use_std=False,
        logger=_Logger(),
    )
    training_stats = []
    monkeypatch.setattr(
        workflow,
        "_record_group_stats",
        lambda usable, *, trainable: training_stats.append((usable, trainable)),
    )

    result = await workflow.arun_episode(engine=None, data={})

    usable = 12 - unscored_slots
    assert recorded_metrics == [([float(i) for i in range(12)], 12)]
    assert training_stats == [(usable, accepted)]
    if accepted:
        assert list(result) == [f"terminal-{i}" for i in range(usable)]
        assert [v.rollout_index for v in result.values()] == list(range(usable))
        for i, interaction in enumerate(result.values()):
            assert interaction.original_reward == float(i)
            assert interaction.reward == pytest.approx(i - (usable - 1) / 2)
            assert interaction._cache["rewards"].item() == interaction.reward
    else:
        assert result is None
    # Rejected episodes are not partially trained or assigned invented scores.
    for i in range(usable, 12):
        assert episodes[i][f"unscored-{i}"].reward is None
        assert episodes[i][f"terminal-{i}"].reward == float(i)


def test_dist_rollout_coordinator_forwards_reward_group_flags(monkeypatch):
    rollout_engine = _RolloutEngine()
    coordinator = DistRolloutCoordinator(rollout_engine, _TrainEngine())
    monkeypatch.setattr(
        coordinator,
        "_broadcast_and_redistribute_trajectories",
        lambda trajectories, preparation_error=None: trajectories,
    )
    monkeypatch.setattr(
        dist_rollout, "current_platform", SimpleNamespace(current_device=lambda: "cpu")
    )
    monkeypatch.setattr(dist_rollout, "tensor_container_to", lambda data, device: data)

    coordinator.prepare_batch(
        dataloader=object(),
        workflow=object(),
        should_accept_fn="examples.swe.filter_function.filter_by_accuracy",
        should_accept_kwargs={"min_accuracy": 0.4, "max_accuracy": 0.8},
        reward_normalization=True,
        reward_normalization_use_std=False,
        drop_incomplete_group=True,
    )
    coordinator.rollout_batch(
        data=[{}],
        workflow=object(),
        min_usable_group_size=2,
        reward_normalization=True,
        reward_normalization_use_std=False,
        drop_incomplete_group=True,
    )

    assert rollout_engine.prepare_kwargs["should_accept_kwargs"] == {
        "min_accuracy": 0.4,
        "max_accuracy": 0.8,
    }
    assert rollout_engine.prepare_kwargs["reward_normalization_use_std"] is False
    assert rollout_engine.rollout_kwargs["reward_normalization_use_std"] is False
    assert rollout_engine.prepare_kwargs["reward_normalization"] is True
    assert rollout_engine.prepare_kwargs["drop_incomplete_group"] is True
    assert rollout_engine.rollout_kwargs["reward_normalization"] is True
    assert rollout_engine.rollout_kwargs["drop_incomplete_group"] is True
    assert rollout_engine.rollout_kwargs["min_usable_group_size"] == 2


def test_ragged_trajectory_gather_routes_to_batched_ragged_gather(monkeypatch):
    monkeypatch.setattr(dist_rollout.dist, "get_world_size", lambda _: 2)
    monkeypatch.setattr(
        dist_rollout.dist,
        "all_gather_object",
        lambda output, value, group=None: output.__setitem__(slice(None), [1, 2]),
    )
    expected = [
        [{"rank": 0, "item": 0}],
        [{"rank": 1, "item": 0}, {"rank": 1, "item": 1}],
    ]
    monkeypatch.setattr(
        dist_rollout,
        "all_gather_ragged_tensor_container",
        lambda items, group=None: expected,
    )

    gathered = dist_rollout._all_gather_ragged_trajectory_lists(
        [{"rank": 0, "item": 0}], group=object()
    )

    assert gathered == expected


def test_equal_trajectory_gather_keeps_fast_path(monkeypatch):
    monkeypatch.setattr(dist_rollout.dist, "get_world_size", lambda _: 2)
    monkeypatch.setattr(
        dist_rollout.dist,
        "all_gather_object",
        lambda output, value, group=None: output.__setitem__(slice(None), [1, 1]),
    )
    expected = [[{"rank": 0}], [{"rank": 1}]]
    monkeypatch.setattr(
        dist_rollout,
        "all_gather_tensor_container",
        lambda items, group=None: expected,
    )

    gathered = dist_rollout._all_gather_ragged_trajectory_lists(
        [{"rank": 0}], group=object()
    )

    assert gathered == expected


def test_stalled_dynamic_preparation_fails_instead_of_spinning(monkeypatch):
    class _EmptyRolloutEngine:
        def __init__(self):
            self.calls = 0

        def prepare_batch(self, *args, **kwargs):
            self.calls += 1
            return []

    rollout_engine = _EmptyRolloutEngine()
    coordinator = DistRolloutCoordinator(rollout_engine, _TrainEngine())
    monkeypatch.setattr(dist_rollout, "ROLLOUT_COLLECTION_STALL_TIMEOUT_SECONDS", 0.0)
    captured = {}
    monkeypatch.setattr(
        coordinator,
        "_broadcast_and_redistribute_trajectories",
        lambda trajectories, preparation_error=None: captured.setdefault(
            "error", preparation_error
        ),
    )

    coordinator.prepare_batch(
        dataloader=object(),
        workflow=object(),
        dynamic_bs=True,
    )

    assert rollout_engine.calls == 8
    assert "added no trainable group" in captured["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["child_error", "child_cancel", "parent_cancel"])
async def test_group_failure_cancels_siblings_before_finalizing(failure):
    """Failed or cancelled groups must not wait forever on unfinished siblings."""
    sibling_started = asyncio.Event()
    sibling_cancelled = asyncio.Event()
    never_set = asyncio.Event()
    finalized = []
    original_error = ValueError("candidate failed")

    class FailingWorkflow(RolloutWorkflow):
        async def arun_episode(self, engine, data):
            if workflow_context.get().sample_idx == 0:
                await sibling_started.wait()
                if failure == "child_error":
                    raise original_error
                if failure == "child_cancel":
                    raise asyncio.CancelledError()
                await never_set.wait()
            else:
                sibling_started.set()
                try:
                    await never_set.wait()
                except asyncio.CancelledError:
                    # Include async teardown to verify it is drained as well.
                    await asyncio.sleep(0)
                    sibling_cancelled.set()
                    raise

        async def _afinalize_processor_cache_group(self, context):
            finalized.append(sibling_cancelled.is_set())

    workflow = GroupedRolloutWorkflow(FailingWorkflow(), group_size=2, logger=_Logger())
    task = asyncio.create_task(workflow.arun_episode(engine=None, data={}))
    try:
        await asyncio.wait_for(sibling_started.wait(), timeout=1)
        if failure == "parent_cancel":
            task.cancel()
        error_type = ValueError if failure == "child_error" else asyncio.CancelledError
        with pytest.raises(error_type) as exc_info:
            # Shield keeps the timeout from making the broken implementation
            # pass by cancelling its otherwise indefinitely waiting siblings.
            await asyncio.wait_for(asyncio.shield(task), timeout=1)
        if failure == "child_error":
            assert exc_info.value is original_error
        assert sibling_cancelled.is_set()
        assert finalized == [True]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_group_metrics_include_failed_slots_before_propagating_error():
    """Completed rewards survive a sibling error in attempted-group metrics."""
    completed = asyncio.Event()
    metrics = []

    class Workflow(RolloutWorkflow):
        async def arun_episode(self, engine, data):
            if workflow_context.get().sample_idx == 0:
                completed.set()
                return {"completion": _interaction(0.75)}
            await completed.wait()
            raise ValueError("failed slot")

        def record_group_metrics(self, data, rewards, group_size):
            metrics.append((rewards, group_size))

    workflow = GroupedRolloutWorkflow(Workflow(), group_size=2, logger=_Logger())
    with pytest.raises(ValueError, match="failed slot"):
        await workflow.arun_episode(engine=None, data={})

    assert metrics == [([0.75, None], 2)]


@pytest.mark.asyncio
async def test_group_metrics_observe_rewards_before_normalization():
    """Per-Stream pass rates must use terminal rewards, not normalized values."""
    metrics = []
    agent = _ListWorkflow([{"first": _interaction(0.0)}, {"second": _interaction(1.0)}])
    agent.record_group_metrics = lambda data, rewards, size: metrics.append(rewards)
    workflow = GroupedRolloutWorkflow(
        agent, group_size=2, logger=_Logger(), reward_normalization=True
    )

    result = await workflow.arun_episode(engine=None, data={})

    assert metrics == [[0.0, 1.0]]
    assert result["first"].reward == pytest.approx(-1.0)
    assert result["second"].reward == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_incomplete_group_metrics_include_complete_groups_in_denominator():
    """A complete group contributes zero to failure counts and rates."""
    stats_tracker.get("rollout").export()
    workflow = GroupedRolloutWorkflow(
        _ListWorkflow(
            [
                {"a": _interaction(1.0)},
                {"b": _interaction(2.0)},
                {"c": _interaction(1.0)},
                None,
            ]
        ),
        group_size=2,
        logger=_Logger(),
    )
    await workflow.arun_episode(engine=None, data={})
    await workflow.arun_episode(engine=None, data={})
    stats = stats_tracker.get("rollout").export()
    assert stats["rollout/incomplete_trajectories"] == 0.5
    assert stats["rollout/incomplete_group"] == 0.5
    assert stats["rollout/incomplete_group__count"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("fifth_usable", [True, False])
async def test_group_prunes_on_unscored_member_only_below_minimum(fifth_usable):
    """A zero reward is usable; a missing reward can make eight slots unreachable."""
    last_seven_started = asyncio.Event()
    release_seven = asyncio.Event()
    started = []
    cancelled = []

    class Member(RolloutWorkflow):
        async def arun_episode(self, engine, data):
            index = workflow_context.get().sample_idx
            if index < 4:
                interaction = _interaction(0.0)
                interaction.reward = None
                return {str(index): interaction}
            if index == 4:
                await last_seven_started.wait()
                interaction = _interaction(0.0)
                if not fifth_usable:
                    interaction.reward = None
                return {str(index): interaction}
            started.append(index)
            if len(started) == 7:
                last_seven_started.set()
            try:
                await release_seven.wait()
            except asyncio.CancelledError:
                cancelled.append(index)
                raise
            return {str(index): _interaction(1.0)}

    group = GroupedRolloutWorkflow(
        Member(), 12, _Logger(), min_usable_group_size=8, reward_normalization=True
    )
    tracker = stats_tracker.get("rollout")
    tracker.export()
    task = asyncio.create_task(group.arun_episode(None, {}))
    try:
        await asyncio.wait_for(last_seven_started.wait(), 2)
        if fifth_usable:
            release_seven.set()
        result = await asyncio.wait_for(asyncio.shield(task), 2)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    stats = tracker.export()
    assert stats["rollout/incomplete_trajectories"] == (4 if fifth_usable else 5)
    assert stats["rollout/incomplete_group"] == 1
    if fifth_usable:
        assert list(result) == [str(i) for i in range(4, 12)]
        assert cancelled == []
    else:
        assert result is None
        assert sorted(cancelled) == list(range(5, 12))


@pytest.mark.asyncio
async def test_eight_successes_wait_for_remaining_trainable_members():
    """A minimum of eight still admits all twelve successes in original order."""
    first_eight = asyncio.Event()
    release_tail = asyncio.Event()

    class Member(RolloutWorkflow):
        async def arun_episode(self, engine, data):
            index = workflow_context.get().sample_idx
            if index >= 8:
                await release_tail.wait()
            elif index == 7:
                first_eight.set()
            return {str(index): _interaction(0.0)}

    group = GroupedRolloutWorkflow(Member(), 12, _Logger(), min_usable_group_size=8)
    task = asyncio.create_task(group.arun_episode(None, {}))
    try:
        await asyncio.wait_for(first_eight.wait(), 2)
        assert not task.done()
        release_tail.set()
        result = await asyncio.wait_for(task, 2)
        assert list(result) == [str(i) for i in range(12)]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["online", "subproc", "inline"])
async def test_proxy_pruning_respects_member_lifetime(mode, monkeypatch):
    from areal.experimental.openai.proxy.workflow import OpenAIProxyWorkflow

    class Agent:
        async def run(self, data):
            return 0.0

    proxy = OpenAIProxyWorkflow(
        mode, agent=Agent(), proxy_gateway_addr="http://gateway.invalid"
    )
    group = GroupedRolloutWorkflow(proxy, 2, _Logger(), drop_incomplete_group=True)
    finished = asyncio.Event()
    first_result = asyncio.get_running_loop().create_future()
    release = asyncio.Event()

    async def episode(engine, data):
        if workflow_context.get().sample_idx == 0:
            first_result.set_result(asyncio.current_task())
            return None
        await release.wait()
        finished.set()
        return {"slow": _interaction(1.0)}

    finalized = []

    async def finalize(context):
        finalized.append(finished.is_set())

    monkeypatch.setattr(proxy, "arun_episode", episode)
    monkeypatch.setattr(proxy, "_afinalize_processor_cache_group", finalize)
    task = asyncio.create_task(group.arun_episode(None, {}))
    try:
        await (await first_result)
        if mode != "inline":
            # Schedule release after the group sees the first member finish.
            asyncio.get_running_loop().call_soon(release.set)
        assert await asyncio.wait_for(task, 2) is None
        assert finalized == [mode != "inline"]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_group_recovery_executes_slots_with_one_attempt():
    from unittest.mock import AsyncMock, Mock

    from areal.infra.group_recovery import GroupRecoveryPolicy
    from areal.infra.workflow_context import get

    attempts = []

    async def run_group(data, run_attempt):
        return await run_attempt("attempt-id")

    async def run_slot(data, episode):
        attempts.append(get().attempt_id)
        return await episode

    policy = Mock(spec=GroupRecoveryPolicy)
    policy.run_group = AsyncMock(side_effect=run_group)
    policy.run_slot = AsyncMock(side_effect=run_slot)
    workflow = _ListWorkflow([{"a": _interaction(1)}, {"b": _interaction(2)}])
    workflow.group_recovery = policy
    group = GroupedRolloutWorkflow(workflow, 2, _Logger(), reward_normalization=True)
    assert set(await group.arun_episode(None, {})) == {"a", "b"}
    assert attempts == ["attempt-id", "attempt-id"]
    policy.run_group.assert_awaited_once()


@pytest.mark.asyncio
async def test_external_cancel_drains_slots_and_survives_retirement_failure():
    import asyncio
    from unittest.mock import AsyncMock, Mock

    from areal.infra.group_recovery import GroupRecoveryPolicy

    started = asyncio.Event()
    drained = asyncio.Event()

    async def run_group(data, run_attempt):
        workflow.group_recovery = None
        return await run_attempt("attempt-id")

    async def run_slot(data, episode):
        try:
            await episode
        finally:
            drained.set()

    async def episode(engine, data):
        started.set()
        await asyncio.Future()

    policy = Mock(spec=GroupRecoveryPolicy)
    policy.run_group.side_effect = run_group
    policy.run_slot.side_effect = run_slot
    workflow = _ListWorkflow([])
    workflow.arun_episode = episode
    workflow.group_recovery = policy
    workflow._afinalize_processor_cache_group = AsyncMock(
        side_effect=OSError("proxy closed")
    )
    group = GroupedRolloutWorkflow(workflow, 1, Mock())
    task = asyncio.create_task(group.arun_episode(None, {}))
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel("trainer stopping")
    with pytest.raises(asyncio.CancelledError, match="trainer stopping"):
        await task
    assert drained.is_set()
    workflow._afinalize_processor_cache_group.assert_awaited_once()


@pytest.mark.asyncio
async def test_recovery_pruning_propagates_cancelled_sibling_contract_error():
    from unittest.mock import AsyncMock, Mock

    from areal.infra.group_recovery import GroupRecoveryPolicy
    from areal.infra.workflow_executor import WorkflowContractError

    started = asyncio.Event()

    async def run_group(data, run_attempt):
        return await run_attempt("attempt-id")

    async def run_slot(data, episode):
        return await episode

    async def episode(engine, data):
        if workflow_context.get().sample_idx == 0:
            await started.wait()
            return None
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError as exc:
            raise WorkflowContractError("slot cleanup failed") from exc

    policy = Mock(spec=GroupRecoveryPolicy)
    policy.run_group.side_effect = run_group
    policy.run_slot.side_effect = run_slot
    workflow = _ListWorkflow([])
    workflow.arun_episode = episode
    workflow.group_recovery = policy
    workflow._afinalize_processor_cache_group = AsyncMock()
    group = GroupedRolloutWorkflow(workflow, 2, Mock(), drop_incomplete_group=True)

    with pytest.raises(WorkflowContractError, match="slot cleanup failed"):
        await asyncio.wait_for(group.arun_episode(None, {}), timeout=2)
    workflow._afinalize_processor_cache_group.assert_awaited_once()
