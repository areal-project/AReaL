# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, call

import pytest
import torch

from areal.api import ModelResponse, RolloutWorkflow
from areal.api.cli_args import InferenceEngineConfig
from areal.experimental.openai.types import InteractionWithTokenLogpReward
from areal.infra.rpc.rtensor import RTensor, TensorShardInfo
from areal.infra.workflow_executor import (
    WorkflowContractFailure,
    WorkflowExecutor,
    _RolloutTaskInput,
)
from areal.utils.logging import get_experiment_log_path
from areal.v2.inference_service.router.backend import RoutingError


class _TrajectoryWorkflow(RolloutWorkflow):
    def __init__(self, trajectory):
        self.trajectory = trajectory

    async def arun_episode(self, engine, data):
        return self.trajectory


def _remote_trajectory(rewards: list[float]):
    return {
        "input_ids": RTensor(
            shard=TensorShardInfo(shard_id="input", node_addr="node-a:1234"),
            data=torch.empty((2, 2), device="meta"),
        ),
        "loss_mask": RTensor(
            shard=TensorShardInfo(shard_id="mask", node_addr="node-b:1234"),
            data=torch.empty((2, 2), device="meta"),
        ),
        "rewards": torch.tensor(rewards),
        "original_rewards": torch.tensor(rewards),
    }


def _executor():
    manager = MagicMock()
    executor = WorkflowExecutor(
        config=InferenceEngineConfig(
            backend="sglang:d1",
            consumer_batch_size=1,
            dump_to_file=False,
        ),
        inference_engine=MagicMock(),
        staleness_manager=manager,
    )
    executor.logger = MagicMock()
    return executor, manager


@pytest.mark.asyncio
async def test_dump_accepted_interactions_by_mode_and_validation_suite(tmp_path):
    """Jobs sharing a weight version keep their own output paths and identities."""
    interaction = InteractionWithTokenLogpReward(
        model_response=ModelResponse(
            input_tokens=[1],
            output_tokens=[2],
            output_logprobs=[-0.1],
            output_versions=[0],
            stop_reason="stop",
        ),
        reward=1.0,
    )
    executor, manager = _executor()
    executor.config.dump_to_file = True
    executor.config.fileroot = str(tmp_path)
    executor.config.experiment_name = "experiment"
    executor.config.trial_name = "trial"
    log_dir = Path(get_experiment_log_path("experiment", "trial", str(tmp_path)))
    executor._get_tokenizer = lambda: MagicMock(
        decode=lambda ids, skip_special_tokens=False: str(ids)
    )
    jobs = [
        (False, None, "rollout/0"),
        (True, None, "eval-rollout/0"),
        (True, "math", "eval-rollout/0/math"),
        (True, "qa.v2", "eval-rollout/0/qa%2Ev2"),
    ]
    for task_id, (is_eval, suite, folder) in enumerate(jobs):
        task = _RolloutTaskInput(
            task_id=task_id,
            data={},
            workflow=_TrajectoryWorkflow({"turn": interaction}),
            is_eval=is_eval,
            eval_suite=suite,
        )
        result = await executor._create_workflow_task(task)()
        assert result is not None and result.trajectory is not None
        record = json.loads((log_dir / folder / f"{task_id}.jsonl").read_text())
        assert record["task_id"] == task_id
        assert record["reward"] == 1.0
        if suite is None:
            assert "eval_suite" not in record
        else:
            assert record["eval_suite"] == suite

    assert manager.on_rollout_accepted.call_count == len(jobs)
    manager.on_rollout_rejected.assert_not_called()


@pytest.mark.asyncio
async def test_filter_accepts_local_rewards_without_clearing_remote_payload(
    monkeypatch,
):
    from examples.swe.filter_function import filter_function

    trajectory = _remote_trajectory([0.0, 1.0])
    executor, manager = _executor()
    clear_node = AsyncMock()
    monkeypatch.setattr(RTensor, "clear_node", clear_node)
    task = executor._create_workflow_task(
        _RolloutTaskInput(
            task_id=1,
            data={},
            workflow=_TrajectoryWorkflow(trajectory),
            should_accept_fn=filter_function,
        )
    )

    result = await task()

    assert result is not None
    assert result.trajectory["input_ids"] is trajectory["input_ids"]
    assert result.trajectory["rollout_group"].row_counts == (2,)
    assert isinstance(result.trajectory["input_ids"], RTensor)
    manager.on_rollout_accepted.assert_called_once_with()
    clear_node.assert_not_awaited()


def _reject(_trajectory):
    return False


def _raise(_trajectory):
    raise RuntimeError("filter failed")


@pytest.mark.parametrize("predicate", [_reject, _raise])
@pytest.mark.asyncio
async def test_filter_rejection_or_failure_clears_remote_payload(
    monkeypatch, predicate
):
    trajectory = _remote_trajectory([1.0, 1.0])
    executor, manager = _executor()
    clear_node = AsyncMock()
    monkeypatch.setattr(RTensor, "clear_node", clear_node)
    task = executor._create_workflow_task(
        _RolloutTaskInput(
            task_id=1,
            data={},
            workflow=_TrajectoryWorkflow(trajectory),
            should_accept_fn=predicate,
        )
    )

    result = await task()

    assert result is not None
    assert result.trajectory is None
    assert result.metrics["rollout/rejected"] == [1.0]
    manager.on_rollout_rejected.assert_called_once_with()
    clear_node.assert_has_awaits(
        [
            call("node-a:1234", ["input"]),
            call("node-b:1234", ["mask"]),
        ],
        any_order=True,
    )


@pytest.mark.asyncio
async def test_filter_rejection_times_out_blocked_remote_cleanup(monkeypatch):
    trajectory = _remote_trajectory([1.0, 1.0])
    executor, manager = _executor()
    cleared = []

    async def partially_blocked_clear(node_addr, shard_ids):
        if node_addr == "node-a:1234":
            await asyncio.Event().wait()
        cleared.append((node_addr, shard_ids))

    monkeypatch.setattr(RTensor, "clear_node", partially_blocked_clear)
    monkeypatch.setattr(
        "areal.infra.workflow_executor._REJECTED_TRAJECTORY_CLEAR_TIMEOUT_SECONDS",
        0.01,
    )
    task = executor._create_workflow_task(
        _RolloutTaskInput(
            task_id=1,
            data={},
            workflow=_TrajectoryWorkflow(trajectory),
            should_accept_fn=_reject,
        )
    )

    result = await asyncio.wait_for(task(), timeout=1.0)

    assert result is not None
    assert result.trajectory is None
    assert result.metrics["rollout/rejected"] == [1.0]
    manager.on_rollout_rejected.assert_called_once_with()
    assert cleared == [("node-b:1234", ["mask"])]
    executor.logger.warning.assert_called_once_with(
        "Timed out after %.1fs clearing rejected trajectory shards on %s",
        0.01,
        "node-a:1234",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "retry_key", "local_rejection"),
    [
        ("ACQUIRE_CANCELLED", None, True),
        ("CONTROL_TIMEOUT", "backend:0", True),
        ("CONTROL_TIMEOUT", "pool", False),
        ("CONTROL_TIMEOUT", None, False),
        ("EXECUTION_UNCERTAIN", None, False),
    ],
)
async def test_workflow_routing_failure_is_scoped_to_episode_when_confirmed(
    code, retry_key, local_rejection
):
    executor, manager = _executor()
    workflow = _TrajectoryWorkflow(_remote_trajectory([1.0, 1.0]))
    original_episode = workflow.arun_episode
    workflow.arun_episode = AsyncMock(
        side_effect=RoutingError(code, retry_key=retry_key)
    )

    result = await executor._create_workflow_task(
        _RolloutTaskInput(task_id=1, data={}, workflow=workflow)
    )()

    manager.on_rollout_rejected.assert_called_once_with()
    if local_rejection:
        assert result.trajectory is None
        assert result.metrics["rollout/rejected"] == [1.0]
        workflow.arun_episode = original_episode
        next_result = await executor._create_workflow_task(
            _RolloutTaskInput(task_id=2, data={}, workflow=workflow)
        )()
        assert next_result.trajectory is not None
        manager.on_rollout_accepted.assert_called_once_with()
    else:
        assert isinstance(result, WorkflowContractFailure)
        assert result.message == code
        manager.on_rollout_accepted.assert_not_called()
