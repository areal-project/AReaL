# SPDX-License-Identifier: Apache-2.0

from itertools import count
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from areal.infra import workflow_executor
from areal.infra.workflow_executor import BatchTaskDispatcher, WorkflowExecutionError


def _dispatcher(monkeypatch):
    stats = SimpleNamespace(accepted=0)
    manager = Mock()
    manager.get_stats.return_value = stats
    manager.get_pending_limit.return_value = 4
    dispatcher = BatchTaskDispatcher(
        max_queue_size=16, task_factory=Mock(), staleness_manager=manager
    )
    monkeypatch.setattr(dispatcher, "submit_task_input", Mock())
    clock = [0.0]
    monkeypatch.setattr(workflow_executor.time, "monotonic", lambda: clock[0])
    inputs = (SimpleNamespace(task_id=i) for i in count())
    return dispatcher, stats, clock, inputs


@pytest.mark.parametrize("pending", [False, True])
def test_fixed_batch_stops_when_rejections_or_missing_callbacks_make_no_progress(
    monkeypatch, pending
):
    dispatcher, _, clock, inputs = _dispatcher(monkeypatch)

    def wait_results(**kwargs):
        clock[0] += 1
        if pending:
            raise TimeoutError
        return [None]

    monkeypatch.setattr(dispatcher, "wait_results", wait_results)
    with pytest.raises(WorkflowExecutionError, match="no accepted rollouts for 2"):
        dispatcher.active_submit_and_wait(inputs, batch_size=4, stall_timeout=2)
    assert clock[0] == 2


def test_fixed_batch_counts_accepted_results_held_in_partial_batch_as_progress(
    monkeypatch,
):
    dispatcher, stats, clock, inputs = _dispatcher(monkeypatch)

    def wait_results(**kwargs):
        clock[0] += 1
        stats.accepted += 1
        if stats.accepted < 4:
            raise TimeoutError
        return [1, 2, 3, 4]

    monkeypatch.setattr(dispatcher, "wait_results", wait_results)
    assert dispatcher.active_submit_and_wait(inputs, batch_size=4, stall_timeout=2) == [
        1,
        2,
        3,
        4,
    ]


def test_ready_batch_is_consumed_before_stall_deadline(monkeypatch):
    dispatcher, _, clock, inputs = _dispatcher(monkeypatch)

    def wait_results(**kwargs):
        clock[0] = 100
        return [1, 2, 3, 4]

    monkeypatch.setattr(dispatcher, "wait_results", wait_results)
    assert dispatcher.active_submit_and_wait(inputs, batch_size=4, stall_timeout=2) == [
        1,
        2,
        3,
        4,
    ]
