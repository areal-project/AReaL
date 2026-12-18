# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the RollPacker control-plane round sampler."""

from __future__ import annotations

import pytest

from tests.rollpacker._bootstrap import bootstrap

bootstrap()

from areal.rollpacker.prompt_stream import PromptStream  # noqa: E402
from areal.rollpacker.sampler import (  # noqa: E402
    DEFAULT_MAX_EMPTY_WAITS,
    DEFAULT_STALL_TIMEOUT_SECONDS,
    DEFAULT_WAIT_SLICE_SECONDS,
    PackedRoundMetrics,
    sample_packed_round,
)


class FakeEngine:
    """Minimal in-memory engine implementing the RollPacker sampler protocol."""

    def __init__(
        self,
        completion_plan,
        *,
        fail_on_wait=False,
        with_wait_any=True,
        quiesce_results=(),
    ):
        self.completion_plan = list(completion_plan)
        self.fail_on_wait = fail_on_wait
        self.with_wait_any = with_wait_any
        # Each False makes one wait_quiesce() call report in-flight cleanup.
        self.quiesce_results = list(quiesce_results)
        self.submitted = []
        self.cancelled = []
        self.quiesce_calls = 0
        self.quiesce_timeouts = []
        self.wait_timeouts = []
        self._next_task_id = 100
        self._pending = {}  # task_id -> submit kwargs
        self._ready = []  # task ids in completion order

    def submit(
        self,
        data,
        workflow,
        workflow_kwargs=None,
        should_accept_fn=None,
        should_accept_kwargs=None,
        group_size=1,
    ):
        task_id = self._next_task_id
        self._next_task_id += 1
        self.submitted.append(
            dict(
                task_id=task_id,
                data=data,
                workflow=workflow,
                workflow_kwargs=workflow_kwargs,
                should_accept_fn=should_accept_fn,
                should_accept_kwargs=should_accept_kwargs,
                group_size=group_size,
            )
        )
        step = self.completion_plan.pop(0) if self.completion_plan else ("ok", 1)
        if step[0] == "hang":
            # The task never reports a result until it is cancelled.
            return task_id
        result = None if step[0] == "none" else {"data": data, "step": step}
        if result is not None and callable(should_accept_fn):
            # Like WorkflowExecutor, the engine evaluates the acceptance
            # filter and reports a rejected group as a None result. Import
            # paths are only recorded here (the fake does not import them).
            if not should_accept_fn(result, **(should_accept_kwargs or {})):
                result = None
        self._ready.append((task_id, result))
        return task_id

    def wait_for_any_task(self, task_ids, timeout=None, raise_timeout=False):
        self.wait_timeouts.append(timeout)
        if self.fail_on_wait:
            raise KeyboardInterrupt("simulated control-plane failure")
        for index, (tid, result) in enumerate(self._ready):
            if tid in task_ids:
                self._ready.pop(index)
                self._pending.pop(tid, None)
                return tid, result
        return None

    def wait_for_task(self, task_id, timeout=None, raise_timeout=True):
        for index, (tid, result) in enumerate(self._ready):
            if tid == task_id:
                self._ready.pop(index)
                return result
        raise TimeoutError

    def cancel_task(self, task_id):
        self.cancelled.append(task_id)
        self._pending.pop(task_id, None)
        return True

    def wait_quiesce(self, timeout=30.0):
        self.quiesce_calls += 1
        self.quiesce_timeouts.append(timeout)
        if self.quiesce_results:
            return self.quiesce_results.pop(0)
        return True


def test_short_round_accepts_first_b_and_cancels_losers():
    """Test that short rounds accept B winners, cancel losers and defer them."""
    # Arrange
    engine = FakeEngine([("ok", 1), ("ok", 2), ("ok", 3)])
    stream = PromptStream(
        list(range(6)), batch_size=2, extra_prompts=1, extra_samples=2
    )
    metrics_seen = []

    # Act
    batch, winners = sample_packed_round(
        engine,
        stream,
        "some.workflow.RLVRWorkflow",
        workflow_kwargs={"reward_fn": "r"},
        on_metrics=metrics_seen.append,
    )

    # Assert
    assert len(batch) == 2
    assert [b["data"] for b in batch] == [0, 1]
    assert winners == [0, 1]
    assert stream.deferred_count == 1
    assert list(stream._deferred) == [2]
    assert stream.completed_steps == 1
    assert engine.cancelled == [102]  # third submitted task cancelled
    assert engine.quiesce_calls == 1
    # short round uses G+E_s via extra_samples kwarg override
    assert engine.submitted[0]["workflow_kwargs"]["extra_samples"] == 2
    assert engine.submitted[0]["group_size"] == 1
    m = metrics_seen[0]
    assert isinstance(m, PackedRoundMetrics)
    assert m.kind == "short"
    assert m.candidate_groups == 3
    assert m.accepted_groups == 2
    assert m.speculative is True
    assert m.cancelled_groups == 1
    assert m.deferred_after_commit == 1
    assert m.extra_prompts == 1
    assert m.extra_samples == 2
    assert m.rolled_back is False
    assert m.as_dict()["speculative"] == 1
    assert stream.last_round_metrics is m


def test_long_round_uses_strict_b_with_zero_extra_samples():
    """Test that long rounds submit exactly B prompts with extra_samples=0."""
    # Arrange
    engine = FakeEngine([("ok", 1), ("ok", 2)])
    stream = PromptStream(
        list(range(8)), batch_size=2, extra_prompts=2, extra_samples=3
    )
    # Build deferred queue of B=2 prompts via a short round first.
    first_engine = FakeEngine([("ok", 1), ("ok", 2), ("ok", 3), ("ok", 4)])
    sample_packed_round(first_engine, stream, "wf.Path", workflow_kwargs={"k": 1})
    engine.submitted.clear()

    # Act
    batch, winners = sample_packed_round(
        engine, stream, "wf.Path", workflow_kwargs={"k": 1}
    )

    # Assert
    assert len(engine.submitted) == 2
    assert engine.submitted[0]["workflow_kwargs"]["extra_samples"] == 0
    assert engine.cancelled == []  # no oversubscription, nothing to cancel
    assert winners == [0, 1]
    assert [b["data"] for b in batch] == [2, 3]  # the deferred prompts
    assert len(batch) == 2
    assert stream.stats.long_rounds == 1
    assert stream.last_round_metrics.speculative is False
    assert stream.last_round_metrics.extra_prompts == 0


def test_rejected_candidate_is_replaced_via_stream_extend():
    """Test that failed/rejected candidates trigger replacement prompts."""
    # Arrange: two of the three initial candidates return None; the pending set
    # empties before B=2 winners are found, so the sampler extends the plan.
    engine = FakeEngine([("none", 0), ("none", 0), ("ok", 2), ("ok", 3)])
    stream = PromptStream(
        list(range(8)), batch_size=2, extra_prompts=1, extra_samples=1
    )
    on_metrics = []

    # Act
    batch, winners = sample_packed_round(
        engine, stream, "wf.Path", workflow_kwargs={}, on_metrics=on_metrics.append
    )

    # Assert
    assert len(engine.submitted) == 4
    assert engine.submitted[-1]["data"] == 3
    assert [b["data"] for b in batch] == [2, 3]
    assert winners == [2, 3]
    assert list(stream._deferred) == [0, 1]
    assert on_metrics[0].candidate_groups == 4
    assert on_metrics[0].accepted_groups == 2
    assert on_metrics[0].extra_prompts == 1  # the one speculative prompt
    assert on_metrics[0].replaced_prompts == 1  # the replacement of a rejected one
    assert on_metrics[0].speculative is True


def test_replacements_of_rejected_candidates_are_not_reported_as_speculative():
    """Test that a round without speculation stays non-speculative when it replaces."""
    # Arrange: no speculative prompt and no extra sample, so nothing is
    # issued beyond the B candidates; two of them are rejected.
    engine = FakeEngine([("none", 0), ("none", 0), ("ok", 2), ("ok", 3)])
    stream = PromptStream(list(range(8)), batch_size=2)
    metrics = []

    # Act
    batch, winners = sample_packed_round(
        engine, stream, "wf.Path", on_metrics=metrics.append
    )

    # Assert: both replacements are counted as replacements, the round is
    # still reported as non-speculative and nothing is cancelled.
    assert [b["data"] for b in batch] == [2, 3]
    assert winners == [2, 3]
    assert len(engine.submitted) == 4
    assert engine.cancelled == []
    m = metrics[0]
    assert m.kind == "short"
    assert (m.candidate_groups, m.accepted_groups) == (4, 2)
    assert (m.extra_prompts, m.replaced_prompts, m.extra_samples) == (0, 2, 0)
    assert m.speculative is False
    assert m.as_dict()["replaced_prompts"] == 2
    assert stream.stats.speculative_prompts == 0


def test_should_accept_fn_filters_candidates():
    """Test that should_accept_fn rejects non-trainable trajectories."""
    # Arrange
    engine = FakeEngine([("ok", 1), ("ok", 2), ("ok", 3), ("ok", 4)])
    stream = PromptStream(list(range(8)), batch_size=2, extra_prompts=1)

    def accept(traj):
        return traj["data"] != 0

    # Act
    batch, winners = sample_packed_round(
        engine,
        stream,
        "wf.Path",
        workflow_kwargs={},
        should_accept_fn=accept,
    )

    # Assert
    assert [b["data"] for b in batch] == [1, 2]
    assert winners == [1, 2]
    # Like the native path, the engine evaluates the filter so a rejected
    # group releases its staleness quota there.
    assert all(s["should_accept_fn"] is accept for s in engine.submitted)
    assert all(s["should_accept_kwargs"] is None for s in engine.submitted)


def test_exception_rolls_back_reservation_and_emits_metrics():
    """Test that a control-plane failure rolls back the stream state."""
    # Arrange
    engine = FakeEngine([("ok", 1), ("ok", 2)], fail_on_wait=True)
    stream = PromptStream(list(range(6)), batch_size=2, extra_prompts=1)
    metrics = []

    # Act
    with pytest.raises(KeyboardInterrupt):
        sample_packed_round(
            engine,
            stream,
            "wf.Path",
            workflow_kwargs={},
            on_metrics=metrics.append,
        )

    # Assert
    assert stream.has_pending is False
    assert stream.completed_steps == 0
    assert stream.deferred_count == 0
    assert stream.stats.rollbacks == 1
    assert metrics[0].rolled_back is True
    assert metrics[0].deferred_after_commit == 0
    assert engine.quiesce_calls == 1


def test_failed_commit_rolls_the_step_back():
    """Test that a round the stream refuses to commit leaves no reservation."""
    # Arrange: an earlier round of the same step is still pending, so the
    # stream rejects a commit of this round alone.
    stream = PromptStream(list(range(12)), batch_size=2, extra_prompts=1)
    sample_packed_round(
        FakeEngine([("ok", 1)] * 3), stream, "wf.Path", workflow_kwargs={}, commit=False
    )
    assert stream.pending_count == 1

    # Act
    with pytest.raises(RuntimeError, match="commit_pending"):
        sample_packed_round(
            FakeEngine([("ok", 1)] * 3), stream, "wf.Path", workflow_kwargs={}
        )

    # Assert: like a failed rollout, the step is rolled back as a whole: no
    # round stays reserved, no prompt is consumed and no step is counted.
    assert stream.has_pending is False
    assert stream.completed_steps == 0
    assert stream.deferred_count == 0
    assert stream.buffer_count == 0
    assert stream.stats.rollbacks == 1


def test_deferred_commit_leaves_round_pending_until_commit_pending():
    """Test that commit=False keeps the round reserved for the trainer."""
    # Arrange
    engine = FakeEngine([("ok", 1), ("ok", 2), ("ok", 3)])
    stream = PromptStream(list(range(6)), batch_size=2, extra_prompts=1)
    metrics = []

    # Act
    batch, winners = sample_packed_round(
        engine,
        stream,
        "wf.Path",
        workflow_kwargs={},
        on_metrics=metrics.append,
        commit=False,
    )

    # Assert: the batch is delivered, but no step is consumed yet. The loser
    # is already deferred so a later round of the step can plan around it.
    assert len(batch) == 2
    assert winners == [0, 1]
    assert stream.has_pending is True
    assert stream.pending_count == 1
    assert stream.completed_steps == 0
    assert stream.deferred_count == 1
    assert stream.projected_deferred_count == 1
    assert metrics[0].deferred_after_commit == 1
    assert metrics[0].rolled_back is False

    committed = stream.commit_pending()
    assert len(committed) == 1
    assert stream.completed_steps == 1
    assert list(stream._deferred) == [2]
    assert not stream.has_pending


def test_losers_of_a_settled_round_turn_the_next_round_into_a_long_round():
    """Test that a later round of a step schedules around settled losers."""
    # Arrange
    stream = PromptStream(list(range(12)), batch_size=2, extra_prompts=2)

    # Act
    batch1, winners1 = sample_packed_round(
        FakeEngine([("ok", 1)] * 4), stream, "wf.Path", workflow_kwargs={}, commit=False
    )
    assert winners1 == [0, 1]
    assert list(stream._deferred) == [2, 3]
    batch2, winners2 = sample_packed_round(
        FakeEngine([("ok", 1)] * 2), stream, "wf.Path", workflow_kwargs={}, commit=False
    )

    # Assert: B losers were already waiting, so the second round drained them
    # as a long round instead of speculating on fresh prompts.
    assert [b["data"] for b in batch2] == [2, 3]
    assert winners2 == [0, 1]
    assert [plan.kind for plan in stream.pending_plans] == ["short", "long"]
    assert stream.completed_steps == 0

    # A failed step discards both rounds together with the settled losers.
    stream.rollback()
    assert stream.deferred_count == 0
    assert not stream.has_pending


def test_settled_losers_are_reissued_when_the_source_runs_out():
    """Test that a short second round reuses settled losers of the same step."""
    # Arrange: no epoch restart, so the source cannot replace anything.
    stream = PromptStream(
        list(range(3)), batch_size=2, extra_prompts=1, restart_epoch_on_exhaust=False
    )
    sample_packed_round(
        FakeEngine([("ok", 1)] * 3), stream, "wf.Path", workflow_kwargs={}, commit=False
    )
    assert list(stream._deferred) == [2]

    # Act
    batch, winners = sample_packed_round(
        FakeEngine([("ok", 1)]), stream, "wf.Path", workflow_kwargs={}, commit=False
    )

    # Assert: the loser gets its long-round retry within the same step.
    assert [b["data"] for b in batch] == [2]
    assert stream.pending_count == 2
    assert stream.commit_pending()[-1].kind == "tail"
    assert stream.deferred_count == 0


def test_failed_post_processing_rolls_back_deferred_rounds():
    """Test that rounds left uncommitted roll back together on failure."""
    # Arrange
    stream = PromptStream(list(range(12)), batch_size=2, extra_prompts=1)
    for _ in range(2):  # one training step collecting two rounds
        sample_packed_round(
            FakeEngine([("ok", 1), ("ok", 2), ("ok", 3)]),
            stream,
            "wf.Path",
            workflow_kwargs={},
            commit=False,
        )
    assert stream.pending_count == 2

    # Act
    with pytest.raises(RuntimeError):
        stream.rollback_on_error(_fail_post_processing)

    # Assert
    assert not stream.has_pending
    assert stream.completed_steps == 0
    assert stream.state_dict()["deferred"] == []
    assert stream.stats.rollbacks == 1


def _fail_post_processing():
    raise RuntimeError("advantage computation failed")


def test_workflow_instance_clone_path_passes_no_kwargs():
    """Test that instance workflows are cloned via clone_with_extra_samples."""

    # Arrange
    class CloneableWorkflow:
        def __init__(self):
            self.cloned_with = []

        def clone_with_extra_samples(self, extra_samples):
            self.cloned_with.append(extra_samples)
            return self

    wf = CloneableWorkflow()
    engine = FakeEngine([("ok", 1), ("ok", 2)])
    stream = PromptStream(
        list(range(4)), batch_size=2, extra_prompts=1, extra_samples=2
    )

    # Act
    batch, _ = sample_packed_round(engine, stream, wf)

    # Assert
    assert len(batch) == 2
    assert wf.cloned_with == [2]
    assert engine.submitted[0]["workflow_kwargs"] is None


def test_fallback_engine_without_wait_for_any_task():
    """Test that sampler falls back to wait_for_task when wait_for_any_task is absent."""

    # Arrange
    class NoWaitAnyEngine(FakeEngine):
        wait_for_any_task = None

    engine = NoWaitAnyEngine([("ok", 1), ("ok", 2), ("ok", 3)])
    stream = PromptStream(list(range(4)), batch_size=2, extra_prompts=1)

    # Act
    batch, winners = sample_packed_round(engine, stream, "wf.Path", workflow_kwargs={})

    # Assert
    assert len(batch) == 2
    assert engine.wait_timeouts == []  # never waits through wait_for_any_task


def test_wait_any_uses_long_slice_bounded_by_round_deadline():
    """Test that wait_for_any_task waits in long slices instead of busy polling."""
    # Arrange
    engine = FakeEngine([("ok", 1), ("ok", 2), ("ok", 3)])
    stream = PromptStream(list(range(4)), batch_size=2, extra_prompts=1)

    # Act
    sample_packed_round(
        engine,
        stream,
        "wf.Path",
        workflow_kwargs={},
        wait_timeout=30.0,
        wait_slice=DEFAULT_WAIT_SLICE_SECONDS,
    )

    # Assert: the slice is bounded by the round deadline (30s < 60s slice).
    assert engine.wait_timeouts
    assert all(29.0 < timeout <= 30.0 for timeout in engine.wait_timeouts)


def test_wait_slice_defaults_to_a_long_interval():
    """Test that the default wait slice is much longer than a busy poll."""
    engine = FakeEngine([("ok", 1), ("ok", 2)])
    stream = PromptStream(list(range(4)), batch_size=2)
    sample_packed_round(engine, stream, "wf.Path", workflow_kwargs={})
    assert engine.wait_timeouts[0] == DEFAULT_WAIT_SLICE_SECONDS
    assert DEFAULT_WAIT_SLICE_SECONDS >= 5.0


def test_get_logger_name_is_available_for_metrics():
    """Test that worker metrics logger name does not raise."""
    engine = FakeEngine([("ok", 1), ("ok", 2)])
    stream = PromptStream(list(range(3)), batch_size=2, extra_prompts=1)
    batch, _ = sample_packed_round(engine, stream, "wf.Path", workflow_kwargs={})
    assert len(batch) == 2


def test_metrics_reach_the_stats_tracker_as_numbers(monkeypatch):
    """Test that every metric field is stored as a float under ``rollpacker/``."""
    # Arrange: AReaL's named tracker keeps the last scope component as prefix
    # and stores ``float(value)`` per key; it would drop the remaining keys if
    # a non-numeric value were forwarded.
    import sys
    import types

    recorded = {}
    tracker_names = []

    class _Tracker:
        def __init__(self, name):
            tracker_names.append(name)

        def scalar(self, **kwargs):
            for key, value in kwargs.items():
                recorded[f"rollpacker/{key}"] = float(value)

    mod = types.ModuleType("areal.utils.stats_tracker")
    mod.get = _Tracker
    monkeypatch.setitem(sys.modules, "areal.utils.stats_tracker", mod)
    areal_utils = sys.modules.get("areal.utils")
    if areal_utils is not None:
        monkeypatch.setattr(areal_utils, "stats_tracker", mod, raising=False)
    engine = FakeEngine([("ok", 1), ("ok", 2), ("ok", 3)])
    stream = PromptStream(
        list(range(6)), batch_size=2, extra_prompts=1, extra_samples=2
    )

    # Act
    sample_packed_round(engine, stream, "wf.Path", workflow_kwargs={})

    # Assert
    assert tracker_names == ["rollpacker"]
    for field in (
        "step",
        "candidate_groups",
        "accepted_groups",
        "speculative",
        "time_to_full_groups_s",
        "loser_cleanup_s",
        "cancelled_groups",
        "deferred_after_commit",
        "extra_prompts",
        "extra_samples",
        "rolled_back",
    ):
        assert isinstance(recorded.get(f"rollpacker/{field}"), float), field
    assert recorded["rollpacker/kind_short"] == 1.0
    assert recorded["rollpacker/kind_long"] == 0.0
    assert recorded["rollpacker/kind_tail"] == 0.0
    assert recorded["rollpacker/accepted_groups"] == 2.0
    assert "rollpacker/round_kind" not in recorded


def test_metrics_reach_areals_real_stats_tracker():
    """Test that a round adds one value per numeric key to AReaL's tracker."""
    # Arrange: ``_emit_metrics`` treats the stats tracker as optional and
    # swallows its errors, so a value the real tracker rejects would disappear
    # silently. Exercise the real tracker instead of a stand-in; the value
    # counts keep the check independent of rounds recorded by earlier tests.
    stats_tracker = pytest.importorskip("areal.utils.stats_tracker")
    from areal.utils.stats_tracker import DistributedStatsTracker

    tracker = stats_tracker.get("rollpacker")
    assert isinstance(tracker, DistributedStatsTracker)
    engine = FakeEngine([("ok", 1), ("ok", 2), ("ok", 3)])
    stream = PromptStream(
        list(range(6)), batch_size=2, extra_prompts=1, extra_samples=2
    )
    before = {key: len(values) for key, values in tracker.stats.items()}

    # Act
    sample_packed_round(engine, stream, "wf.Path", workflow_kwargs={})

    # Assert
    after = {key: len(values) for key, values in tracker.stats.items()}
    added = {key for key in after if after[key] != before.get(key, 0)}
    assert added == {
        f"rollpacker/{field}"
        for field in (
            "step",
            "candidate_groups",
            "accepted_groups",
            "speculative",
            "time_to_full_groups_s",
            "loser_cleanup_s",
            "cancelled_groups",
            "deferred_after_commit",
            "extra_prompts",
            "extra_samples",
            "replaced_prompts",
            "rolled_back",
            "kind_short",
            "kind_long",
            "kind_tail",
        )
    }
    for key in added:
        assert after[key] - before.get(key, 0) == 1, key
    assert tracker.stats["rollpacker/accepted_groups"][-1] == 2.0
    assert tracker.stats["rollpacker/replaced_prompts"][-1] == 0.0
    assert tracker.stats["rollpacker/kind_short"][-1] == 1.0
    assert tracker.stats["rollpacker/kind_long"][-1] == 0.0


def test_string_filter_is_forwarded_and_not_called_locally():
    """Test that string import-path filters are left to the remote engine."""
    # Arrange
    engine = FakeEngine([("ok", 1), ("ok", 2), ("ok", 3)])
    stream = PromptStream(list(range(6)), batch_size=2, extra_prompts=1)

    # Act
    batch, _ = sample_packed_round(
        engine,
        stream,
        "wf.Path",
        workflow_kwargs={},
        should_accept_fn="some.module.accept",
        should_accept_kwargs={"threshold": 0.5},
    )

    # Assert
    assert len(batch) == 2
    assert engine.submitted[0]["should_accept_fn"] == "some.module.accept"
    assert engine.submitted[0]["should_accept_kwargs"] == {"threshold": 0.5}


def test_string_filter_without_kwargs_forwards_no_kwargs():
    """Test that a string filter without kwargs does not forward an empty dict."""
    engine = FakeEngine([("ok", 1), ("ok", 2)])
    stream = PromptStream(list(range(4)), batch_size=2)
    sample_packed_round(
        engine, stream, "wf.Path", workflow_kwargs={}, should_accept_fn="m.accept"
    )
    assert engine.submitted[0]["should_accept_fn"] == "m.accept"
    assert engine.submitted[0]["should_accept_kwargs"] is None


def test_callable_filter_with_kwargs_is_forwarded_to_the_engine():
    """Test that callable filters and their kwargs are evaluated by the engine."""
    # Arrange
    engine = FakeEngine([("ok", 1), ("ok", 2), ("ok", 3), ("ok", 4)])
    stream = PromptStream(list(range(8)), batch_size=2, extra_prompts=1)

    def accept(traj, *, threshold):
        return traj["data"] >= threshold

    # Act
    batch, winners = sample_packed_round(
        engine,
        stream,
        "wf.Path",
        workflow_kwargs={},
        should_accept_fn=accept,
        should_accept_kwargs={"threshold": 2},
    )

    # Assert
    assert [b["data"] for b in batch] == [2, 3]
    assert winners == [2, 3]
    assert all(s["should_accept_fn"] is accept for s in engine.submitted)
    assert all(s["should_accept_kwargs"] == {"threshold": 2} for s in engine.submitted)


def test_slow_loser_cleanup_is_awaited_before_the_round_returns():
    """Test that a round keeps waiting while cancelled losers clean up."""
    # Arrange
    engine = FakeEngine(
        [("ok", 1), ("ok", 2), ("ok", 3)], quiesce_results=[False, True]
    )
    stream = PromptStream(list(range(6)), batch_size=2, extra_prompts=1)
    metrics = []

    # Act
    batch, winners = sample_packed_round(
        engine, stream, "wf.Path", on_metrics=metrics.append, quiesce_timeout=5.0
    )

    # Assert
    assert [b["data"] for b in batch] == [0, 1]
    assert winners == [0, 1]
    assert engine.quiesce_calls == 2
    assert engine.quiesce_timeouts == [5.0, 5.0]
    assert metrics[0].rolled_back is False


def test_unquiesced_losers_fail_the_round_and_roll_it_back():
    """Test that losers that never quiesce abort the round instead of training."""
    # Arrange
    engine = FakeEngine([("ok", 1), ("ok", 2), ("ok", 3)], quiesce_results=[False] * 6)
    stream = PromptStream(list(range(6)), batch_size=2, extra_prompts=1)
    metrics = []

    # Act
    with pytest.raises(TimeoutError, match="finished cleaning up"):
        sample_packed_round(
            engine, stream, "wf.Path", on_metrics=metrics.append, quiesce_timeout=1.0
        )

    # Assert
    # Two bounded waits, then the round is rolled back instead of handed to
    # the trainer with losers still generating.
    assert engine.quiesce_calls == 2
    assert engine.cancelled  # the losers were cancelled
    assert metrics[-1].rolled_back is True
    assert list(stream._deferred) == []
    assert stream.completed_steps == 0


def test_should_accept_kwargs_validation():
    """Test that non-dict should_accept_kwargs is rejected."""
    engine = FakeEngine([("ok", 1)])
    stream = PromptStream(list(range(2)), batch_size=1)
    with pytest.raises(ValueError):
        sample_packed_round(
            engine,
            stream,
            "wf.Path",
            should_accept_fn=lambda x: True,
            should_accept_kwargs=[("x", 1)],
        )
    assert engine.submitted == []  # rejected before reserving or submitting
    assert not stream.has_pending


def test_should_accept_kwargs_without_filter_is_rejected():
    """Test that kwargs without an acceptance filter are rejected."""
    engine = FakeEngine([("ok", 1)])
    stream = PromptStream(list(range(2)), batch_size=1)
    with pytest.raises(ValueError):
        sample_packed_round(
            engine,
            stream,
            "wf.Path",
            should_accept_kwargs={"threshold": 1},
        )


def test_unsupported_filter_type_is_rejected():
    """Test that neither callables nor import paths are accepted as filters."""
    engine = FakeEngine([("ok", 1)])
    stream = PromptStream(list(range(2)), batch_size=1)
    with pytest.raises(ValueError):
        sample_packed_round(engine, stream, "wf.Path", should_accept_fn=123)
    assert not stream.has_pending


def test_stall_guard_aborts_after_persistent_empty_waits():
    """Test that a round whose candidates keep being rejected is declared stalled."""
    # Arrange: every candidate is rejected, so every wait is empty.
    engine = FakeEngine([("none", 0)] * 20)
    stream = PromptStream(list(range(50)), batch_size=2, extra_prompts=1)
    metrics = []

    # Act
    with pytest.raises(TimeoutError, match="stalled"):
        sample_packed_round(
            engine,
            stream,
            "wf.Path",
            workflow_kwargs={},
            on_metrics=metrics.append,
            max_empty_waits=3,
            stall_timeout=0.0,
        )

    # Assert: the three rejected candidates of the first wave are enough. No
    # replacement is submitted and the reservation is rolled back.
    assert len(engine.submitted) == 3
    assert metrics[0].rolled_back is True
    assert metrics[0].accepted_groups == 0
    assert not stream.has_pending
    assert stream.completed_steps == 0


def test_stall_guard_fires_while_candidates_never_report_a_result():
    """Test that candidates which never finish are declared stalled, not awaited."""
    # Arrange: one group is accepted and the other two never report a result.
    # The wave never drains, so no replacement can be submitted; like AReaL's
    # collection guard, the round must give up instead of waiting for
    # ``wait_timeout``.
    engine = FakeEngine([("ok", 1), ("hang", 0), ("hang", 0)])
    stream = PromptStream(list(range(50)), batch_size=2, extra_prompts=1)
    metrics = []

    # Act
    with pytest.raises(TimeoutError, match="stalled"):
        sample_packed_round(
            engine,
            stream,
            "wf.Path",
            on_metrics=metrics.append,
            max_empty_waits=3,
            stall_timeout=0.0,
        )

    # Assert: the two silent candidates are cancelled and the round rolls back.
    assert len(engine.submitted) == 3
    silent = [engine.submitted[1]["task_id"], engine.submitted[2]["task_id"]]
    assert sorted(engine.cancelled) == sorted(silent)
    assert metrics[-1].rolled_back is True
    assert metrics[-1].accepted_groups == 1
    assert metrics[-1].cancelled_groups == 2
    assert not stream.has_pending
    assert stream.completed_steps == 0


def test_accepted_group_resets_the_empty_wait_streak():
    """Test that an accepted group restarts the stall streak."""
    # Arrange: never three rejections in a row, with a limit of three empty
    # waits and no minimum duration.
    engine = FakeEngine(
        [("none", 0), ("none", 0), ("ok", 1), ("none", 0), ("none", 0), ("ok", 2)]
    )
    stream = PromptStream(list(range(20)), batch_size=2, extra_prompts=1)

    # Act
    batch, winners = sample_packed_round(
        engine,
        stream,
        "wf.Path",
        workflow_kwargs={},
        max_empty_waits=3,
        stall_timeout=0.0,
    )

    # Assert: the initial wave of 3 plus one replacement per drained wave; the
    # accepted groups are prompt 2 and the second replacement (prompt 5).
    assert [b["data"] for b in batch] == [2, 5]
    assert winners == [2, 5]
    assert len(engine.submitted) == 6
    assert stream.completed_steps == 1


def test_stall_bound_never_shrinks_the_wait_below_the_poll_interval():
    """Test that the stall bound cannot turn the wait into a zero-timeout spin."""
    # Arrange: every candidate is rejected and the stall deadline is closer than
    # one poll interval.
    engine = FakeEngine([("none", 0)] * 50000)
    stream = PromptStream(list(range(100000)), batch_size=2, extra_prompts=1)

    # Act
    with pytest.raises(TimeoutError, match="stalled"):
        sample_packed_round(
            engine,
            stream,
            "wf.Path",
            workflow_kwargs={},
            max_empty_waits=3,
            stall_timeout=0.02,
        )

    # Assert
    assert engine.wait_timeouts
    assert all(timeout >= 0.05 for timeout in engine.wait_timeouts)


def test_fast_empty_burst_does_not_abort_the_round():
    """Test that a short all-reject burst is replaced and the round completes."""
    # Arrange
    engine = FakeEngine([("none", 0), ("none", 0), ("none", 0), ("ok", 1), ("ok", 2)])
    stream = PromptStream(list(range(10)), batch_size=2, extra_prompts=1)

    # Act
    batch, _ = sample_packed_round(
        engine,
        stream,
        "wf.Path",
        workflow_kwargs={},
        max_empty_waits=2,
        stall_timeout=DEFAULT_STALL_TIMEOUT_SECONDS,
    )

    # Assert
    assert len(batch) == 2
    assert stream.completed_steps == 1


def test_partial_round_when_stream_has_no_replacements_left():
    """Test that the round returns what it has when the source is exhausted."""
    # Arrange
    engine = FakeEngine([("none", 0), ("ok", 1), ("none", 0)])
    stream = PromptStream(list(range(3)), batch_size=2, restart_epoch_on_exhaust=False)

    # Act
    batch, winners = sample_packed_round(engine, stream, "wf.Path", workflow_kwargs={})

    # Assert
    assert [b["data"] for b in batch] == [1]
    assert winners == [1]
    assert len(engine.submitted) == 3  # prompts 0, 1 and the replacement 2
    assert stream.last_round_metrics.accepted_groups == 1


def test_defaults_mirror_areal_dynamic_collection_stall_rule():
    """Test that the sampler stall defaults equal AReaL's collection guard."""
    from areal.infra.workflow_executor import (  # noqa: E402
        MAX_CONSECUTIVE_EMPTY_ROLLOUT_ROUNDS,
        ROLLOUT_COLLECTION_STALL_TIMEOUT_SECONDS,
    )

    assert DEFAULT_MAX_EMPTY_WAITS == MAX_CONSECUTIVE_EMPTY_ROLLOUT_ROUNDS
    assert DEFAULT_STALL_TIMEOUT_SECONDS == ROLLOUT_COLLECTION_STALL_TIMEOUT_SECONDS


def test_workflow_error_after_reservation_rolls_the_round_back():
    """Test that a workflow which cannot be built releases its reservation."""
    # Arrange: the workflow rejects the sample count planned for the round.
    engine = FakeEngine([("ok", 1), ("ok", 2)])

    class BrokenWorkflow:
        @staticmethod
        def clone_with_extra_samples(extra_samples):
            raise ValueError("unsupported extra samples")

    stream = PromptStream(list(range(6)), batch_size=2, extra_prompts=1)

    # Act
    with pytest.raises(ValueError, match="unsupported extra samples"):
        sample_packed_round(engine, stream, BrokenWorkflow())

    # Assert: nothing was submitted and the transaction is closed again. A
    # later round must not inherit prompts that were never raced.
    assert engine.submitted == []
    assert not stream.has_pending
    assert stream.completed_steps == 0
    assert stream.deferred_count == 0
    batch, winners = sample_packed_round(engine, stream, "wf.Path", workflow_kwargs={})
    assert [b["data"] for b in batch] == [0, 1]
    assert winners == [0, 1]
    assert stream.completed_steps == 1


def test_rollback_metrics_keep_the_count_of_cancelled_losers():
    """Test that losers cancelled during a rollback are counted despite a failed quiesce."""
    # Arrange: the control plane fails with every candidate in flight, and the
    # engine never confirms that the cancelled groups stopped.
    engine = FakeEngine(
        [("ok", 1), ("ok", 2), ("ok", 3)],
        fail_on_wait=True,
        quiesce_results=[False] * 6,
    )
    stream = PromptStream(list(range(6)), batch_size=2, extra_prompts=1)
    metrics = []

    # Act
    with pytest.raises(KeyboardInterrupt):
        sample_packed_round(
            engine, stream, "wf.Path", on_metrics=metrics.append, quiesce_timeout=1.0
        )

    # Assert: the original error is raised; the metrics of the rolled-back
    # round still report the three cancellations that were issued.
    assert sorted(engine.cancelled) == [s["task_id"] for s in engine.submitted]
    assert metrics[-1].rolled_back is True
    assert metrics[-1].accepted_groups == 0
    assert metrics[-1].cancelled_groups == 3
    assert not stream.has_pending
    assert stream.completed_steps == 0


def test_final_step_delivers_b_groups_from_a_larger_deferred_queue():
    """Test that the last step issues only the B deferred prompts it delivers."""
    # Arrange: B=2 with one speculative prompt. Two candidates are rejected and
    # replaced, and the replacement loses the race, so three prompts are
    # deferred when the last of the two steps begins.
    engine = FakeEngine([("none", 0), ("none", 0), ("ok", 1), ("none", 0)])
    stream = PromptStream(list(range(10)), batch_size=2, extra_prompts=1, max_steps=2)
    metrics = []
    batch0, _ = sample_packed_round(
        engine, stream, "wf.Path", on_metrics=metrics.append
    )
    assert [b["data"] for b in batch0] == [2, 4]
    assert stream.state_dict()["deferred"] == [0, 1, 3]
    engine.submitted.clear()

    # Act
    batch1, winners1 = sample_packed_round(
        engine, stream, "wf.Path", on_metrics=metrics.append
    )

    # Assert: the oldest B deferred prompts are issued and delivered; the
    # surplus is neither generated nor dropped, and the round reports it.
    assert [b["data"] for b in batch1] == [0, 1]
    assert winners1 == [0, 1]
    assert [s["data"] for s in engine.submitted] == [0, 1]
    final = metrics[-1]
    assert final.kind == "tail"
    assert final.speculative is False
    assert (final.candidate_groups, final.accepted_groups) == (2, 2)
    assert (final.extra_prompts, final.extra_samples) == (0, 0)
    assert final.deferred_after_commit == 1
    assert stream.state_dict()["deferred"] == [3]
    assert engine.cancelled == []


def test_last_step_stays_non_speculative_when_its_prompts_are_rejected_again():
    """Test that the replacements of the last step are not reported as speculation."""
    # Arrange: the first step rejects two candidates and delivers their
    # replacements, so the two rejected prompts are deferred.
    engine = FakeEngine(
        [
            ("none", 0),
            ("ok", 1),
            ("none", 0),
            ("ok", 1),
        ]
    )
    stream = PromptStream(list(range(10)), batch_size=2, max_steps=2)
    batch0, _ = sample_packed_round(engine, stream, "wf.Path")
    assert [b["data"] for b in batch0] == [1, 3]
    assert stream.state_dict()["deferred"] == [0, 2]
    engine.submitted.clear()
    # The last step issues both; a prompt whose generation keeps failing the
    # filter is rejected again and replaced, like in any other round.
    engine.completion_plan = [("none", 0), ("none", 0), ("ok", 1), ("ok", 1)]
    metrics = []

    # Act
    batch1, winners1 = sample_packed_round(
        engine, stream, "wf.Path", on_metrics=metrics.append
    )

    # Assert: the last step delivers B x G rows without issuing anything
    # beyond its B prompts, and reports the replacements as what they are.
    assert [b["data"] for b in batch1] == [4, 5]
    assert winners1 == [2, 3]  # ordinals in the plan: the two replacements
    assert [s["data"] for s in engine.submitted] == [0, 2, 4, 5]
    assert all(s["workflow_kwargs"]["extra_samples"] == 0 for s in engine.submitted)
    assert engine.cancelled == []
    final = metrics[-1]
    assert final.kind == "tail"
    assert final.speculative is False
    assert (final.candidate_groups, final.accepted_groups) == (4, 2)
    assert (final.extra_prompts, final.replaced_prompts) == (0, 2)
    assert final.deferred_after_commit == 2
    assert stream.state_dict()["deferred"] == [0, 2]
    assert stream.completed_steps == 2


class FailingQuiesceEngine(FakeEngine):
    """Engine whose quiesce wait reports a failure of the rollout backend."""

    def wait_quiesce(self, timeout=30.0):
        self.quiesce_calls += 1
        raise RuntimeError("Background thread failed: worker exited") from WorkerLost()


class WorkerLost(RuntimeError):
    pass


def test_quiesce_failure_is_reported_instead_of_a_cleanup_timeout():
    """Test that an engine failing the quiesce wait fails the round with its error."""
    # Arrange: the winners are in, and confirming that the loser stopped
    # raises the failure the engine recorded (a lost worker).
    engine = FailingQuiesceEngine([("ok", 1), ("ok", 2), ("ok", 3)])
    stream = PromptStream(list(range(6)), batch_size=2, extra_prompts=1)
    metrics = []

    # Act
    with pytest.raises(RuntimeError, match="Background thread failed") as raised:
        stream.rollback_on_error(
            lambda: sample_packed_round(
                engine, stream, "wf.Path", on_metrics=metrics.append
            )
        )

    # Assert: the failure is raised at once, not retried into a timeout that
    # hides it; the round is rolled back like any other failed round.
    assert isinstance(raised.value.__cause__, WorkerLost)
    assert engine.quiesce_calls == 1
    assert metrics[-1].rolled_back is True
    assert not stream.has_pending
    assert stream.completed_steps == 0
