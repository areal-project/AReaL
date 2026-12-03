# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks for v1 rollout timing attribution."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from tests.test_teacher_rtensor_cleanup import _trainer

from areal.experimental.openai.proxy.session_trace import ProxySessionTrace
from areal.infra.controller.train_controller import TrainController
from areal.utils import stats_tracker
from areal.utils.rollout_timeperf import (
    RolloutTraceObserver,
    SessionTiming,
)


def _observer() -> RolloutTraceObserver:
    return RolloutTraceObserver([], "test-key", Mock())


def test_attribute_step_concurrent_sessions_splits_wall_time_by_active_count():
    """Two generating sessions and one post_process session split 60s as 40/20."""
    observer = _observer()
    for session_id, phase in (
        ("a", "generate"),
        ("b", "generate"),
        ("c", "post_process"),
    ):
        session = SessionTiming(session_id)
        session.apply({"kind": "session_start", "at": 0.0})
        if phase == "generate":
            session.apply({"kind": "generate_start", "at": 0.0})
        else:
            session.apply(
                {
                    "kind": "phase_interval",
                    "at": 0.0,
                    "phase": "post_process",
                    "started_at": 0.0,
                    "ended_at": 60.0,
                }
            )
        observer._sessions[("proxy", session_id)] = session

    result = observer.attribute_step(0.0, 60.0, 60.0)

    assert result["generate"] == pytest.approx(40.0)
    assert result["post_process"] == pytest.approx(20.0)
    assert result["other"] == pytest.approx(0.0)
    assert sum(result.values()) == pytest.approx(60.0)


def test_attribute_step_sglang_mode_uses_only_server_generate_intervals():
    """Client wait outside the SGLang reported span belongs to other."""
    observer = _observer()
    observer.use_sglang_server_timing = True
    session = SessionTiming("a")
    for event in (
        {"kind": "session_start", "at": 0.0},
        {"kind": "generate_start", "at": 0.0},
        {"kind": "generate_end", "at": 50.0},
        {
            "kind": "phase_interval",
            "at": 50.0,
            "phase": "server_generate",
            "started_at": 10.0,
            "ended_at": 40.0,
            "source_id": "session:1",
        },
        {"kind": "session_end", "at": 60.0},
    ):
        session.apply(event)
    observer._sessions[("proxy", "a")] = session

    result = observer.attribute_step(0.0, 60.0, 60.0)

    assert result["generate"] == pytest.approx(30.0)
    assert result["other"] == pytest.approx(30.0)
    assert sum(result.values()) == pytest.approx(60.0)


def test_attribute_step_sglang_report_wins_over_overlapping_client_phase():
    """A delayed proxy phase event cannot hide a completed server interval."""
    observer = _observer()
    observer.use_sglang_server_timing = True
    session = SessionTiming("a")
    session.apply({"kind": "session_start", "at": 0.0})
    session.apply(
        {
            "kind": "phase_interval",
            "at": 60.0,
            "phase": "pre_process",
            "started_at": 0.0,
            "ended_at": 60.0,
        }
    )
    session.apply(
        {
            "kind": "phase_interval",
            "at": 40.0,
            "phase": "server_generate",
            "started_at": 10.0,
            "ended_at": 40.0,
            "source_id": "a:1.1",
        }
    )
    session.apply({"kind": "session_end", "at": 60.0})
    observer._sessions[("proxy", "a")] = session

    result = observer.attribute_step(0.0, 60.0, 60.0)

    assert result["generate"] == pytest.approx(30.0)
    assert result["pre_process"] == pytest.approx(30.0)


def test_attribute_step_clips_sessions_and_assigns_unobserved_time_to_other():
    """Only explicit intervals inside the trainer's rollout scope are counted."""
    observer = _observer()
    session = SessionTiming("a")
    for event in (
        {"kind": "session_start", "at": -20.0},
        {"kind": "generate_start", "at": -10.0},
        {"kind": "generate_end", "at": 20.0},
        {
            "kind": "phase_interval",
            "at": 20.0,
            "phase": "post_process",
            "started_at": 20.0,
            "ended_at": 40.0,
        },
        {"kind": "session_end", "at": 50.0},
    ):
        session.apply(event)
    observer._sessions[("proxy", "a")] = session

    result = observer.attribute_step(0.0, 60.0, 61.0)

    assert result["generate"] == pytest.approx(61.0 / 3.0)
    assert result["post_process"] == pytest.approx(61.0 / 3.0)
    assert result["other"] == pytest.approx(61.0 / 3.0)
    assert sum(result.values()) == pytest.approx(61.0)


def test_proxy_trace_deduplicates_phase_intervals():
    """Repeated reporting of the same phase interval does not create duplicates."""
    trace = ProxySessionTrace()
    session_uuid = trace.start_session("session")
    trace.begin_generate(session_uuid)
    trace.end_generate(session_uuid)
    assert trace.record_phase(session_uuid, "pre_process", 10.0, None, source_id="1")
    assert trace.record_phase(session_uuid, "pre_process", 10.0, None, source_id="1")
    assert trace.record_phase(session_uuid, "pre_process", 10.0, 20.0, source_id="1")
    events = trace.events_after(0)["events"]

    assert sum(event["kind"] == "phase_interval" for event in events) == 2
    assert events[-1]["ended_at"] == 20.0


def _mock_proxy(monkeypatch, handler):
    client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: client(transport=httpx.MockTransport(handler), **kwargs),
    )


def test_poll_keeps_reused_session_ids_until_pruned(monkeypatch):
    events = [
        {"kind": "session_start", "at": 0, "session_uuid": "old"},
        {"kind": "generate_start", "at": 0, "session_uuid": "old"},
        {"kind": "session_end", "at": 8, "session_uuid": "old"},
        {"kind": "session_start", "at": 8, "session_uuid": "new"},
        {
            "kind": "phase_interval",
            "at": 10,
            "session_uuid": "new",
            "phase": "post_process",
            "started_at": 8,
            "ended_at": 10,
        },
    ]
    batch = {
        "events": [dict(event, session_id="task") for event in events],
        "next_cursor": len(events),
        "latest_seq": len(events),
    }
    _mock_proxy(monkeypatch, lambda request: httpx.Response(200, json=batch))
    observer = RolloutTraceObserver(["http://proxy"], "key", Mock())
    assert observer.poll_once()
    result = observer.attribute_step(0, 10, 10)
    assert (result["generate"], result["post_process"]) == (8, 2)
    assert {session.session_id for session in observer._sessions.values()} == {"task"}
    observer.prune_completed(8)
    assert list(observer._sessions) == [("http://proxy", "new")]


def test_proxy_trace_rejects_late_events_for_ended_uuid():
    trace = ProxySessionTrace()
    old = trace.start_session("task")
    trace.begin_generate(old)
    trace.end_session(old)
    new = trace.start_session("task")
    trace.begin_generate(new)
    cursor = trace.events_after(0)["next_cursor"]

    assert not trace.record_phase(old, "post_process", 1, 2)
    trace.begin_generate(old)
    trace.end_generate(old)
    trace.end_session(old)
    assert trace.events_after(cursor)["events"] == []
    assert trace.record_phase(new, "post_process", 1, 2, backend=None)
    trace.end_generate(new)
    trace.end_session(new)
    events = trace.events_after(0)["events"]
    assert all(event["session_id"] == "task" for event in events)
    assert [(e["session_uuid"], e["kind"]) for e in events] == [
        (old, "session_start"),
        (old, "generate_start"),
        (old, "generate_end"),
        (old, "session_end"),
        (new, "session_start"),
        (new, "generate_start"),
        (new, "phase_interval"),
        (new, "generate_end"),
        (new, "session_end"),
    ]
    assert "backend" not in events[6]


@pytest.mark.parametrize("finished_before_commit", [False, True])
def test_sglang_generation_spans_two_rollout_windows(finished_before_commit):
    observer = _observer()
    observer.use_sglang_server_timing = True
    session = SessionTiming("task", started_at=0, generate_started_at=0)
    observer._sessions[("proxy", "uuid")] = session

    def finish():
        session.apply({"kind": "generate_end", "at": 20})
        session.apply(
            {
                "kind": "phase_interval",
                "at": 20,
                "phase": "server_generate",
                "started_at": 0,
                "ended_at": 20,
            }
        )

    if finished_before_commit:
        finish()
    first = observer.attribute_step(0, 10, 10)
    assert first["generate"] == (10 if finished_before_commit else 0)
    assert first["generate_pending"] == (0 if finished_before_commit else 10)
    assert first["other"] == 0
    observer.prune_completed(10)
    if not finished_before_commit:
        finish()
    second = observer.attribute_step(10, 30, 20)
    assert (second["generate"], second["generate_pending"], second["other"]) == (
        10,
        0,
        10,
    )


def test_slow_poll_preserves_snapshot_and_bounds_trainer_wait(monkeypatch):
    stalled = threading.Event()
    release = threading.Event()

    def proxy(request):
        if request.url.params["after"] == "0":
            events = [
                {"kind": "session_start", "session_id": "legacy", "at": 0},
                {"kind": "generate_start", "session_id": "legacy", "at": 1},
            ]
            return httpx.Response(
                200, json={"events": events, "next_cursor": 2, "latest_seq": 2}
            )
        stalled.set()
        release.wait(2)
        raise httpx.ReadTimeout("slow proxy")

    _mock_proxy(monkeypatch, proxy)
    observer = RolloutTraceObserver(["http://proxy"], "key", Mock())
    assert not observer.wait_for_poll(observer.request_poll(), timeout=10)
    # Seed a usable snapshot, then block the background collector at the endpoint.
    assert observer.poll_once()
    observer.start()
    try:
        assert stalled.wait(1)
        started = time.monotonic()
        target = observer.request_poll()
        assert not observer.wait_for_poll(target, timeout=0.02)
        result = observer.attribute_step(0, 10, 10)
        assert time.monotonic() - started < 0.5
        assert result["generate"] == 9
        release.set()
        assert not observer.wait_for_poll(target, timeout=1)
        assert observer._completed_generation >= target
        assert observer.attribute_step(0, 10, 10) == result
    finally:
        release.set()
        observer.close()


@pytest.mark.parametrize("awex,sglang", [(True, True), (False, True), (False, False)])
def test_trainer_commits_deferred_rollout_breakdown(monkeypatch, awex, sglang):
    """A timing learned during evaluation must reach the same commit as its parent."""
    tracker = stats_tracker.DistributedStatsTracker()
    monkeypatch.setattr(stats_tracker, "TRACKERS", {"": tracker})
    monkeypatch.setattr(stats_tracker, "record_timing", tracker.record_timing)
    monkeypatch.setenv("AREAL_SPMD_MODE", "0")
    trainer = _trainer(teacher=None)
    trainer.config.scheduler = SimpleNamespace(type="local")
    trainer.config.total_train_steps = 1
    trainer.config.actor.weight_update_mode = "awex" if awex else "xccl"
    trainer.actor.prepare_batch.return_value = [{}]
    trainer.actor._custom_function_call.return_value = {}
    trainer.actor.export_stats.side_effect = lambda: TrainController.export_stats(
        trainer.actor
    )
    trainer.eval_rollout = None
    trainer.rollout.export_stats.return_value = {}
    trainer.stats_logger = Mock()
    # Use both production export paths with worker RPC isolated.
    del (
        trainer._prepare_awex_evaluation,
        trainer._export_stats_then_restore_awex_rollout,
    )
    observer = _observer()
    observer.use_sglang_server_timing = sglang
    trainer._rollout_trace_observer = observer
    session = SessionTiming("task", started_at=0, generate_started_at=0)
    observer._sessions[("proxy", "uuid")] = session
    poll = Mock(side_effect=[1, 2])
    monkeypatch.setattr(observer, "request_poll", poll)
    wait = Mock(return_value=False)
    monkeypatch.setattr(observer, "wait_for_poll", wait)

    def evaluate(**kwargs):
        assert poll.call_count == 1
        if awex:
            assert "timeperf/rollout" not in stats_tracker.get().stats
        now = time.time()
        session.apply({"kind": "generate_end", "at": now})
        session.apply(
            {
                "kind": "phase_interval",
                "phase": "server_generate",
                "at": now,
                "started_at": 0,
                "ended_at": now,
            }
        )

    trainer._evaluate.side_effect = evaluate
    trainer.train(workflow=object())

    assert poll.call_count == 2
    wait.assert_called_once_with(2, timeout=0.5)
    trainer.stats_logger.commit.assert_called_once()
    stats = trainer.stats_logger.commit.call_args.args[-1]
    assert stats["timeperf/rollout"] > 0
    assert stats["timeperf/rollout/generate"] == pytest.approx(
        stats["timeperf/rollout"]
    )
    assert stats["timeperf/rollout/other"] == 0
    if sglang:
        assert stats["timeperf/rollout/generate_pending"] == 0
    else:
        assert "timeperf/rollout/generate_pending" not in stats


def test_pending_generate_yields_to_explicit_and_measured_intervals():
    observer = _observer()
    observer.use_sglang_server_timing = True
    session = SessionTiming("public", started_at=0, generate_started_at=0)
    session.phase_intervals = {
        ("pre_process", "sibling", 2): 7,
        ("server_generate", "rid", 5): 8,
    }
    observer._sessions[("proxy", "uuid")] = session
    result = observer.attribute_step(0, 10, 10)
    assert result["pre_process"] == 3
    assert result["generate"] == 3
    assert result["generate_pending"] == 4
    assert sum(result.values()) == 10


def test_poll_request_wakes_idle_collector_and_close_wakes_it_again():
    observer = _observer()
    observer.start()
    try:
        target = observer.request_poll()
        assert observer.wait_for_poll(target, timeout=1)
        target = observer.request_poll()
        assert observer.wait_for_poll(target, timeout=1)
    finally:
        thread = observer._thread
        observer.close()
    assert not thread.is_alive()
