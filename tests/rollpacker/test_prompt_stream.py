# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the RollPacker PromptStream scheduling core."""

from __future__ import annotations

import pytest

from tests.rollpacker._bootstrap import bootstrap

bootstrap()

from areal.rollpacker.prompt_stream import (  # noqa: E402
    PromptStream,
    RollPackerDataLoaderAdapter,
    StreamExhaustedError,
)


def test_short_round_issues_b_plus_extra_fresh_prompts():
    """Test that a short round reserves B+extra fresh prompts with speculation."""
    # Arrange
    stream = PromptStream(
        list(range(20)), batch_size=4, extra_prompts=2, extra_samples=3
    )

    # Act
    plan = stream.reserve()

    # Assert
    assert plan.kind == "short"
    assert plan.is_short and plan.is_speculative
    assert plan.expected_size == 4
    assert plan.candidate_size == 6
    assert plan.prompts == [0, 1, 2, 3, 4, 5]
    assert plan.extra_samples == 3
    assert stream.has_pending and stream.pending_count == 1
    assert stream.pending_plans == (plan,)


def test_short_round_loser_waits_in_deferred_queue_until_b_accumulates():
    """Test that a short-round loser is deferred FIFO, not dropped or reissued."""
    # Arrange
    stream = PromptStream(list(range(50)), batch_size=4, extra_prompts=1)
    plan = stream.reserve()  # [0, 1, 2, 3, 4]

    # Act
    stream.commit(plan, winner_ordinals=[0, 1, 2, 3])  # loser 4 is deferred
    plan2 = stream.reserve()

    # Assert: fewer than B deferred -> the next round is a plain short round
    # of fresh prompts; the loser keeps its FIFO position.
    assert stream.deferred_count == 1
    assert stream.completed_steps == 1
    assert plan2.kind == "short"
    assert plan2.prompts == [5, 6, 7, 8, 9]
    stream.commit(plan2, winner_ordinals=[4, 0, 1, 2])  # loser is prompt 8
    assert list(stream._deferred) == [4, 8]


def test_long_round_triggers_at_b_and_drains_deferred_fifo_with_strict_b():
    """Test that long rounds pull exactly B prompts from the deferred FIFO."""
    # Arrange
    stream = PromptStream(
        list(range(6)), batch_size=2, extra_prompts=2, extra_samples=3
    )
    plan1 = stream.reserve()
    assert plan1.kind == "short" and plan1.prompts == [0, 1, 2, 3]
    stream.commit(plan1, winner_ordinals=[2, 3])
    assert list(stream._deferred) == [0, 1]  # FIFO order preserved

    # Act
    plan2 = stream.reserve()

    # Assert
    assert plan2.kind == "long" and plan2.is_long and not plan2.is_speculative
    assert plan2.prompts == [0, 1]
    assert plan2.expected_size == 2
    assert plan2.candidate_size == 2
    assert plan2.extra_samples == 0
    stream.commit(plan2, winner_ordinals=[0, 1])
    assert stream.stats.long_rounds == 1
    assert stream.deferred_count == 0


def test_long_round_uses_only_deferred_when_queue_has_enough():
    """Test that no source prompts are used while deferred queue >= B."""
    stream = PromptStream(list(range(10)), batch_size=2, extra_prompts=2)
    plan = stream.reserve()  # [0, 1, 2, 3]
    stream.commit(plan, winner_ordinals=[0, 1])  # deferred [2, 3]
    consumed_before = stream.buffer_count
    plan2 = stream.reserve()
    assert plan2.kind == "long"
    assert plan2.prompts == [2, 3]
    assert stream.buffer_count == consumed_before  # untouched source buffer


def test_epoch_boundary_fills_leftover_deferred_into_tail_round():
    """Test that leftover deferred prompts are filled up at an epoch boundary."""
    # Arrange: one loser waiting, only one unread prompt left in the epoch.
    stream = PromptStream(
        list(range(4)), batch_size=2, extra_prompts=1, extra_samples=2
    )
    plan1 = stream.reserve()
    assert plan1.kind == "short" and plan1.prompts == [0, 1, 2]
    stream.commit(plan1, winner_ordinals=[0, 1])  # deferred [2]

    # Act: the round wants 3 prompts but the epoch only has [3] left.
    plan2 = stream.reserve()

    # Assert: the deferred prompt and the epoch remainder form a tail round
    # completed from the next epoch, still speculative.
    assert plan2.kind == "tail" and plan2.is_tail and plan2.is_speculative
    assert plan2.prompts == [2, 3, 0]
    assert plan2.expected_size == 2
    assert plan2.candidate_size == 3
    assert plan2.extra_samples == 2
    assert stream._source_epoch == 1
    assert stream.stats.epochs_completed == 1
    assert stream.epochs_completed == 1
    stream.commit(plan2, winner_ordinals=[0, 1])  # prompts 2 and 3 win
    assert list(stream._deferred) == [0]
    assert stream.stats.tail_rounds == 1


def test_epoch_boundary_tail_keeps_the_candidate_budget_of_a_short_round():
    """Test that a boundary tail round issues at most B + extra prompts."""
    # Arrange: two losers are waiting and the epoch ends with three unread
    # prompts, one more than the round of B + extra = 4 candidates needs.
    stream = PromptStream(
        list(range(11)), batch_size=3, extra_prompts=1, extra_samples=2
    )
    plan1 = stream.reserve()  # [0, 1, 2, 3]
    stream.commit(plan1, winner_ordinals=[1, 2, 3])  # deferred [0]
    plan2 = stream.reserve()  # [4, 5, 6, 7]
    stream.commit(plan2, winner_ordinals=[1, 2, 3])  # deferred [0, 4]

    # Act: the round wants 4 prompts, the epoch only holds [8, 9, 10].
    tail = stream.reserve()

    # Assert: the deferred prompts and the first two unread ones form the tail
    # round; a prompt beyond the budget would only queue behind the others
    # instead of racing them, so it stays buffered for the next round.
    assert tail.kind == "tail"
    assert tail.candidate_size == 4
    assert tail.prompts == [0, 4, 8, 9]
    assert tail.extra_samples == 2
    assert stream.buffer_count == 1
    assert stream._source_epoch == 0  # the epoch did not have to restart
    stream.commit(tail, winner_ordinals=[0, 1, 2])  # deferred [9]
    nxt = stream.reserve()
    assert nxt.kind == "tail"  # one loser is waiting and the epoch is over
    assert nxt.prompts == [9, 10, 0, 1]  # the buffered prompt comes first


def test_round_spans_epoch_boundary_when_source_is_smaller_than_round():
    """Test that a round without deferred prompts is filled across epochs."""
    # Arrange
    stream = PromptStream(list(range(2)), batch_size=2, extra_prompts=2)

    # Act
    plan = stream.reserve()

    # Assert
    assert plan.kind == "short"
    assert plan.prompts == [0, 1, 0, 1]
    assert plan.candidate_size == 4
    assert stream._source_epoch == 1
    assert stream.epochs_completed == 1
    # Rolling the round back also rewinds the epoch it consumed.
    stream.rollback(plan)
    assert stream.epochs_completed == 0 and stream.stats.epochs_completed == 0
    assert stream._source_epoch == 0


def test_final_step_tail_drains_deferred_and_tops_up_to_b_without_speculation():
    """Test that the last step fills leftover deferred prompts into a B round."""
    # Arrange
    stream = PromptStream(
        list(range(10)),
        batch_size=4,
        extra_prompts=2,
        extra_samples=1,
        max_steps=2,
        restart_epoch_on_exhaust=False,
    )
    plan1 = stream.reserve()
    assert plan1.kind == "short"
    assert plan1.prompts == [0, 1, 2, 3, 4, 5]
    stream.commit(plan1, winner_ordinals=[0, 1, 2, 3])  # deferred [4, 5]

    # Act
    plan2 = stream.reserve()

    # Assert: exactly B prompts, no speculation, no deferred prompt left.
    assert plan2.kind == "tail"
    assert not plan2.is_speculative
    assert plan2.expected_size == 4
    assert plan2.candidate_size == 4
    assert plan2.prompts == [4, 5, 6, 7]
    assert plan2.extra_samples == 0
    stream.commit(plan2, winner_ordinals=[0, 1, 2, 3])
    assert stream.deferred_count == 0
    assert stream.completed_steps == 2
    with pytest.raises(StreamExhaustedError):
        stream.reserve()


def test_final_step_issues_at_most_b_deferred_prompts_and_keeps_the_surplus():
    """Test that the last step issues only the B deferred prompts it delivers."""
    # Arrange: candidates replaced after a rejection leave more than B losers.
    stream = PromptStream(list(range(20)), batch_size=2, max_steps=2)
    plan1 = stream.reserve()  # [0, 1]
    stream.extend(plan1, 3)  # rejected candidates replaced: [0, 1, 2, 3, 4]
    stream.commit(plan1, winner_ordinals=[0])  # deferred [1, 2, 3, 4] > B

    # Act
    final = stream.reserve()

    # Assert: the oldest B deferred prompts, neither a fresh prompt nor a
    # surplus one, so that no group is generated only to be cancelled.
    assert final.kind == "tail"
    assert final.prompts == [1, 2]
    assert final.candidate_size == final.expected_size == 2
    assert final.extra_samples == 0
    assert not final.is_speculative
    assert stream.buffer_count == 0

    # The surplus keeps its FIFO order and stays part of the checkpoint.
    stream.commit(final, winner_ordinals=[0, 1])
    assert stream.state_dict()["deferred"] == [3, 4]


def test_surplus_of_the_last_step_is_delivered_when_the_run_continues():
    """Test that a run resumed with more steps consumes the surplus first."""
    # Arrange: two prompts are still deferred when the step budget is reached.
    stream = PromptStream(list(range(20)), batch_size=2, max_steps=2)
    plan1 = stream.reserve()
    stream.extend(plan1, 3)
    stream.commit(plan1, winner_ordinals=[0])
    stream.commit(stream.reserve(), winner_ordinals=[0, 1])
    assert stream.state_dict()["deferred"] == [3, 4]

    # Act: the run is resumed with a larger step budget, so that the next step
    # is an ordinary one again.
    stream.max_steps = 4
    plan = stream.reserve()

    # Assert: a long round delivers the waiting prompts before any fresh one.
    assert plan.kind == "long"
    assert plan.prompts == [3, 4]
    assert plan.extra_samples == 0
    assert not plan.is_speculative
    stream.commit(plan, winner_ordinals=[0, 1])
    assert stream.deferred_count == 0


def test_replacements_leave_the_speculation_of_a_round_unchanged():
    """Test that replacements of rejected candidates are not speculative prompts."""
    # Arrange: a short round with one speculative prompt gets two replacements.
    stream = PromptStream(list(range(20)), batch_size=2, extra_prompts=1)
    plan = stream.reserve()
    assert plan.speculative_prompts == 1 and plan.is_speculative
    added = stream.extend(plan, 2)

    # Act
    stream.commit(plan, winner_ordinals=[0, 1])

    # Assert: the candidate count follows the replacements, the speculative
    # count does not, and the statistics count speculative prompts only.
    assert added == [3, 4]
    assert plan.prompts == [0, 1, 2, 3, 4]
    assert plan.candidate_size == 5
    assert plan.speculative_prompts == 1
    assert plan.is_speculative
    assert stream.stats.speculative_prompts == 1


def test_replacements_keep_a_long_round_non_speculative():
    """Test that a long round issuing replacements is still not speculative."""
    # Arrange: two short rounds leave two deferred prompts for a long round.
    stream = PromptStream(list(range(20)), batch_size=2, extra_prompts=1)
    stream.commit(stream.reserve(), winner_ordinals=[0, 1])  # deferred [2]
    stream.commit(stream.reserve(), winner_ordinals=[0, 1])  # deferred [2, 5]
    plan = stream.reserve()
    assert plan.kind == "long" and plan.prompts == [2, 5]
    stream.extend(plan, 1)

    # Act
    stream.commit(plan, winner_ordinals=[0, 1, 2])

    # Assert
    assert plan.candidate_size == 3
    assert plan.speculative_prompts == 0
    assert not plan.is_speculative
    assert stream.stats.speculative_prompts == 2  # one per short round
    assert stream.stats.long_rounds == 1


def test_penultimate_round_caps_speculation_for_the_final_step():
    """Test that the penultimate round leaves at most B deferred prompts."""
    # Arrange
    stream = PromptStream(list(range(50)), batch_size=4, extra_prompts=3, max_steps=3)
    plan1 = stream.reserve()
    assert plan1.candidate_size == 7  # B + extra_prompts
    stream.commit(plan1, winner_ordinals=[0, 1, 2, 3])  # deferred [4, 5, 6]

    # Act
    plan2 = stream.reserve()  # second of three steps

    # Assert: extra capped to B - len(deferred) = 1 instead of 3.
    assert plan2.kind == "short"
    assert plan2.prompts == [7, 8, 9, 10, 11]
    assert plan2.candidate_size == 5
    stream.commit(plan2, winner_ordinals=[0, 1, 2, 3])  # loser 11 joins the queue
    final = stream.reserve()
    assert final.kind == "tail"
    assert final.prompts == [4, 5, 6, 11]
    assert final.candidate_size == final.expected_size == 4


def test_no_restart_mode_delivers_shrunk_tail_when_source_is_exhausted():
    """Test that without epoch restarts the last round shrinks to what is left."""
    # Arrange
    stream = PromptStream(list(range(3)), batch_size=2, restart_epoch_on_exhaust=False)
    plan1 = stream.reserve()
    assert plan1.prompts == [0, 1]
    stream.commit(plan1, winner_ordinals=[0, 1])

    # Act
    plan2 = stream.reserve()

    # Assert
    assert plan2.kind == "tail"
    assert plan2.expected_size == 1
    assert plan2.prompts == [2]
    stream.commit(plan2, winner_ordinals=[0])
    with pytest.raises(StreamExhaustedError):
        stream.reserve()


def test_empty_source_raises_on_reserve():
    """Test that a stream without any prompt raises StreamExhaustedError."""
    stream = PromptStream(None, batch_size=2)
    assert stream.exhausted
    with pytest.raises(StreamExhaustedError):
        stream.reserve()


def test_rollback_restores_snapshot_and_does_not_advance_steps():
    """Test that rollback restores deferred/buffer/state and counters."""
    # Arrange
    stream = PromptStream(list(range(5)), batch_size=2, extra_prompts=1)
    plan = stream.reserve()
    assert plan.prompts == [0, 1, 2]
    stream.commit(plan, winner_ordinals=[0])  # accepts 1, defers 2
    assert stream.completed_steps == 1
    assert stream.deferred_count == 2

    # Act
    plan2 = stream.reserve()  # long round [1, 2]
    assert plan2.kind == "long"
    stream.rollback(plan2)

    # Assert
    assert stream.has_pending is False
    assert stream.completed_steps == 1
    assert list(stream._deferred) == [1, 2]
    again = stream.reserve()
    assert again.kind == "long" and again.prompts == [1, 2]
    stream.rollback()
    assert not stream.has_pending
    stream.rollback()  # no-op without pending rounds


def test_multi_round_transaction_commits_all_rounds_as_one_step():
    """Test that several reserved rounds commit together and count as one step."""
    # Arrange
    stream = PromptStream(list(range(20)), batch_size=2, extra_prompts=1)
    round1 = stream.reserve()
    round1.winner_ordinals = [0, 1]  # prompts [0, 1, 2]: loser 2
    round2 = stream.reserve()
    round2.winner_ordinals = [0, 1]  # prompts [3, 4, 5]: loser 5
    assert round1.step_index == round2.step_index == 0
    assert stream.pending_count == 2
    assert stream.projected_deferred_count == 2

    # Act
    committed = stream.commit_pending()

    # Assert
    assert committed == [round1, round2]
    assert stream.completed_steps == 1
    assert list(stream._deferred) == [2, 5]
    assert not stream.has_pending
    assert stream.commit_pending() == []
    with pytest.raises(RuntimeError):
        # A single-round commit is ambiguous once several rounds are pending.
        other = PromptStream(list(range(20)), batch_size=2)
        other.reserve()
        pending = other.reserve()
        other.commit(pending)


def test_settle_defers_losers_immediately_and_rollback_withdraws_them():
    """Test that settled losers are visible to planning but not committed."""
    # Arrange
    stream = PromptStream(list(range(20)), batch_size=2, extra_prompts=2)
    round1 = stream.reserve()  # [0, 1, 2, 3]
    before = stream.state_dict()

    # Act
    stream.settle(round1, winner_ordinals=[3, 0])

    # Assert: both losers wait in the live queue, the step is not consumed.
    assert round1.settled is True
    assert round1.winner_ordinals == [3, 0]
    assert list(stream._deferred) == [1, 2]
    assert stream.deferred_count == stream.projected_deferred_count == 2
    assert stream.pending_count == 1 and stream.completed_steps == 0
    assert stream.stats.committed_prompts == 0

    # A checkpoint taken now still replays the whole step.
    assert stream.state_dict()["deferred"] == before["deferred"]

    # Act
    stream.rollback()

    # Assert
    assert stream.deferred_count == 0
    assert not stream.has_pending


def test_commit_counts_a_settled_round_once():
    """Test that committing a settled round neither re-defers nor re-counts."""
    # Arrange
    stream = PromptStream(list(range(10)), batch_size=2, extra_prompts=1)
    plan = stream.reserve()  # [0, 1, 2]
    stream.settle(plan, winner_ordinals=[2, 0])

    # Act
    committed = stream.commit_pending()

    # Assert
    assert committed == [plan]
    assert list(stream._deferred) == [1]
    assert stream.stats.committed_prompts == 2
    assert stream.stats.deferred_prompts == 1
    assert stream.stats.short_rounds == 1
    assert stream.completed_steps == 1


def test_settle_rejects_stale_plans_repeats_and_late_extends():
    """Test that settle only accepts a pending round exactly once."""
    # Arrange
    stream = PromptStream(list(range(10)), batch_size=2, extra_prompts=1)
    plan = stream.reserve()
    stale = PromptStream(list(range(10)), batch_size=2).reserve()

    # Act / Assert
    with pytest.raises(ValueError, match="reserved plan"):
        stream.settle(stale)
    with pytest.raises(IndexError):
        stream.settle(plan, winner_ordinals=[0, 7])
    assert stream.deferred_count == 0  # a failed settle changes nothing
    stream.settle(plan, winner_ordinals=[0, 1])
    with pytest.raises(RuntimeError, match="already deferred"):
        stream.settle(plan, winner_ordinals=[0, 1])
    with pytest.raises(RuntimeError, match="before the losers"):
        stream.extend(plan, 1)


def test_rollback_discards_every_round_of_the_transaction():
    """Test that a failed step restores the pre-step snapshot of the stream."""
    # Arrange
    stream = PromptStream(list(range(20)), batch_size=2, extra_prompts=1)
    first = stream.reserve()
    stream.commit(first, winner_ordinals=[0, 1])  # deferred [2], step 1 done
    before = stream.state_dict()
    round1 = stream.reserve()
    round1.winner_ordinals = [0, 1]
    round2 = stream.reserve()
    round2.winner_ordinals = [0, 1]
    assert stream.pending_count == 2

    # Act
    stream.rollback()

    # Assert
    after = stream.state_dict()
    after.pop("stats")
    before.pop("stats")
    assert after == before
    assert stream.stats.rollbacks == 1
    assert stream.pending_count == 0
    replayed = stream.reserve()
    assert replayed.prompts == [3, 4, 5]
    with pytest.raises(ValueError):
        # Stale plan of the discarded transaction.
        stream.rollback(round1)
    stream.rollback(replayed)
    assert not stream.has_pending


def test_rollback_on_error_rolls_back_open_rounds_and_reraises():
    """Test that rollback_on_error discards pending rounds when the run fails."""

    # Arrange
    def fail():
        raise RuntimeError("advantage computation failed")

    stream = PromptStream(list(range(10)), batch_size=2)
    assert stream.rollback_on_error(lambda: 7) == 7  # success passes through
    stream.reserve()

    # Act / Assert
    with pytest.raises(RuntimeError, match="advantage computation failed"):
        stream.rollback_on_error(fail)
    assert not stream.has_pending
    assert stream.completed_steps == 0


def test_epoch_restart_and_state_dict_roundtrip():
    """Test that state_dict/load_state_dict preserves deferred, buffer and steps."""
    stream = PromptStream(list(range(10)), batch_size=2, extra_prompts=2)
    plan = stream.reserve()
    assert plan.prompts == [0, 1, 2, 3]
    stream.commit(plan, winner_ordinals=[0, 1])  # deferred [2, 3]
    state = stream.state_dict()
    assert state["completed_steps"] == 1
    assert state["deferred"] == [2, 3]

    restored = PromptStream(list(range(10)), batch_size=2, extra_prompts=2)
    restored.load_state_dict(state)
    assert restored.deferred_count == 2
    assert restored.completed_steps == 1
    plan_next = restored.reserve()
    assert plan_next.kind == "long"
    assert plan_next.prompts == [2, 3]


def test_load_state_dict_keeps_the_configured_speculation_budget():
    """Test that a checkpoint restores progress, not scheduling hyperparameters."""
    # Arrange: a checkpoint written by a run with another speculation budget.
    stream = PromptStream(list(range(10)), batch_size=2, extra_prompts=2)
    plan = stream.reserve()
    stream.commit(plan, winner_ordinals=[0, 1])
    state = stream.state_dict()
    state["extra_prompts"] = 5
    state["extra_samples"] = 7

    # Act
    resumed = PromptStream(
        list(range(10)), batch_size=2, extra_prompts=1, extra_samples=3
    )
    resumed.load_state_dict(state)

    # Assert: progress is restored, the current configuration keeps control.
    assert (resumed.extra_prompts, resumed.extra_samples) == (1, 3)
    assert resumed.deferred_count == 2
    assert resumed.completed_steps == 1
    plan = resumed.reserve()
    assert plan.kind == "long"
    assert plan.prompts == [2, 3]

    # A short round of the resumed run speculates with the configured count.
    fresh = PromptStream(
        list(range(10)), batch_size=2, extra_prompts=1, extra_samples=3
    )
    fresh.load_state_dict(PromptStream([], batch_size=2, extra_prompts=5).state_dict())
    assert (fresh.extra_prompts, fresh.extra_samples) == (1, 3)
    plan = fresh.reserve()
    assert plan.kind == "short"
    assert plan.candidate_size == 3
    assert plan.extra_samples == 3


def test_load_state_dict_rejects_a_checkpoint_of_another_batch_size():
    """Test that progress of another B x G layout is refused, not adopted."""
    # Arrange
    state = PromptStream(list(range(10)), batch_size=2).state_dict()
    resumed = PromptStream(list(range(10)), batch_size=4)

    # Act / Assert
    with pytest.raises(ValueError, match="batch size of 2"):
        resumed.load_state_dict(state)
    assert resumed.batch_size == 4


def test_pending_reservation_state_dict_serializes_pre_reservation_snapshot():
    """Test that saving mid-step persists the pre-reservation snapshot."""
    # Arrange
    stream = PromptStream(list(range(6)), batch_size=2, extra_prompts=1)
    first = stream.reserve()
    stream.commit(first, winner_ordinals=[0, 1])
    committed = stream.state_dict()

    # Act
    stream.reserve()
    stream.reserve()

    # Assert
    assert stream.state_dict() == committed
    stream.commit_pending()
    assert stream.state_dict() != committed


def test_invalid_constructor_arguments_raise():
    """Test that invalid PromptStream configuration raises ValueError."""
    with pytest.raises(ValueError):
        PromptStream(list(range(3)), batch_size=0)
    with pytest.raises(ValueError):
        PromptStream(list(range(3)), batch_size=1, extra_prompts=-1)
    with pytest.raises(ValueError):
        PromptStream(list(range(3)), batch_size=1, extra_samples=-1)
    with pytest.raises(ValueError):
        PromptStream(list(range(3)), batch_size=1, max_steps=-1)


def test_invalid_constructor_rejects_bool_and_non_int():
    """Test that bool/float/str numeric args are rejected."""
    with pytest.raises(ValueError):
        PromptStream(list(range(3)), batch_size=True)
    with pytest.raises(ValueError):
        PromptStream(list(range(3)), batch_size=1, extra_prompts=1.5)
    with pytest.raises(ValueError):
        PromptStream(list(range(3)), batch_size=1, extra_samples="1")
    with pytest.raises(ValueError):
        PromptStream(list(range(3)), batch_size=1, max_steps=True)


def test_extend_replaces_rejected_candidates_across_epoch_restart():
    """Test that extend() pulls replacements from the source, restarting epochs."""
    # Arrange
    stream = PromptStream(list(range(3)), batch_size=1)
    plan = stream.reserve()  # [0]

    # Act
    added = stream.extend(plan, 5)

    # Assert
    assert added == [1, 2, 0, 1, 2]
    assert plan.prompts == [0, 1, 2, 0, 1, 2]
    assert plan.candidate_size == 6
    assert stream._source_epoch == 1
    assert stream.extend(plan, 0) == []
    assert stream.deferred_count == 0


def test_extend_rejects_a_plan_that_is_not_the_latest_reservation():
    """Test that extend() only accepts the most recently reserved plan."""
    stream = PromptStream(list(range(10)), batch_size=2)
    first = stream.reserve()
    stream.commit(first, winner_ordinals=[0, 1])
    stream.reserve()
    with pytest.raises(ValueError):
        stream.extend(first, 1)


class _FakeDataLoader:
    def __init__(self, batches):
        self._batches = batches
        self.batch_size = len(batches[0]) if batches else 1
        self.loaded = None

    def __len__(self):
        return len(self._batches)

    def __iter__(self):
        return iter([list(b) for b in self._batches])

    def state_dict(self):
        return {"cursor": 0}

    def load_state_dict(self, state):
        self.loaded = state


def test_dataloader_adapter_embeds_stream_state():
    """Test that the adapter persists RollPacker state via dataloader state_dict."""
    loader = _FakeDataLoader([[1, 2], [3, 4], [5, 6]])
    stream = PromptStream(loader, batch_size=2, extra_prompts=1)
    adapter = RollPackerDataLoaderAdapter(loader, stream)
    assert len(adapter) == 3
    assert adapter.batch_size == 2
    assert adapter.stream is stream
    assert adapter.dataloader is loader

    plan = stream.reserve()
    assert plan.prompts == [1, 2, 3]
    stream.commit(plan, winner_ordinals=[0, 1])
    saved = adapter.state_dict()
    assert "rollpacker" in saved
    assert saved["rollpacker"]["deferred"] == [3]

    loader2 = _FakeDataLoader([[1, 2], [3, 4], [5, 6]])
    stream2 = PromptStream(loader2, batch_size=2, extra_prompts=1)
    adapter2 = RollPackerDataLoaderAdapter(loader2, stream2)
    adapter2.load_state_dict(saved)
    assert stream2.deferred_count == stream.deferred_count
    assert stream2.completed_steps == 1
    assert loader2.loaded == {"cursor": 0}


class _StatefulLoader:
    def __init__(self, batches):
        self._batches = batches
        self.batch_size = len(batches[0]) if batches else 1
        self.cursor = 0
        self.loaded = []
        # Sampler epoch at every state_dict() call.
        self.read_epochs = []
        self.epoch = 0
        # Cursor the next iterator fast-forwards to, as after restoring the
        # state of a stateful dataloader.
        self._resume_at = 0

    class _Sampler:
        def __init__(self, owner):
            self.owner = owner
            self.epoch = 0
            self.set_epoch_calls = []

        def set_epoch(self, epoch):
            self.epoch = epoch
            self.set_epoch_calls.append(epoch)
            self.owner.epoch = epoch

    @property
    def sampler(self):
        if not hasattr(self, "_sampler"):
            self._sampler = self._Sampler(self)
        return self._sampler

    def __len__(self):
        return len(self._batches)

    def __iter__(self):
        def gen():
            # Like a real AReaL dataloader, a fresh iterator starts a new epoch
            # from the beginning and one created after a restore skips the
            # batches the restored state already yielded; state_dict() reports
            # the progress cursor.
            index, self._resume_at = self._resume_at, 0
            while index < len(self._batches):
                batch = list(self._batches[index])
                index += 1
                self.cursor = index
                yield batch

        return gen()

    def state_dict(self):
        self.read_epochs.append(self.sampler.epoch)
        return {"cursor": self.cursor, "epoch": self.epoch}

    def load_state_dict(self, state):
        self.loaded.append(dict(state))
        self.cursor = state["cursor"]
        self.epoch = state["epoch"]
        self._resume_at = state["cursor"]


def test_building_the_stream_does_not_read_the_dataloader_state():
    """Test that the dataloader state is first read when a transaction begins."""
    loader = _StatefulLoader([[1, 2], [3, 4]])
    stream = PromptStream(loader, batch_size=2, extra_prompts=0)
    # Reading the state of a real dataloader starts its iterator and workers.
    assert loader.read_epochs == []

    plan = stream.reserve()

    assert set(loader.read_epochs) == {0}
    assert plan.prompts == [1, 2]


def test_first_rollback_restores_initial_dataloader_state():
    """Test that rolling back the first reservation restores the source cursor."""
    loader = _StatefulLoader([[1, 2], [3, 4], [5, 6]])
    stream = PromptStream(loader, batch_size=2, extra_prompts=0)
    plan = stream.reserve()
    assert plan.prompts == [1, 2]
    assert loader.cursor == 1
    stream.rollback(plan)
    assert loader.loaded[-1] == {"cursor": 0, "epoch": 0}
    assert loader.cursor == 0
    assert stream.reserve().prompts == [1, 2]


def test_rollback_replays_the_prompts_of_the_rolled_back_round():
    """Test that a rolled-back round is drawn again from the restored cursor."""
    loader = _StatefulLoader([[1, 2], [3, 4], [5, 6]])
    stream = PromptStream(loader, batch_size=2, extra_prompts=0)
    stream.commit(stream.reserve(), winner_ordinals=[0, 1])
    plan = stream.reserve()
    assert plan.prompts == [3, 4]

    stream.rollback(plan)
    replayed = stream.reserve()

    assert loader.loaded[-1] == {"cursor": 1, "epoch": 0}
    assert replayed.prompts == [3, 4]


def test_epoch_restart_advances_sampler_epoch_and_roundtrips_state():
    """Test that source restart advances sampler epoch and state preserves it."""
    loader = _StatefulLoader([[1, 2]])
    stream = PromptStream(loader, batch_size=2, extra_prompts=0)
    plan = stream.reserve()
    stream.commit(plan, winner_ordinals=[0, 1])
    # Exhausted source restarts on the next reserve -> new epoch.
    plan2 = stream.reserve()
    assert plan2.prompts == [1, 2]
    assert plan2.kind == "short"
    assert stream._source_epoch == 1
    assert loader.sampler.epoch == 1
    stream.commit(plan2, winner_ordinals=[0, 1])
    state = stream.state_dict()
    assert state["source_epoch"] == 1

    loader2 = _StatefulLoader([[1, 2]])
    restored = PromptStream(loader2, batch_size=2, extra_prompts=0)
    restored.load_state_dict(state)
    assert restored._source_epoch == 1
    assert loader2.sampler.epoch == 1


def test_adapter_load_without_dataloader_state_keeps_loader_untouched():
    """Test that adapter skips dataloader.load_state_dict for empty inner state."""
    loader = _StatefulLoader([[1, 2], [3, 4]])
    stream = PromptStream(loader, batch_size=2, extra_prompts=0)
    adapter = RollPackerDataLoaderAdapter(loader, stream)
    plan = stream.reserve()
    stream.commit(plan, winner_ordinals=[0, 1])
    saved = adapter.state_dict()
    only_stream = {"rollpacker": saved["rollpacker"]}
    loader2 = _StatefulLoader([[1, 2], [3, 4]])
    stream2 = PromptStream(loader2, batch_size=2, extra_prompts=0)
    adapter2 = RollPackerDataLoaderAdapter(loader2, stream2)
    adapter2.load_state_dict(only_stream)
    # The adapter itself does not pass an empty dataloader state; the stream
    # still restores its embedded source cursor through loader2.
    assert len(loader2.loaded) == 1
    assert loader2.loaded[0]["cursor"] == 1
    assert stream2.completed_steps == 1


def test_adapter_load_of_a_checkpoint_without_stream_state_adopts_the_cursor():
    """Test that resuming a checkpoint written without RollPacker cannot rewind it."""
    # Arrange: a run trained without the plugin stopped after two batches.
    loader = _StatefulLoader([[1, 2], [3, 4], [5, 6]])
    stream = PromptStream(loader, batch_size=2, extra_prompts=0)
    adapter = RollPackerDataLoaderAdapter(loader, stream)

    # Act
    adapter.load_state_dict({"cursor": 2, "epoch": 0})
    plan = stream.reserve()
    stream.rollback(plan)

    # Assert: the rollback restores the resumed position, not the position the
    # dataloader had when the stream was created.
    assert plan.prompts == [5, 6]
    assert loader.loaded[-1] == {"cursor": 2, "epoch": 0}
    assert loader.cursor == 2
    assert stream.reserve().prompts == plan.prompts


def test_checkpoint_without_stream_state_resumes_with_the_epoch_set_after_the_load():
    """Test that a checkpoint without stream state resumes with the restored epoch."""
    # Arrange: RecoverHandler loads the dataloader state, then sets the sampler
    # epoch, and only then is the recovery complete.
    loader = _StatefulLoader([[1, 2]])
    stream = PromptStream(loader, batch_size=2, extra_prompts=0)
    adapter = RollPackerDataLoaderAdapter(loader, stream)
    adapter.load_state_dict({"cursor": 0, "epoch": 0})
    loader.sampler.set_epoch(3)

    # Act
    plan = stream.reserve()

    # Assert: the first round is drawn with the restored epoch, not epoch 0.
    assert plan.prompts == [1, 2]
    assert stream._source_epoch == 3
    assert loader.sampler.epoch == 3


def test_checkpoint_without_stream_state_is_adopted_after_the_sampler_epoch():
    """Test that the restored dataloader state is not read before the sampler epoch."""
    # Arrange: a stateful dataloader fixes the sample order of an epoch when
    # its state is first read, so the stream must read it only after
    # RecoverHandler set the sampler epoch of the checkpoint.
    loader = _StatefulLoader([[1, 2], [3, 4]])
    stream = PromptStream(loader, batch_size=2, extra_prompts=0)
    adapter = RollPackerDataLoaderAdapter(loader, stream)
    loader.read_epochs.clear()

    # Act
    adapter.load_state_dict({"cursor": 1, "epoch": 0})
    reads_after_load = list(loader.read_epochs)
    loader.sampler.set_epoch(4)
    plan = stream.reserve()

    # Assert: nothing was read at load time; the round adopted the final
    # position and a rollback restores it.
    assert reads_after_load == []
    assert plan.prompts == [3, 4]
    assert loader.read_epochs and set(loader.read_epochs) == {4}
    stream.rollback(plan)
    assert loader.loaded[-1] == {"cursor": 1, "epoch": 4}
    assert stream.reserve().prompts == plan.prompts


def test_checkpoint_with_stream_state_keeps_the_epoch_of_the_stream():
    """Test that a resumed stream keeps the epoch of its own transaction base."""
    # Arrange: a checkpoint with stream state is resumed. RecoverHandler applies
    # the raw sampler epoch of the checkpoint afterwards, which can be ahead of
    # the epoch the stream saved when the checkpoint interrupted a step that had
    # already started a new epoch. The fake only records the epoch it is asked
    # for; that the replay follows the order of that epoch is checked with the
    # real dataloader in test_dataloader_resume.py.
    loader = _StatefulLoader([[1, 2], [3, 4], [5, 6]])
    stream = PromptStream(loader, batch_size=2, extra_prompts=0)
    adapter = RollPackerDataLoaderAdapter(loader, stream)
    stream.commit(stream.reserve(), winner_ordinals=[0, 1])
    saved = adapter.state_dict()
    assert saved["rollpacker"]["source_epoch"] == 0
    loader2 = _StatefulLoader([[1, 2], [3, 4], [5, 6]])
    stream2 = PromptStream(loader2, batch_size=2, extra_prompts=0)
    adapter2 = RollPackerDataLoaderAdapter(loader2, stream2)
    adapter2.load_state_dict(saved)
    assert stream2._source_epoch == 0
    loader2.sampler.set_epoch(7)

    # Act
    plan2 = stream2.reserve()

    # Assert: the stream keeps the epoch of its own snapshot and draws the
    # round with it; the epoch set afterwards on the sampler is not its base.
    assert plan2.prompts == [3, 4]
    assert stream2._source_epoch == 0
    assert loader2.sampler.epoch == 0


def test_load_state_dict_keeps_the_configured_step_limit():
    """Test that the step limit of the current configuration is kept on resume."""
    # Arrange
    stream = PromptStream(list(range(10)), batch_size=2, max_steps=10)
    plan = stream.reserve()
    stream.commit(plan, winner_ordinals=[0, 1])
    state = stream.state_dict()
    assert state["max_steps"] == 10

    # Act
    resumed = PromptStream(list(range(10)), batch_size=2, max_steps=2)
    resumed.load_state_dict(state)

    # Assert: one step is left and it is the final one, so it does not speculate.
    assert resumed.max_steps == 2
    assert resumed.steps_remaining == 1
    assert resumed.reserve().kind == "tail"
