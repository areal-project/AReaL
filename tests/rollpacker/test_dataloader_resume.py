# SPDX-License-Identifier: Apache-2.0
"""RollPacker stream tests with the stateful dataloader AReaL trains with.

That dataloader is torchdata's ``StatefulDataLoader`` over a shuffled
``DistributedSampler``. Its state does not hold the samples of an epoch, only
the position: a restored iterator is fast-forwarded through the order of the
sampler epoch that is current when the iterator is created. The lightweight
dataloader fakes of ``test_prompt_stream.py`` cannot model this, so resume and
rollback are checked here against the real dataloader (CPU is enough).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from torch.utils.data import DistributedSampler

from tests.rollpacker._bootstrap import bootstrap

bootstrap()

from areal.rollpacker.prompt_stream import (  # noqa: E402
    PromptStream,
    RollPackerDataLoaderAdapter,
)

PROMPTS = 12
BATCH_SIZE = 2
BATCHES_PER_EPOCH = PROMPTS // BATCH_SIZE


def _stateful_dataloader_cls():
    """The real ``StatefulDataLoader``, or ``None`` when only a stub is installed."""
    from torchdata.stateful_dataloader import StatefulDataLoader

    if not callable(getattr(StatefulDataLoader, "state_dict", None)):
        return None  # the offline bootstrap stubs torchdata when it is missing
    return StatefulDataLoader


StatefulDataLoader = _stateful_dataloader_cls()

pytestmark = pytest.mark.skipif(
    StatefulDataLoader is None, reason="torchdata is not installed"
)


def _sampler_epoch_key() -> str:
    """Name under which ``RecoverHandler`` stores the sampler epoch."""
    recover_py = Path(__file__).resolve().parents[2] / "areal" / "utils" / "recover.py"
    source = recover_py.read_text(encoding="utf-8")
    match = re.search(r'^\s*_SAMPLER_EPOCH_KEY\s*=\s*"([^"]+)"', source, re.MULTILINE)
    assert match, "RecoverHandler._SAMPLER_EPOCH_KEY was renamed"
    return match.group(1)


def _dataloader_of(prompts, batch_size):
    dataset = list(range(prompts))
    return StatefulDataLoader(
        dataset,
        batch_size=batch_size,
        sampler=DistributedSampler(dataset, 1, 0, shuffle=True, seed=0, drop_last=True),
        drop_last=True,
        num_workers=0,
        collate_fn=lambda samples: samples,
    )


def _dataloader():
    return _dataloader_of(PROMPTS, BATCH_SIZE)


def _epoch_prompts(epoch, prompts=PROMPTS, batch_size=BATCH_SIZE):
    """Batches of one epoch in the order an uninterrupted run receives them."""
    loader = _dataloader_of(prompts, batch_size)
    loader.sampler.set_epoch(epoch)
    return [list(batch) for batch in loader]


def _recover(loader, adapter, info):
    """Load a checkpoint the way ``RecoverHandler.load`` does."""
    state = dict(info)
    sampler_epoch = state.pop(_sampler_epoch_key(), None)
    adapter.load_state_dict(state)
    sampler = getattr(loader, "sampler", None)
    if sampler_epoch is not None and isinstance(sampler, DistributedSampler):
        sampler.set_epoch(sampler_epoch)


def _resumed_stream_of(
    prompts=PROMPTS, batch_size=BATCH_SIZE, stream_batch_size=BATCH_SIZE
):
    """A fresh dataloader and stream, as a resumed process creates them."""
    loader = _dataloader_of(prompts, batch_size)
    stream = PromptStream(loader, batch_size=stream_batch_size)
    return loader, stream, RollPackerDataLoaderAdapter(loader, stream)


def _resumed_stream():
    return _resumed_stream_of()


@pytest.mark.parametrize(("epoch", "trained"), [(0, 3), (2, 4)])
def test_checkpoint_without_rollpacker_resumes_where_the_run_stopped(epoch, trained):
    """Test that a checkpoint of a run without RollPacker resumes in the same order."""
    # Arrange: a run without the plugin stopped after some batches of an epoch.
    loader = _dataloader()
    loader.sampler.set_epoch(epoch)
    batches = iter(loader)
    for _ in range(trained):
        next(batches)
    info = dict(loader.state_dict())
    info[_sampler_epoch_key()] = loader.sampler.epoch
    expected = _epoch_prompts(epoch)[trained]

    resumed, stream, adapter = _resumed_stream()
    _recover(resumed, adapter, info)

    # Act
    plan = stream.reserve()
    stream.rollback(plan)
    replayed = stream.reserve()

    # Assert: the resumed run continues with the prompts the stopped run would
    # have trained on next, also after a rolled-back step.
    assert plan.prompts == expected
    assert replayed.prompts == expected
    assert resumed.sampler.epoch == epoch


def test_building_the_stream_does_not_start_the_dataloader():
    """Test that the dataloader is started by the first round, not by the stream."""
    # Arrange: torchdata creates the iterator, and with it the worker
    # processes, when the state of the dataloader is first read.
    loader = _dataloader()
    stream = PromptStream(loader, batch_size=BATCH_SIZE)
    assert getattr(loader, "_iterator", "missing") is None

    # Act
    plan = stream.reserve()

    # Assert
    assert plan.prompts == _epoch_prompts(0)[0]
    assert getattr(loader, "_iterator", "missing") is not None


def test_checkpoint_with_rollpacker_replays_the_interrupted_step():
    """Test that a checkpoint written inside a step resumes with the same prompts."""
    # Arrange: one step is committed and the next round reserved when the
    # checkpoint is written.
    epoch = 2
    loader = _dataloader()
    loader.sampler.set_epoch(epoch)
    stream = PromptStream(loader, batch_size=BATCH_SIZE)
    adapter = RollPackerDataLoaderAdapter(loader, stream)
    stream.commit(stream.reserve(), winner_ordinals=list(range(BATCH_SIZE)))
    stream.reserve()
    info = dict(adapter.state_dict())
    info[_sampler_epoch_key()] = loader.sampler.epoch
    expected = _epoch_prompts(epoch)[1]

    resumed, stream2, adapter2 = _resumed_stream()
    _recover(resumed, adapter2, info)

    # Act
    plan = stream2.reserve()

    # Assert: the interrupted step starts again with its own prompts.
    assert plan.prompts == expected
    assert plan.step_index == 1


@pytest.mark.parametrize("checkpoint_first", [False, True])
def test_first_round_follows_the_epoch_the_stream_was_built_with(checkpoint_first):
    """Test that the first round and its replay use the epoch of the stream."""
    # Arrange: the sampler is moved to another epoch after the stream was
    # built. Reading the state of the dataloader creates its iterator in the
    # order of the epoch that is current then, and every later round reuses it.
    loader = _dataloader()
    stream = PromptStream(loader, batch_size=BATCH_SIZE)
    adapter = RollPackerDataLoaderAdapter(loader, stream)
    loader.sampler.set_epoch(3)
    if checkpoint_first:
        adapter.state_dict()

    # Act
    plan = stream.reserve()
    stream.rollback(plan)
    replayed = stream.reserve()

    # Assert: the round is drawn, and the rollback replays it, in the order of
    # the epoch of the stream.
    assert plan.prompts == _epoch_prompts(0)[0]
    assert replayed.prompts == plan.prompts
    assert loader.sampler.epoch == 0


def test_checkpoint_inside_a_step_that_changed_epoch_replays_the_step():
    """Test that a step is replayed from the epoch it began in."""
    # Arrange: the reserved round consists of the last batch of an epoch and
    # the first batches of the next one, so the sampler is one epoch ahead of
    # the base of the step when the checkpoint is written.
    epoch = 1
    loader = _dataloader()
    loader.sampler.set_epoch(epoch)
    stream = PromptStream(loader, batch_size=BATCH_SIZE)
    adapter = RollPackerDataLoaderAdapter(loader, stream)
    for _ in range(BATCHES_PER_EPOCH - 1):
        stream.commit(stream.reserve(), winner_ordinals=list(range(BATCH_SIZE)))
    plan = stream.reserve()
    stream.extend(plan, 2 * BATCH_SIZE)
    assert loader.sampler.epoch == epoch + 1
    info = dict(adapter.state_dict())
    info[_sampler_epoch_key()] = loader.sampler.epoch
    this_epoch, next_epoch = _epoch_prompts(epoch), _epoch_prompts(epoch + 1)
    expected = this_epoch[-1] + next_epoch[0] + next_epoch[1]

    resumed, stream2, adapter2 = _resumed_stream()
    _recover(resumed, adapter2, info)

    # Act
    plan2 = stream2.reserve()
    added2 = stream2.extend(plan2, 2 * BATCH_SIZE)

    # Assert: the replayed round starts where the step began and follows the
    # order of that epoch, although the sampler was set to the newer epoch
    # after the checkpoint was loaded.
    assert plan2.prompts == expected
    assert added2 == next_epoch[0] + next_epoch[1]
    assert resumed.sampler.epoch == epoch + 1


def test_rollback_of_a_step_that_started_a_new_epoch_replays_its_prompts():
    """Test that a round crossing into a new epoch is replayed after a rollback."""
    # Arrange: one batch is left in the epoch when a step is extended by
    # replacement candidates.
    epoch = 1
    loader = _dataloader()
    loader.sampler.set_epoch(epoch)
    stream = PromptStream(loader, batch_size=BATCH_SIZE)
    for _ in range(BATCHES_PER_EPOCH - 1):
        stream.commit(stream.reserve(), winner_ordinals=list(range(BATCH_SIZE)))
    this_epoch, next_epoch = _epoch_prompts(epoch), _epoch_prompts(epoch + 1)
    expected = this_epoch[-1] + next_epoch[0] + next_epoch[1]

    # Act
    plan = stream.reserve()
    added = stream.extend(plan, 2 * BATCH_SIZE)
    stream.rollback(plan)
    replayed = stream.reserve()
    replayed_added = stream.extend(replayed, 2 * BATCH_SIZE)

    # Assert: both rounds consist of the rest of the epoch and the beginning of
    # the next one, drawn in the order of that next epoch.
    assert plan.kind == "short"
    assert plan.prompts == expected
    assert added == next_epoch[0] + next_epoch[1]
    assert replayed.prompts == expected
    assert replayed_added == added
    assert loader.sampler.epoch == epoch + 1


def test_epochs_restart_in_order_while_the_stream_is_consumed():
    """Test that the stream walks through the epochs like the native dataloader."""
    # Arrange
    epoch = 3
    loader = _dataloader()
    loader.sampler.set_epoch(epoch)
    stream = PromptStream(loader, batch_size=BATCH_SIZE)

    # Act: consume one full epoch and the first batch of the next one.
    seen = []
    for _ in range(BATCHES_PER_EPOCH + 1):
        plan = stream.reserve()
        stream.commit(plan, winner_ordinals=list(range(BATCH_SIZE)))
        seen.append(plan.prompts)

    # Assert
    assert seen == _epoch_prompts(epoch) + _epoch_prompts(epoch + 1)[:1]
    assert loader.sampler.epoch == epoch + 1
    assert stream.epochs_completed == 1


BOUNDARY_PROMPTS = 15
BOUNDARY_BATCH = 3
BOUNDARY_BATCH_SIZE = 2


def _stream_at_a_used_up_epoch():
    """A stream whose last committed step used up the prompts of an epoch.

    With batches of 3 and ``B=2`` the unread buffer holds 1, 2, 0, ... prompts
    after successive steps. The seventh step takes the first two prompts of the
    last batch and loses one prompt, so the eighth step finds one deferred and
    one buffered prompt when the epoch runs out: that tail round is filled
    without touching the next epoch, which therefore has not been started when
    it is committed.
    """
    loader = _dataloader_of(BOUNDARY_PROMPTS, BOUNDARY_BATCH)
    stream = PromptStream(loader, batch_size=BOUNDARY_BATCH_SIZE)
    for _ in range(6):
        stream.commit(stream.reserve(), winner_ordinals=[0, 1])
    plan = stream.reserve()
    assert plan.kind == "short"
    stream.commit(plan, winner_ordinals=[1])
    plan = stream.reserve()
    assert plan.kind == "tail" and plan.candidate_size == BOUNDARY_BATCH_SIZE
    stream.commit(plan, winner_ordinals=[0, 1])
    assert loader.sampler.epoch == 0
    assert stream.epochs_completed == 0
    return loader, stream


def test_rollback_after_a_step_that_used_up_an_epoch_replays_the_next_round():
    """Test that the round after an epoch-ending step is replayed after a rollback."""
    # Arrange
    loader, stream = _stream_at_a_used_up_epoch()
    next_epoch = _epoch_prompts(1, BOUNDARY_PROMPTS, BOUNDARY_BATCH)

    # Act
    plan = stream.reserve()
    stream.rollback(plan)
    replayed = stream.reserve()

    # Assert: both rounds start the next epoch from its first prompt, instead
    # of skipping it: the restored dataloader is put back to the end of the
    # epoch that ran out, not ahead into the next one.
    assert plan.kind == "short"
    assert plan.prompts == next_epoch[0][:BOUNDARY_BATCH_SIZE]
    assert replayed.prompts == plan.prompts
    assert loader.sampler.epoch == 1
    assert stream.epochs_completed == 1


def test_checkpoint_after_a_step_that_used_up_an_epoch_resumes_the_next_round():
    """Test that a checkpoint taken after an epoch-ending step resumes in order."""
    # Arrange
    loader, stream = _stream_at_a_used_up_epoch()
    adapter = RollPackerDataLoaderAdapter(loader, stream)
    info = dict(adapter.state_dict())
    assert info["rollpacker"]["exhausted"] is True
    info[_sampler_epoch_key()] = loader.sampler.epoch
    uninterrupted = stream.reserve().prompts

    # Act
    resumed, stream2, adapter2 = _resumed_stream_of(
        BOUNDARY_PROMPTS, BOUNDARY_BATCH, stream_batch_size=BOUNDARY_BATCH_SIZE
    )
    _recover(resumed, adapter2, info)
    plan = stream2.reserve()
    stream2.rollback(plan)
    replayed = stream2.reserve()

    # Assert: the resumed run starts the next epoch where the uninterrupted
    # run does, also when its first round is rolled back.
    assert (
        uninterrupted
        == _epoch_prompts(1, BOUNDARY_PROMPTS, BOUNDARY_BATCH)[0][:BOUNDARY_BATCH_SIZE]
    )
    assert plan.prompts == uninterrupted
    assert replayed.prompts == uninterrupted
    assert resumed.sampler.epoch == 1
    assert stream2.epochs_completed == 1
