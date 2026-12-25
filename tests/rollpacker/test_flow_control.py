# SPDX-License-Identifier: Apache-2.0
"""Offline tests for RollPacker's rollout flow-control sizing.

The capacity numbers come from AReaL's real ``StalenessManager`` and follow
the division a multi-controller ``WorkflowExecutor`` applies
(``// train_data_parallel_size``).
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from tests.rollpacker._bootstrap import bootstrap

bootstrap()

from areal.infra.staleness_manager import StalenessManager  # noqa: E402
from areal.rollpacker import (  # noqa: E402
    UNBOUNDED_STALENESS,
    apply_rollpacker_flow_control,
    flow_control,
    required_concurrency,
)

BATCH_SIZE = 32
EXTRA_PROMPTS = 8


def _engine_config(**overrides) -> SimpleNamespace:
    """The engine config fields the rollout dispatcher reads (AReaL defaults)."""
    fields = {
        "max_head_offpolicyness": 0,
        "max_concurrent_rollouts": None,
        "consumer_batch_size": BATCH_SIZE,
        "queue_size": None,
        "deterministic_sampling": False,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


class _Version:
    def __init__(self, version: int = 0):
        self.version = version

    def get_version(self) -> int:
        return self.version


def _started_rollouts(config, *, steps_done: int, dp: int = 1) -> int:
    """Rollouts a dispatcher can start at the beginning of a training step.

    Mirrors ``WorkflowExecutor.initialize``: both limits are divided by the
    data-parallel size, the staleness quota counts the batches accepted by the
    ``steps_done`` earlier steps, and no rollout of the new step runs yet.
    """
    max_concurrent = config.max_concurrent_rollouts or config.consumer_batch_size
    consumer_batch_size = max(1, config.consumer_batch_size // dp)
    manager = StalenessManager(
        version_provider=_Version(steps_done),
        max_concurrent_rollouts=max(1, max_concurrent // dp),
        consumer_batch_size=consumer_batch_size,
        max_staleness=config.max_head_offpolicyness,
    )
    manager.rollout_stat.accepted = steps_done * consumer_batch_size
    return manager.get_capacity()


def test_native_budget_queues_the_speculative_prompts_of_a_packed_round():
    """Test that AReaL's default flow control admits only B prompts per round."""
    # Arrange
    config = _engine_config()

    # Act
    started = _started_rollouts(config, steps_done=3)

    # Assert: the per-version quota is one batch, so E_p prompts wait for a
    # regular prompt to finish instead of racing it.
    assert started == BATCH_SIZE
    assert started < required_concurrency(BATCH_SIZE, EXTRA_PROMPTS)


def test_flow_control_lets_every_prompt_of_a_round_run_at_any_step():
    """Test that packed rounds get B + E_p slots and no per-version quota."""
    # Arrange
    config = _engine_config()

    # Act
    decision = apply_rollpacker_flow_control(
        config, batch_size=BATCH_SIZE, extra_prompts=EXTRA_PROMPTS
    )

    # Assert
    assert decision.required_concurrency == BATCH_SIZE + EXTRA_PROMPTS
    assert config.max_head_offpolicyness == UNBOUNDED_STALENESS
    assert config.max_concurrent_rollouts == BATCH_SIZE + EXTRA_PROMPTS
    for steps_done in (0, 1, 3, 50):
        assert _started_rollouts(config, steps_done=steps_done) == (
            BATCH_SIZE + EXTRA_PROMPTS
        )


def test_flow_control_covers_every_data_parallel_rank():
    """Test that each rank's executor gets B_rank + E_p slots."""
    # Arrange
    dp, per_rank_batch, extra_prompts = 8, 4, 1
    config = _engine_config(consumer_batch_size=per_rank_batch * dp)

    # Act
    decision = apply_rollpacker_flow_control(
        config,
        batch_size=per_rank_batch,
        extra_prompts=extra_prompts,
        data_parallel_world_size=dp,
    )

    # Assert: (B_rank + E_p) * dp in total, (B_rank + E_p) on each rank.
    assert decision.max_concurrent_rollouts == (per_rank_batch + extra_prompts) * dp
    assert (
        _started_rollouts(config, steps_done=10, dp=dp)
        == per_rank_batch + extra_prompts
    )


def test_flow_control_keeps_a_larger_explicit_limit_and_raises_a_smaller_one():
    """Test that an explicit max_concurrent_rollouts is raised only if too small."""
    # Arrange
    roomy = _engine_config(max_concurrent_rollouts=256)
    tight = _engine_config(max_concurrent_rollouts=16)
    messages: list[str] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            messages.append(record.getMessage())

    # AReaL's getLogger() replaces the root logger and the logger registry on
    # every call, so a lookup by name may return another object and pytest's
    # root-logger capture may not see the record. Capture on the module's
    # logger itself instead.
    logger = flow_control.logger
    collector = _Collect(level=logging.WARNING)
    previous_level = logger.level
    logger.addHandler(collector)
    logger.setLevel(logging.WARNING)
    try:
        # Act
        kept = apply_rollpacker_flow_control(
            roomy, batch_size=BATCH_SIZE, extra_prompts=EXTRA_PROMPTS
        )
        raised = apply_rollpacker_flow_control(
            tight, batch_size=BATCH_SIZE, extra_prompts=EXTRA_PROMPTS
        )
    finally:
        logger.removeHandler(collector)
        logger.setLevel(previous_level)

    # Assert
    assert (kept.max_concurrent_rollouts, kept.raised_concurrency) == (256, False)
    assert (raised.max_concurrent_rollouts, raised.raised_concurrency) == (40, True)
    assert [message for message in messages if "from 16 to 40" in message]


def test_flow_control_rejects_deterministic_sampling():
    """Test that first-B-finish racing is refused together with determinism."""
    # Arrange
    config = _engine_config(deterministic_sampling=True)

    # Act / Assert
    with pytest.raises(ValueError, match="deterministic_sampling"):
        apply_rollpacker_flow_control(
            config, batch_size=BATCH_SIZE, extra_prompts=EXTRA_PROMPTS
        )
    # Nothing was written before the refusal.
    assert config.max_head_offpolicyness == 0
    assert config.max_concurrent_rollouts is None


def test_flow_control_validates_its_arguments():
    """Test that non-positive or non-integer sizes raise clear ValueError."""
    # Act / Assert
    for bad in (0, -1, True, 2.0, "4"):
        with pytest.raises(ValueError, match="batch_size"):
            required_concurrency(bad, EXTRA_PROMPTS)
        with pytest.raises(ValueError, match="data_parallel_world_size"):
            required_concurrency(BATCH_SIZE, EXTRA_PROMPTS, bad)
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError, match="extra_prompts"):
            required_concurrency(BATCH_SIZE, bad)
    assert required_concurrency(BATCH_SIZE, 0, 1) == BATCH_SIZE
