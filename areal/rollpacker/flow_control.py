# SPDX-License-Identifier: Apache-2.0
"""Rollout flow-control sizing for RollPacker.

AReaL's rollout dispatchers throttle submissions with a ``StalenessManager``:
a queued task starts only while ``get_capacity()`` is positive, where

.. code-block:: text

   capacity = min(max_concurrent_rollouts - running,
                  (max_head_offpolicyness + version + 1) * consumer_batch_size
                  - (accepted + running))

The example configs set ``consumer_batch_size = train_dataset.batch_size``
and leave ``max_head_offpolicyness = 0`` and ``max_concurrent_rollouts``
unset, so both terms allow exactly one training batch in flight per
version. That is the right budget for the native synchronous path, which
submits one batch per step and consumes all of it.

A packed round instead submits ``B + extra_prompts`` prompts and keeps only
the first ``B`` groups. Under the native budget the speculative prompts
would wait in the queue until a regular prompt finishes, start as a
replacement rather than as a race, and be cancelled at the end of the round
without ever contributing. The speculation then only costs queue slots.

RollPacker is synchronous: weights are synced before the round starts and
no update happens while it runs, so every trajectory of a round is
0-staleness by construction and the per-version quota has nothing to
protect. :func:`apply_rollpacker_flow_control` therefore relaxes the two
limits on the engine's config copy only. The trainer's own copy of
``config.rollout`` is left untouched; features that read it directly
(stale-token masking, LoRA adapter retention) keep the configured value.
"""

from __future__ import annotations

from dataclasses import dataclass

from areal.utils import logging

# AReaL's getLogger() attaches the handler to the named logger itself: its
# configuration gives the root logger none, so a logger created with the
# stdlib factory would emit nothing in a training process.
logger = logging.getLogger("RollPackerFlowControl")

# Same sentinel AReaL's trainer uses for evaluation rollouts, which have no
# off-policyness control either.
UNBOUNDED_STALENESS = int(1e12)


@dataclass(frozen=True)
class FlowControlDecision:
    """Flow-control values written to the engine config of a RollPacker run.

    Attributes:
        max_head_offpolicyness: Staleness quota written to the config.
        max_concurrent_rollouts: Concurrency limit written to the config.
        required_concurrency: Rollouts one packed round needs in flight on
            the dispatcher that throttles it.
        raised_concurrency: Whether an explicitly configured
            ``max_concurrent_rollouts`` was below ``required_concurrency``
            and was raised.
    """

    max_head_offpolicyness: int
    max_concurrent_rollouts: int
    required_concurrency: int
    raised_concurrency: bool


def required_concurrency(
    batch_size: int, extra_prompts: int, data_parallel_world_size: int = 1
) -> int:
    """Count the rollouts one packed round keeps in flight on a dispatcher.

    Parameters
    ----------
    batch_size : int
        Prompts a data-parallel rank consumes per training step (``B`` per
        rank, i.e. the batch size of the rank's dataloader).
    extra_prompts : int
        Speculative prompts each rank adds to a short round (``E_p``).
    data_parallel_world_size : int
        Data-parallel ranks that submit packed rounds to the same
        dispatcher. The multi-controller executors divide
        ``max_concurrent_rollouts`` by this number, and the v1 single
        ``RolloutController`` serves all of them, so both need the
        per-rank demand multiplied by it.

    Returns
    -------
    int
        ``(batch_size + extra_prompts) * data_parallel_world_size``.
    """
    _validate_sizes(batch_size, extra_prompts, data_parallel_world_size)
    return (batch_size + extra_prompts) * data_parallel_world_size


def _validate_sizes(
    batch_size: int, extra_prompts: int, data_parallel_world_size: int
) -> None:
    for name, value in (
        ("batch_size", batch_size),
        ("data_parallel_world_size", data_parallel_world_size),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive int, got {value!r}")
    if (
        isinstance(extra_prompts, bool)
        or not isinstance(extra_prompts, int)
        or extra_prompts < 0
    ):
        raise ValueError(
            f"extra_prompts must be a non-negative int, got {extra_prompts!r}"
        )


def apply_rollpacker_flow_control(
    config,
    *,
    batch_size: int,
    extra_prompts: int,
    data_parallel_world_size: int = 1,
) -> FlowControlDecision:
    """Size the rollout flow control of ``config`` for packed rounds.

    Parameters
    ----------
    config : InferenceEngineConfig
        The engine's working copy of ``config.rollout`` (the trainer passes a
        deep copy, like it does for evaluation rollouts). It is modified in
        place:

        - ``max_head_offpolicyness`` becomes :data:`UNBOUNDED_STALENESS`, so
          the per-version quota no longer serializes the speculative
          prompts.
        - ``max_concurrent_rollouts`` becomes
          :func:`required_concurrency` when it is unset or smaller; a larger
          explicit value is kept.
    batch_size : int
        See :func:`required_concurrency`.
    extra_prompts : int
        See :func:`required_concurrency`.
    data_parallel_world_size : int, optional
        See :func:`required_concurrency`.

    Returns
    -------
    FlowControlDecision
        The values written, for logging.

    Raises
    ------
    ValueError
        ``rollout.deterministic_sampling`` is enabled: packed rounds keep the
        first ``B`` groups that finish, so which trajectories train is not
        reproducible even with deterministic request seeds.
    """
    if getattr(config, "deterministic_sampling", False):
        raise ValueError(
            "rollpacker.enable is not supported with "
            "rollout.deterministic_sampling=True: a packed round keeps the "
            "first B groups that finish, so the racing outcome is not "
            "reproducible. Disable one of the two options."
        )
    required = required_concurrency(batch_size, extra_prompts, data_parallel_world_size)
    configured = getattr(config, "max_concurrent_rollouts", None)
    raised = configured is not None and configured < required
    max_concurrent = required if raised or configured is None else int(configured)
    if raised:
        logger.warning(
            "RollPacker raised rollout.max_concurrent_rollouts from %s to %d so "
            "the B + extra_prompts = %d prompts of a packed round can race "
            "instead of queueing behind each other.",
            configured,
            required,
            batch_size + extra_prompts,
        )
    config.max_head_offpolicyness = UNBOUNDED_STALENESS
    config.max_concurrent_rollouts = max_concurrent
    return FlowControlDecision(
        max_head_offpolicyness=UNBOUNDED_STALENESS,
        max_concurrent_rollouts=max_concurrent,
        required_concurrency=required,
        raised_concurrency=raised,
    )
