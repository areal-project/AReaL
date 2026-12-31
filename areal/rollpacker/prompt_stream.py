# SPDX-License-Identifier: Apache-2.0
"""Cross-round prompt scheduling core for the RollPacker plugin.

The module intentionally depends only on the Python standard library and on
AReaL's logging module so that the scheduling core can be unit-tested without
torch, Ray, NPU or vLLM installed.

Terminology
-----------
- ``B``: number of prompts (groups) delivered to one training step.
- ``extra_prompts``: number of speculative prompts submitted in a short round.
- ``extra_samples``: number of speculative trajectories per prompt inside a
  packed workflow (used by the sampler and worker-side packed workflows).
- short round: speculative round that issues ``B + extra_prompts`` fresh prompts
  from the source. Prompts waiting in the deferred queue are left untouched.
- long round: deferred-drain round that issues exactly ``B`` prompts taken from
  the FIFO deferred queue, with no oversubscription. It runs as soon as the
  queue holds ``B`` prompts.
- tail round: boundary fill-up round. Deferred prompts that never reached ``B``
  would otherwise wait forever, so they are issued again at a boundary: at the
  end of an epoch they are topped up with fresh prompts (still speculative). In
  the last step of a run the oldest ``B`` of them are issued, topped up to ``B``
  with fresh prompts when fewer are waiting, without speculation, since its
  losers could not be consumed anymore. The step before leaves at most ``B``
  prompts deferred; a surplus can only come from rejected candidates and stays
  deferred for a run that continues past its step budget.
- transaction: every round reserved before its commit belongs to the same
  transaction. The losers of a finished round join the deferred queue as soon
  as the round completes, so a later round of the same step is planned against
  the complete queue. A rollback restores the snapshot taken before the first
  round of the transaction, which removes them again.
"""

from __future__ import annotations

import copy
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, TypeVar

from areal.utils import logging

__all__ = [
    "PromptStream",
    "RollPackerDataLoaderAdapter",
    "RoundPlan",
    "StreamExhaustedError",
]

_STATE_VERSION = 1

logger = logging.getLogger("RollPackerStream")

T = TypeVar("T")


class StreamExhaustedError(RuntimeError):
    """Raised when ``reserve`` is called on an exhausted stream."""


@dataclass
class RoundPlan:
    """Description of one reserved rollout round.

    Attributes
    ----------
    kind : str
        One of ``"short"``, ``"long"`` or ``"tail"``.
    prompts : list[Any]
        The prompts (raw dataloader samples) submitted in this round.
    expected_size : int
        Number of winning prompts required to form the training batch (``B``).
    candidate_size : int
        Number of candidate prompts issued in this round so far, including
        the replacements of rejected candidates appended by
        :meth:`PromptStream.extend`.
    extra_samples : int
        Per-prompt extra candidates the worker-side packed workflow should
        create. Zero for long rounds and for the last step of a run.
    step_index : int
        Value of ``completed_steps`` when this round was reserved.
    winner_ordinals : list[int] | None
        Ordinals of the accepted prompts, recorded by the sampler when a round
        is left uncommitted for a later :meth:`PromptStream.commit_pending`.
    settled : bool
        Whether the losing prompts were already appended to the live deferred
        queue by :meth:`PromptStream.settle` (they are still discarded by
        :meth:`PromptStream.rollback` until the step is committed).
    speculative_prompts : int
        Prompts reserved beyond ``expected_size`` when the round was planned.
        They race the regular ones and are cancelled once the batch is full.
        Replacement prompts are not counted: each of them takes the place of
        a rejected candidate that could not have been delivered.
    """

    kind: str
    prompts: list[Any]
    expected_size: int
    candidate_size: int
    extra_samples: int
    step_index: int
    winner_ordinals: list[int] | None = None
    settled: bool = False
    speculative_prompts: int = 0

    @property
    def is_short(self) -> bool:
        return self.kind == "short"

    @property
    def is_long(self) -> bool:
        return self.kind == "long"

    @property
    def is_tail(self) -> bool:
        return self.kind == "tail"

    @property
    def is_speculative(self) -> bool:
        """Whether the round was planned to race more prompts than it delivers.

        Replacement prompts issued for rejected candidates do not count: a
        round that never speculated stays non-speculative when it replaces
        them.
        """

        return self.speculative_prompts > 0


@dataclass
class PromptStreamStats:
    """Cumulative scheduling counters exposed for logging and tests."""

    short_rounds: int = 0
    long_rounds: int = 0
    tail_rounds: int = 0
    speculative_prompts: int = 0
    deferred_prompts: int = 0
    committed_prompts: int = 0
    rollbacks: int = 0
    epochs_completed: int = 0
    _extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "short_rounds": self.short_rounds,
            "long_rounds": self.long_rounds,
            "tail_rounds": self.tail_rounds,
            "speculative_prompts": self.speculative_prompts,
            "deferred_prompts": self.deferred_prompts,
            "committed_prompts": self.committed_prompts,
            "rollbacks": self.rollbacks,
            "epochs_completed": self.epochs_completed,
        }


def _validate_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _is_batch_source(source: Any) -> bool:
    """Heuristic deciding whether ``source`` yields batches (lists) of prompts.

    AReaL dataloaders (``StatefulDataLoader`` / ``_EmptyDataLoader``) expose
    ``batch_size`` and/or ``state_dict`` and yield lists of prompt samples.
    Plain Python sequences/generators are treated as streams of single prompts.
    """

    if isinstance(source, (list, tuple, Iterator)):
        return False
    return hasattr(source, "batch_size") or hasattr(source, "state_dict")


class PromptStream:
    """Manages short/long/tail rounds and transactional prompt reservation.

    Every round delivers exactly ``B`` winning prompts. Failed candidates are
    replaced from the source by :meth:`extend`, which starts the next epoch when
    the current one runs out (mirroring ``cycle_dataloader``).

    Parameters
    ----------
    source : Iterable[Any] | None
        Prompt source. Either a dataloader-like object (yields batches of
        prompts, has ``batch_size`` and optionally ``state_dict`` /
        ``load_state_dict``) or an iterable of prompt items.
    batch_size : int
        Number of prompts (groups) delivered per training step (``B``).
    extra_prompts : int
        Speculative prompts per short round.
    extra_samples : int
        Speculative trajectories per prompt in short rounds. Stored for the
        sampler; long rounds and the last step of a run always use zero.
    max_steps : int | None
        Optional hard limit on the number of committed training steps. The last
        step never speculates and fills up to ``B`` leftover deferred prompts
        into its round.
    restart_epoch_on_exhaust : bool
        When True (default) and the source is exhausted, the next prompt is
        taken from a fresh epoch so rounds can always be filled.
    """

    STATE_VERSION = _STATE_VERSION

    def __init__(
        self,
        source: Iterable[Any] | None = None,
        *,
        batch_size: int = 1,
        extra_prompts: int = 0,
        extra_samples: int = 0,
        max_steps: int | None = None,
        restart_epoch_on_exhaust: bool = True,
        deferred: Iterable[Any] | None = None,
    ):
        batch_size = _validate_int("batch_size", batch_size, 1)
        extra_prompts = _validate_int("extra_prompts", extra_prompts, 0)
        extra_samples = _validate_int("extra_samples", extra_samples, 0)
        if max_steps is not None:
            max_steps = _validate_int("max_steps", max_steps, 0)

        self.batch_size = batch_size
        self.extra_prompts = extra_prompts
        self.extra_samples = extra_samples
        self.max_steps = max_steps
        self.restart_epoch_on_exhaust = restart_epoch_on_exhaust

        self._source = source
        self._batch_source = source is not None and _is_batch_source(source)
        self._source_epoch = self._get_source_epoch()
        # Plain iterables that are not dataloaders are materialized so that
        # reserve/rollback can restore their cursor deterministically.
        self._source_items: list[Any] | None = None
        self._source_pos = 0
        if source is not None and not self._batch_source:
            self._source_items = list(source)
        self._source_iter: Iterator[Any] | None = None
        # Dataloader state a rollback restores. Reading the state of a stateful
        # dataloader creates its iterator and its worker processes, so the
        # initial state is not read here but when it is first needed.
        self._source_state: Any = None
        self._source_state_unread = self._batch_source
        # Set by request_source_adoption() until the stream has taken over the
        # position somebody else restored on the dataloader.
        self._source_adoption_pending = False
        self._exhausted = False
        if source is None:
            self._exhausted = True

        self._deferred: deque[Any] = deque(deferred or ())
        self._buffer: list[Any] = []

        self.completed_steps = 0
        self.epochs_completed = 0
        self.stats = PromptStreamStats()
        # Metrics of the most recent round, set by the sampler.
        self.last_round_metrics: Any = None

        # Rounds reserved since the last commit form one transaction. The
        # snapshot is taken before the first one and restored by rollback().
        self._pending_plans: list[RoundPlan] = []
        self._pending_snapshot: dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # Source pulling
    # ------------------------------------------------------------------
    def _read_source_epoch(self) -> int | None:
        """Epoch reported by the source's sampler, or ``None`` if it has none."""

        sampler = getattr(self._source, "sampler", None)
        epoch = getattr(sampler, "epoch", None)
        if isinstance(epoch, int) and not isinstance(epoch, bool):
            return epoch
        return None

    def _get_source_epoch(self) -> int:
        return self._read_source_epoch() or 0

    def _set_source_epoch(self, epoch: int) -> None:
        self._source_epoch = int(epoch)
        sampler = getattr(self._source, "sampler", None)
        set_epoch = getattr(sampler, "set_epoch", None)
        if callable(set_epoch):
            set_epoch(self._source_epoch)

    def _new_source_iterator(self) -> Iterator[Any]:
        assert self._source is not None
        # Mirror cycle_dataloader: advance the distributed sampler epoch on
        # every new epoch so shuffling/training order changes across epochs and
        # restored epoch state stays reproducible.
        self._set_source_epoch(self._source_epoch)
        return iter(self._source)

    def _capture_source_state(self) -> Any:
        if self._batch_source and hasattr(self._source, "state_dict"):
            try:
                state = self._source.state_dict()
            except Exception:  # pragma: no cover - defensive
                return None
            return copy.deepcopy(state)
        return None

    def _transaction_source_state(self) -> Any:
        """Dataloader state that a rollback of the next transaction restores."""

        if self._source_state_unread:
            self._source_state_unread = False
            # Reading the state creates the iterator of a stateful dataloader
            # in the order of the sampler epoch that is current then, and the
            # rounds reuse that iterator: the epoch of the stream is made
            # current first, as before any other new iterator.
            self._set_source_epoch(self._source_epoch)
            self._source_state = self._capture_source_state()
        return self._source_state

    def _flatten_yield(self, value: Any) -> list[Any]:
        if self._batch_source:
            return list(value)
        return [value]

    def _pull_one_batch(self) -> int:
        """Pull the next batch from the source into ``_buffer``.

        Returns the number of prompt items added (0 when exhausted).
        """

        if self._exhausted:
            return 0
        if self._source is None:
            self._exhausted = True
            return 0

        if self._batch_source:
            if self._source_iter is None:
                self._source_iter = self._new_source_iterator()
            try:
                batch = next(self._source_iter)
            except StopIteration:
                self._exhausted = True
                self._source_iter = None
                return 0
            items = self._flatten_yield(batch)
            self._buffer.extend(items)
            self._source_state_unread = False
            self._source_state = self._capture_source_state()
            return len(items)
        else:
            assert self._source_items is not None
            if self._source_pos >= len(self._source_items):
                self._exhausted = True
                return 0
            item = self._source_items[self._source_pos]
            self._source_pos += 1
            self._buffer.append(item)
            return 1

    def _fill_buffer_until(self, target_buffer: int) -> int:
        """Pull batches until ``len(buffer) >= target_buffer``.

        Returns the number of buffered (source) prompts currently available.
        """

        while len(self._buffer) < target_buffer:
            if self._pull_one_batch() == 0:
                break
        return len(self._buffer)

    def _restart_source(self) -> None:
        self._restart_source_state()
        self.stats.epochs_completed += 1
        self.epochs_completed += 1

    def _restart_source_state(self) -> None:
        self._exhausted = False
        self._source_iter = None
        self._source_state = None
        if self._source_items is not None:
            self._source_pos = 0
        self._set_source_epoch(self._source_epoch + 1)

    @property
    def _can_restart_source(self) -> bool:
        return self.restart_epoch_on_exhaust and self._source is not None

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def remaining_known(self) -> int:
        """Prompts known to be still uncommitted (deferred + buffer)."""

        return len(self._deferred) + len(self._buffer)

    @property
    def deferred_count(self) -> int:
        return len(self._deferred)

    @property
    def buffer_count(self) -> int:
        return len(self._buffer)

    @property
    def has_pending(self) -> bool:
        return bool(self._pending_plans)

    @property
    def pending_count(self) -> int:
        """Number of rounds reserved in the open transaction."""

        return len(self._pending_plans)

    @property
    def pending_plans(self) -> tuple[RoundPlan, ...]:
        """Rounds of the open transaction, in reservation order."""

        return tuple(self._pending_plans)

    @property
    def projected_deferred_count(self) -> int:
        """Deferred prompts once every pending round is committed.

        Losers of settled rounds are already part of the live queue; a pending
        round that is still running has no known losers yet.
        """

        count = len(self._deferred)
        for plan in self._pending_plans:
            if not plan.settled and plan.winner_ordinals is not None:
                count += len(plan.prompts) - len(plan.winner_ordinals)
        return count

    @property
    def exhausted(self) -> bool:
        return self._exhausted and not self._buffer and not self._deferred

    @property
    def steps_remaining(self) -> int | None:
        if self.max_steps is None:
            return None
        return max(0, self.max_steps - self.completed_steps)

    # ------------------------------------------------------------------
    # Reservation transaction
    # ------------------------------------------------------------------
    def _steps_limit_reached(self) -> bool:
        return self.max_steps is not None and self.completed_steps >= self.max_steps

    def _snapshot(self) -> dict[str, Any]:
        return {
            "deferred": list(self._deferred),
            "buffer": list(self._buffer),
            "source_pos": self._source_pos,
            "source_epoch": self._source_epoch,
            "source_state": copy.deepcopy(self._transaction_source_state()),
            "exhausted": self._exhausted,
            "completed_steps": self.completed_steps,
            "epochs_completed": self.epochs_completed,
            "stats": copy.deepcopy(self.stats),
        }

    def _restore(self, snapshot: dict[str, Any]) -> None:
        self._deferred = deque(snapshot["deferred"])
        self._buffer = list(snapshot["buffer"])
        self._source_pos = snapshot["source_pos"]
        self._source_epoch = snapshot.get("source_epoch", self._source_epoch)
        self._source_state_unread = False
        self._source_state = copy.deepcopy(snapshot["source_state"])
        self._exhausted = snapshot["exhausted"]
        self.completed_steps = snapshot["completed_steps"]
        self.epochs_completed = snapshot["epochs_completed"]
        self.stats = copy.deepcopy(snapshot["stats"])
        self._source_iter = None
        if self._batch_source:
            self._restore_source_position(best_effort=True)

    def _restore_source_position(self, *, best_effort: bool) -> None:
        """Put the dataloader back to the source state of the restored snapshot.

        The state of a stateful dataloader is a position inside an epoch: a
        restored iterator is fast-forwarded through the order of the sampler
        epoch that is current when it is created, so the epoch of the snapshot
        is made current first. A snapshot taken after the epoch ran out holds
        the position after its last batch, and the next round must see that
        epoch run out again before the stream starts the next one: skipping
        ahead would fast-forward through the new epoch instead and leave no
        prompt for it.

        A rollback restores on a best effort basis, as the dataloader was
        never asked whether it can rewind; resuming from a checkpoint raises
        when the dataloader rejects its own saved state.
        """

        restored = False
        if self._source_state is not None and hasattr(self._source, "load_state_dict"):
            try:
                self._source.load_state_dict(copy.deepcopy(self._source_state))
                restored = True
            except Exception:
                if not best_effort:
                    raise
                self._source_iter = None  # pragma: no cover - best effort restore
        self._set_source_epoch(self._source_epoch)
        if restored:
            self._exhausted = False

    def _make_plan(
        self, kind: str, prompts: list[Any], *, extra_samples: int
    ) -> RoundPlan:
        expected_size = (
            min(self.batch_size, len(prompts)) if kind == "tail" else self.batch_size
        )
        return RoundPlan(
            kind=kind,
            prompts=prompts,
            expected_size=expected_size,
            candidate_size=len(prompts),
            extra_samples=extra_samples,
            step_index=self.completed_steps,
            speculative_prompts=max(0, len(prompts) - expected_size),
        )

    def _drain_source_into_buffer(self, target: int) -> None:
        """Fill the unread buffer up to ``target`` prompts, starting new epochs.

        Mirrors ``cycle_dataloader``: when the current epoch runs out the next
        one begins, until ``target`` prompts are buffered or the source cannot
        provide any more (no restart allowed, or an empty source).
        """

        while len(self._buffer) < target:
            if self._fill_buffer_until(target) >= target:
                return
            if not self._can_restart_source:
                return
            before = len(self._buffer)
            self._restart_source()
            self._pull_one_batch()
            if len(self._buffer) == before:
                return  # the restarted source yields no prompts

    def _take_deferred_and_buffer(self) -> list[Any]:
        prompts = list(self._deferred)
        prompts.extend(self._buffer)
        self._deferred.clear()
        self._buffer.clear()
        return prompts

    def _plan_round(self) -> RoundPlan:
        """Take the prompts of the next round out of the stream."""

        max_steps = self.max_steps
        final_step = max_steps is not None and self.completed_steps + 1 >= max_steps
        penultimate_step = (
            max_steps is not None and self.completed_steps + 2 >= max_steps
        )

        if final_step:
            # Last step of the run: the prompts waiting in the deferred queue
            # take part in one last round, oldest first, topped up with fresh
            # prompts to reach B. Its losers could not be consumed anymore, so
            # the round never speculates. The step before leaves at most B
            # prompts deferred; when rejections make more of them wait anyway,
            # only the first B take part. The others stay deferred instead of
            # being generated only to be cancelled: a run that continues past
            # its step budget consumes them first, and ``deferred_after_commit``
            # of the last round reports how many are waiting.
            prompts = [
                self._deferred.popleft()
                for _ in range(min(len(self._deferred), self.batch_size))
            ]
            need = max(0, self.batch_size - len(prompts))
            self._drain_source_into_buffer(need)
            take = min(need, len(self._buffer))
            prompts.extend(self._buffer.pop(0) for _ in range(take))
            if not prompts:
                raise StreamExhaustedError("Prompt stream source is exhausted")
            return self._make_plan("tail", extra_samples=0, prompts=prompts)

        deferred_count = len(self._deferred)
        if deferred_count >= self.batch_size:
            # Long round: strictly B prompts from the FIFO deferred queue.
            prompts = [self._deferred.popleft() for _ in range(self.batch_size)]
            return self._make_plan("long", prompts, extra_samples=0)

        extra = self.extra_prompts
        if penultimate_step:
            # Leave at most B deferred prompts for the final step.
            extra = max(0, min(extra, self.batch_size - deferred_count))
        need = self.batch_size + extra

        if deferred_count and self._fill_buffer_until(need) < need:
            # Epoch boundary with prompts still waiting in the deferred queue:
            # fill them into this round instead of carrying them over to wait
            # further, topped up with the unread prompts of the epoch that just
            # ended and then with fresh ones from the next. Like a short round
            # the tail issues at most B + extra candidates: the flow control is
            # sized for that many, and a prompt beyond it would only queue
            # behind the others instead of racing them. It stays buffered.
            prompts = list(self._deferred)
            self._deferred.clear()
            self._drain_source_into_buffer(need - len(prompts))
            take = min(need - len(prompts), len(self._buffer))
            prompts.extend(self._buffer.pop(0) for _ in range(take))
            return self._make_plan("tail", prompts, extra_samples=self.extra_samples)

        # Short round: B + extra fresh prompts. The deferred queue keeps waiting
        # until it holds B prompts (long round) or a boundary fills it up.
        self._drain_source_into_buffer(need)
        if len(self._buffer) >= need:
            fresh = [self._buffer.pop(0) for _ in range(need)]
            return self._make_plan("short", fresh, extra_samples=self.extra_samples)

        # The source cannot fill the round (no epoch restarts allowed, or an
        # empty source): deliver what is left as a shrunk tail round.
        prompts = self._take_deferred_and_buffer()
        if not prompts:
            raise StreamExhaustedError("Prompt stream source is exhausted")
        return self._make_plan("tail", prompts, extra_samples=self.extra_samples)

    def reserve(self) -> RoundPlan:
        """Reserve prompts for the next rollout round.

        Every round delivers ``B`` winning prompts. Rounds reserved before a
        commit form one transaction, finalized by :meth:`commit` (single round),
        :meth:`commit_pending` (every pending round) or discarded by
        :meth:`rollback`. The losers of a finished round enter the deferred
        queue right away through :meth:`settle`, so the next round of the same
        step is planned against the complete queue; a rollback removes them
        again together with the rest of the transaction.
        """

        if self._steps_limit_reached():
            raise StreamExhaustedError(
                f"max_steps={self.max_steps} reached after {self.completed_steps} steps"
            )
        self._adopt_pending_source()
        snapshot = self._snapshot() if not self._pending_plans else None
        plan = self._plan_round()
        if snapshot is not None:
            self._pending_snapshot = snapshot
        self._pending_plans.append(plan)
        return plan

    def extend(self, plan: RoundPlan, count: int) -> list[Any]:
        """Append up to ``count`` replacement prompts to the latest plan.

        Used by the control plane when reserved candidates failed validation.
        Replacement prompts come from the unread source; the deferred queue is
        never touched. When the source runs out the next epoch is started, like
        ``cycle_dataloader``, so a round can always deliver ``B`` winners.
        Returns the list of newly appended prompts (shorter than ``count`` only
        when the stream cannot provide more prompts).
        """

        if not self._pending_plans or plan is not self._pending_plans[-1]:
            raise ValueError(
                "extend() must be called with the most recently reserved plan"
            )
        if plan.settled:
            raise RuntimeError(
                "extend() must be called before the losers of the round are "
                "settled with PromptStream.settle()"
            )
        if count <= 0:
            return []
        self._drain_source_into_buffer(count)
        take = min(count, len(self._buffer))
        added = [self._buffer.pop(0) for _ in range(take)]
        if added:
            plan.prompts.extend(added)
            plan.candidate_size = len(plan.prompts)
        return added

    def _defer_losers(self, plan: RoundPlan) -> None:
        """Append the losing prompts of a finished round to the deferred queue."""

        if plan.winner_ordinals is None:
            winner_indices = set(range(len(plan.prompts)))
        else:
            # Keep the completion order, without duplicates.
            plan.winner_ordinals = list(
                dict.fromkeys(int(i) for i in plan.winner_ordinals)
            )
            winner_indices = set(plan.winner_ordinals)
            if any(i < 0 or i >= len(plan.prompts) for i in winner_indices):
                raise IndexError("winner ordinal out of range for reserved plan")

        losers = [
            prompt
            for idx, prompt in enumerate(plan.prompts)
            if idx not in winner_indices
        ]
        # Deferred queue is FIFO: losers append after older deferred prompts.
        self._deferred.extend(losers)
        plan.settled = True

    def settle(
        self, plan: RoundPlan, winner_ordinals: Iterable[int] | None = None
    ) -> None:
        """Record the winners of a finished round and defer its losers.

        Called as soon as a round delivered its batch, while the round is
        still reserved: the training step is not committed yet (a failure
        still discards everything through :meth:`rollback`), but a later
        round of the same step must already see the deferred prompts. The
        queue length decides between a long and a short round, and a long
        round takes its prompts from the queue.

        Parameters
        ----------
        plan : RoundPlan
            A reserved round whose rollout finished.
        winner_ordinals : Iterable[int] | None
            Ordinals (indices into ``plan.prompts``) of the accepted prompts.
            ``None`` accepts every prompt (no loser).
        """

        if plan not in self._pending_plans:
            raise ValueError("settle() must be called with a reserved plan")
        if plan.settled:
            raise RuntimeError("The losers of this round were already deferred")
        if winner_ordinals is not None:
            plan.winner_ordinals = [int(i) for i in winner_ordinals]
        self._defer_losers(plan)

    def _commit_plan(self, plan: RoundPlan, winner_ordinals=None) -> None:
        if winner_ordinals is not None:
            plan.winner_ordinals = [int(i) for i in winner_ordinals]
        if not plan.settled:
            self._defer_losers(plan)

        winners = (
            len(plan.prompts)
            if plan.winner_ordinals is None
            else len(plan.winner_ordinals)
        )
        losers = len(plan.prompts) - winners

        self.stats.committed_prompts += winners
        self.stats.deferred_prompts += losers
        if plan.kind == "short":
            self.stats.short_rounds += 1
        elif plan.kind == "long":
            self.stats.long_rounds += 1
        elif plan.kind == "tail":
            self.stats.tail_rounds += 1
        else:  # pragma: no cover - defensive
            raise ValueError(f"Unknown round kind: {plan.kind}")
        # Replacement prompts of rejected candidates are not speculative.
        self.stats.speculative_prompts += plan.speculative_prompts

    def _close_transaction(self) -> None:
        self._pending_plans = []
        self._pending_snapshot = None

    def commit(
        self, plan: RoundPlan, winner_ordinals: Iterable[int] | None = None
    ) -> None:
        """Commit a reserved round and defer every non-winning prompt.

        Parameters
        ----------
        plan : RoundPlan
            The plan returned by :meth:`reserve`. It must be the only pending
            round; use :meth:`commit_pending` for multi-round transactions.
        winner_ordinals : Iterable[int] | None
            Ordinals (indices into ``plan.prompts``) of the prompts that were
            accepted into the training batch. ``None`` accepts every prompt.
        """

        if plan not in self._pending_plans:
            raise ValueError("commit() must be called with a reserved plan")
        if len(self._pending_plans) > 1:
            raise RuntimeError(
                "Several rounds are pending in this transaction; finalize them "
                "with commit_pending()"
            )
        if winner_ordinals is not None:
            plan.winner_ordinals = [int(i) for i in winner_ordinals]
        self._commit_plan(plan, plan.winner_ordinals)
        self._close_transaction()
        self.completed_steps += 1

    def commit_pending(self) -> list[RoundPlan]:
        """Commit every pending round of the open transaction, in order.

        Each round is committed with the winner ordinals recorded on its plan
        (all prompts when none were recorded); losers that :meth:`settle` has
        not deferred yet are deferred FIFO here. Called once the training batch
        built from these rounds has legitimately completed advantage
        computation / post-processing.
        """

        if not self._pending_plans:
            return []
        plans = list(self._pending_plans)
        for plan in plans:
            self._commit_plan(plan, plan.winner_ordinals)
        self._close_transaction()
        self.completed_steps += 1
        return plans

    def rollback(self, plan: RoundPlan | None = None) -> None:
        """Discard the open transaction, restoring its pre-reservation snapshot.

        Deferred queue, unread buffer, source cursor and step counters return to
        the state before the first pending round, so a failed step neither
        consumes nor duplicates prompts.
        """

        if not self._pending_plans:
            return
        if plan is not None and plan not in self._pending_plans:
            raise ValueError("rollback() called with a stale plan")
        assert self._pending_snapshot is not None
        self._restore(self._pending_snapshot)
        self.stats.rollbacks += 1
        self._close_transaction()

    def rollback_on_error(self, run: Callable[[], T]) -> T:
        """Run ``run()`` and roll back the open transaction if it raises.

        The trainer wraps a training run with this method: rounds reserved by a
        step that fails before :meth:`commit_pending` (during rollout collection
        or batch post-processing) are rolled back. A failure after the commit
        leaves nothing pending and changes nothing.
        """

        try:
            return run()
        except BaseException:
            self.rollback()
            raise

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        """Serialize scheduling state for checkpoint / resume.

        An open transaction is not persisted: checkpointing mid-step serializes
        the pre-reservation snapshot so a resumed run replays the step instead
        of observing a partially consumed stream.
        """

        if self._pending_plans:
            snapshot = self._pending_snapshot
        else:
            # Without an open transaction the current position is the one to
            # persist, so a requested source adoption is applied first.
            self._adopt_pending_source()
            snapshot = None
        if snapshot is not None:
            deferred = snapshot["deferred"]
            buffer = snapshot["buffer"]
            source_pos = snapshot["source_pos"]
            source_epoch = snapshot["source_epoch"]
            source_state = snapshot["source_state"]
            exhausted = snapshot["exhausted"]
            completed_steps = snapshot["completed_steps"]
            epochs_completed = snapshot["epochs_completed"]
            stats = snapshot["stats"]
        else:
            deferred = list(self._deferred)
            buffer = list(self._buffer)
            source_pos = self._source_pos
            source_epoch = self._source_epoch
            source_state = self._transaction_source_state()
            exhausted = self._exhausted
            completed_steps = self.completed_steps
            epochs_completed = self.epochs_completed
            stats = self.stats
        return {
            "version": _STATE_VERSION,
            "batch_size": self.batch_size,
            "extra_prompts": self.extra_prompts,
            "extra_samples": self.extra_samples,
            "max_steps": self.max_steps,
            "completed_steps": completed_steps,
            "epochs_completed": epochs_completed,
            "deferred": copy.deepcopy(deferred),
            "buffer": copy.deepcopy(buffer),
            "source_pos": source_pos,
            "source_epoch": source_epoch,
            "source_state": copy.deepcopy(source_state),
            "exhausted": exhausted,
            "stats": copy.deepcopy(stats),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore scheduling state saved by :meth:`state_dict`.

        Only progress is restored: deferred queue, unread buffer, source
        cursor, step counters and statistics. The scheduling hyperparameters
        keep the values of this stream, i.e. of the current configuration.
        The batch size is fixed by the dataloader, and resuming with another
        ``extra_prompts`` / ``extra_samples`` budget must not silently reuse
        the checkpointed one. A checkpoint written with another batch size
        is rejected: its deferred prompts and source cursor belong to a
        different ``B x G`` layout.

        Raises
        ------
        ValueError
            The state was written with another ``batch_size`` or state
            format version.
        """

        version = state.get("version", _STATE_VERSION)
        if version != _STATE_VERSION:
            raise ValueError(f"Unsupported PromptStream state version: {version}")
        saved_batch_size = state.get("batch_size")
        if saved_batch_size is not None and int(saved_batch_size) != int(
            self.batch_size
        ):
            raise ValueError(
                "The checkpoint was written with a RollPacker batch size of "
                f"{int(saved_batch_size)} per data-parallel rank, but this run "
                f"uses {int(self.batch_size)}. Resuming with another "
                "train_dataset.batch_size (or data-parallel size) is not "
                "supported: the deferred prompts and the dataloader cursor "
                "of the checkpoint belong to the old batch."
            )
        for name in ("extra_prompts", "extra_samples", "max_steps"):
            saved = state.get(name)
            current = getattr(self, name)
            if saved is None or (current is not None and int(saved) == int(current)):
                continue
            logger.info(
                "RollPacker resumes with %s=%s from the current configuration "
                "(the checkpoint was written with %s=%s).",
                name,
                current,
                name,
                saved,
            )
        self.completed_steps = int(state.get("completed_steps", 0))
        self.epochs_completed = int(state.get("epochs_completed", 0))
        self._deferred = deque(copy.deepcopy(list(state.get("deferred", ()))))
        self._buffer = copy.deepcopy(list(state.get("buffer", ())))
        self._source_pos = int(state.get("source_pos", 0))
        self._source_epoch = int(state.get("source_epoch", self._get_source_epoch()))
        self._source_state_unread = False
        self._source_state = copy.deepcopy(state.get("source_state"))
        self._exhausted = bool(state.get("exhausted", False))
        stats = state.get("stats")
        self.stats = copy.deepcopy(stats) if stats is not None else PromptStreamStats()
        self._close_transaction()
        # The saved position of the stream is the one to continue from.
        self._source_adoption_pending = False
        self._source_iter = None
        if self._batch_source:
            self._restore_source_position(best_effort=False)

    def request_source_adoption(self) -> None:
        """Start the next transaction from the current position of the source.

        The stream restores the dataloader itself on a rollback, from the state
        it copied when the transaction began. That copy has to follow the
        source when somebody else moves it, e.g. ``RecoverHandler`` resuming a
        checkpoint written without RollPacker. The adoption is deferred to the
        next :meth:`reserve` or :meth:`state_dict`: such a restore ends with
        the sampler epoch, and a stateful dataloader fixes the sample order of
        an epoch when its iterator is created, i.e. when its state is first
        read.
        """

        self._source_adoption_pending = True

    def _adopt_pending_source(self) -> None:
        if self._source_adoption_pending:
            self.adopt_source_state()

    def adopt_source_state(self) -> None:
        """Take the current position of the source as the stream's own.

        The stream keeps a copy of the dataloader state and the sampler epoch
        so that a rollback can put the source back to where the open
        transaction began. This replaces both with the values the source has
        right now. Call it once a restore done by somebody else is complete
        (including the sampler epoch) and before the next :meth:`reserve`.
        """

        self._source_adoption_pending = False
        self._source_iter = None
        epoch = self._read_source_epoch()
        if epoch is not None:
            self._source_epoch = epoch
        self._source_state_unread = False
        self._source_state = self._capture_source_state()


class RollPackerDataLoaderAdapter:
    """Wrap an AReaL dataloader so recover checkpoints include stream state.

    The adapter delegates everything to the wrapped dataloader but extends
    ``state_dict()`` / ``load_state_dict()`` with a ``"rollpacker"`` entry
    holding the :class:`PromptStream` scheduling state (deferred queue, unread
    buffer and source cursor). ``RecoverHandler`` therefore persists and
    restores the RollPacker progress without any recover-module changes.
    """

    _KEY = "rollpacker"

    def __init__(self, dataloader: Any, stream: PromptStream):
        self._dataloader = dataloader
        self._stream = stream

    @property
    def stream(self) -> PromptStream:
        return self._stream

    @property
    def dataloader(self) -> Any:
        return self._dataloader

    def state_dict(self) -> dict[str, Any]:
        # The state of the stream is read first. Reading the state of a
        # stateful dataloader creates its iterator, and with it the sample
        # order of the sampler epoch that is current then; the stream makes
        # its own epoch current before it reads, so the dataloader state below
        # belongs to the order the next round is drawn in.
        stream_state = self._stream.state_dict()
        state = self._dataloader.state_dict()
        state = {} if state is None else dict(state)
        state[self._KEY] = stream_state
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        state = dict(state_dict)
        rollpacker_state = state.pop(self._KEY, None)
        if state:
            self._dataloader.load_state_dict(state)
        if rollpacker_state is not None:
            self._stream.load_state_dict(rollpacker_state)
        else:
            # A checkpoint written without RollPacker moved only the dataloader.
            # The stream adopts that position with its first round; otherwise
            # its rollback would rewind the dataloader to where it was when the
            # stream was built.
            self._stream.request_source_adoption()

    def __len__(self) -> int:
        return len(self._dataloader)

    def __iter__(self):
        return iter(self._dataloader)

    def __getattr__(self, name: str) -> Any:
        if name in {"_dataloader", "_stream"}:
            raise AttributeError(name)
        return getattr(self._dataloader, name)
