# SPDX-License-Identifier: Apache-2.0
"""Control-plane RollPacker round sampler.

``sample_packed_round`` drives one synchronous packed round against an
inference engine:

1. ``PromptStream.reserve()`` plans a short (``B + extra_prompts`` fresh
   prompts), long (``B`` from the FIFO deferred queue) or tail (boundary
   fill-up) round.
2. Every prompt is submitted as one packed workflow group task.
3. The first ``B`` complete valid groups are accepted (group-level racing).
   Rejected groups are replaced with fresh prompts from the stream.
4. Remaining slow groups are cancelled via the engine cancellation API and the
   engine is awaited until quiescent (``loser_cleanup_s``).
5. The round is committed with ``PromptStream.commit`` (deferring losing
   prompts FIFO) or, with ``commit=False``, its losers are deferred through
   ``PromptStream.settle`` and the round is left pending, so the trainer can
   commit every round of a training step at once, after the batch legitimately
   completed advantage computation / post-processing. Any exception rolls the
   reservation back (which also removes the deferred losers again) and
   releases resources.

The sampler only relies on a small engine protocol:
``submit``, ``wait_for_any_task`` (or ``wait_for_task``), ``cancel_task`` and
``wait_quiesce``. The shipped engine adapters expose this protocol.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from areal.rollpacker.prompt_stream import PromptStream, RoundPlan
from areal.utils import logging

__all__ = [
    "PackedRoundMetrics",
    "sample_packed_round",
    "DEFAULT_QUIESCE_TIMEOUT_SECONDS",
    "DEFAULT_MAX_EMPTY_WAITS",
    "DEFAULT_STALL_TIMEOUT_SECONDS",
]

logger = logging.getLogger("RollPackerSampler")

# Framework-managed cancellation SLA; not exposed in user CLI config.
DEFAULT_QUIESCE_TIMEOUT_SECONDS = 30.0
DEFAULT_WAIT_TIMEOUT_SECONDS = 24 * 3600.0
# Same stall rule as AReaL's dynamic collection (workflow_executor): a round is
# stalled only when at least this many consecutive waits added no accepted group
# AND the streak lasted at least this long. One wait is one pass of the
# collection loop, so it is also empty when nothing reports a result and the
# candidates of the wave never drain. Requiring both conditions keeps fast
# legitimate all-reject bursts (e.g. a staleness flush right after a weight
# update) from aborting the run.
DEFAULT_MAX_EMPTY_WAITS = 8
DEFAULT_STALL_TIMEOUT_SECONDS = 1800.0
# Long wait slice for engines exposing ``wait_for_any_task`` (a condition
# variable wait, so there is no polling cost); engines without it fall back to
# short ``wait_for_task`` polls.
DEFAULT_WAIT_SLICE_SECONDS = 60.0


@dataclass
class PackedRoundMetrics:
    """Scheduling metrics for one packed round (logged as ``rollpacker/*``).

    ``deferred_after_commit`` counts the prompts the round leaves for later
    long rounds. With ``commit=False`` the round is still reserved, but its
    losers are already deferred (a rollback of the step removes them again).

    ``candidate_groups`` counts every prompt the round issued. Only the
    speculative prompts reserved beyond ``B`` are reported as
    ``extra_prompts``; the replacements of rejected candidates are reported
    as ``replaced_prompts``, so a round that never speculated reports
    ``speculative`` as false even when it replaced rejected candidates.
    """

    step: int
    kind: str
    candidate_groups: int
    accepted_groups: int
    speculative: bool
    time_to_full_groups_s: float
    loser_cleanup_s: float
    cancelled_groups: int
    deferred_after_commit: int
    extra_prompts: int
    extra_samples: int
    replaced_prompts: int = 0
    rolled_back: bool = False

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly view; ``speculative``/``rolled_back`` become 0/1."""

        return {
            "step": self.step,
            "round_kind": self.kind,
            "candidate_groups": self.candidate_groups,
            "accepted_groups": self.accepted_groups,
            "speculative": int(self.speculative),
            "time_to_full_groups_s": self.time_to_full_groups_s,
            "loser_cleanup_s": self.loser_cleanup_s,
            "cancelled_groups": self.cancelled_groups,
            "deferred_after_commit": self.deferred_after_commit,
            "extra_prompts": self.extra_prompts,
            "extra_samples": self.extra_samples,
            "replaced_prompts": self.replaced_prompts,
            "rolled_back": int(self.rolled_back),
        }


def _workflow_for_round(
    workflow: Any, workflow_kwargs: dict[str, Any] | None, extra_samples: int
) -> tuple[Any, dict[str, Any] | None]:
    """Return ``(workflow_spec, workflow_kwargs)`` for the planned round."""

    clone_fn = getattr(workflow, "clone_with_extra_samples", None)
    if callable(clone_fn):
        return clone_fn(extra_samples), None
    kwargs = dict(workflow_kwargs or {})
    kwargs["extra_samples"] = int(extra_samples)
    return workflow, kwargs


def _wait_any(
    engine: Any,
    pending: set[int],
    poll_timeout: float,
    has_wait_any: bool,
    wait_slice: float,
) -> tuple[int, Any] | None:
    """Wait until any pending task completes; returns ``(task_id, result)``."""

    if has_wait_any:
        completed = engine.wait_for_any_task(
            sorted(pending), timeout=min(wait_slice, poll_timeout)
        )
        if completed is None:
            return None
        task_id, result = completed
        if task_id is None:
            return None
        return task_id, result
    # Fallback: poll one task at a time with a short timeout.
    for task_id in list(pending):
        try:
            result = engine.wait_for_task(
                task_id, timeout=poll_timeout, raise_timeout=True
            )
        except TimeoutError:
            continue
        return task_id, result
    return None


def _resolve_acceptance(
    should_accept_fn: Callable[..., bool] | str | None,
    should_accept_kwargs: dict[str, Any] | None,
) -> tuple[Callable[..., bool] | str | None, bool]:
    """Validate the acceptance filter the engine will evaluate.

    Returns ``(accept_filter, forward_kwargs)``. The filter is always
    evaluated by the engine that runs the rollout, exactly as in the native
    synchronous path: a rejected group then releases its staleness quota
    there. Filtering an engine-accepted trajectory locally instead would leak
    that quota and, with ``max_head_offpolicyness=0``, stall the next round.

    A callable requires an in-process (SPMD/worker) engine; the v1
    single-controller ``RolloutController`` only accepts import-path strings
    and rejects callables at submission like it does without RollPacker.
    """

    if should_accept_kwargs is not None and not isinstance(should_accept_kwargs, dict):
        raise ValueError("should_accept_kwargs must be a dict or None")
    if should_accept_fn is None:
        if should_accept_kwargs:
            raise ValueError("should_accept_kwargs requires should_accept_fn to be set")
        return None, False
    if not callable(should_accept_fn) and not isinstance(should_accept_fn, str):
        raise ValueError(
            "should_accept_fn must be a callable, an import-path string or None, "
            f"got {type(should_accept_fn).__name__}"
        )
    return should_accept_fn, should_accept_kwargs is not None


def sample_packed_round(
    engine: Any,
    stream: PromptStream,
    workflow: Any,
    *,
    workflow_kwargs: dict[str, Any] | None = None,
    should_accept_fn: Callable[..., bool] | str | None = None,
    should_accept_kwargs: dict[str, Any] | None = None,
    on_metrics: Callable[[PackedRoundMetrics], None] | None = None,
    commit: bool = True,
    quiesce_timeout: float = DEFAULT_QUIESCE_TIMEOUT_SECONDS,
    wait_timeout: float = DEFAULT_WAIT_TIMEOUT_SECONDS,
    poll_interval: float = 0.05,
    wait_slice: float = DEFAULT_WAIT_SLICE_SECONDS,
    max_empty_waits: int = DEFAULT_MAX_EMPTY_WAITS,
    stall_timeout: float = DEFAULT_STALL_TIMEOUT_SECONDS,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Execute one synchronous packed round.

    Parameters
    ----------
    engine : Any
        Rollout front-end exposing ``submit``, ``wait_for_any_task`` (or
        ``wait_for_task``), ``cancel_task`` and ``wait_quiesce``.
    stream : PromptStream
        Prompt scheduler holding the reservation transaction.
    workflow : Any
        Packed workflow spec (instance, or import path + ``workflow_kwargs``).
    should_accept_fn : callable | str | None
        Group acceptance filter, evaluated by the engine on every finished
        group exactly as in the native rollout path (callables need an
        in-process engine; the v1 ``RolloutController`` takes import paths).
    commit : bool
        Commit the round when it succeeds. With ``False`` the losing prompts
        are deferred right away (``PromptStream.settle``) and the round stays
        pending, so the caller can commit several rounds of one training step
        together with ``PromptStream.commit_pending`` once the batch is
        processed, or roll them all back.
    max_empty_waits, stall_timeout : int, float
        Stall guard, mirroring AReaL's dynamic collection rule. A wait is one
        pass of the collection loop; it is empty when it yields no accepted
        group (a timeout, or a rejected group). The round is declared stalled
        only when at least ``max_empty_waits`` consecutive empty waits lasted
        at least ``stall_timeout`` seconds. A fast all-reject burst therefore
        stays alive, while candidates that never report a result do not hang
        the round until ``wait_timeout``.

    Returns
    -------
    batch : list[dict[str, Any]]
        Accepted packed group trajectories in completion order (at most the
        plan's ``expected_size``, i.e. ``B`` for complete rounds).
    winner_ordinals : list[int]
        Ordinals (indices into the reserved plan's prompts) of the accepted
        prompts, in completion order. Losing prompts are deferred FIFO when
        the round is committed.
    """

    accept_filter, forward_kwargs = _resolve_acceptance(
        should_accept_fn, should_accept_kwargs
    )

    plan: RoundPlan = stream.reserve()
    try:
        # The workflow follows the plan: a tail round races with fewer samples.
        extra_samples = plan.extra_samples
        wf, kwargs = _workflow_for_round(workflow, workflow_kwargs, extra_samples)
    except BaseException:
        # Nothing was submitted, but the reservation must not stay open: a
        # later commit of the transaction would count every prompt of this
        # round as a winner.
        stream.rollback(plan)
        raise
    round_start = time.perf_counter()

    task_to_ordinal: dict[int, int] = {}
    pending: set[int] = set()
    winners: list[tuple[int, dict[str, Any]]] = []
    required = plan.expected_size
    full_at: float | None = None
    cancelled_groups = 0
    loser_cleanup_s = 0.0
    submitted = 0
    # Stall guard state (see DEFAULT_MAX_EMPTY_WAITS): consecutive waits
    # without an accepted group, and when that streak began.
    empty_waits = 0
    streak_start: float | None = None

    has_wait_any = callable(getattr(engine, "wait_for_any_task", None))

    def submit_ordinals(ordinals: list[int]) -> None:
        for ordinal in ordinals:
            prompt = plan.prompts[ordinal]
            submit_kwargs: dict[str, Any] = {}
            if kwargs is not None:
                submit_kwargs["workflow_kwargs"] = kwargs
            if forward_kwargs:
                submit_kwargs["should_accept_kwargs"] = should_accept_kwargs
            task_id = engine.submit(
                data=prompt,
                workflow=wf,
                should_accept_fn=accept_filter,
                group_size=1,
                **submit_kwargs,
            )
            task_to_ordinal[task_id] = ordinal
            pending.add(task_id)

    def submit_replacements() -> bool:
        """Submit fresh prompts for the shortfall; False if none are left."""

        nonlocal submitted
        shortfall = required - len(winners)
        added = stream.extend(plan, shortfall)
        if not added:
            return False
        new_ordinals = list(range(submitted, submitted + len(added)))
        submitted += len(added)
        submit_ordinals(new_ordinals)
        return True

    def wait_for_loser_cleanup() -> None:
        """Block until the cancelled groups report quiescence.

        Training and weight sync must not start while a loser is still
        generating, so an engine that keeps reporting in-flight cancellations
        after two bounded waits is a hard error rather than a warning. An
        engine that raises here reports a failure of its own (a lost worker, a
        failed dispatcher); it propagates instead of being retried into a
        timeout that hides it.
        """

        wait_quiesce = getattr(engine, "wait_quiesce", None)
        if not callable(wait_quiesce):
            return
        for attempt in range(2):
            try:
                if wait_quiesce(timeout=quiesce_timeout):
                    return
            except Exception as exc:  # noqa: BLE001
                logger.warning("RollPacker wait_quiesce failed: %s", exc)
                raise
            logger.warning(
                "RollPacker cancelled groups are still cleaning up "
                "(wait %d/2, %.0fs each)",
                attempt + 1,
                quiesce_timeout,
            )
        raise TimeoutError(
            f"RollPacker could not confirm that the {len(pending)} cancelled loser "
            f"group(s) of step {plan.step_index} finished cleaning up within "
            f"{2 * quiesce_timeout:.0f}s; refusing to train or sync weights on top "
            "of in-flight rollouts"
        )

    def cancel_pending() -> None:
        """Cancel every pending group and wait until the losers are quiescent.

        The cancelled count is kept even when the quiescence wait fails, so the
        metrics of a rolled-back round still report what was cancelled.
        """

        nonlocal loser_cleanup_s, cancelled_groups
        if not pending:
            return
        cleanup_start = time.perf_counter()
        try:
            for task_id in list(pending):
                try:
                    was_cancelled = engine.cancel_task(task_id)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "RollPacker cancel_task(%s) failed: %s", task_id, exc
                    )
                    was_cancelled = False
                if was_cancelled:
                    cancelled_groups += 1
            wait_for_loser_cleanup()
        finally:
            loser_cleanup_s += time.perf_counter() - cleanup_start
            pending.clear()

    def check_stall(now: float) -> None:
        if (
            empty_waits >= max_empty_waits
            and streak_start is not None
            and now - streak_start >= stall_timeout
        ):
            raise TimeoutError(
                f"RollPacker round stalled: {empty_waits} consecutive waits "
                f"added no group in {now - streak_start:.1f}s "
                f"({len(winners)}/{required} groups ready)"
            )

    def count_empty_wait() -> None:
        nonlocal empty_waits, streak_start
        empty_waits += 1
        if streak_start is None:
            streak_start = time.perf_counter()

    try:
        submit_ordinals(list(range(plan.candidate_size)))
        submitted = plan.candidate_size
        deadline = None if wait_timeout is None else round_start + wait_timeout
        while len(winners) < required:
            now = time.perf_counter()
            if deadline is not None and now > deadline:
                raise TimeoutError(
                    f"RollPacker round timed out after {wait_timeout}s "
                    f"({len(winners)}/{required} groups ready)"
                )
            check_stall(now)
            if not pending:
                # Every candidate of this wave finished: the round only goes on
                # with replacement prompts pulled from the stream.
                if not submit_replacements():
                    logger.warning(
                        "RollPacker round step=%d delivers only %d/%d groups: "
                        "the prompt stream has no replacement prompts left",
                        plan.step_index,
                        len(winners),
                        required,
                    )
                    break
            wait_for = poll_interval
            if has_wait_any:
                wait_for = wait_slice
                if deadline is not None:
                    wait_for = min(wait_for, max(deadline - now, 0.0))
                if streak_start is not None:
                    # Wake up when the stall guard may fire instead of sleeping
                    # through a further full slice.
                    wait_for = min(
                        wait_for, max(streak_start + stall_timeout - now, 0.0)
                    )
                # Never wait for zero time: a zero slice would busy-loop until
                # the deadline or stall guard fires at the top of the loop.
                wait_for = max(wait_for, poll_interval)
            completed = _wait_any(engine, pending, wait_for, has_wait_any, wait_slice)
            if completed is None:
                # Nothing finished within this wait: an empty wait, counted by
                # the stall guard exactly like a rejected group.
                count_empty_wait()
                continue
            task_id, trajectory = completed
            pending.discard(task_id)
            ordinal = task_to_ordinal.pop(task_id, None)
            if ordinal is None or trajectory is None:
                count_empty_wait()
                continue
            winners.append((ordinal, trajectory))
            empty_waits = 0
            streak_start = None
            if len(winners) == required:
                full_at = time.perf_counter()

        # Early stop: cancel every slow/losing group and confirm quiescence.
        cancel_pending()
    except BaseException:
        try:
            cancel_pending()
        except Exception as cleanup_exc:  # noqa: BLE001
            # Keep the error that failed the round; the cleanup failure is
            # logged and reported through the metrics of the rolled-back round.
            logger.error(
                "RollPacker could not quiesce cancelled groups while rolling "
                "back step %d: %s",
                plan.step_index,
                cleanup_exc,
            )
        stream.rollback(plan)
        metrics = _build_metrics(
            plan=plan,
            winners=winners,
            extra_samples=extra_samples,
            full_at=full_at,
            round_start=round_start,
            loser_cleanup_s=loser_cleanup_s,
            cancelled_groups=cancelled_groups,
            deferred=stream.deferred_count,
            rolled_back=True,
        )
        stream.last_round_metrics = metrics
        _emit_metrics(metrics, on_metrics)
        raise

    winner_ordinals = [ordinal for ordinal, _ in winners]
    batch = [trajectory for _, trajectory in winners]
    try:
        if commit:
            stream.commit(plan, winner_ordinals=winner_ordinals)
        else:
            # The step is not committed yet, but the losers are already visible
            # to the planning of a possible next round of this step.
            stream.settle(plan, winner_ordinals=winner_ordinals)
    except BaseException:
        # The stream refused to finalize the round, e.g. because several
        # rounds are pending while only one may be committed. The round then
        # belongs to no step: its prompts go back to the stream, as after a
        # failed rollout.
        try:
            stream.rollback(plan)
        except Exception as cleanup_exc:  # noqa: BLE001
            logger.error(
                "RollPacker could not roll back step %d after the stream "
                "rejected its finalization: %s",
                plan.step_index,
                cleanup_exc,
            )
        raise
    deferred = stream.deferred_count

    metrics = _build_metrics(
        plan=plan,
        winners=winners,
        extra_samples=extra_samples,
        full_at=full_at,
        round_start=round_start,
        loser_cleanup_s=loser_cleanup_s,
        cancelled_groups=cancelled_groups,
        deferred=deferred,
        rolled_back=False,
    )
    stream.last_round_metrics = metrics
    _emit_metrics(metrics, on_metrics)
    return batch, winner_ordinals


def _build_metrics(
    *,
    plan: RoundPlan,
    winners: list[tuple[int, dict[str, Any]]],
    extra_samples: int,
    full_at: float | None,
    round_start: float,
    loser_cleanup_s: float,
    cancelled_groups: int,
    deferred: int,
    rolled_back: bool,
) -> PackedRoundMetrics:
    extra_prompts = plan.speculative_prompts
    replaced_prompts = max(0, plan.candidate_size - plan.expected_size - extra_prompts)
    return PackedRoundMetrics(
        step=plan.step_index,
        kind=plan.kind,
        candidate_groups=plan.candidate_size,
        accepted_groups=len(winners),
        speculative=bool(extra_prompts or extra_samples),
        time_to_full_groups_s=(full_at or time.perf_counter()) - round_start,
        loser_cleanup_s=loser_cleanup_s,
        cancelled_groups=cancelled_groups,
        deferred_after_commit=deferred,
        extra_prompts=extra_prompts,
        extra_samples=extra_samples,
        replaced_prompts=replaced_prompts,
        rolled_back=rolled_back,
    )


def _emit_metrics(
    metrics: PackedRoundMetrics,
    on_metrics: Callable[[PackedRoundMetrics], None] | None,
) -> None:
    values = metrics.as_dict()
    logger.info(
        "RollPacker round step=%d kind=%s candidates=%d accepted=%d "
        "speculative=%d extra_prompts=%d replaced=%d extra_samples=%d "
        "time_to_full_groups_s=%.3f loser_cleanup_s=%.3f deferred=%d",
        metrics.step,
        metrics.kind,
        metrics.candidate_groups,
        metrics.accepted_groups,
        values["speculative"],
        metrics.extra_prompts,
        metrics.replaced_prompts,
        metrics.extra_samples,
        metrics.time_to_full_groups_s,
        metrics.loser_cleanup_s,
        metrics.deferred_after_commit,
    )
    try:
        from areal.utils import stats_tracker

        tracker = stats_tracker.get("rollpacker")
        # The named tracker prefixes every key with ``rollpacker/`` and stores
        # ``float(value)`` per key, so only numeric fields are forwarded; the
        # round kind becomes one 0/1 counter per kind.
        scalars = {
            key: value
            for key, value in values.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        for name in ("short", "long", "tail"):
            scalars[f"kind_{name}"] = int(metrics.kind == name)
        tracker.scalar(**scalars)
    except Exception:
        # stats_tracker is optional for offline tests.
        pass
    if on_metrics is not None:
        on_metrics(metrics)
