# SPDX-License-Identifier: Apache-2.0
"""Worker-side packed workflows: intra-group racing and early-stop cancel.

A packed workflow generates ``G + extra_samples`` candidate trajectories for a
single prompt concurrently and keeps the first ``G`` valid candidates. Once
``G`` valid trajectories have been collected, all remaining slow candidates are
cancelled and their sessions closed (close fence) before the packed result is
returned to the control plane. For long/tail rounds ``extra_samples`` is zero,
so exactly ``G`` trajectories are generated.

Like AReaL's ``GroupedRolloutWorkflow``, every candidate runs with its own
workflow context (stable ``sample_idx`` identity, a group-scoped processor
cache) and its own backend session, so proxy/agentic trajectories of different
candidates never share a session identity.
"""

from __future__ import annotations

import asyncio
import copy
import math
import uuid
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import torch

from areal.api import InferenceEngine, ModelRequest, RolloutWorkflow
from areal.rollpacker.cancel import (
    SessionClosedError,
    SessionFence,
    abort_with_retry,
    reset_current_session_fence,
    set_current_session_fence,
)
from areal.utils import logging
from areal.utils.data import RolloutGroup, concat_padded_tensors, get_batch_size
from areal.utils.dynamic_import import import_from_string

__all__ = [
    "PackedWorkflow",
    "PackedRLVRWorkflow",
    "PackedAgenticWorkflow",
    "FencedEngine",
    "validate_packed_candidate",
]

logger = logging.getLogger("RollPackerWorkflow")


def _execution_context_tools() -> tuple[Any, Any, Any, Any]:
    """Import the worker-side execution-context helpers.

    Imported lazily (like ``GroupedRolloutWorkflow._run_group_attempt``) so the
    module can be imported without the full inference stack being initialized.
    """

    from areal.infra import workflow_context
    from areal.infra.processor_cache import ProcessorCallCache
    from areal.infra.workflow_context import WorkflowContext
    from areal.v2.inference_service.router.client import backend_session

    return workflow_context, WorkflowContext, ProcessorCallCache, backend_session


class FencedEngine:
    """Engine proxy that enforces a per-session close fence.

    Every ``agenerate`` first checks ``fence.check_open()`` so a cancelled
    session rejects late inference requests with :class:`SessionClosedError`.
    On cancellation the proxy closes the fence and best-effort aborts the
    request on the underlying engine (with retry): engines that know which
    backend requests a session issued abort exactly those
    (``abort_fenced_request``), other engines get the request id.
    """

    def __init__(self, engine: Any, fence: SessionFence):
        object.__setattr__(self, "_engine", engine)
        object.__setattr__(self, "_fence", fence)

    async def agenerate(self, req: ModelRequest) -> Any:
        engine = object.__getattribute__(self, "_engine")
        fence = object.__getattribute__(self, "_fence")
        fence.check_open()
        try:
            return await engine.agenerate(req)
        except asyncio.CancelledError:
            fence.close()
            abort = getattr(engine, "abort_fenced_request", None)
            if not callable(abort):
                abort = getattr(engine, "abort_request", None)
            if callable(abort):
                await abort_with_retry(
                    lambda: abort(req.rid),
                    label=f"abort:{req.rid}",
                    logger=logger,
                )
            raise
        except SessionClosedError:
            raise
        except Exception:
            if fence.closed:
                # A late response from a request racing with session close
                # must not be attributed to the closed session.
                raise SessionClosedError("Rollout session is closed") from None
            raise

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_engine"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_engine"), name, value)


def validate_packed_candidate(
    result: Any,
    expected_version: int | None,
    check_policy_version: bool = True,
    check_reward: bool = True,
) -> tuple[bool, str]:
    """Validate one candidate trajectory for packed racing.

    A candidate is valid when it is non-empty, has finite reward(s) and (for
    tensor trajectories carrying ``versions``) every generated token was
    produced by the expected policy version (strict 0-staleness).
    """

    if result is None:
        return False, "empty"
    if not isinstance(result, dict) or len(result) == 0:
        return False, "empty"

    # Interaction-based trajectories: {completion_id: InteractionWithTokenLogpReward}
    try:
        from areal.experimental.openai.types import InteractionWithTokenLogpReward
    except Exception:
        InteractionWithTokenLogpReward = None

    if InteractionWithTokenLogpReward is not None and all(
        isinstance(v, InteractionWithTokenLogpReward) for v in result.values()
    ):
        if check_reward:
            for interaction in result.values():
                reward = getattr(interaction, "reward", None)
                if reward is None:
                    return False, "missing_reward"
                try:
                    if not math.isfinite(float(reward)):
                        return False, "non_finite_reward"
                except (TypeError, ValueError):
                    return False, "invalid_reward"
        return True, ""

    if "input_ids" not in result:
        return False, "missing_input_ids"

    if check_reward:
        if "rewards" not in result:
            return False, "missing_reward"
        rewards = result["rewards"]
        try:
            values = rewards.to(torch.float32)
            if not bool(torch.isfinite(values).all()):
                return False, "non_finite_reward"
        except Exception:
            # Non-tensor reward; be conservative and reject malformed values.
            try:
                if not math.isfinite(float(rewards)):
                    return False, "non_finite_reward"
            except (TypeError, ValueError):
                return False, "invalid_reward"

    if check_policy_version and expected_version is not None and "versions" in result:
        versions = result["versions"]
        mask = result.get("loss_mask")
        try:
            if mask is not None:
                output_versions = versions[mask.to(torch.int64) == 1]
            else:
                output_versions = versions
            output_versions = output_versions.to(torch.int64)
            output_versions = output_versions[output_versions >= 0]
            if output_versions.numel() > 0:
                unique = torch.unique(output_versions)
                if unique.numel() != 1 or int(unique[0].item()) != int(
                    expected_version
                ):
                    return False, "policy_version_mismatch"
        except Exception:
            return False, "invalid_versions"

    return True, ""


def _combine_results(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Combine G valid trajectories using AReaL's grouped rollout contract."""

    if not results:
        return None
    try:
        from areal.experimental.openai.types import InteractionWithTokenLogpReward
    except Exception:
        InteractionWithTokenLogpReward = None

    first = results[0]
    if (
        InteractionWithTokenLogpReward is not None
        and isinstance(first, dict)
        and first
        and all(isinstance(v, InteractionWithTokenLogpReward) for v in first.values())
    ):
        merged: dict[str, InteractionWithTokenLogpReward] = {}
        for index, result in enumerate(results):
            if merged.keys() & result.keys():
                raise ValueError("Rollout interaction IDs must be unique")
            for interaction in result.values():
                interaction.rollout_index = index
            merged.update(result)
        return merged if merged else None

    tensors = [
        {
            k: v
            for k, v in result.items()
            if k not in {"rollout_reward", "rollout_group"}
        }
        for result in results
    ]
    # Each single-trajectory episode has batch dim 1.
    group = RolloutGroup(
        tuple(get_batch_size(result) for result in results),
        tuple(result.get("rollout_reward") for result in results),
    )
    concatenated = concat_padded_tensors(tensors)
    concatenated["rollout_group"] = group
    return concatenated if concatenated else None


class PackedWorkflow(RolloutWorkflow):
    """Generic packed workflow: intra-group racing with early-stop cancel.

    Parameters
    ----------
    workflow : RolloutWorkflow | type | str | Any
        Inner single-trajectory workflow: a ``RolloutWorkflow`` instance,
        subclass or import path, or an agent-like workflow (any object with an
        async ``run`` method) which the engine wraps in an ``OpenAIProxyWorkflow``
        (single-controller v1 rollout with started proxy workers). The inner
        workflow must let every episode be cancelled: workflows with a
        ``GroupRecoveryPolicy`` or with ``supports_group_pruning`` ``False``
        are refused with a ``WorkflowContractError`` (see
        :meth:`_check_inner_contract`).
    workflow_kwargs : dict | None
        Constructor kwargs when ``workflow`` is a class or import path.
    group_size : int
        Number of winning trajectories ``G`` required per prompt.
    extra_samples : int
        Extra speculative candidates per prompt. Set to zero for long rounds.
    check_policy_version : bool
        Reject candidates whose generated tokens come from another policy
        version (strict 0-staleness).
    check_reward : bool
        Reject candidates with missing / non-finite rewards.
    reward_normalization : bool
        Apply per-prompt reward normalization to interaction-based winners,
        matching ``GroupedRolloutWorkflow``'s rollout-time semantics.
    reward_normalization_use_std : bool
        Divide by the group reward std when normalizing (``False`` subtracts
        only the mean).
    """

    supports_group_pruning = True

    def __init__(
        self,
        workflow: RolloutWorkflow | type | str,
        *,
        group_size: int,
        extra_samples: int = 0,
        workflow_kwargs: dict[str, Any] | None = None,
        check_policy_version: bool = True,
        check_reward: bool = True,
        reward_normalization: bool = False,
        reward_normalization_use_std: bool = True,
    ):
        if group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {group_size}")
        if extra_samples < 0:
            raise ValueError(f"extra_samples must be >= 0, got {extra_samples}")
        self.group_size = int(group_size)
        self.extra_samples = int(extra_samples)
        self._workflow_spec = workflow
        self._workflow_kwargs = dict(workflow_kwargs or {})
        self._resolved_workflow: RolloutWorkflow | None = None
        self._proxy_addr: str | None = None
        self.check_policy_version = check_policy_version
        self.check_reward = check_reward
        self.reward_normalization = bool(reward_normalization)
        self.reward_normalization_use_std = bool(reward_normalization_use_std)

    # ------------------------------------------------------------------
    def bind_proxy_addr(self, proxy_addr: str | None) -> None:
        """Bind the OpenAI proxy address used to run agent-like workflows.

        Called by the engine when it resolves this workflow on a worker
        (``RemoteInfEngine._resolve_workflow``). Agent-like inner workflows
        (objects that are not ``RolloutWorkflow``) are wrapped in an
        ``OpenAIProxyWorkflow`` against this proxy, exactly like unwrapped
        agent workflows.
        """

        if proxy_addr != self._proxy_addr:
            self._proxy_addr = proxy_addr
            self._resolved_workflow = None

    def _wrap_agent(self, engine: Any, agent: Any, spec: Any) -> RolloutWorkflow:
        """Wrap an agent-like inner workflow the way the engine does."""

        wrap = getattr(engine, "_wrap_openai_agent", None)
        if self._proxy_addr is None or not callable(wrap):
            raise ValueError(
                f"PackedWorkflow inner workflow {spec!r} is agent-like (not a "
                "RolloutWorkflow) and requires the OpenAI proxy: use the "
                "single-controller v1 RolloutController and start proxy workers "
                "(RolloutController.start_proxy())."
            )
        return wrap(agent, proxy_addr=self._proxy_addr)

    def _resolve_inner(self, engine: Any = None) -> RolloutWorkflow:
        if self._resolved_workflow is not None:
            return self._resolved_workflow
        workflow = self._workflow_spec
        if isinstance(workflow, RolloutWorkflow):
            resolved = workflow
        elif isinstance(workflow, str):
            imported = import_from_string(workflow)
            if isinstance(imported, RolloutWorkflow):
                resolved = imported
            elif isinstance(imported, type) and issubclass(imported, RolloutWorkflow):
                resolved = imported(**self._workflow_kwargs)
            else:
                agent = (
                    imported(**self._workflow_kwargs)
                    if isinstance(imported, type)
                    else imported
                )
                resolved = self._wrap_agent(engine, agent, workflow)
        elif isinstance(workflow, type) and issubclass(workflow, RolloutWorkflow):
            resolved = workflow(**self._workflow_kwargs)
        else:
            # Agent-like class (instantiated here) or instance, wrapped by the
            # engine in an OpenAIProxyWorkflow like any other agent workflow.
            agent = (
                workflow(**self._workflow_kwargs)
                if isinstance(workflow, type)
                else workflow
            )
            resolved = self._wrap_agent(engine, agent, workflow)
        # Checked before caching, so an unsupported inner workflow fails every
        # episode instead of only the first one.
        self._check_inner_contract(resolved)
        self._resolved_workflow = resolved
        return resolved

    @staticmethod
    def _check_inner_contract(inner: RolloutWorkflow) -> None:
        """Reject inner workflows whose episodes RollPacker cannot cancel.

        A losing group must stop and release its backend session before the
        training step starts. That needs full control of every episode, which
        these kinds of inner workflow do not give:

        - a packed workflow would race inside the race: every candidate of
          the outer group would deliver a whole inner group, so a prompt
          yields ``G * G`` rows instead of ``G``. A packed workflow passed as
          an import path that only the worker can import reaches this point
          wrapped by the generic packed workflow;
        - a workflow with a ``GroupRecoveryPolicy`` replays its groups through
          its own runner (``run_group`` / ``run_slot``) instead of taking part
          in the packed race;
        - a workflow that cannot be pruned (``supports_group_pruning`` is
          ``False``, e.g. an OpenAI-proxy agent in ``subproc`` mode): its
          rollouts outlive the cancellation of the local waiter, so a
          "cancelled" loser may still be generating.

        Raises
        ------
        WorkflowContractError
            The inner workflow is not supported. The engine reports the
            contract error as a terminal failure of the task instead of
            retrying the rollout.
        """

        from areal.infra.group_recovery import group_recovery_for
        from areal.infra.workflow_executor import WorkflowContractError

        if isinstance(inner, PackedWorkflow) or (
            isinstance(inner, type) and issubclass(inner, PackedWorkflow)
        ):
            raise WorkflowContractError(
                "RollPacker does not support a packed workflow as the inner "
                f"workflow (got {inner!r}): it would nest two races and deliver "
                "G x G rows per prompt. Pass the plain workflow to train(), or "
                "an import path of the packed workflow that the trainer process "
                "can import."
            )
        if group_recovery_for(inner) is not None:
            raise WorkflowContractError(
                "RollPacker does not support inner workflows with a group "
                "recovery policy (GroupRecoveryPolicy): packed groups race "
                f"their candidates and are never replayed. Got {type(inner).__name__}; "
                "remove the policy from the workflow passed to train()."
            )
        if not getattr(inner, "supports_group_pruning", True):
            raise WorkflowContractError(
                "RollPacker does not support inner workflows whose rollouts "
                "cannot be cancelled (supports_group_pruning is False): a "
                "losing group could still be generating when the training "
                f"step starts. Got {type(inner).__name__}; for an OpenAI-proxy "
                "agent use rollout.agent.mode=inline."
            )

    def clone_with_extra_samples(self, extra_samples: int) -> PackedWorkflow:
        """Return a shallow clone with a different ``extra_samples`` value.

        Used by the control-plane sampler: short rounds use the configured
        ``extra_samples`` while long/tail rounds use zero. The clone shares the
        resolved inner workflow and proxy binding of this instance.
        """

        cloned = copy.copy(self)
        cloned.extra_samples = int(extra_samples)
        return cloned

    async def _afinalize_group(
        self, inner: RolloutWorkflow, group_context: Any
    ) -> None:
        """Retire group-scoped resources of the inner workflow (best effort)."""

        finalizer = getattr(inner, "_afinalize_processor_cache_group", None)
        if callable(finalizer):
            try:
                await finalizer(group_context)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "PackedWorkflow processor-cache group finalization failed: %s",
                    exc,
                )

    # ------------------------------------------------------------------
    async def arun_episode(
        self, engine: InferenceEngine, data: dict[str, Any]
    ) -> dict[str, Any] | None:
        inner = self._resolve_inner(engine)
        expected_version: int | None = None
        if self.check_policy_version and hasattr(engine, "get_version"):
            try:
                expected_version = engine.get_version()
            except Exception:
                expected_version = None

        # Mirror GroupedRolloutWorkflow: every candidate gets its own workflow
        # context (stable sample identity for proxy sessions and seeding, plus
        # a group-scoped processor cache) and its own backend session.
        (
            workflow_context,
            WorkflowContext,
            ProcessorCallCache,
            backend_session,
        ) = _execution_context_tools()
        parent = workflow_context.get()
        group_context = WorkflowContext(
            is_eval=parent.is_eval,
            task_id=parent.task_id,
            group_size=self.group_size,
            processor_cache=ProcessorCallCache(),
            attempt_id=parent.attempt_id,
            group_execution_id=uuid.uuid4().hex,
        )

        num_candidates = self.group_size + self.extra_samples
        fences: dict[int, SessionFence] = {}
        tasks: dict[int, asyncio.Task[Any]] = {}
        done_queue: asyncio.Queue[int] = asyncio.Queue()

        async def run_candidate(index: int) -> tuple[int, Any, bool, str]:
            fence = SessionFence(label=f"candidate-{index}")
            fences[index] = fence
            token = set_current_session_fence(fence)
            # Each asyncio task owns a copy of the context, so the per-candidate
            # context below is invisible to the other candidates.
            workflow_context.set(replace(group_context, sample_idx=index))
            try:
                fenced_engine = FencedEngine(engine, fence)
                async with backend_session(engine):
                    result = await inner.arun_episode(fenced_engine, data)
                ok, reason = validate_packed_candidate(
                    result,
                    expected_version,
                    check_policy_version=self.check_policy_version,
                    check_reward=self.check_reward,
                )
                return index, result, ok, reason
            except (SessionClosedError, asyncio.CancelledError):
                raise
            finally:
                reset_current_session_fence(token)
                workflow_context.set(parent)

        def _on_done(index: int, task: asyncio.Task[Any]) -> None:
            done_queue.put_nowait(index)

        for index in range(num_candidates):
            task = asyncio.create_task(
                run_candidate(index), name=f"rollpacker-candidate-{index}"
            )
            tasks[index] = task
            task.add_done_callback(lambda t, i=index: _on_done(i, t))

        winners: list[tuple[int, dict[str, Any]]] = []
        rejected_reasons: dict[str, int] = {}
        completed = 0
        cancelled_count = 0
        try:
            while tasks and len(winners) < self.group_size:
                index = await done_queue.get()
                task = tasks.pop(index, None)
                if task is None:
                    continue
                completed += 1
                if task.cancelled():
                    continue
                try:
                    _, result, ok, reason = task.result()
                except (SessionClosedError, asyncio.CancelledError):
                    continue
                except Exception as exc:  # noqa: BLE001 - one candidate failure
                    logger.warning("PackedWorkflow candidate %d failed: %s", index, exc)
                    rejected_reasons["exception"] = (
                        rejected_reasons.get("exception", 0) + 1
                    )
                    continue
                if not ok:
                    rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1
                    continue
                winners.append((index, result))

            # Early stop: enough valid trajectories collected, cancel the rest.
            slow_tasks = [t for t in tasks.values() if not t.done()]
            if len(winners) >= self.group_size and slow_tasks:
                for index in list(tasks):
                    fence = fences.get(index)
                    if fence is not None:
                        fence.close()
                for task in slow_tasks:
                    task.cancel()
                    cancelled_count += 1
                await asyncio.gather(*tasks.values(), return_exceptions=True)
                tasks.clear()
            elif tasks:
                # Not enough winners: drain remaining candidates to completion.
                await asyncio.gather(*tasks.values(), return_exceptions=True)
                tasks.clear()
        except BaseException:
            # Parent cancellation / unexpected error: close all sessions and
            # drain in-flight candidates before propagating.
            for fence in fences.values():
                fence.close()
            for task in tasks.values():
                if not task.done():
                    task.cancel()
            if tasks:
                await asyncio.gather(*tasks.values(), return_exceptions=True)
            tasks.clear()
            raise
        finally:
            await self._afinalize_group(inner, group_context)

        self._record_request_metrics(
            num_candidates=num_candidates,
            completed=completed,
            winners=len(winners),
            cancelled=cancelled_count,
            rejected=rejected_reasons,
        )

        if len(winners) < self.group_size:
            logger.warning(
                "PackedWorkflow produced only %d/%d valid trajectories "
                "(candidates=%d, rejected=%s)",
                len(winners),
                self.group_size,
                num_candidates,
                rejected_reasons,
            )
            return None

        selected = [result for _, result in winners[: self.group_size]]
        if self.reward_normalization and self.group_size > 1:
            if not self._normalize_selected_rewards(selected):
                return None
        return _combine_results(selected)

    def _normalize_selected_rewards(self, selected: list[dict[str, Any]]) -> bool:
        """Normalize interaction rewards across the winning group.

        Tensor trajectories are normalized later by the trainer's
        ``actor.reward_norm``; rollout-time normalization here is the
        interaction-based equivalent of ``GroupedRolloutWorkflow``.
        """

        try:
            from areal.experimental.openai.types import (
                InteractionWithTokenLogpReward,
                normalize_logical_rollout_rewards,
            )
        except Exception:
            return True
        first = selected[0]
        if not (
            isinstance(first, dict)
            and first
            and all(
                isinstance(v, InteractionWithTokenLogpReward) for v in first.values()
            )
        ):
            return True
        if not normalize_logical_rollout_rewards(
            selected, use_std=self.reward_normalization_use_std
        ):
            logger.warning(
                "reward_normalization: dropping packed group with unscored interactions"
            )
            return False
        return True

    @staticmethod
    def _record_request_metrics(
        *,
        num_candidates: int,
        completed: int,
        winners: int,
        cancelled: int,
        rejected: dict[str, int],
    ) -> None:
        try:
            from areal import workflow_context
            from areal.utils import stats_tracker

            tracker = stats_tracker.get(workflow_context.stat_scope())
            tracker.scalar(
                packed_candidates=num_candidates,
                packed_completed=completed,
                packed_winners=winners,
                packed_cancelled=cancelled,
                packed_rejected=sum(rejected.values()),
            )
        except Exception:
            # Metrics must never break rollout execution (e.g. offline tests).
            pass


class PackedRLVRWorkflow(PackedWorkflow):
    """Packed RLVR workflow: G + extra_samples racing single-turn trajectories.

    Constructs its inner :class:`~areal.workflow.rlvr.RLVRWorkflow` from the
    same arguments as RLVRWorkflow, plus ``group_size`` and ``extra_samples``.
    It is not bound to any dataset or reward implementation.
    """

    def __init__(
        self,
        reward_fn: Callable[..., Any] | str,
        gconfig: Any,
        tokenizer: Any,
        *,
        group_size: int,
        extra_samples: int = 0,
        enable_thinking: bool = False,
        get_input_ids_fn: Any = None,
        data_extract_prompt_fn: Any = None,
        r3_num_moe_layers: int | None = None,
        r3_topk: int | None = None,
        check_policy_version: bool = True,
        check_reward: bool = True,
        reward_normalization: bool = False,
        reward_normalization_use_std: bool = True,
    ):
        from areal.workflow.rlvr import (
            RLVRWorkflow,
            default_data_extract_prompt_fn,
            default_get_input_ids_fn,
        )

        self._rlvr_kwargs = {
            "reward_fn": reward_fn,
            "gconfig": gconfig,
            "tokenizer": tokenizer,
            "enable_thinking": enable_thinking,
            "get_input_ids_fn": (
                default_get_input_ids_fn
                if get_input_ids_fn is None
                else get_input_ids_fn
            ),
            "data_extract_prompt_fn": (
                default_data_extract_prompt_fn
                if data_extract_prompt_fn is None
                else data_extract_prompt_fn
            ),
            "r3_num_moe_layers": r3_num_moe_layers,
            "r3_topk": r3_topk,
        }
        super().__init__(
            RLVRWorkflow(**self._rlvr_kwargs),
            group_size=group_size,
            extra_samples=extra_samples,
            check_policy_version=check_policy_version,
            check_reward=check_reward,
            reward_normalization=reward_normalization,
            reward_normalization_use_std=reward_normalization_use_std,
        )

    def clone_with_extra_samples(self, extra_samples: int) -> PackedRLVRWorkflow:
        cloned = copy.copy(self)
        cloned.extra_samples = int(extra_samples)
        return cloned


class PackedAgenticWorkflow(PackedWorkflow):
    """Packed wrapper for multi-turn agentic workflows.

    Works with any :class:`RolloutWorkflow` (e.g. ``MultiTurnWorkflow``) or an
    agent-like workflow without hard-coding dataset or agent names. Each
    candidate runs with its own :class:`FencedEngine` so a closed/cancelled
    session rejects late inference requests.
    """

    def __init__(
        self,
        workflow: RolloutWorkflow | type | str,
        *,
        group_size: int,
        extra_samples: int = 0,
        workflow_kwargs: dict[str, Any] | None = None,
        check_policy_version: bool = True,
        check_reward: bool = True,
        reward_normalization: bool = False,
        reward_normalization_use_std: bool = True,
    ):
        super().__init__(
            workflow,
            workflow_kwargs=workflow_kwargs,
            group_size=group_size,
            extra_samples=extra_samples,
            check_policy_version=check_policy_version,
            check_reward=check_reward,
            reward_normalization=reward_normalization,
            reward_normalization_use_std=reward_normalization_use_std,
        )

    def clone_with_extra_samples(self, extra_samples: int) -> PackedAgenticWorkflow:
        cloned = copy.copy(self)
        cloned.extra_samples = int(extra_samples)
        return cloned
