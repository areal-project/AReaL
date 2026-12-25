# SPDX-License-Identifier: Apache-2.0
"""RollPacker plugin for AReaL: long-tail aware synchronous RL batching.

The plugin implements two-level speculative racing on top of regular AReaL
rollouts:

- Control plane: :class:`PromptStream` schedules short rounds (``B + E_p``
  prompts with ``G + E_s`` candidates each), long deferred-drain rounds
  (strictly ``B`` prompts, no oversubscription) and boundary tail rounds that
  keep deferred prompts from being stranded. :func:`sample_packed_round`
  submits one round, accepts the first ``B`` complete groups and cancels the
  losing slow groups. The rounds of a training step are reserved
  transactionally and committed together once the batch is processed.
- Worker plane: :class:`PackedWorkflow` / :class:`PackedRLVRWorkflow` /
  :class:`PackedAgenticWorkflow` race ``G + E_s`` trajectories per prompt,
  keep the first ``G`` valid ones and cancel the rest.

When ``rollpacker.enable`` is ``False`` (default) the plugin is completely
disabled and the native AReaL synchronous rollout path is unchanged.
"""

from areal.rollpacker.cancel import (
    RequestCancelFence,
    SessionClosedError,
    SessionFence,
    abort_with_retry,
    confirm_quiescent,
    current_session_fence,
    ensure_session_open,
)
from areal.rollpacker.flow_control import (
    UNBOUNDED_STALENESS,
    FlowControlDecision,
    apply_rollpacker_flow_control,
    required_concurrency,
)
from areal.rollpacker.prompt_stream import (
    PromptStream,
    RollPackerDataLoaderAdapter,
    RoundPlan,
    StreamExhaustedError,
)
from areal.rollpacker.sampler import (
    DEFAULT_QUIESCE_TIMEOUT_SECONDS,
    PackedRoundMetrics,
    sample_packed_round,
)
from areal.rollpacker.workflows import (
    FencedEngine,
    PackedAgenticWorkflow,
    PackedRLVRWorkflow,
    PackedWorkflow,
    validate_packed_candidate,
)
from areal.utils.dynamic_import import import_from_string

__all__ = [
    "PromptStream",
    "RollPackerDataLoaderAdapter",
    "RoundPlan",
    "StreamExhaustedError",
    "SessionFence",
    "SessionClosedError",
    "RequestCancelFence",
    "current_session_fence",
    "ensure_session_open",
    "abort_with_retry",
    "confirm_quiescent",
    "FencedEngine",
    "PackedWorkflow",
    "PackedRLVRWorkflow",
    "PackedAgenticWorkflow",
    "validate_packed_candidate",
    "PackedRoundMetrics",
    "sample_packed_round",
    "DEFAULT_QUIESCE_TIMEOUT_SECONDS",
    "build_packed_workflow_spec",
    "UNBOUNDED_STALENESS",
    "FlowControlDecision",
    "apply_rollpacker_flow_control",
    "required_concurrency",
]

PACKED_WORKFLOW_IMPORT_PATH = "areal.rollpacker.workflows.PackedAgenticWorkflow"


def build_packed_workflow_spec(
    workflow,
    workflow_kwargs: dict | None = None,
    *,
    group_size: int,
    extra_samples: int = 0,
    require_serializable: bool = False,
    reward_normalization: bool = False,
    reward_normalization_use_std: bool = True,
):
    """Wrap an arbitrary AReaL workflow spec into a packed workflow spec.

    Parameters
    ----------
    workflow : str | type | RolloutWorkflow
        The original workflow passed to ``train()``. Import paths and classes are
        wrapped into :class:`PackedAgenticWorkflow` import path + kwargs so the
        spec can be shipped to remote workers over RPC; instances (including an
        already-packed :class:`PackedWorkflow` whose inner workflow is an
        import path/class) are serialized the same way when possible, otherwise
        wrapped in-process.
        No dataset or agent name is hard-coded. An already-packed workflow
        given as an import path must be importable in the trainer process:
        the path is resolved here to keep its own packed arguments, and a
        path only the worker can import is wrapped like a plain workflow and
        then refused by the worker (a packed inner workflow would nest two
        races).
    workflow_kwargs : dict | None
        Original constructor kwargs of the inner workflow.
    group_size : int
        ``G``: number of winning trajectories per prompt.
    extra_samples : int
        ``E_s``: speculative extra candidates per prompt for short rounds.
    require_serializable : bool
        When ``True`` (e.g. v1 ``RolloutController`` ships workflow specs to
        remote workers), raise ``ValueError`` instead of returning an
        in-process-only instance that cannot cross RPC.

    Returns
    -------
    (workflow_spec, packed_kwargs)
        ``workflow_spec`` is a string import path (for serializable inputs) or a
        workflow instance (for non-serializable instance inputs).
        ``packed_kwargs`` is ``None`` for instances (the sampler clones them per
        round) and a dict for import-path specs (the sampler overrides
        ``extra_samples`` per round).
    """

    if isinstance(group_size, bool) or not isinstance(group_size, int):
        raise ValueError(f"group_size must be an int, got {group_size!r}")
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if isinstance(extra_samples, bool) or not isinstance(extra_samples, int):
        raise ValueError(f"extra_samples must be an int, got {extra_samples!r}")
    if extra_samples < 0:
        raise ValueError(f"extra_samples must be >= 0, got {extra_samples}")
    if workflow_kwargs is not None and not isinstance(workflow_kwargs, dict):
        raise ValueError("workflow_kwargs must be a dict or None")

    def _path(spec) -> str:
        if isinstance(spec, str):
            return spec
        return f"{spec.__module__}.{spec.__name__}"

    norm_kwargs: dict[str, object] = {}
    if reward_normalization:
        norm_kwargs = {
            "reward_normalization": True,
            "reward_normalization_use_std": bool(reward_normalization_use_std),
        }

    def _check_packed_group_size(configured: int) -> None:
        # The sampler submits every prompt as one task, so the packed
        # workflow alone decides how many trajectories a group carries. It
        # must agree with the ``B x G`` batch the trainer expects.
        if int(configured) != int(group_size):
            raise ValueError(
                f"The packed workflow's group_size ({configured}) does not "
                f"match gconfig.n_samples ({group_size}); pass the inner "
                "workflow instead, or use the same group size"
            )

    packed_cls = None
    if isinstance(workflow, type) and issubclass(workflow, PackedWorkflow):
        packed_cls = workflow
    elif isinstance(workflow, str):
        # Like the trainer's enter_workflow_scope(), resolve the path here
        # when possible; worker-only modules are still resolved downstream.
        # Only a plain workflow may stay unresolved: the worker refuses a
        # packed one it finds wrapped (see PackedWorkflow._check_inner_contract).
        try:
            imported = import_from_string(workflow)
        except Exception:  # noqa: BLE001 - any import problem defers to the worker
            imported = None
        if isinstance(imported, type) and issubclass(imported, PackedWorkflow):
            packed_cls = imported

    if packed_cls is not None:
        # An already-packed class (e.g. PackedRLVRWorkflow) takes the packed
        # arguments itself; wrapping it again would nest two races.
        packed_kwargs = dict(workflow_kwargs or {})
        if "group_size" in packed_kwargs:
            _check_packed_group_size(packed_kwargs["group_size"])
        packed_kwargs["group_size"] = int(group_size)
        packed_kwargs["extra_samples"] = int(extra_samples)
        packed_kwargs.update(norm_kwargs)
        return _path(packed_cls), packed_kwargs

    if isinstance(workflow, str) or isinstance(workflow, type):
        packed_kwargs = {
            "workflow": _path(workflow),
            "workflow_kwargs": dict(workflow_kwargs or {}),
            "group_size": int(group_size),
            "extra_samples": int(extra_samples),
            **norm_kwargs,
        }
        return PACKED_WORKFLOW_IMPORT_PATH, packed_kwargs

    if isinstance(workflow, PackedWorkflow):
        cls = type(workflow)
        _check_packed_group_size(workflow.group_size)
        if workflow_kwargs:
            raise ValueError(
                "workflow_kwargs cannot be applied to a PackedWorkflow "
                "instance: its inner workflow is already constructed. Pass "
                "the kwargs to the packed workflow instead."
            )
        if cls in (PackedWorkflow, PackedAgenticWorkflow) and isinstance(
            workflow._workflow_spec, (str, type)
        ):
            packed_kwargs = {
                "workflow": _path(workflow._workflow_spec),
                "workflow_kwargs": dict(workflow._workflow_kwargs),
                "group_size": int(workflow.group_size),
                "extra_samples": int(extra_samples),
                "check_policy_version": bool(workflow.check_policy_version),
                "check_reward": bool(workflow.check_reward),
                **norm_kwargs,
            }
            return f"{cls.__module__}.{cls.__name__}", packed_kwargs
        if require_serializable:
            raise ValueError(
                "workflow must be an import path or a class with an import "
                "path/class inner workflow when using a remote RPC rollout "
                "controller; got a non-serializable instance"
            )
        cloned = workflow.clone_with_extra_samples(extra_samples)
        cloned.reward_normalization = bool(reward_normalization)
        cloned.reward_normalization_use_std = bool(reward_normalization_use_std)
        return cloned, None

    if require_serializable:
        raise ValueError(
            "workflow must be an import path or a class (with workflow_kwargs) "
            "when using a remote RPC rollout controller; got an in-process "
            f"instance of {type(workflow).__name__}"
        )

    # Arbitrary in-process RolloutWorkflow instance.
    return (
        PackedAgenticWorkflow(
            workflow,
            group_size=int(group_size),
            extra_samples=int(extra_samples),
            reward_normalization=bool(reward_normalization),
            reward_normalization_use_std=bool(reward_normalization_use_std),
        ),
        None,
    )
