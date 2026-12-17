# SPDX-License-Identifier: Apache-2.0
"""Offline tests for RollPacker trainer/workflow-spec integration helpers."""

from __future__ import annotations

import ast
import asyncio
import pathlib
import sys
import types
import uuid

import pytest

from tests.rollpacker._bootstrap import bootstrap

bootstrap()

from areal.api import RolloutWorkflow  # noqa: E402
from areal.infra.workflow_executor import WorkflowContractError  # noqa: E402
from areal.rollpacker import (  # noqa: E402
    PACKED_WORKFLOW_IMPORT_PATH,
    PackedAgenticWorkflow,
    PackedRLVRWorkflow,
    PackedWorkflow,
    build_packed_workflow_spec,
)


class _InnerWorkflow(RolloutWorkflow):
    def __init__(self, tag: str = "default"):
        self.tag = tag

    async def arun_episode(self, engine, data):
        return None


def test_string_workflow_builds_serializable_packed_spec():
    """Test that a workflow import path is shipped as RPC-safe spec + kwargs."""
    spec, kwargs = build_packed_workflow_spec(
        "areal.workflow.rlvr.RLVRWorkflow",
        {"reward_fn": "r"},
        group_size=4,
        extra_samples=1,
    )
    assert spec == PACKED_WORKFLOW_IMPORT_PATH
    assert kwargs == {
        "workflow": "areal.workflow.rlvr.RLVRWorkflow",
        "workflow_kwargs": {"reward_fn": "r"},
        "group_size": 4,
        "extra_samples": 1,
    }


def test_class_workflow_builds_serializable_packed_spec():
    """Test that a workflow class is converted to its module import path."""
    spec, kwargs = build_packed_workflow_spec(
        _InnerWorkflow, {"tag": "x"}, group_size=2, extra_samples=0
    )
    assert spec == PACKED_WORKFLOW_IMPORT_PATH
    assert kwargs["workflow"] == (
        "tests.rollpacker.test_trainer_integration._InnerWorkflow"
    )
    assert kwargs["workflow_kwargs"] == {"tag": "x"}


def test_packed_workflow_with_import_path_inner_is_serializable():
    """Test that PackedWorkflow/PackedAgenticWorkflow preserve spec metadata."""
    packed = PackedWorkflow(
        "areal.workflow.rlvr.RLVRWorkflow",
        workflow_kwargs={"reward_fn": "r"},
        group_size=3,
        extra_samples=1,
        check_reward=False,
    )
    spec, kwargs = build_packed_workflow_spec(
        packed, group_size=3, extra_samples=0, require_serializable=True
    )
    assert spec == "areal.rollpacker.workflows.PackedWorkflow"
    assert kwargs["workflow"] == "areal.workflow.rlvr.RLVRWorkflow"
    assert kwargs["workflow_kwargs"] == {"reward_fn": "r"}
    assert kwargs["group_size"] == 3
    assert kwargs["extra_samples"] == 0
    assert kwargs["check_reward"] is False

    agentic = PackedAgenticWorkflow(
        _InnerWorkflow, workflow_kwargs={"tag": "a"}, group_size=2
    )
    spec2, kwargs2 = build_packed_workflow_spec(
        agentic, group_size=2, require_serializable=True
    )
    assert spec2 == "areal.rollpacker.workflows.PackedAgenticWorkflow"
    assert kwargs2["workflow_kwargs"] == {"tag": "a"}


def test_inprocess_instances_rejected_when_serializable_required():
    """Test that v1 RPC controllers reject non-serializable workflow instances."""
    with pytest.raises(ValueError, match="import path or a class"):
        build_packed_workflow_spec(
            _InnerWorkflow(), group_size=2, require_serializable=True
        )
    with pytest.raises(ValueError, match="non-serializable instance"):
        build_packed_workflow_spec(
            PackedWorkflow(_InnerWorkflow(), group_size=2),
            group_size=2,
            require_serializable=True,
        )


def test_arbitrary_instance_wrapped_in_process_when_allowed():
    """Test that arbitrary RolloutWorkflow instances work with v2/in-process."""
    inner = _InnerWorkflow()
    spec, kwargs = build_packed_workflow_spec(inner, group_size=2, extra_samples=1)
    assert isinstance(spec, PackedAgenticWorkflow)
    assert spec.group_size == 2
    assert spec.extra_samples == 1
    assert kwargs is None


def test_build_packed_workflow_spec_forwards_reward_normalization():
    """Test that rollout-time reward normalization config reaches packed workers."""
    spec, kwargs = build_packed_workflow_spec(
        "areal.workflow.rlvr.RLVRWorkflow",
        {},
        group_size=2,
        reward_normalization=True,
        reward_normalization_use_std=False,
    )
    assert spec == PACKED_WORKFLOW_IMPORT_PATH
    assert kwargs["reward_normalization"] is True
    assert kwargs["reward_normalization_use_std"] is False

    inner = _InnerWorkflow()
    packed = PackedWorkflow(inner, group_size=2)
    spec2, kwargs2 = build_packed_workflow_spec(
        packed,
        group_size=2,
        require_serializable=False,
        reward_normalization=True,
        reward_normalization_use_std=False,
    )
    assert isinstance(spec2, PackedWorkflow)
    assert spec2.reward_normalization is True
    assert spec2.reward_normalization_use_std is False
    assert kwargs2 is None


def test_build_packed_workflow_spec_validates_arguments():
    """Test that bool/non-int/invalid sizes raise clear ValueError."""
    with pytest.raises(ValueError):
        build_packed_workflow_spec("wf", group_size=True)
    with pytest.raises(ValueError):
        build_packed_workflow_spec("wf", group_size=0)
    with pytest.raises(ValueError):
        build_packed_workflow_spec("wf", group_size=1, extra_samples=-1)
    with pytest.raises(ValueError):
        build_packed_workflow_spec("wf", group_size=1, extra_samples=1.5)
    with pytest.raises(ValueError):
        build_packed_workflow_spec("wf", workflow_kwargs=["bad"], group_size=1)


def test_packed_workflow_class_is_not_wrapped_a_second_time():
    """Test that an already-packed class builds its own spec instead of nesting."""
    # Arrange
    kwargs = {"reward_fn": "r", "gconfig": "cfg", "tokenizer": "tok"}

    # Act
    spec, packed_kwargs = build_packed_workflow_spec(
        PackedRLVRWorkflow,
        dict(kwargs),
        group_size=4,
        extra_samples=2,
        require_serializable=True,
        reward_normalization=True,
    )

    # Assert: two nested races would deliver G * G trajectories per prompt.
    assert spec == "areal.rollpacker.workflows.PackedRLVRWorkflow"
    assert packed_kwargs == {
        **kwargs,
        "group_size": 4,
        "extra_samples": 2,
        "reward_normalization": True,
        "reward_normalization_use_std": True,
    }


def test_packed_workflow_import_path_is_not_wrapped_a_second_time():
    """Test that a packed import path resolves to the packed class spec."""
    # Arrange
    path = "areal.rollpacker.workflows.PackedRLVRWorkflow"

    # Act
    spec, packed_kwargs = build_packed_workflow_spec(
        path, {"reward_fn": "r"}, group_size=4, extra_samples=1
    )

    # Assert
    assert spec == path
    assert packed_kwargs == {
        "reward_fn": "r",
        "group_size": 4,
        "extra_samples": 1,
    }


_WORKER_ONLY_MODULE = '''\
import asyncio

from areal.api import RolloutWorkflow
from areal.rollpacker.workflows import PackedWorkflow

CALLS = []


class PlainWorkflow(RolloutWorkflow):
    async def arun_episode(self, engine, data):
        CALLS.append(data)
        await asyncio.sleep(0)
        return None


class WorkerOnlyPacked(PackedWorkflow):
    """A packed workflow defined in a module only the rollout worker has."""
'''


def test_packed_import_path_of_a_worker_only_module_is_refused_by_the_worker(
    tmp_path, monkeypatch
):
    """Test that a packed path the trainer cannot import never races twice."""
    # Arrange: the trainer process cannot import the module, so the packed
    # path cannot be told apart from a plain one and is shipped like a plain
    # workflow (the worker imports it).
    module = "worker_only_packed_" + uuid.uuid4().hex[:8]
    (tmp_path / f"{module}.py").write_text(_WORKER_ONLY_MODULE, encoding="utf-8")
    monkeypatch.delitem(sys.modules, module, raising=False)
    packed_path = f"{module}.WorkerOnlyPacked"
    spec, kwargs = build_packed_workflow_spec(
        packed_path,
        {"workflow": f"{module}.PlainWorkflow", "group_size": 2},
        group_size=2,
        extra_samples=1,
        require_serializable=True,
    )
    assert spec == PACKED_WORKFLOW_IMPORT_PATH
    assert kwargs["workflow"] == packed_path

    # Act: on the rollout worker the module is importable.
    monkeypatch.syspath_prepend(str(tmp_path))
    packed = PackedAgenticWorkflow(**kwargs)
    with pytest.raises(WorkflowContractError, match="packed workflow as the inner"):
        asyncio.run(packed.arun_episode(types.SimpleNamespace(), {"prompt": 0}))

    # Assert: the nested race never started; the contract error names the fix.
    assert sys.modules[module].CALLS == []
    assert packed._resolved_workflow is None


def test_packed_workflow_group_size_must_match_n_samples():
    """Test that a packed workflow disagreeing with n_samples fails clearly."""
    # Arrange
    packed = PackedWorkflow("a.b.C", group_size=3)

    # Act / Assert: the sampler submits group_size=1 tasks, so the packed
    # workflow alone decides the group size and must agree with n_samples.
    with pytest.raises(ValueError, match="does not match gconfig.n_samples"):
        build_packed_workflow_spec(packed, group_size=4)
    with pytest.raises(ValueError, match="does not match gconfig.n_samples"):
        build_packed_workflow_spec(
            "areal.rollpacker.workflows.PackedRLVRWorkflow",
            {"reward_fn": "r", "group_size": 3},
            group_size=4,
        )
    # A matching group size is accepted and overridden with the configured one.
    spec, kwargs = build_packed_workflow_spec(
        "areal.rollpacker.workflows.PackedRLVRWorkflow",
        {"reward_fn": "r", "group_size": 4},
        group_size=4,
        extra_samples=3,
    )
    assert kwargs["group_size"] == 4
    assert kwargs["extra_samples"] == 3


def test_packed_workflow_instance_rejects_workflow_kwargs():
    """Test that kwargs for an already constructed inner workflow are refused."""
    # Arrange
    packed = PackedWorkflow("a.b.C", workflow_kwargs={"tag": "x"}, group_size=2)

    # Act / Assert
    with pytest.raises(ValueError, match="workflow_kwargs cannot be applied"):
        build_packed_workflow_spec(packed, {"tag": "y"}, group_size=2)
    # Empty kwargs keep working: the inner workflow keeps its own.
    spec, kwargs = build_packed_workflow_spec(packed, {}, group_size=2)
    assert spec == "areal.rollpacker.workflows.PackedWorkflow"
    assert kwargs["workflow_kwargs"] == {"tag": "x"}


class _AgentLikeWorkflow:
    """Agent-like workflow class (async run method, not a RolloutWorkflow)."""

    def __init__(self, tool: str = "search"):
        self.tool = tool

    async def run(self, prompt):
        return prompt


def test_agent_like_class_builds_serializable_packed_spec():
    """Test that agent-like workflow classes ship as packed spec + kwargs."""
    # Arrange
    agent = _AgentLikeWorkflow

    # Act
    spec, kwargs = build_packed_workflow_spec(
        agent,
        {"tool": "code"},
        group_size=2,
        extra_samples=1,
        require_serializable=True,
    )

    # Assert: the worker resolves the agent class and wraps it with the proxy.
    assert spec == PACKED_WORKFLOW_IMPORT_PATH
    assert (
        kwargs["workflow"]
        == "tests.rollpacker.test_trainer_integration._AgentLikeWorkflow"
    )
    assert kwargs["workflow_kwargs"] == {"tool": "code"}
    packed = PackedAgenticWorkflow(**kwargs)
    assert isinstance(packed._workflow_spec, str)


# --------------------------------------------------------------------------
# The trainer module needs the full training stack and cannot be imported
# without GPUs, so its RollPacker wiring is verified from its syntax tree.
# --------------------------------------------------------------------------


def _trainer_method(name: str) -> ast.stmt:
    source = (
        pathlib.Path(__file__).resolve().parents[2]
        / "areal"
        / "trainer"
        / "rl_trainer.py"
    )
    tree = ast.parse(source.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "PPOTrainer":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return item
    raise AssertionError(f"PPOTrainer.{name} not found")


def _attribute_calls(method: ast.AST, attr: str) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == attr
    ]


def _name_calls(method: ast.AST, name: str) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
    ]


def _first_arg_is(call: ast.Call, value: str) -> bool:
    return (
        bool(call.args)
        and isinstance(call.args[0], ast.Constant)
        and call.args[0].value == value
    )


def test_train_delegates_to_the_loop_through_rollback_on_error():
    """Test that train() wraps the training loop with the stream rollback guard."""
    # Arrange
    train = _trainer_method("train")
    loop = _trainer_method("_train_impl")

    # Assert
    doc = train.body[0]
    assert isinstance(doc, ast.Expr) and isinstance(doc.value, ast.Constant)
    assert _attribute_calls(train, "rollback_on_error"), "train() must guard the loop"
    loops = [n for n in ast.walk(train) if isinstance(n, (ast.For, ast.AsyncFor))]
    assert not loops, (
        "the step loop belongs to _train_impl so a failing step hits the guard"
    )
    assert _attribute_calls(loop, "commit_pending"), "_train_impl must commit rounds"


def test_packed_rounds_commit_only_after_advantage_computation():
    """Test that reserved rounds are committed after advantages, before updates."""
    # Arrange
    loop = _trainer_method("_train_impl")
    sample_calls = _name_calls(loop, "sample_packed_round")
    commit_calls = _attribute_calls(loop, "commit_pending")
    timing_calls = _attribute_calls(loop, "record_timing")
    staging_calls = _attribute_calls(loop, "maybe_wait_for_staging")

    # Assert
    assert sample_calls, "the packed branch must call sample_packed_round"
    for call in sample_calls:
        commit_kw = [kw for kw in call.keywords if kw.arg == "commit"]
        assert commit_kw and isinstance(commit_kw[0].value, ast.Constant)
        assert commit_kw[0].value.value is False
    assert len(commit_calls) == 1
    advantage = [
        c.lineno for c in timing_calls if _first_arg_is(c, "compute_advantage")
    ]
    update = [c.lineno for c in timing_calls if _first_arg_is(c, "train_step")]
    assert advantage and update
    assert advantage[0] < commit_calls[0].lineno < staging_calls[0].lineno <= update[0]


def test_trainer_rejects_v2_single_controller_rollout_for_rollpacker():
    """Test that the unsupported v2 controller fails fast with a clear error."""
    # Arrange
    loop = _trainer_method("_train_impl")
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(loop):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    checks = [
        call
        for call in _name_calls(loop, "isinstance")
        if len(call.args) == 2
        and isinstance(call.args[1], ast.Name)
        and call.args[1].id == "RolloutControllerV2"
    ]
    assert checks, "the packed branch must reject RolloutControllerV2"

    # Assert: each check guards a raise of ValueError mentioning rollpacker.
    for check in checks:
        node = check
        while node in parents and not isinstance(node, ast.If):
            node = parents[node]
        assert isinstance(node, ast.If)
        raises = [s for s in ast.walk(node) if isinstance(s, ast.Raise)]
        assert raises
        assert all(
            isinstance(s.exc, ast.Call)
            and isinstance(s.exc.func, ast.Name)
            and s.exc.func.id == "ValueError"
            for s in raises
        )
        assert "rollpacker" in ast.unparse(node)


def test_trainer_sizes_rollout_flow_control_on_the_engine_config_copy_only():
    """Test that packed rounds get relaxed flow control on the engine's copy."""
    # Arrange
    init = _trainer_method("_init_rollout")
    sizing = _trainer_method("_apply_rollpacker_flow_control")

    # Assert: the trainer sizes the deep working copy, never config.rollout
    # itself (stale-token masking and LoRA retention read the original).
    copies = [
        node
        for node in ast.walk(init)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "deepcopy"
        and any(isinstance(t, ast.Name) and t.id == "config" for t in node.targets)
    ]
    assert copies, "_init_rollout must work on a deep copy of config.rollout"
    eval_branches = [
        node
        for node in ast.walk(init)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "is_eval"
        and "max_head_offpolicyness" in ast.unparse(node)
    ]
    assert len(eval_branches) == 1
    calls = _attribute_calls(init, "_apply_rollpacker_flow_control")
    assert len(calls) == 1
    assert isinstance(calls[0].args[0], ast.Name) and calls[0].args[0].id == "config"
    assert not any(
        calls[0] is node for stmt in eval_branches[0].body for node in ast.walk(stmt)
    ), "evaluation rollouts must keep their own flow control"
    assert any(
        calls[0] is node for stmt in eval_branches[0].orelse for node in ast.walk(stmt)
    )

    # Without the plugin there is no stream: return before touching anything.
    guards = [
        node
        for node in ast.walk(sizing)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "stream is None"
    ]
    assert guards and any(isinstance(n, ast.Return) for n in ast.walk(guards[0]))
    apply_calls = _name_calls(sizing, "apply_rollpacker_flow_control")
    assert len(apply_calls) == 1
    keywords = {kw.arg: ast.unparse(kw.value) for kw in apply_calls[0].keywords}
    assert keywords["batch_size"] == "stream.batch_size"
    assert keywords["extra_prompts"] == "stream.extra_prompts"
    assert "data_parallel_world_size" in keywords
