# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from areal.api.cli_args import InferenceEngineConfig
from areal.trainer import dpo_trainer, rl_trainer, rw_trainer, sft_trainer
from areal.trainer.dpo_trainer import DPOTrainer
from areal.trainer.rl_trainer import PPOTrainer
from areal.trainer.rw_trainer import RWTrainer
from areal.trainer.sft_trainer import SFTTrainer
from areal.trainer.validation import EvaluationSuite
from areal.utils import stats_logger as stats_logger_module
from areal.utils.stats_logger import StatsLogger


class _StopAfterFirstUpdate(Exception):
    pass


class _FakeSaver:
    def maybe_wait_for_staging(self) -> None:
        pass


class _FakeDataLoader(list):
    sampler = None


class _FakeLastStepInfo:
    def next(self):
        return SimpleNamespace(global_step=1)


class _FakeDeviceStats:
    def log(self, _message: str) -> None:
        pass


class _FakeLogprobs:
    ndim = 1

    def unsqueeze(self, _dim: int):
        return self


class _FakeRef:
    def compute_logp(self, batch):
        return [_FakeLogprobs() for _ in batch]

    def get_device_stats(self) -> _FakeDeviceStats:
        return _FakeDeviceStats()


class _CallbackEvaluator:
    def evaluate_before_train(self, evaluate_fn) -> bool:
        evaluate_fn()
        return True


class _RecordingEvaluator:
    def __init__(self):
        self.callbacks = []

    def evaluate_before_train(self, evaluate_fn) -> bool:
        self.callbacks.append(evaluate_fn)
        return False


class _FailingUpdateActor:
    def __init__(self, update_method: str, events: list[tuple]):
        self.update_method = update_method
        self.events = events

    def __getattr__(self, name: str):
        if name == self.update_method:
            return self._update
        raise AttributeError(name)

    def _update(self, _batch) -> None:
        self.events.append(("update", {}))
        raise _StopAfterFirstUpdate


class _FailingPPOActor:
    parallel_strategy = SimpleNamespace(dp_size=1)

    def __init__(self, events: list[tuple]):
        self.events = events

    def prepare_batch(self, *_args, **_kwargs):
        return [{}]

    def compute_advantages(self, _rollout_batch, **_kwargs):
        return [{}]

    def get_device_stats(self) -> _FakeDeviceStats:
        return _FakeDeviceStats()

    def ppo_update(self, _adv_batch) -> None:
        self.events.append(("update", {}))
        raise _StopAfterFirstUpdate


def _disable_timing_contexts(monkeypatch, module) -> None:
    monkeypatch.setattr(
        module.stats_tracker,
        "record_timing",
        lambda *_args, **_kwargs: nullcontext(),
    )
    monkeypatch.setattr(
        module.perf_tracer,
        "trace_scope",
        lambda *_args, **_kwargs: nullcontext(),
    )


def _record_initial_eval(events: list[tuple], *_args, **_kwargs) -> bool:
    events.append(("initial_eval", {}))
    return True


def _record_commit(events: list[tuple], **kwargs) -> None:
    events.append(("commit", kwargs))


def _build_supervised_trainer(
    trainer_cls,
    update_method: str,
    events: list[tuple],
    *,
    recovered: bool = False,
):
    trainer = trainer_cls.__new__(trainer_cls)
    trainer.config = SimpleNamespace(
        total_train_epochs=1,
        total_train_steps=None,
        memory_profiler=None,
    )
    trainer.recover_info = (
        SimpleNamespace(last_step_info=_FakeLastStepInfo()) if recovered else None
    )
    trainer.train_dataloader = _FakeDataLoader([[{}], [{}]] if recovered else [[{}]])
    trainer.saver = _FakeSaver()
    trainer.actor = _FailingUpdateActor(update_method, events)
    trainer._load_bcast_from = lambda data_generator: next(data_generator)
    trainer._evaluate_before_train = lambda: _record_initial_eval(events)
    trainer._export_and_commit_stats = lambda **kwargs: _record_commit(events, **kwargs)
    if trainer_cls is DPOTrainer:
        trainer.ref = _FakeRef()
    return trainer


def _build_ppo_trainer(events: list[tuple], *, recovered: bool = False):
    trainer = PPOTrainer.__new__(PPOTrainer)
    trainer._validation_suites = []
    trainer.mopd_execution_plan = None
    trainer.config = SimpleNamespace(
        valid_dataset=None,
        scheduler=SimpleNamespace(type="local"),
        total_train_epochs=1,
        total_train_steps=None,
        rollout=InferenceEngineConfig(agent=None, _version="v1"),
        teacher=None,
        gconfig=SimpleNamespace(
            n_samples=1,
            reward_normalization=False,
            reward_normalization_use_std=True,
            drop_incomplete_group=False,
        ),
        dynamic_bs=False,
        actor=SimpleNamespace(
            _version="v1",
            weight_update_mode="xccl",
            min_usable_group_size=None,
            resolve_min_usable_group_size=lambda _: 1,
            should_compute_prox_logp=lambda: False,
        ),
        memory_profiler=None,
    )
    trainer.recover_info = (
        SimpleNamespace(last_step_info=_FakeLastStepInfo()) if recovered else None
    )
    trainer.train_dataloader = [[{}], [{}]] if recovered else [[{}]]
    trainer.saver = _FakeSaver()
    trainer.actor = _FailingPPOActor(events)
    trainer.rollout = None
    trainer.critic = None
    trainer.ref = None
    trainer.teacher = None
    trainer.mopd_execution_plan = None
    trainer.mopd_teacher_phase = None
    trainer._should_offload_rollout = False
    trainer._should_offload_actor = False
    trainer._requires_proxy_workflow = lambda _workflow: False
    trainer._evaluate_before_train = lambda *_args, **_kwargs: _record_initial_eval(
        events
    )
    trainer._export_and_commit_stats = lambda **kwargs: _record_commit(events, **kwargs)
    return trainer


@pytest.mark.parametrize(
    ("module", "trainer_cls", "update_method"),
    [
        (sft_trainer, SFTTrainer, "train_lm"),
        (dpo_trainer, DPOTrainer, "train_dpo"),
        (rw_trainer, RWTrainer, "train_rw"),
    ],
    ids=["sft", "dpo", "rw"],
)
@pytest.mark.parametrize("recovered", [False, True], ids=["fresh", "recovered"])
def test_supervised_trainers_order_initial_eval_around_recovery(
    monkeypatch,
    module,
    trainer_cls,
    update_method: str,
    recovered: bool,
):
    """Trainer call sites should run a baseline only before a fresh update."""
    _disable_timing_contexts(monkeypatch, module)
    events: list[tuple] = []
    trainer = _build_supervised_trainer(
        trainer_cls,
        update_method,
        events,
        recovered=recovered,
    )

    with pytest.raises(_StopAfterFirstUpdate):
        trainer.train()

    if recovered:
        assert [event for event, _ in events] == ["update"]
    else:
        assert [event for event, _ in events] == ["initial_eval", "commit", "update"]
        assert events[1][1] == {
            "epoch": -1,
            "epoch_step": -1,
            "global_step": -1,
        }


@pytest.mark.parametrize("recovered", [False, True], ids=["fresh", "recovered"])
def test_ppo_trainer_orders_initial_eval_around_recovery(monkeypatch, recovered: bool):
    """PPO should record a version-zero baseline only on a fresh run."""
    _disable_timing_contexts(monkeypatch, rl_trainer)
    events: list[tuple] = []
    trainer = _build_ppo_trainer(events, recovered=recovered)

    with pytest.raises(_StopAfterFirstUpdate):
        trainer.train(workflow=object())

    if recovered:
        assert [event for event, _ in events] == ["update"]
    else:
        assert [event for event, _ in events] == ["initial_eval", "commit", "update"]
        assert events[1][1] == {
            "epoch": -1,
            "epoch_step": -1,
            "global_step": -1,
        }


@pytest.mark.parametrize("enabled", [None, False, True])
def test_ppo_trainer_only_passes_token_age_limit_when_enabled(monkeypatch, enabled):
    _disable_timing_contexts(monkeypatch, rl_trainer)
    trainer = _build_ppo_trainer([])
    assert trainer.config.rollout.mask_stale_tokens is False
    if enabled is not None:
        trainer.config.rollout.mask_stale_tokens = enabled
    trainer.config.rollout.max_head_offpolicyness = 1
    trainer.actor.ppo_update = Mock(side_effect=_StopAfterFirstUpdate)

    with pytest.raises(_StopAfterFirstUpdate):
        trainer.train(workflow=object())

    trainer.actor.ppo_update.assert_called_once_with(
        [{}], **({"max_head_offpolicyness": 1} if enabled else {})
    )


@pytest.mark.parametrize("role", ["ref", "critic", "teacher", None])
@pytest.mark.parametrize(
    ("version", "mode"), [("v1", "awex"), ("v1", "disk"), ("v2", "awex")]
)
def test_ppo_train_colocated_auxiliary_scoring_releases_rollout_first(
    monkeypatch, role, version, mode
):
    """Auxiliary scoring must not overlap rollout memory or load the actor early."""
    _disable_timing_contexts(monkeypatch, rl_trainer)
    trainer = _build_ppo_trainer([])
    trainer.config.actor._version = version
    trainer.config.actor.weight_update_mode = mode
    trainer.config.rollout._version = version
    awex_colocate = version == "v1" and mode == "awex"
    trainer._should_offload_rollout = not awex_colocate
    trainer._should_offload_actor = not awex_colocate
    trainer.rollout = Mock()
    released = set()
    memory_tags = {"kv_cache", "weights", "cuda_graph"}

    def release_rollout(*, tags=None):
        trainer.rollout.pause.assert_called_once()
        pause = (
            trainer.rollout.pause_generation_sync
            if awex_colocate
            else trainer.rollout.pause_generation
        )
        pause.assert_called_once()
        released.update(memory_tags if tags is None else tags)

    trainer.rollout.offload.side_effect = release_rollout
    trainer.actor.onload = Mock()
    auxiliary = Mock(parallel_strategy=SimpleNamespace(dp_size=1))

    def check_auxiliary_memory():
        assert released == memory_tags, "rollout memory is still resident"
        trainer.actor.onload.assert_not_called()

    def score(batch):
        check_auxiliary_memory()
        return [object() for _ in batch]

    auxiliary.onload.side_effect = check_auxiliary_memory
    auxiliary.compute_logp.side_effect = score
    auxiliary.compute_values.side_effect = score
    if role is not None:
        setattr(trainer, role, auxiliary)
        setattr(trainer, f"_should_offload_{role}", True)
    if role == "teacher":
        trainer.config.teacher = SimpleNamespace(
            engine_type="train", rl_loss_weight=1.0, distill_loss_weight=1.0
        )

    def check_actor_memory():
        assert released == memory_tags
        if role is not None:
            scorer = (
                auxiliary.compute_values if role == "critic" else auxiliary.compute_logp
            )
            scorer.assert_called_once()
            if role != "critic":
                auxiliary.offload.assert_called_once()

    trainer.actor.onload.side_effect = check_actor_memory

    with pytest.raises(_StopAfterFirstUpdate):
        trainer.train(workflow=object())

    trainer.actor.onload.assert_called_once()
    assert trainer.rollout.offload.call_count == (3 if awex_colocate else 1)


@pytest.mark.parametrize("role", ["ref", "teacher", "critic"])
def test_ppo_train_auxiliary_models_use_live_routes_and_preserve_actor_batch(
    monkeypatch, role
):
    """Auxiliary scoring/updates exclude actor routing without cloning tensors."""
    _disable_timing_contexts(monkeypatch, rl_trainer)
    trainer = _build_ppo_trainer([])
    routed = torch.ones(1, 3, 2, 2, dtype=torch.int32)
    valid = torch.tensor([True])
    tokens = torch.ones(1, 3, dtype=torch.long)
    rollout = [
        {"input_ids": tokens, "routed_experts": routed, "r3_routing_valid": valid}
    ]
    trainer.actor.prepare_batch = lambda *args, **kwargs: rollout
    trainer.actor.compute_advantages = lambda batch: batch
    trainer.config.actor.should_compute_prox_logp = lambda: True
    actor_calls = []

    def actor_batch(batch):
        assert batch[0]["routed_experts"] is routed
        assert batch[0]["r3_routing_valid"] is valid
        assert batch[0]["input_ids"] is tokens

    def actor_score(batch):
        actor_batch(batch)
        actor_calls.append("score")
        return [torch.zeros(1, 3)]

    def actor_update(batch):
        actor_batch(batch)
        actor_calls.append("update")
        if role != "critic":
            raise _StopAfterFirstUpdate

    trainer.actor.compute_logp = actor_score
    trainer.actor.ppo_update = actor_update
    trainer.actor.step_lr_scheduler = Mock()
    auxiliary = Mock(parallel_strategy=SimpleNamespace(dp_size=1))
    setattr(trainer, role, auxiliary)
    setattr(trainer, f"_should_offload_{role}", False)

    def auxiliary_batch(batch):
        assert batch[0] is not rollout[0]
        assert "routed_experts" not in batch[0]
        assert "r3_routing_valid" not in batch[0]
        assert batch[0]["input_ids"] is tokens

    def score(batch):
        auxiliary_batch(batch)
        # Mutating the view must not affect the actor's trajectory dictionary.
        batch[0].pop("input_ids")
        return [torch.zeros(1, 3)]

    auxiliary.compute_logp.side_effect = score
    auxiliary.compute_values.side_effect = score
    if role == "teacher":
        trainer.config.teacher = SimpleNamespace(
            engine_type="train", rl_loss_weight=1.0, distill_loss_weight=1.0
        )
    if role == "critic":

        def critic_update(batch):
            auxiliary_batch(batch)
            raise _StopAfterFirstUpdate

        auxiliary.ppo_update.side_effect = critic_update

    with pytest.raises(_StopAfterFirstUpdate):
        trainer.train(workflow=object())

    assert actor_calls == ["score", "update"]
    actor_batch(rollout)
    if role == "critic":
        auxiliary.compute_values.assert_called_once()
        auxiliary.ppo_update.assert_called_once()
    else:
        auxiliary.compute_logp.assert_called_once()


@pytest.mark.parametrize(
    ("requires_rl", "explicit_minimum", "expected"),
    [(False, None, 1), (False, 3, 3), (True, None, 2)],
)
@pytest.mark.parametrize("version", ["v1", "v2"])
def test_rollout_minimum_uses_only_active_rl_estimator(
    monkeypatch, requires_rl, explicit_minimum, expected, version
):
    from areal.api.cli_args import NormConfig, PPOActorConfig

    _disable_timing_contexts(monkeypatch, rl_trainer)
    trainer = _build_ppo_trainer([])
    trainer.config.actor = PPOActorConfig(
        reward_norm=NormConfig(mean_level="group", std_level="group", group_size=4),
        min_usable_group_size=explicit_minimum,
    )
    trainer.config.gconfig.n_samples = 4
    trainer.config.rollout._version = version
    trainer.mopd_execution_plan = SimpleNamespace(requires_rl=requires_rl)

    def prepare_batch(*args, **kwargs):
        assert kwargs["min_usable_group_size"] == expected
        assert ("reward_normalization_use_std" in kwargs) == (version == "v1")
        raise _StopAfterFirstUpdate

    trainer.actor.prepare_batch = prepare_batch
    with pytest.raises(_StopAfterFirstUpdate):
        trainer.train(workflow=object())


def test_v2_mean_only_rollout_normalization_fails_before_sampling():
    trainer = _build_ppo_trainer([])
    trainer.config.rollout._version = "v2"
    trainer.config.gconfig.reward_normalization = True
    trainer.config.gconfig.reward_normalization_use_std = False
    trainer.actor.prepare_batch = Mock()

    with pytest.raises(ValueError, match="requires a v1 rollout backend"):
        trainer.train(workflow=object())

    trainer.actor.prepare_batch.assert_not_called()


def test_ppo_initial_eval_offloads_rollout_when_evaluation_fails(monkeypatch):
    """A failed colocated baseline must still restore the offloaded state."""
    _disable_timing_contexts(monkeypatch, rl_trainer)
    events: list[str] = []
    trainer = PPOTrainer.__new__(PPOTrainer)
    trainer.eval_rollout = object()
    trainer._validation_suites = [EvaluationSuite(None, [], 1, workflow=object())]
    trainer.evaluator = _CallbackEvaluator()
    trainer._should_offload_rollout = True
    trainer._onload_rollout = lambda *, is_eval: events.append(f"onload:{is_eval}")
    trainer._offload_rollout = lambda *, is_eval: events.append(f"offload:{is_eval}")

    def fail_evaluation(**_kwargs):
        events.append("evaluate")
        raise RuntimeError("evaluation failed")

    trainer._evaluate_fn = fail_evaluation

    with pytest.raises(RuntimeError, match="evaluation failed"):
        trainer._evaluate_before_train()

    assert events == ["onload:True", "evaluate", "offload:True"]


def test_ppo_consumes_initial_eval_without_complete_evaluation_inputs():
    """PPO should consume the baseline when no evaluation workflow is provided."""
    evaluator = _RecordingEvaluator()
    trainer = PPOTrainer.__new__(PPOTrainer)
    trainer.eval_rollout = object()
    trainer._validation_suites = [EvaluationSuite(None, [], 1)]
    trainer.evaluator = evaluator

    ran = trainer._evaluate_before_train()

    assert ran is False
    assert evaluator.callbacks == [None]


def test_initial_eval_stats_use_step_zero_before_first_update(monkeypatch):
    """Baseline and first-update metrics should occupy distinct log steps."""
    stats_logger = StatsLogger.__new__(StatsLogger)
    stats_logger.ft_spec = SimpleNamespace(
        total_train_epochs=1,
        steps_per_epoch=1,
        total_train_steps=1,
    )
    stats_logger._last_commit_step = -1
    stats_logger._trackio_enabled = False
    stats_logger.summary_writer = None
    stats_logger.print_stats = lambda _stats: None
    logged_steps: list[int] = []

    monkeypatch.setattr(stats_logger_module.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(
        stats_logger_module.wandb,
        "log",
        lambda _data, *, step, commit=None: logged_steps.append(step),
    )
    monkeypatch.setattr(
        stats_logger_module.swanlab,
        "log",
        lambda _data, *, step: None,
    )

    stats_logger.commit(
        epoch=-1,
        step=-1,
        global_step=-1,
        data={"eval/reward": 0.5},
    )
    stats_logger.commit(
        epoch=0,
        step=0,
        global_step=0,
        data={"train/loss": 0.1},
    )

    assert logged_steps == [0, 1]
    assert stats_logger.state_dict() == {"last_commit_step": 1}


@pytest.mark.parametrize("training_fails", [False, True])
def test_workflow_scope_failure_preserves_primary_error_and_flushes_trace(
    monkeypatch, training_fails
):
    from contextlib import ExitStack

    trainer = object.__new__(PPOTrainer)
    trainer._workflow_scopes = ExitStack()
    release = Mock(side_effect=OSError("scope cleanup failed"))
    trainer._workflow_scopes.callback(release)
    save_trace = Mock()
    monkeypatch.setattr(rl_trainer.perf_tracer, "save", save_trace)

    expected = ValueError if training_fails else OSError
    message = "training failed" if training_fails else "scope cleanup failed"
    with pytest.raises(expected, match=message), trainer:
        if training_fails:
            raise ValueError(message)
    release.assert_called_once_with()
    save_trace.assert_called_once_with(force=True)


@pytest.mark.parametrize(
    "version,scheduler,enabled",
    [("v1", "ray", True), ("v2", "ray", False), ("v1", "local", False)],
)
def test_training_scopes_match_rollout_backend(
    tmp_path, monkeypatch, version, scheduler, enabled
):
    from contextlib import ExitStack
    from pathlib import Path

    from examples.swe.arena_agent import ArenaStreamAgentWorkflow

    trainer = _build_ppo_trainer([])
    trainer.config.rollout._version = version
    trainer._validation_suites = [EvaluationSuite(None, [], 1)]
    trainer.config.scheduler.type = scheduler
    trainer.config.cluster = SimpleNamespace(fileroot=str(tmp_path))
    trainer._workflow_scopes = ExitStack()
    captured = []

    class Captured(Exception):
        pass

    def capture(workflow, kwargs):
        captured.append(kwargs)
        if len(captured) == 2:
            raise Captured
        return kwargs

    monkeypatch.setattr(trainer, "_maybe_inject_r3_workflow_kwargs", capture)
    try:
        with pytest.raises(Captured):
            trainer.train(
                workflow=ArenaStreamAgentWorkflow,
                eval_workflow="examples.swe.arena_agent.ArenaStreamAgentWorkflow",
                workflow_kwargs={"timeout": 1},
                eval_workflow_kwargs={"timeout": 2},
            )
        for i, kw in enumerate(captured, 1):
            assert kw["timeout"] == i
            assert ("recovery_directory" in kw) == enabled
            if enabled:
                assert Path(kw["recovery_directory"]).is_dir()
    finally:
        trainer._workflow_scopes.close()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "template,defaults,overrides,samples,error",
    [
        (
            "hf",
            {"temperature": 0.5, "max_tokens": 16},
            {"temperature": 0.0},
            None,
            None,
        ),
        ("hf", {"seed": 0}, {}, 4, "seed"),
        ("hf", {"seed": 42}, {}, None, "seed"),
        ("hf", {"seed": 42}, {}, 1, None),
        ("hf", {}, {"stop": ["end"]}, None, None),
        ("concat", {}, {"stop": ["end"]}, None, "stop.*concat"),
        ("concat", {"stop": ["end"]}, {}, None, "stop.*concat"),
        ("concat", {"stop": ["end"]}, {"stop": []}, None, None),
    ],
)
def test_proxy_suite_workflow_resolution_and_sampling(
    template, defaults, overrides, samples, error
):
    """Each suite validates the settings of its effective workflow before training."""
    from areal.api.cli_args import (
        AgentConfig,
        DatasetSourceConfig,
        ValidationSuiteConfig,
    )

    trainer = _build_ppo_trainer([])
    workflow = "areal.workflow.openai.math_agent.MathAgent"
    trainer.config.rollout.agent = AgentConfig(
        agent_cls_path=workflow, chat_template_type=template
    )
    trainer.config.rollout.deterministic_sampling = True
    trainer.config.eval_gconfig = SimpleNamespace(n_samples=4, seed=None)
    suites = {
        "math": ValidationSuiteConfig(
            sources=[
                DatasetSourceConfig(path="gsm8k", type="rl"),
                DatasetSourceConfig(path="aime", type="rl"),
            ],
            n_samples=samples,
            **overrides,
        ),
        "other": ValidationSuiteConfig(
            path="other", workflow="second.Agent", top_p=0.8
        ),
    }
    trainer._validation_suites = [
        EvaluationSuite(
            name, [], cfg.n_samples or trainer.config.eval_gconfig.n_samples, cfg
        )
        for name, cfg in suites.items()
    ]
    trainer._requires_proxy_workflow = lambda wf: isinstance(wf, str)
    trainer._ensure_proxy_started = Mock()
    expected = (
        pytest.raises(ValueError, match=f"math.*{error}")
        if error
        else pytest.raises(_StopAfterFirstUpdate)
    )
    with expected:
        trainer.train(
            workflow=object(), eval_workflow=workflow, eval_workflow_kwargs=defaults
        )
    if error:
        trainer._ensure_proxy_started.assert_not_called()
    else:
        assert {s.name: (s.workflow, s.kwargs) for s in trainer._validation_suites} == {
            "math": (workflow, defaults | overrides),
            "other": ("second.Agent", {"top_p": 0.8}),
        }


@pytest.mark.parametrize(
    "seed,samples,overrides,error",
    [
        (42, 1, {}, None),
        (42, 4, {}, "seed"),
        (None, 4, {}, None),
        (None, 4, {"temperature": 0.0}, "workflow class or import path"),
    ],
)
def test_spmd_suite_reuses_native_workflow_sampling(
    monkeypatch, seed, samples, overrides, error
):
    """An existing workflow keeps its own generation settings when a suite changes k."""
    from areal.api.cli_args import GenerationHyperparameters, ValidationSuiteConfig
    from areal.workflow.rlvr import RLVRWorkflow

    monkeypatch.setenv("AREAL_SPMD_MODE", "1")
    trainer = _build_ppo_trainer([])
    trainer.config.rollout.deterministic_sampling = True
    trainer.config.eval_gconfig = GenerationHyperparameters(n_samples=1, seed=seed)
    config = ValidationSuiteConfig(path="gsm8k", n_samples=samples, **overrides)
    trainer._validation_suites = [EvaluationSuite("math", [], samples, config)]
    workflow = RLVRWorkflow(
        reward_fn=lambda *args: 1.0,
        gconfig=trainer.config.eval_gconfig,
        tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=1),
    )
    expected = (
        pytest.raises(ValueError, match=f"math.*{error}")
        if error
        else pytest.raises(_StopAfterFirstUpdate)
    )
    with expected:
        trainer.train(workflow=workflow, eval_workflow=workflow)
    if not error:
        (suite,) = trainer._validation_suites
        assert suite.workflow is workflow and suite.kwargs == {}
