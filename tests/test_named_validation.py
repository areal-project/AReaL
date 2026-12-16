# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError

from tests.test_grouped_rollout_workflow import _ListWorkflow
from tests.test_workflow_executor_filtering import _executor, _TrajectoryWorkflow

from areal.api import ModelResponse
from areal.api.cli_args import (
    GenerationHyperparameters,
    GRPOConfig,
    InferenceEngineConfig,
    PPOConfig,
    ValidationSuiteConfig,
    ValidDatasetConfig,
    save_config,
    to_structured_cfg,
)
from areal.experimental.openai.types import InteractionWithTokenLogpReward
from areal.infra.data_service.rdataset import RDataset
from areal.infra.remote_inf_engine import GroupedRolloutWorkflow
from areal.infra.workflow_executor import _RolloutTaskInput
from areal.trainer.rl_trainer import PPOTrainer
from areal.trainer.validation import (
    ValidationTotals,
    suite_workflow_kwargs,
    validate_shared_data_service,
)
from areal.utils import stats_tracker
from areal.utils.data import RolloutGroup


def _parse_config(*, valid_dataset):
    raw = OmegaConf.load(Path(__file__).parents[1] / "examples/math/gsm8k_grpo.yaml")
    raw.valid_dataset = valid_dataset
    return OmegaConf.to_object(to_structured_cfg(raw, GRPOConfig))


def test_valid_dataset_supports_single_and_named_benchmarks(tmp_path):
    """Single and named validation datasets share the same dataset fields."""
    dataset = dict(
        path="math",
        type="rl",
        split="validation",
        batch_size=16,
        pin_memory=True,
        num_workers=2,
        max_length=256,
        scheduling_spec=None,
        dataset_kwargs={"subset": "algebra"},
    )
    single = _parse_config(valid_dataset=dataset)
    assert single.valid_dataset == ValidDatasetConfig(**dataset)

    aime = dict(path="aime", type="rl", temperature=0, n_samples=4)
    config = _parse_config(
        valid_dataset={
            "math": dataset,
            "aime": dict(aime, batch_size="${valid_dataset.math.batch_size}"),
        }
    )
    assert config.valid_dataset["math"] == ValidationSuiteConfig(**dataset)
    assert config.valid_dataset["aime"] == ValidationSuiteConfig(**aime, batch_size=16)
    save_config(config, tmp_path)
    saved = OmegaConf.load(tmp_path / "config.yaml")
    assert saved.valid_dataset.math.split == "validation"
    assert (
        OmegaConf.to_object(to_structured_cfg(saved, GRPOConfig)).valid_dataset
        == config.valid_dataset
    )


def test_python_valid_dataset_accepts_dataset_configs_and_mappings():
    """Python callers can reuse an existing dataset config under a benchmark name."""
    dataset = {"path": "math", "type": "rl", "batch_size": 16}
    single = PPOConfig(valid_dataset=dataset)
    assert single.valid_dataset == ValidDatasetConfig(**dataset)
    named = PPOConfig(valid_dataset={"math": single.valid_dataset, "other": dataset})
    assert (
        named.valid_dataset["math"]
        == named.valid_dataset["other"]
        == ValidationSuiteConfig(**dataset)
    )


def test_named_valid_dataset_keeps_mixtures():
    """A mixture of sources is one benchmark with its own loader options."""
    entry = {"sources": [{"path": "math", "type": "rl"}], "split": "validation"}
    config = _parse_config(valid_dataset={"mix": entry})
    mix = config.valid_dataset["mix"]
    assert mix.sources[0].path == "math" and mix.type is None
    assert mix.split == "validation"


def test_named_valid_dataset_rejects_invalid_entries():
    """Unknown options and ambiguous or missing dataset sources fail before loading."""
    with pytest.raises(ValueError, match="valid_dataset"):
        PPOConfig(valid_dataset=[{"path": "math"}])
    with pytest.raises(ConfigKeyError):
        _parse_config(valid_dataset={"math": {"path": "math", "batch_sze": 8}})
    with pytest.raises(ConfigKeyError):
        _parse_config(valid_dataset={"path": "a", "math": {"path": "b"}})
    with pytest.raises(ValueError, match="path or sources"):
        _parse_config(valid_dataset={"math": {"n_samples": 4}})
    with pytest.raises(ValueError, match="cannot be combined"):
        _parse_config(
            valid_dataset={
                "math": {"path": "a", "sources": [{"path": "b", "type": "rl"}]}
            }
        )


@pytest.mark.parametrize("name,k", [("two/parts", 1), ("", 1), ("math", 0)])
def test_invalid_suite_config_rejected(name, k):
    """Invalid counts and names cannot silently merge metric namespaces."""
    with pytest.raises(ValueError, match="validation suite"):
        PPOConfig(valid_dataset={name: {"path": "data", "n_samples": k}})


def test_independent_workflow_does_not_inherit_default_eval_seed():
    config = PPOConfig(
        rollout=InferenceEngineConfig(deterministic_sampling=True),
        eval_gconfig=GenerationHyperparameters(n_samples=1, seed=42),
        valid_dataset={
            "math": dict(path="math", type="rl", workflow="other.Agent", n_samples=4)
        },
    )
    suite = config.valid_dataset["math"]
    defaults = {"gconfig": config.eval_gconfig}
    assert suite_workflow_kwargs("math", suite, suite.workflow, defaults) == {}


def test_suite_sampling_overrides_preserve_workflow_defaults():
    """The same suite controls native generation and both proxy clients."""
    from areal.workflow.anthropic.math_agent import MathAgent as AnthropicAgent
    from areal.workflow.openai.math_agent import MathAgent as OpenAIAgent

    opts = dict(temperature=0, top_p=0.8, top_k=5, max_new_tokens=64, stop=["end"])
    suite = ValidationSuiteConfig(path="aime", **opts)
    config = GenerationHyperparameters(temperature=0.7)
    native = suite_workflow_kwargs(
        "math", suite, "rlvr.Workflow", {"gconfig": config, "tokenizer": "tok"}
    )
    assert native == {"gconfig": config.new(greedy=True, **opts), "tokenizer": "tok"}
    assert not config.greedy and config.temperature == 0.7

    defaults = {"temperature": 0.7, "max_tokens": 256, "extra_body": {"user": "test"}}
    original = deepcopy(defaults)
    for agent, limit_key, stop_key in (
        (OpenAIAgent, "max_completion_tokens", "stop"),
        (AnthropicAgent, "max_tokens", "stop_sequences"),
    ):
        kwargs = suite_workflow_kwargs("math", suite, agent, defaults)
        assert agent(**kwargs).kwargs == {
            "temperature": 0,
            "top_p": 0.8,
            limit_key: 64,
            stop_key: ["end"],
            "extra_body": {"user": "test", "top_k": 5},
        }
        assert defaults == original


@pytest.mark.parametrize("enabled", [False, True])
def test_passrate_requires_exact_success_reward(enabled):
    """Only reward 1 is a pass, including when rewards can exceed one."""
    totals = ValidationTotals(2, log_passrate=enabled)
    totals.add([{"eval_scores": [0.5, 1.5]}, {"eval_scores": [0, 1]}])
    assert totals.metrics().get("pass@2") == (0.5 if enabled else None)


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.setenv("AREAL_SPMD_MODE", "0")
    monkeypatch.setattr(stats_tracker, "TRACKERS", {})
    trainer = PPOTrainer.__new__(PPOTrainer)
    trainer.config = PPOConfig()
    trainer.tokenizer = trainer.processor = None
    trainer.actor = Mock()
    trainer.actor.is_data_parallel_head.return_value = True
    return trainer


@pytest.mark.parametrize(
    "world_size,options,error",
    [
        (4, {"batch_size": 4}, "dataset_config.type"),
        (4, {"type": "rl"}, "must be divisible"),
        (4, {"type": "rl", "batch_size": 1}, "must be divisible"),
        (4, {"type": "rl", "batch_size": 2}, "must be divisible"),
        (2, {"type": "rl", "batch_size": 2}, None),
        (2, {"type": "rl", "batch_size": 4}, None),
    ],
)
def test_suite_loader_sharding(tmp_path, trainer, world_size, options, error):
    """Valid batches cover the selected split once, including an uneven last batch."""
    from datasets import Dataset, DatasetDict

    DatasetDict(
        test=Dataset.from_dict({"answer": [-1]}),
        validation=Dataset.from_dict({"answer": [0, 1, 2]}),
    ).save_to_disk(tmp_path)
    suite = ValidationSuiteConfig(
        path=str(tmp_path), split="validation", scheduling_spec=None, **options
    )
    trainer.actor.data_parallel_world_size = world_size
    if error:
        trainer.actor.data_parallel_rank = 0
        with pytest.raises(ValueError, match=error):
            trainer._create_suite_dataloader(suite, 0)
        return

    answers = []
    for rank in range(world_size):
        trainer.actor.data_parallel_rank = rank
        loader = trainer._create_suite_dataloader(suite, 0)
        assert loader.batch_size == options["batch_size"] // world_size
        answers.extend(item["answer"] for batch in loader for item in batch)
    assert sorted(answers) == [0, 1, 2]


@pytest.mark.parametrize(
    "overrides,field",
    [
        ({"setup_timeout": 600}, "setup_timeout"),
        ({"num_dataset_workers": 2}, "num_dataset_workers"),
        ({"num_workers": 4}, "num_workers"),
        ({"scheduling_spec": {"cpu": 8}}, "scheduling_spec"),
    ],
)
@pytest.mark.parametrize("remote_train", [True, False])
def test_remote_datasets_require_consistent_service_settings(
    monkeypatch, remote_train, overrides, field
):
    """The training dataset or first remote suite determines the shared service."""
    monkeypatch.setenv("AREAL_SPMD_MODE", "0")
    suites = {"local": dict(path="a", scheduling_spec=None, setup_timeout=900)}
    if not remote_train:
        suites["first"] = dict(path="c")
    suites["math"] = dict(path="b", **overrides)
    config = PPOConfig(valid_dataset=suites)
    dataset = RDataset(path="train") if remote_train else []
    owner = "train_dataset" if remote_train else "first"
    with pytest.raises(ValueError, match=f"math.*{owner}.*{field}"):
        PPOTrainer(config, train_dataset=dataset)


def test_remote_suites_share_controller_and_release_all_sources(monkeypatch, trainer):
    factory = Mock()
    controller = factory.return_value
    controller.register_dataset.side_effect = lambda dataset_id, **kwargs: dict(
        dataset_id=dataset_id, api_key=dataset_id, total_samples=1
    )
    monkeypatch.setattr("areal.trainer.rl_trainer.DataController", factory)
    trainer.scheduler = Mock()
    trainer.data_controller = None
    trainer._suite_rdatasets = {}
    trainer.actor.data_parallel_rank = 0
    trainer.actor.data_parallel_world_size = 1
    trainer.config = PPOConfig(
        valid_dataset={
            "mix": {"sources": [dict(path=p, type="rl") for p in ("a", "b")]},
            "other": dict(path="c", type="rl", batch_size=4),
        }
    )
    validate_shared_data_service(trainer.config.valid_dataset, remote_train=None)
    for index, suite in enumerate(trainer.config.valid_dataset.values()):
        trainer._create_suite_dataloader(suite, index)

    controller.initialize.assert_called_once()
    calls = controller.register_dataset.call_args_list
    assert [c.kwargs["dataset_path"] for c in calls] == ["a", "b", "c"]
    ids = [c.kwargs["dataset_id"] for c in calls]
    assert len(set(ids)) == 3
    trainer.close()
    assert [c.args[0] for c in controller.unregister_dataset.call_args_list] == ids
    controller.destroy.assert_called_once()


@pytest.mark.parametrize(
    "rows,refs,rewards",
    [
        ((2, 2), (None, 1.0), [1.0, 0.0, 0.0, 0.0]),
        ((2, 1), (1.0, 0.0), None),
    ],
)
def test_multiturn_scores_prefer_rollout_reference_then_terminal_row(
    rows, refs, rewards
):
    result = {"rollout_group": RolloutGroup(rows, refs)}
    if rewards is not None:
        result["rewards"] = torch.tensor(rewards)
    totals = ValidationTotals(2, log_passrate=True)
    totals.add([result])
    assert totals.metrics() == {
        "prompt_count": 1,
        "sample_count": 2,
        "incomplete_prompt_count": 0,
        "mean_reward": 0.5,
        "pass@2": 1.0,
    }

    partial = {
        "rollout_group": RolloutGroup((1, 1)),
        "rewards": torch.tensor([1.0, torch.nan]),
    }
    totals.add([None, {"interactions": []}, partial])
    assert totals.metrics() == {
        "prompt_count": 4,
        "sample_count": 3,
        "incomplete_prompt_count": 3,
        "mean_reward": 2 / 3,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("second_reward", [None, 0.0])
async def test_grouped_evaluation_distinguishes_missing_scores_from_zero(
    monkeypatch, tensor, second_reward
):
    """Both export formats count only the terminal turn of a multi-turn answer."""
    monkeypatch.setattr(stats_tracker, "TRACKERS", {})
    response = ModelResponse([1], [2], [-0.1], [0]) if tensor else None

    def turn(score):
        return InteractionWithTokenLogpReward(model_response=response, reward=score)

    workflow = _ListWorkflow(
        [{"start": turn(0.0), "end": turn(1.0)}, {"other": turn(second_reward)}]
    )
    executor, _ = _executor()
    task = _RolloutTaskInput(
        task_id=1,
        data={},
        is_eval=True,
        eval_suite="math",
        workflow=GroupedRolloutWorkflow(workflow, 2, executor.logger),
    )
    result = await executor._create_workflow_task(task)()
    totals = ValidationTotals(2, log_passrate=True)
    totals.add([result.trajectory])
    metrics = totals.metrics()
    missing = second_reward is None
    assert metrics["prompt_count"] == 1
    assert metrics["sample_count"] == (1 if missing else 2)
    assert metrics["incomplete_prompt_count"] == int(missing)
    assert metrics["mean_reward"] == (1.0 if missing else 0.5)
    assert metrics.get("pass@2") == (None if missing else 1.0)


@pytest.mark.asyncio
async def test_named_evaluation_tracks_tensor_fields_and_scores_per_suite():
    """Suites can use different tensors and report scores separately from row rewards."""
    executor, _ = _executor()
    executor.config.check_trajectory_format = True
    totals = {name: ValidationTotals(1, log_passrate=True) for name in ("math", "qa")}
    turns = torch.zeros(1, 2)
    episodes = [
        ("math", {"turn_ids": turns, "eval_scores": [None]}),
        ("qa", {"eval_scores": [1.0]}),
        ("math", {"turn_ids": turns}),
    ]
    for i, (name, extra) in enumerate(episodes):
        trajectory = {
            "input_ids": torch.ones((1, 2)),
            "attention_mask": torch.ones((1, 2)),
            "rewards": torch.tensor([0.0]),
            **extra,
        }
        task = _RolloutTaskInput(
            task_id=i,
            data={},
            workflow=_TrajectoryWorkflow(trajectory),
            is_eval=True,
            eval_suite=name,
        )
        result = await executor._create_workflow_task(task)()
        assert result is not None
        totals[name].add([result.trajectory])

    assert totals["math"].metrics() == {
        "prompt_count": 2,
        "sample_count": 1,
        "incomplete_prompt_count": 1,
        "mean_reward": 0.0,
    }
    assert totals["qa"].metrics()["pass@1"] == 1.0


def test_suites_submit_separate_groups_and_export_step_metrics(trainer):
    """Named datasets support different group sizes and a short last batch."""
    trainer.config.log_passrate = True
    trainer.config.valid_dataset = {
        "math": ValidationSuiteConfig(path="math", n_samples=1),
        "aime": ValidationSuiteConfig(
            path="aime", input_key="question", label_key="gold"
        ),
    }
    trainer.config.eval_gconfig.n_samples = 2
    trainer.valid_dataloader = None
    row = {"question": "1+1", "gold": "2"}
    trainer._suite_loaders = {"math": [[{}, {}], [{}]], "aime": [[row]]}
    trainer._suite_workflows = {
        "math": ("math_wf", {"temperature": 0}),
        "aime": ("aime_wf", {"temperature": 0.7}),
    }
    trainer.eval_rollout = Mock()
    batches = [[{"eval_scores": [s]} for s in (0, 1, 1)], [{"eval_scores": [0, 1]}]]
    trainer.eval_rollout.wait.side_effect = batches
    trainer._evaluate_fn(None, None)

    calls = trainer.eval_rollout.submit.call_args_list
    assert [
        (c.args[1], c.args[2], c.kwargs["group_size"], c.kwargs["eval_suite"])
        for c in calls
    ] == [("math_wf", {"temperature": 0}, 1, "math")] * 3 + [
        ("aime_wf", {"temperature": 0.7}, 2, "aime")
    ]
    assert calls[-1].args[0]["messages"] == [{"role": "user", "content": "1+1"}]
    assert calls[-1].args[0]["answer"] == "2"
    assert "messages" not in row
    assert trainer.actor.clear_batches.call_count == len(batches)
    metrics = stats_tracker.export_all(reduce_group=None)
    for name, prompts, samples, mean, k, passed in [
        ("math", 3, 3, 2 / 3, 1, 2 / 3),
        ("aime", 1, 2, 0.5, 2, 1.0),
    ]:
        prefix = f"eval/{name}/"
        assert metrics[prefix + "prompt_count"] == prompts
        assert metrics[prefix + "sample_count"] == samples
        assert metrics[prefix + "incomplete_prompt_count"] == 0
        assert metrics[prefix + "mean_reward"] == pytest.approx(mean)
        assert metrics[prefix + f"pass@{k}"] == pytest.approx(passed)
