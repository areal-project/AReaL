# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests between the Harbor recipes, trainer and evidence checks."""

import json
import sys
import threading
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

from examples.harbor import train
from examples.harbor.collection import filter_mixed_reward_group, watch_collection
from examples.harbor.scripts import run_experiment as runner
from examples.harbor.tbench_backend import TerminalBenchBackend

from areal.api.cli_args import (
    DatasetSourceConfig,
    TrainDatasetConfig,
    ValidDatasetConfig,
    load_expr_config,
)
from areal.dataset import RoutedDataset
from areal.infra.workflow_executor import WorkflowContractError


def test_harbor_sources_keep_upstream_mixture_sampling(tmp_path):
    """A source-only configuration routes real Harbor rows with the chosen policy."""
    first, second = tmp_path / "first", tmp_path / "second"
    runner._fixture(first, "a", "First task", "true")
    runner._fixture(first, "b", "Second task", "true")
    runner._fixture(second, "c", "Third task", "true")
    config = train.HarborTrainConfig(
        train_dataset=TrainDatasetConfig(
            sources=[
                DatasetSourceConfig(path=str(root), type="rl")
                for root in (first, second)
            ],
            scheduling_spec=None,
            mixture_sampling_policy="uniform",
        )
    )

    dataset, valid = train.prepare_datasets(config)

    assert isinstance(dataset, RoutedDataset)
    assert valid is None
    assert [row["task_id"] for row in dataset] == ["a", "c", "b", "c"]


@pytest.mark.parametrize(
    "options",
    [
        {"manifest": "tasks.jsonl"},
        {"require_tb1_split": True},
        {"valid_dataset": ValidDatasetConfig(path="held-out", type="rl")},
    ],
)
def test_harbor_sources_reject_path_only_options(options):
    """Never bypass manifest selection or split validation for a routed dataset."""
    config = train.HarborTrainConfig(
        train_dataset=TrainDatasetConfig(
            sources=[DatasetSourceConfig(path="tasks", type="rl")]
        ),
        **options,
    )

    with pytest.raises(ValueError, match=r"train_dataset\.sources cannot be combined"):
        train.prepare_datasets(config)


@pytest.mark.parametrize("mode", ["baseline", "smoke", "control"])
def test_launcher_handoff(tmp_path, monkeypatch, mode):
    args, env = runner.prepare(mode, tmp_path, None)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("AREAL_PROXY_ADMIN_KEY", "testing-only")
    fake = ModuleType("areal.trainer")
    fake.PPOTrainer = MagicMock()
    monkeypatch.setitem(sys.modules, "areal.trainer", fake)

    train.main(args)
    trainer = fake.PPOTrainer.return_value.__enter__.return_value
    trainer.train.assert_called_once()
    call = trainer.train.call_args.kwargs
    config = fake.PPOTrainer.call_args.args[0]
    assert config.total_train_steps == 1
    assert config.cluster.n_gpus_per_node == 1
    assert config.train_dataset.batch_size == 1
    assert len(fake.PPOTrainer.call_args.kwargs["train_dataset"]) == 1
    if mode == "baseline":
        assert call["workflow"] == "areal.experimental.env.harbor.HarborBackend"
        assert fake.PPOTrainer.call_args.kwargs["valid_dataset"] is None
        assert "dynamic_filter_fn" not in call
        return

    assert call["workflow"] == call["eval_workflow"] == train.TB1_BACKEND
    assert (
        config.actor.optimizer.warmup_steps == config.actor.optimizer.weight_decay == 0
    )
    assert config.actor.optimizer.lr > 0 and config.saver.freq_steps == 1
    assert config.gconfig.n_samples == 4 and config.eval_gconfig.n_samples == 2
    assert len(fake.PPOTrainer.call_args.kwargs["valid_dataset"]) == 1
    assert ("dynamic_filter_fn" in call) == (mode == "smoke")
    assert call["eval_workflow_kwargs"]["max_consecutive_unusable_groups"] == 0
    assert call["eval_workflow_kwargs"]["trials_dir"].endswith("/eval")
    assert TerminalBenchBackend(**call["workflow_kwargs"]).reward_key == "all_passed"
    config.eval_gconfig.temperature = 0.3
    assert (
        config.build_workflow_kwargs(evaluation=True)["agent_kwargs"]["temperature"]
        == 0.3
    )
    assert config.build_workflow_kwargs()["agent_kwargs"]["temperature"] == 1.0


def test_long_recipe_cannot_silently_train_on_smoke_tasks(tmp_path, monkeypatch):
    _, env = runner.prepare("smoke", tmp_path, None)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("AREAL_PROXY_ADMIN_KEY", "testing-only")
    cfg, _ = load_expr_config(
        ["--config", str(runner.CONFIGS / runner.TB1)], train.HarborTrainConfig
    )
    assert cfg.require_tb1_split and cfg.filter_mixed_rewards
    assert (
        cfg.total_train_steps,
        cfg.train_dataset.batch_size,
        cfg.gconfig.n_samples,
    ) == (25, 4, 8)
    assert (cfg.valid_dataset.batch_size, cfg.eval_gconfig.n_samples) == (10, 3)
    assert cfg.evaluator.eval_before_train and cfg.evaluator.freq_steps == 5
    assert cfg.actor.optimizer.warmup_steps == 5
    cfg.train_dataset.batch_size = 1
    with pytest.raises(ValueError, match="Wrong TB1"):
        train.prepare_datasets(cfg)
    cfg.gconfig.n_samples = 1
    with pytest.raises(ValueError, match="two samples"):
        train.prepare_datasets(cfg)


def test_mixed_groups_use_original_rewards_and_reset(tmp_path):
    kwargs = {"max_consecutive_rejections": 2, "run_key": str(tmp_path)}
    flat = {"rewards": [0, 0]}
    assert not filter_mixed_reward_group(flat, **kwargs)
    assert filter_mixed_reward_group({**flat, "original_rewards": [0, 1]}, **kwargs)
    assert not filter_mixed_reward_group(flat, **kwargs)
    with pytest.raises(WorkflowContractError, match="constant-reward"):
        filter_mixed_reward_group({"rewards": [1, 1]}, **kwargs)
    with pytest.raises(WorkflowContractError, match="finite"):
        filter_mixed_reward_group({"rewards": [0, float("nan")]}, **kwargs)


def test_watchdog_wakes_stalled_collector_and_restores_method():
    failed = threading.Event()
    errors = []

    def fail(exc):
        errors.append(exc)
        failed.set()

    def collect():
        assert failed.wait(2.0)
        raise errors[0]

    trainer = SimpleNamespace(
        actor=SimpleNamespace(prepare_batch=collect),
        rollout=SimpleNamespace(
            dispatcher=SimpleNamespace(fail=fail),
            staleness_manager=SimpleNamespace(
                get_stats=lambda: SimpleNamespace(accepted=1)
            ),
        ),
    )
    with pytest.raises(RuntimeError, match="stalled"), watch_collection(trainer, 0.05):
        trainer.actor.prepare_batch()
    assert trainer.actor.prepare_batch is collect


def test_swapping_scores_preserves_mean_but_breaks_trial_join(tmp_path):
    logs, trials = tmp_path / "logs", tmp_path / "trials"
    for split, directory in (("rollout", trials), ("eval-rollout", trials / "eval")):
        dest = logs / split / "0"
        dest.mkdir(parents=True)
        rows = []
        for i in [0, 1]:
            name = f"task-7-{i}-example-abcdef12"
            trial = directory / name
            (trial / "verifier").mkdir(parents=True)
            (trial / "verifier/reward.txt").write_text(str(i))
            grade = {"all_passed": i}
            (trial / "result.json").write_text(
                json.dumps(
                    {
                        "trial_name": name,
                        "task_name": "task",
                        "verifier_result": {"rewards": grade},
                    }
                )
            )
            rows.append(
                {
                    "reward": i,
                    "session_id": f"7:{i}-example",
                    "metadata": {
                        "harbor_trial_name": name,
                        "harbor_task_id": "task",
                        "harbor_rewards": grade,
                    },
                }
            )
        (dest / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert runner.verify_verdicts(logs, trials) == 4
    for row in rows:
        row["reward"] = 1 - row["reward"]
        row["metadata"]["harbor_rewards"]["all_passed"] = row["reward"]
    (dest / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="grade disagree"):
        runner.verify_verdicts(logs, trials)
