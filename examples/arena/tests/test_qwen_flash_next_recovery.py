# SPDX-License-Identifier: Apache-2.0
"""Check required recovery at the recipe's actual training boundary."""

from types import SimpleNamespace

import pytest

from examples.arena import train_arena_rl as train_swe_rl
from examples.arena.qwen38_flash_next import train_rl
from examples.arena.utils import SWEPPOConfig

import areal
from areal.api import cli_args
from areal.engine import sglang_remote


@pytest.mark.parametrize(
    ("profile", "require_recover", "checkpoint_loaded", "should_fail"),
    [
        ("swe", None, False, False),
        ("swe", "0", False, False),
        ("swe", "1", False, True),
        ("swe", "1", True, False),
        ("swe-eval", "1", False, False),
    ],
)
def test_recipe_required_recovery_checks_loaded_state_before_training(
    monkeypatch, tmp_path, profile, require_recover, checkpoint_loaded, should_fail
):
    # Dataset replacement is covered separately; this test stops at training.
    monkeypatch.setattr(
        train_rl,
        "prepare_arena_training_dataset",
        lambda dataset, streams, config: dataset,
    )
    events = []
    recovered_state = (
        SimpleNamespace(last_step_info=SimpleNamespace(global_step=5))
        if checkpoint_loaded
        else None
    )
    config = SWEPPOConfig(
        experiment_name="arena-recovery-test",
        trial_name="trial",
        actor=cli_args.PPOActorConfig(optimizer=cli_args.OptimizerConfig(lr=1e-5)),
        should_accept_fn="filter",
        should_accept_kwargs={"min_accuracy": 0.4, "max_accuracy": 0.8},
    )
    config.econfig.dataset_source = "arena"
    config.train_dataset.batch_size = 1
    config.recover.mode = "auto"

    class Trainer:
        def __init__(self, config, **kwargs):
            self.recover_info = recovered_state
            events.append("initialized")

        def __enter__(self):
            events.append("entered")
            return self

        def __exit__(self, *args):
            events.append("closed")
            return False

        def train(self, **kwargs):
            assert kwargs["dynamic_filter_kwargs"] == config.should_accept_kwargs
            events.append("trained")

    class RemoteEngine:
        @classmethod
        def as_controller(cls, *args, **kwargs):
            return cls()

    original_factory = vars(RemoteEngine)["as_controller"]
    monkeypatch.setitem(areal.__dict__, "PPOTrainer", Trainer)
    monkeypatch.setattr(cli_args, "load_expr_config", lambda *args: (config, None))
    monkeypatch.setattr(sglang_remote, "RemoteSGLangEngine", RemoteEngine)
    monkeypatch.setattr(
        train_swe_rl,
        "get_arena_mixture_dataset",
        lambda *args, **kwargs: ([{"data_id": "env:task@v1"}], ["stream"]),
    )
    monkeypatch.delenv("QWEN_ARENA_TASK_IDS_FILE", raising=False)
    monkeypatch.delenv("QWEN_EQUAL_STREAM_SAMPLING", raising=False)
    if profile == "swe-eval":
        selection = tmp_path / "tasks.json"
        selection.write_text('["env:task@v1"]')
        monkeypatch.setenv("QWEN_ARENA_TASK_IDS_FILE", str(selection))
    if require_recover is None:
        monkeypatch.delenv("QWEN_REQUIRE_RECOVER", raising=False)
    else:
        monkeypatch.setenv("QWEN_REQUIRE_RECOVER", require_recover)

    if should_fail:
        with pytest.raises(RuntimeError, match="no checkpoint was loaded"):
            train_rl.main(profile, [])
        assert events == ["initialized", "entered", "closed"]
    else:
        train_rl.main(profile, [])
        assert events == ["initialized", "entered", "trained", "closed"]
    assert vars(RemoteEngine)["as_controller"] is original_factory
    assert type(RemoteEngine.as_controller()) is RemoteEngine
    if profile == "swe-eval":
        assert config.recover.mode == "disabled"
        assert config.total_train_steps == 0
