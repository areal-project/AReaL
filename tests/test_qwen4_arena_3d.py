# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

from examples.swe import train_swe_rl
from examples.swe.rl.qwen4_35b_a3b.arena_3d.model_view import prepare_view
from examples.swe.rl.qwen4_35b_a3b.arena_3d.train import prepare_training
from examples.swe.utils import SWEPPOConfig

from areal.api.cli_args import parse_cli_args, to_structured_cfg
from areal.dataset.arena_stream import ArenaStreamDataset

RECIPE = Path(__file__).resolve().parents[1] / "examples/swe/rl/qwen4_35b_a3b"


@pytest.fixture
def hf_root(tmp_path):
    """Build a minimal synthetic checkpoint directory without weights."""
    root = tmp_path / "original"
    root.mkdir()
    processor = {"size": {"shortest_edge": 65536, "longest_edge": 16777216}}
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    (root / "config.json").write_text("{}")
    index = {"weight_map": {"fixture": "one.safetensors"}}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    (root / "one.safetensors").touch()
    return root


@pytest.mark.parametrize(
    "name", ["config.json", "model.safetensors.index.json", "one.safetensors"]
)
def test_3d_rejects_external_checkpoint_files(hf_root, tmp_path, name):
    """Fail before reading an external index or creating the view."""
    outside = tmp_path / name
    (hf_root / name).rename(outside)
    (hf_root / name).symlink_to(outside)
    with pytest.raises(ValueError, match="inside the HF root"):
        prepare_view(hf_root, tmp_path / "view", create=True)
    assert not (tmp_path / "view").exists()


def test_3d_rejects_unindexed_shards(hf_root, tmp_path):
    """A stray weight file must not be exported."""
    (hf_root / "extra.safetensors").touch()
    with pytest.raises(ValueError, match="shard set"):
        prepare_view(hf_root, tmp_path / "view", create=True)


def test_3d_processor_view_preserves_index_and_shards(tmp_path, hf_root):
    """The view can only change the image limit and must reuse the trusted shards."""
    root = hf_root
    processor = json.loads((root / "preprocessor_config.json").read_text())
    view = tmp_path / "view"
    with pytest.raises(ValueError, match="separate"):
        prepare_view(root, root / "unsafe", create=True)
    prepare_view(root, view, create=True)
    prepare_view(root, view)
    assert json.loads((root / "preprocessor_config.json").read_text()) == processor
    assert (
        json.loads((view / "preprocessor_config.json").read_text())["size"][
            "longest_edge"
        ]
        == 1048576
    )
    with pytest.raises(FileExistsError):
        prepare_view(root, view, create=True)
    (view / "one.safetensors").unlink()
    (view / "one.safetensors").touch()
    with pytest.raises(ValueError, match="Unlinked"):
        prepare_view(root, view)


def test_3d_recipe_pins_two_streams_and_enables_replay(tmp_path, monkeypatch):
    """Compose the real structured config and verify the trainer's dataset contract."""
    monkeypatch.delenv("ARENA_STREAM_ID", raising=False)
    env = {
        "QWEN4_TRIAL_NAME": "test",
        "AREAL_OUTPUT_ROOT": str(tmp_path),
        "AREAL_LOCAL_RECOVERY_ROOT": str(tmp_path / "recover"),
        "ARENA_OPENAPI_BASE": "https://arena.invalid",
        "ARENA_3D_HARNESS": "fixture@1.0.0",
        "QWEN4_MODEL_PATH": str(tmp_path / "view"),
        "AREAL_QWEN4_HF_WEIGHTS_ROOT": str(tmp_path / "original"),
        "SWE_RL_ADMIN_API_KEY": "fixture",
        "WANDB_MODE": "disabled",
    }
    for name in ("STORYBOOK", "MODELING"):
        env[f"ARENA_{name}_STREAM"] = name.lower()
        for kind in ("REWARDS", "SNAPSHOT"):
            pin = tmp_path / f"{name}-{kind}"
            pin.touch()
            env[f"ARENA_{name}_{kind}"] = str(pin)
    for key, val in env.items():
        monkeypatch.setenv(key, val)
    cfg, _ = parse_cli_args(["--config", str(RECIPE / "train_3d.yaml")])
    config = OmegaConf.to_object(to_structured_cfg(cfg, SWEPPOConfig))
    assert config.actor.megatron.enable_router_replay
    assert (
        config.rollout.return_routed_experts
        and config.sglang.enable_return_routed_experts
    )
    assert (
        config.actor.scheduling_spec[0].env_vars["AREAL_QWEN4_HF_WEIGHTS_ROOT"]
        == env["AREAL_QWEN4_HF_WEIGHTS_ROOT"]
    )
    assert config.actor.path == env["QWEN4_MODEL_PATH"]
    assert config.train_dataset.batch_size == config.rollout.consumer_batch_size == 32
    assert config.gconfig.n_samples == 12 and config.saver.freq_steps == 5
    assert config.actor.token_rewards_as_adv and config.actor.reward_norm is None
    assert [s.stream_id for s in config.econfig.arena_streams] == [
        "storybook",
        "modeling",
    ]
    dataset = MagicMock(spec=ArenaStreamDataset)
    loader = MagicMock(return_value=(dataset, config.econfig.arena_streams))
    monkeypatch.setattr(train_swe_rl, "get_arena_mixture_dataset", loader)
    monkeypatch.setattr(
        train_swe_rl, "wrap_arena_training_dataset", lambda *args: dataset
    )
    pin.unlink()
    with pytest.raises(FileNotFoundError):
        prepare_training(config)
    loader.assert_not_called()
    pin.touch()
    result, kwargs = prepare_training(config)
    assert result is dataset
    assert kwargs["reject_terminal_task_failures"]
    assert kwargs["econfig"]["arena_response_validation_policy"] == "final_response"
    assert loader.call_args.kwargs["size_multiple"] == 32
