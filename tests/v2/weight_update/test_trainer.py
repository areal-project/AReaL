# SPDX-License-Identifier: Apache-2.0
from unittest.mock import Mock

import pytest
from transformers import PretrainedConfig

from areal.api.alloc_mode import ModelAllocation
from areal.api.cli_args import PPOConfig
from areal.api.io_struct import WeightUpdateMeta
from areal.trainer.rl_trainer import PPOTrainer


@pytest.fixture
def trainer(tmp_path) -> PPOTrainer:
    trainer = object.__new__(PPOTrainer)
    config = PPOConfig(experiment_name="test", trial_name="trial")
    config.cluster.fileroot = str(tmp_path)
    config.actor._version = config.rollout._version = "v2"
    config.actor.path = "base-model"
    config.gconfig.lora_name = "adapter"
    trainer.config = config
    trainer.actor_alloc = ModelAllocation.from_str("fsdp:d1", name="actor")
    trainer.rollout_alloc = ModelAllocation.from_str("vllm:d1", name="rollout")
    trainer._should_offload_actor = trainer._should_offload_rollout = False
    trainer._should_offload_critic = trainer._should_offload_ref = False
    trainer._should_offload_teacher = False
    return trainer


@pytest.mark.parametrize(
    ("actor", "backend", "mode"),
    [
        ("fsdp", "vllm", None),
        ("fsdp", "vllm", "disk"),
        ("megatron", "vllm", None),
        ("megatron", "sglang", "disk"),
    ],
)
def test_full_weight_disk_skips_awex_model_check(
    trainer, monkeypatch, actor, backend, mode
):
    trainer.rollout_alloc = ModelAllocation.from_str(f"{backend}:d1", name="rollout")
    trainer.actor_alloc = ModelAllocation.from_str(f"{actor}:d1", name="actor")
    if mode is not None:
        trainer.config.actor.weight_update_mode = mode
    load_config = Mock(
        side_effect=AssertionError("disk does not use the AWEX converter")
    )
    monkeypatch.setattr(PretrainedConfig, "get_config_dict", load_config)

    trainer._validate_cfg()
    meta = trainer._build_v2_weight_update_meta()

    load_config.assert_not_called()
    assert meta == WeightUpdateMeta.from_disk(
        "test", "trial", trainer.config.cluster.fileroot
    )


@pytest.mark.parametrize("mode", [None, "awex"])
def test_sglang_full_weights_use_awex_by_default(trainer, mode):
    trainer.rollout_alloc = ModelAllocation.from_str("sglang:d1", name="rollout")
    if mode is not None:
        trainer.config.actor.weight_update_mode = mode
    trainer._validate_cfg()
    assert trainer._build_v2_weight_update_meta() == WeightUpdateMeta.from_awex()


@pytest.mark.parametrize("use_lora", [False, True])
def test_vllm_rejects_explicit_awex(trainer, use_lora):
    trainer.config.actor.use_lora = use_lora
    trainer.config.actor.weight_update_mode = "awex"
    with pytest.raises(ValueError, match="actor.weight_update_mode=disk"):
        trainer._validate_cfg()


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
def test_lora_keeps_versioned_disk_updates(trainer, backend):
    trainer.rollout_alloc = ModelAllocation.from_str(f"{backend}:d1", name="rollout")
    trainer.config.actor.use_lora = True
    trainer.config.rollout.max_head_offpolicyness = 3
    meta = trainer._build_v2_weight_update_meta()
    assert meta.type == "disk"
    assert meta.use_lora
    assert meta.lora_name == "adapter"
    assert meta.base_model_name == "base-model"
    assert meta.lora_keep_versions == 5
