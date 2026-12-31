# SPDX-License-Identifier: Apache-2.0
import pickle
from pathlib import Path

from examples.swe.config import SweSFTConfig
from examples.swe.train_sft import SweSFTConfig as DriverConfig

from areal.api.alloc_mode import ModelAllocation
from areal.api.cli_args import parse_cli_args, to_structured_cfg

RECIPE = Path(__file__).parents[1] / "examples/swe/sft/qwen38_27b/train.yaml"


def test_ray_sft_config_uses_importable_worker_type(monkeypatch, tmp_path):
    for key in ("MODEL_PATH", "SFT_DATASET_PATH", "AREAL_FILEROOT"):
        monkeypatch.setenv(key, str(tmp_path / key))
    monkeypatch.setenv("TRIAL_NAME", "smoke")
    raw, _ = parse_cli_args(["--config", str(RECIPE), "train_dataset.max_length=8192"])
    config = to_structured_cfg(raw, config_cls=DriverConfig)
    assert pickle.loads(pickle.dumps(DriverConfig)) is SweSFTConfig
    assert DriverConfig.__module__ == "examples.swe.config"
    assert config.scheduler.type == "ray"
    parallel = ModelAllocation.from_str(config.actor.backend).parallel
    assert (
        config.cluster.n_nodes * config.cluster.n_gpus_per_node == parallel.world_size
    )
    assert config.actor.backend == "megatron:d2p1t8c1e1"
    assert config.actor.megatron.enable_chunked_logits
    assert config.actor.megatron.lm_head_loss_chunk_size == 1024
    assert not config.actor.megatron.language_model_only
    assert config.actor.mb_spec.max_tokens_per_mb == 8192
    assert config.train_dataset.scheduling_spec is None
    assert config.train_dataset.batch_size * config.total_train_steps == 6
