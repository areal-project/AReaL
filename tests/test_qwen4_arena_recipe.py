# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from datasets import Dataset

from examples.swe import train_swe_rl
from examples.swe.utils import ArenaStreamConfig

import areal
from areal.api.alloc_mode import ModelAllocation
from areal.api.cli_args import SGLangConfig
from areal.engine import sglang_remote


@pytest.mark.parametrize("recipe_name", ["train.yaml", "train_d2t4.yaml"])
def test_qwen4_arena_recipe_configures_swe_training_and_rollout(
    tmp_path, monkeypatch, recipe_name
):
    recipe = (
        Path(__file__).resolve().parents[1]
        / "examples/swe/rl/qwen4_35b_a3b"
        / recipe_name
    )
    for name, value in {
        "AREAL_OUTPUT_ROOT": str(tmp_path / "outputs"),
        "AREAL_LOCAL_RECOVERY_ROOT": str(tmp_path / "recovery"),
        "ARENA_OPENAPI_BASE": "https://arena.invalid",
        "ARENA_STREAM_ID": "test-stream",
        "QWEN4_MODEL_PATH": str(tmp_path / "checkpoint"),
        "SWE_RL_ADMIN_API_KEY": "test-key",
        "WANDB_MODE": "disabled",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("areal.api.cli_args.name_resolve.reconfigure", lambda cfg: None)
    stream = ArenaStreamConfig(name="swe", stream_id="test-stream")
    dataset = Dataset.from_list([{"arena_stream_name": "swe", "data_id": "test"}])
    load_dataset = MagicMock(return_value=(dataset, [stream]))
    monkeypatch.setattr(train_swe_rl, "get_arena_mixture_dataset", load_dataset)
    trainer_class = MagicMock()
    trainer = trainer_class.return_value.__enter__.return_value
    monkeypatch.setattr(areal, "PPOTrainer", trainer_class)

    train_swe_rl.main(["--config", str(recipe)])

    config = trainer_class.call_args.args[0]
    assert load_dataset.call_args.args[0].arena_streams[0].stream_id == "test-stream"
    assert trainer.train.call_args.kwargs["workflow_kwargs"]["econfig"][
        "arena_recovery_root"
    ] == str(tmp_path / "recovery")
    parallel = ModelAllocation.from_str(config.actor.backend).parallel
    assert config.cluster.n_gpus_per_node == parallel.world_size
    assert config.actor.weight_update_mode == "awex"
    assert config.actor.gae_timestep_unit == "turn"
    assert config.actor.prox_logp_method == "reuse_train_logp"
    assert config.actor.advantage.outcome_reward_shaping is None
    assert config.rollout.agent.export_style == "concat"
    assert config.actor.megatron.moe_permute_fusion
    assert config.saver.freq_steps == 20
    assert config.actor.scheduling_spec[0].env_vars["QWEN4_ACTOR_COMPACT_QSA"] == "1"
    assert (
        config.actor.scheduling_spec[0].env_vars["QWEN4_ACTOR_PACKED_GDN_FLASHQLA"]
        == "1"
    )

    monkeypatch.setattr(
        "areal.api.cli_args.pkg_version.get_version",
        lambda name: "1.0.1.dev554+gb69214f3",
    )
    args = SGLangConfig.build_args(config.sglang, tp_size=1, base_gpu_id=0)
    assert args["attention_backend"] == "trtllm_mha"
    assert args["cuda_graph_max_bs_decode"] == args["max_running_requests"] == 64
    assert args["kv_cache_dtype"] == args["mamba_ssm_dtype"] == "bfloat16"
    assert args["moe_runner_backend"] == "flashinfer_cutlass"
    assert (
        args["linear_attn_prefill_backend"]
        == args["linear_attn_decode_backend"]
        == "flashinfer"
    )
    assert not args["disable_radix_cache"]
    assert args["enable_memory_saver"]

    allocation_keys = ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")
    actor_env = config.actor.scheduling_spec[0].env_vars
    rollout_env = config.rollout.scheduling_spec[0].env_vars
    assert actor_env["PYTORCH_ALLOC_CONF"] == "expandable_segments:True"
    assert rollout_env["AREAL_QWEN4_R3_COMPACT"] == "1"
    assert not config.rollout.return_routed_experts
    assert not config.sglang.enable_return_routed_experts
    assert not config.actor.megatron.enable_router_replay
    for name in allocation_keys:
        monkeypatch.setenv(name, rollout_env[name])
    launch = MagicMock()
    monkeypatch.setattr(sglang_remote.subprocess, "Popen", launch)
    sglang_remote.SGLangBackend().launch_server(
        {**args, "awex_colocate_mode": True, "port": 19000, "nccl_port": 19001}
    )
    command = launch.call_args.args[0]
    assert command.count("--cuda-graph-max-bs-decode") == 1
    assert command[command.index("--cuda-graph-max-bs-decode") + 1] == "64"
    assert "--cuda-graph-max-bs" not in command
    assert "--cuda-graph-max-bs-prefill" not in command
    for name in allocation_keys:
        assert launch.call_args.kwargs["env"][name] == "expandable_segments:False"
