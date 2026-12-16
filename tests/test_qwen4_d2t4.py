# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from examples.swe.utils import SWEPPOConfig

from areal.api.alloc_mode import ModelAllocation
from areal.api.cli_args import load_expr_config

RECIPE = Path(__file__).resolve().parents[1] / "examples/swe/rl/qwen4_35b_a3b"


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("cudnn_qsa", [False, True])
def test_qwen4_d2t4_swe_config(tmp_path, monkeypatch, replay, cudnn_qsa):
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
    args = ["--config", str(RECIPE / "train_d2t4.yaml")]
    if cudnn_qsa:
        args.append('+actor.scheduling_spec.0.env_vars.QWEN4_ACTOR_CUDNN_QSA="1"')
    if replay:
        args.extend(
            [
                "actor.megatron.enable_router_replay=true",
                "rollout.return_routed_experts=true",
                "sglang.enable_return_routed_experts=true",
            ]
        )
    config, _ = load_expr_config(args, SWEPPOConfig)

    actor = config.actor
    mg = actor.megatron
    parallel = ModelAllocation.from_str(actor.backend).parallel
    assert parallel.world_size == config.cluster.n_gpus_per_node == 8
    assert (parallel.dp_size, parallel.tp_size, parallel.ep_size) == (2, 4, 8)
    assert config.rollout.backend == "sglang:d8t1"
    assert config.train_dataset.batch_size == config.rollout.consumer_batch_size == 16
    assert config.sglang.mem_fraction_static == 0.70
    assert config.sglang.enable_memory_saver
    assert config.econfig.timeout == 5400
    assert actor.ppo_update_rpc_timeout == 21600
    assert actor.weight_update_mode == "awex"
    assert actor.optimizer.type == "adam"
    assert mg.ddp.use_distributed_optimizer
    assert not mg.async_save
    assert not config.enable_offload
    assert mg.cpu_staged_offload.enabled
    assert mg.cpu_staged_offload.buffer_count == 2
    assert mg.cpu_staged_offload.bucket_size_mb == 128
    assert config.gconfig.n_samples == actor.reward_norm.group_size == 12
    assert actor.min_usable_group_size == 8
    assert actor.advantage.outcome_reward_shaping is None
    assert actor.loss_aggregation == "token_mean"
    actor_env = actor.scheduling_spec[0].env_vars
    assert actor_env["QWEN4_ACTOR_COMPACT_QSA"] == "1"
    assert actor_env["QWEN4_ACTOR_PACKED_GDN_FLASHQLA"] == "1"
    assert actor_env.get("QWEN4_ACTOR_CUDNN_QSA", "0") == ("1" if cudnn_qsa else "0")
    assert mg.bridge_type == "mcore-bridge"
    assert not mg.moe_router_fusion and not mg.enable_mtp
    assert config.rollout.agent.chat_template_type == "concat"
    assert config.rollout.agent.export_style == "concat"
    assert (
        config.sglang.chunked_prefill_size == config.sglang.max_prefill_tokens == 32768
    )
    assert config.sglang.speculative_algorithm is None
    assert config.rollout.scheduling_spec[0].env_vars["AREAL_QWEN4_R3_COMPACT"] == "1"
    assert config.econfig.arena_tool_call_limit == 480
    assert mg.enable_router_replay is replay
    assert config.rollout.return_routed_experts is replay
    assert config.sglang.enable_return_routed_experts is replay
