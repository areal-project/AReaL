# SPDX-License-Identifier: Apache-2.0

import math
from pathlib import Path
from statistics import median
from unittest.mock import MagicMock

import torch
from datasets import Dataset

from examples.swe import train_swe_rl
from examples.swe.rl.qwen4_35b_a3b.efficiency import reward_weighted_efficiency
from examples.swe.utils import ArenaStreamConfig

import areal
from areal.api.cli_args import SGLangConfig
from areal.engine import sglang_remote
from areal.trainer.ppo.actor import PPOActor
from areal.trainer.ppo.advantage import OutcomeRewardInputs, resolve_advantage_fn
from areal.utils.data import RolloutGroup, TrajBatchMeta


def test_qwen4_arena_recipe_uses_training_entry_and_shapes_rewards(
    tmp_path, monkeypatch
):
    recipe = (
        Path(__file__).resolve().parents[1] / "examples/swe/rl/qwen4_35b_a3b/train.yaml"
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
    assert config.cluster.n_gpus_per_node == 8
    assert config.actor.weight_update_mode == "awex"
    assert config.actor.gae_timestep_unit == "turn"
    assert config.actor.prox_logp_method == "reuse_train_logp"
    outcome = resolve_advantage_fn(config.actor).outcome
    assert outcome.func is reward_weighted_efficiency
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
    assert args["cuda_graph_max_bs"] == args["max_running_requests"] == 64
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
    for name in allocation_keys:
        monkeypatch.setenv(name, rollout_env[name])
    launch = MagicMock()
    monkeypatch.setattr(sglang_remote.subprocess, "Popen", launch)
    sglang_remote.SGLangBackend().launch_server(
        {**args, "awex_colocate_mode": True, "port": 19000, "nccl_port": 19001}
    )
    for name in allocation_keys:
        assert launch.call_args.kwargs["env"][name] == "expandable_segments:False"

    batch = {
        "input_ids": torch.ones(3, 5, dtype=torch.long),
        "attention_mask": torch.ones(3, 5, dtype=torch.bool),
        "loss_mask": torch.tensor([[0, 1, 1, 0, 0], [0, 1, 1, 1, 1], [0, 1, 0, 0, 0]]),
        "turn_ids": torch.tensor(
            [[-1, 0, 0, -1, -1], [-1, 0, 0, 1, 1], [-1, 0, -1, -1, -1]]
        ),
        "is_truncated": torch.zeros(3, dtype=torch.bool),
        "logprobs": torch.zeros(3, 5),
        "rewards": torch.tensor([1.0, 1.0, 0.0]),
        "original_rewards": torch.tensor([1.0, 1.0, 0.0]),
    }
    actor = PPOActor(config.actor, engine=None)
    (shaped,) = actor.compute_advantages([batch])
    assert shaped["rewards"][0] > 1 > shaped["rewards"][1] > 0
    assert shaped["rewards"][2] == 0
    torch.testing.assert_close(
        shaped["original_rewards"], torch.tensor([1.0, 1.0, 0.0]), rtol=0, atol=0
    )


def test_qwen4_efficiency_compares_logical_rollouts_within_each_prompt():
    from areal.api.cli_args import NormConfig, PPOActorConfig

    # Prompt 1 has a successful split rollout, a success exactly at the cutoff,
    # a positive score below the cutoff, and a failed row with no actions.
    # Prompt 2 has no successes. Prompt 3 has one success and a zero-score row.
    rows = torch.tensor([0.4, 0.8, 0.5, 0.49, 0.0, 0.0, -0.25, 1.0, 0.0])
    row_turns = [1, 1, 1, 4, 0, 1, 1, 1, 0]
    row_tokens = [1, 3, 6, 6, 0, 1, 2, 4, 0]
    mask = torch.arange(6) < torch.tensor(row_tokens)[:, None]
    turn_ids = torch.where(
        mask, torch.arange(6).minimum(torch.tensor(row_turns)[:, None] - 1), -1
    )
    config = PPOActorConfig(
        reward_norm=NormConfig(mean_level="group", std_level=None, group_size=4)
    )
    meta = TrajBatchMeta(
        3,
        [5, 2, 2],
        [6, 6, 6],
        [
            RolloutGroup((2, 1, 1, 1), (0.8, None, None, None)),
            None,
            RolloutGroup((1, 1)),
        ],
    )
    result = reward_weighted_efficiency(
        OutcomeRewardInputs(
            {"rewards": rows, "loss_mask": mask, "turn_ids": turn_ids}, config, meta
        ),
        success_threshold=0.5,
        strength=0.1,
        factor_min=0.5,
        factor_max=1.5,
        relative_dead_zone=math.log(1.1),
        turn_weight=0.5,
        response_token_weight=0.5,
    )

    def factor(cost, reference):
        delta = math.log(cost / reference)
        adjusted = math.copysign(max(0.0, abs(delta) - math.log(1.1)), delta)
        return min(1.5, max(0.5, 1 / (0.9 + 0.1 * math.exp(adjusted)))) ** 0.5

    both = [(2, 4), (1, 6)]
    reference_turns, reference_tokens = [median(metric) for metric in zip(*both)]
    first, second = [
        min(factor(turns, reference_turns), factor(tokens, reference_tokens))
        for turns, tokens in both
    ]
    torch.testing.assert_close(
        result.rewards,
        rows * torch.tensor([first, first, second, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    )
    torch.testing.assert_close(
        result.normalization_rewards,
        torch.tensor([0.8 * first, 0.5 * second, 0.49, 0.0, 0.0, -0.25, 1.0, 0.0]),
    )
