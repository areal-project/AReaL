# SPDX-License-Identifier: Apache-2.0

"""Compose the checked-in efficiency overlay as the Arena launcher stages it."""

import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from examples.arena import train_arena_rl as train_swe_rl
from examples.arena.arena_agent import ArenaBackend
from examples.arena.qwen38_flash_next import train_rl as flash_entry
from examples.arena.rl.qwen38_27b import qwen27_train_rl
from examples.arena.rl.qwen38_27b.validate_recover_preflight import load_recovery_config
from examples.arena.utils import SWEPPOConfig
from examples.swe.efficiency import (
    EFFICIENCY_OUTCOME,
    REWARD_VALIDATION_FAILED,
    efficiency_outcome,
    validate_efficiency_options,
)
from tests.experimental.openai.test_response_reward_validation import _interaction

import areal
from areal.api.cli_args import PPOActorConfig, parse_cli_args, to_structured_cfg
from areal.engine import sglang_remote
from areal.experimental.openai.proxy import proxy_rollout_server
from areal.experimental.openai.proxy.server import (
    ExportTrajectoriesRequest,
    SessionData,
    deserialize_interactions,
)
from areal.experimental.openai.types import concat_tensor_interactions
from areal.trainer.ppo.actor import PPOActor
from areal.trainer.ppo.advantage import resolve_advantage_fn


@pytest.fixture
def staged_efficiency_config(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[3]
    monkeypatch.setenv("QWEN_REPO", str(repo))
    config_path = tmp_path / "train.yaml"
    shutil.copyfile(
        repo / "examples/arena/rl/qwen38_27b/train_efficiency.yaml", config_path
    )
    return config_path


def test_arena_efficiency_profile_resolves_from_staged_train_yaml(
    staged_efficiency_config,
):
    """The existing launcher resolves the base profile and the composed objective."""
    merged, _ = parse_cli_args(["--config", str(staged_efficiency_config)])
    config = to_structured_cfg(merged, SWEPPOConfig)
    assert config.should_accept_fn is None
    assert not config.gconfig.reward_normalization
    assert config.econfig.arena_llm_route_mode == "session_gateway"
    assert config.rollout.agent.prefix_matcher.endswith(".swe_prefix_matcher")
    assert config.rollout.agent.chat_template_kwargs == {"reasoning_effort": "medium"}
    assert (
        "examples.swe.preprocessors.StripAllSystemReminders"
        in config.rollout.agent.message_preprocessors
    )
    assert not config.rollout.agent.prm.enabled
    assert not config.rollout.agent.prm.scorers
    assert config.actor.advantage.process_adv_shaping is None
    assert config.actor.gae_timestep_unit == "turn"
    assert not config.actor.losses
    actor_cfg = PPOActorConfig(
        loss_aggregation=config.actor.loss_aggregation,
        advantage=OmegaConf.to_object(config.actor.advantage),
        reward_norm=OmegaConf.to_object(config.actor.reward_norm),
        losses=OmegaConf.to_object(config.actor.losses),
    )
    pipeline = resolve_advantage_fn(actor_cfg)

    assert pipeline.outcome.func is efficiency_outcome
    options = validate_efficiency_options(actor_cfg, **pipeline.outcome.keywords)
    assert options.combine == "min"
    assert options.reward_composition == "reward_weighted"
    assert options.success_threshold == 1e-6
    assert [
        (component.weight, component.metric) for component in options.components
    ] == [
        (0.5, "response_tokens"),
        (0.5, "turns"),
    ]


@pytest.fixture
def resolved_efficiency_config(staged_efficiency_config, monkeypatch):
    for name in (
        "EXPERIMENT_ROOT",
        "QWEN_ACTOR_IMAGE",
        "QWEN_ACTOR_LIBRARY_PATH",
        "QWEN_ACTOR_PYTHONPATH",
        "QWEN_ARENA_OUTPUT",
        "QWEN_ARENA_TRIAL",
        "QWEN_DENSE_RUNTIME",
        "QWEN_ENV_FILE",
        "QWEN_EXPERIMENT_NAME",
        "QWEN_MODEL",
        "QWEN_MOUNTS",
        "QWEN_NODELIST",
        "QWEN_RESERVATION",
        "QWEN_ROLLOUT_IMAGE",
        "QWEN_ROLLOUT_PYTHONPATH",
        "QWEN_RUNTIME_SCRIPT",
        "SWE_RL_ADMIN_API_KEY",
    ):
        monkeypatch.setenv(name, "test-value")

    monkeypatch.setenv("ARENA_OPENAPI_BASE", "https://arena.example")
    return load_recovery_config(staged_efficiency_config)


def test_recovery_preflight_composes_staged_efficiency_profile(
    resolved_efficiency_config,
):
    """Recovery resolves Hydra defaults and inherits the base checkpoint settings."""
    config = resolved_efficiency_config
    assert config.should_accept_fn is None
    assert config.actor.megatron.use_checkpoint_opt_param_scheduler
    assert (
        config.actor.advantage.outcome_reward_shaping.implementation
        == EFFICIENCY_OUTCOME
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("reward_composition", ["binary", "reward_weighted"])
async def test_qwen_efficiency_entry_keeps_rejected_outcome_zero(
    monkeypatch, resolved_efficiency_config, reward_composition, tmp_path
):
    """The Slurm entry enables the row mask for binary outcome rewards."""
    config = resolved_efficiency_config
    config.actor.advantage.outcome_reward_shaping.kwargs["reward_composition"] = (
        reward_composition
    )
    monkeypatch.delenv("QWEN_ARENA_TASK_IDS_FILE", raising=False)
    monkeypatch.delenv("QWEN_EQUAL_STREAM_SAMPLING", raising=False)
    monkeypatch.delenv("QWEN_REQUIRE_RECOVER", raising=False)
    monkeypatch.delenv("ARENA_LLM_BASE_URL", raising=False)
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "test-token")
    manifest = tmp_path / "arena-streams-123.json"
    monkeypatch.setenv("QWEN_CLEANUP_STREAMS_MANIFEST", str(manifest))
    resolved_stream = replace(
        config.econfig.arena_streams[0], stream_id="resolved-stream"
    )
    trainer_args = {}
    server_args_by_entry = []

    class RemoteEngine:
        @classmethod
        def as_controller(cls):
            def fork_workers(*, command):
                return command

            scheduler = SimpleNamespace(fork_workers=fork_workers)
            return SimpleNamespace(
                initialize=lambda *, server_args: server_args,
                scheduler=scheduler,
                start_proxy=lambda: scheduler.fork_workers(
                    command="areal.experimental.openai.proxy.proxy_rollout_server"
                ),
            )

    class Trainer:
        recover_info = None

        def __init__(self, config, **kwargs):
            assert json.loads(manifest.read_text()) == {
                "stream_ids": ["resolved-stream"]
            }
            trainer_args["actor_config"] = config.actor
            controller = RemoteEngine.as_controller()
            server_args_by_entry.append(
                controller.initialize(
                    server_args={"ple_offload_embedding": True, "tp_size": 2}
                )
            )
            assert controller.start_proxy() == "examples.arena.qwen38_flash_next.proxy"
            assert controller.scheduler.fork_workers(command="unrelated") == "unrelated"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def train(self, **kwargs):
            trainer_args.update(kwargs)

    monkeypatch.setattr(areal, "PPOTrainer", Trainer)
    monkeypatch.setattr(sglang_remote, "RemoteSGLangEngine", RemoteEngine)
    monkeypatch.setattr(
        "areal.api.cli_args.load_expr_config", lambda *args: (config, "train.yaml")
    )
    monkeypatch.setattr(
        train_swe_rl,
        "get_arena_mixture_dataset",
        lambda *args, **kwargs: ([], [resolved_stream]),
    )
    monkeypatch.setattr(sys, "argv", ["qwen27_train_rl", "swe"])
    original_decorator = flash_entry.decorate_controller
    qwen27_train_rl.main()
    assert flash_entry.decorate_controller is original_decorator
    agent = ArenaBackend(**trainer_args["workflow_kwargs"])
    flash_entry.main("swe", [])
    assert server_args_by_entry == [
        {"tp_size": 2},
        {
            "ple_offload_embedding": True,
            "tp_size": 2,
            "linear_attn_prefill_backend": "flashinfer",
            "linear_attn_decode_backend": "flashinfer",
        },
    ]

    success = SessionData(session_id="success")
    success.completions["invalid"] = _interaction(
        "invalid",
        messages=[{"role": "user", "content": "compacted section"}],
        error="invalid_tool_call",
    )
    success.completions["terminal"] = _interaction("terminal")
    success.set_reward(None, 1.0, final_task_reward=True)
    failure = SessionData(session_id="failure")
    failure.completions["failed"] = _interaction("failed")
    failure.set_reward(None, 0.0, final_task_reward=True)
    sessions = {session.session_id: session for session in (success, failure)}
    monkeypatch.setattr(proxy_rollout_server, "_session_cache", sessions)
    monkeypatch.setattr(proxy_rollout_server, "_prm_runner", None)

    interactions = {}
    for index, (session, score) in enumerate(((success, 1.0), (failure, 0.0))):
        session.finish()
        result = await proxy_rollout_server.export_trajectories(
            ExportTrajectoriesRequest(
                session_id=session.session_id, style="concat", episode_reward=score
            )
        )
        rows = deserialize_interactions(result.interactions)
        agent.augment_exported_interactions(rows)
        for row in rows.values():
            row.rollout_index = index
        interactions.update(rows)

    data = concat_tensor_interactions(interactions)
    if reward_composition == "binary":
        torch.testing.assert_close(
            data[REWARD_VALIDATION_FAILED],
            torch.tensor([True, False, False]),
            rtol=0,
            atol=0,
        )
    else:
        assert REWARD_VALIDATION_FAILED not in data
    actor_config = replace(trainer_args["actor_config"], kl_ctl=0, adv_norm=None)
    actor = PPOActor(actor_config, engine=None)
    (shaped,) = actor.compute_advantages([data])
    torch.testing.assert_close(
        shaped["rewards"], torch.tensor([0.0, 1.0, 0.0]), rtol=0, atol=0
    )


def test_efficiency_group_ignores_post_reward_background_cost(
    resolved_efficiency_config,
):
    """Equal tasks stay tied when one session also generates a late title."""
    config = resolved_efficiency_config
    samples = config.gconfig.n_samples
    assert samples == 12
    interactions = {}
    for index in range(samples):
        key = f"task-{index}"
        session = SessionData(key)
        session.completions[key] = _interaction(key)
        session.set_reward(None, 1.0, final_task_reward=True)
        if index == 0:
            session.completions["title"] = _interaction(
                "title", messages=[{"role": "user", "content": "Summarize"}]
            )
        session.finish()
        rows = session.export_interactions(
            discount=1.0, style="concat", episode_reward=1.0
        )
        for row in rows.values():
            row.rollout_index = index
        interactions.update(rows)

    data = concat_tensor_interactions(interactions)
    assert data["rollout_group"].row_counts == (1,) * samples
    assert data["rollout_group"].rewards == (1.0,) * samples
    (shaped,) = PPOActor(config.actor, engine=None).compute_advantages([data])
    torch.testing.assert_close(shaped["rewards"], torch.ones(samples), rtol=0, atol=0)
    advantages = shaped["advantages"][shaped["loss_mask"].bool()]
    torch.testing.assert_close(advantages, torch.zeros_like(advantages), rtol=0, atol=0)
