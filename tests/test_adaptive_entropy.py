# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from omegaconf import OmegaConf

from areal.api.cli_args import (
    AdaptiveEntropyConfig,
    GRPOConfig,
    MegatronEngineConfig,
    MOPDLossConfig,
    PPOActorConfig,
    PPOConfig,
    RejectionSamplingConfig,
    parse_cli_args,
    save_config,
    to_structured_cfg,
)
from areal.trainer.ppo.actor import PPOActor, grpo_loss_fn
from areal.trainer.ppo.entropy import AdaptiveEntropy
from areal.utils.functional.loss_aggregation import TokenMean
from areal.utils.stats_tracker import DistributedStatsTracker


def _actor_config(**overrides):
    kwargs = dict(
        backend="megatron:d1",
        ppo_n_minibatches=1,
        megatron=MegatronEngineConfig(entropy_requires_grad=True),
        adaptive_entropy={"target": 0.25},
    )
    return PPOActorConfig(**(kwargs | overrides))


def test_entropy_disabled_and_unsupported_backend():
    assert AdaptiveEntropy.from_config(PPOActorConfig(backend="fsdp:d1")) is None
    with pytest.raises(ValueError, match="Megatron"):
        _actor_config(backend="fsdp:d1")


@pytest.mark.parametrize("backend", ["megatron:d4t2p2", "megatron[actor]:d4t2p2"])
def test_entropy_allows_named_backend_and_joint_mtp(backend):
    mcore = MegatronEngineConfig(
        entropy_requires_grad=True, enable_mtp=True, enable_mtp_training=True
    )
    assert _actor_config(backend=backend, megatron=mcore).adaptive_entropy is not None


@pytest.mark.parametrize("option", ["teacher", "mopd"])
def test_entropy_rejects_distillation_before_launch(option):
    with pytest.raises(ValueError, match="distillation"):
        PPOConfig(actor=_actor_config(), **{option: object()})


def test_adaptive_entropy_yaml_override_and_round_trip(tmp_path):
    path = tmp_path / "training.yaml"
    path.write_text(
        """
actor:
  experiment_name: test
  trial_name: test
  backend: megatron:d1
  ppo_n_minibatches: 1
  megatron:
    entropy_requires_grad: true
  adaptive_entropy:
    target: 0.3
    increment: 0.0005
    maximum: 0.002
    initial: 0.001
"""
    )
    raw, _ = parse_cli_args(
        ["--config", str(path), "actor.adaptive_entropy.target=0.25"]
    )
    config = OmegaConf.to_object(to_structured_cfg(raw, PPOConfig).actor)
    controller = PPOActor(config, engine=None)._entropy_controller
    assert controller.target == 0.25
    assert controller.increment == 0.0005
    assert controller.maximum == 0.002
    assert controller.initial == 0.001
    save_config(config, tmp_path)
    saved = OmegaConf.load(tmp_path / "config.yaml")
    assert AdaptiveEntropyConfig(**saved.adaptive_entropy) == config.adaptive_entropy


@pytest.mark.parametrize("empty", [False, True])
def test_megatron_grpo_recipe_applies_entropy_after_group_normalization(empty):
    recipe = (
        Path(__file__).resolve().parents[1] / "examples/math/gsm8k_grpo_megatron.yaml"
    )
    raw, _ = parse_cli_args(
        [
            "--config",
            str(recipe),
            "+actor.megatron.entropy_requires_grad=true",
            "+actor.adaptive_entropy={target:0.3,initial:0.001}",
        ]
    )
    cfg = OmegaConf.to_object(to_structured_cfg(raw, GRPOConfig).actor)
    assert cfg.reward_norm.mean_level == "group"
    n = cfg.reward_norm.group_size
    h = torch.full((n, 2), 0.1, requires_grad=True)

    def train_batch(batch, *, loss_fn, loss_weight_fn):
        # Opposite group-relative advantages still receive the same entropy term.
        assert batch["advantages"][:, 0].min() < 0 < batch["advantages"][:, 0].max()
        if empty:
            batch["policy_version_mask"] = torch.zeros_like(batch["loss_mask"])
        loss = loss_fn(batch["logprobs"], h, batch)
        loss.backward()
        return {"update_successful": True}

    engine = SimpleNamespace(
        train=lambda: None,
        train_batch=train_batch,
        get_version=lambda: 0,
        data_parallel_group=None,
        device=h.device,
    )
    reducer = Mock(return_value=None)
    actor = PPOActor(cfg, engine, entropy_reducer=reducer)
    batch = {
        "input_ids": torch.zeros(n, 2, dtype=torch.long),
        "attention_mask": torch.ones(n, 2, dtype=torch.bool),
        "loss_mask": torch.tensor([[False, True]]).repeat(n, 1),
        "logprobs": torch.zeros(n, 2),
        "prox_logp": torch.zeros(n, 2),
        "rewards": torch.arange(n).float(),
        "is_truncated": torch.zeros(n, dtype=torch.bool),
    }
    tracker = DistributedStatsTracker("ppo_actor")
    with patch("areal.trainer.ppo.actor.stats_tracker", tracker):
        actor.ppo_update(actor.compute_advantages([batch]))
    reducer.assert_called_once()
    metrics = tracker.export()
    prefix = "ppo_actor/update/"
    assert metrics[prefix + "entropy_accepted_tokens"] == (0 if empty else n)
    assert metrics[prefix + "entropy_alpha"] == pytest.approx(0.001)
    expected = torch.zeros_like(h)
    if empty:
        assert prefix + "entropy_accepted" not in metrics
        assert metrics[prefix + "entropy_alpha_next"] == pytest.approx(0.001)
    else:
        assert metrics[prefix + "entropy_accepted"] == pytest.approx(0.1)
        expected[:, 0] = -0.001 / n
    torch.testing.assert_close(h.grad, expected, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize(
    "settings",
    [
        {"target": 0},
        {"target": float("nan")},
        {"target": 0.25, "increment": 0},
        {"target": 0.25, "maximum": float("inf")},
        {"target": 0.25, "increment": 0.03},
        {"target": 0.25, "initial": -0.1},
        {"target": 0.25, "initial": 0.03},
    ],
)
def test_invalid_adaptive_entropy_config(settings):
    with pytest.raises(ValueError, match="adaptive_entropy"):
        PPOActorConfig(backend="megatron:d1", adaptive_entropy=settings)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("target", 1e-50),
        ("target", 1e40),
        ("increment", 1e-50),
        ("initial", 1e-50),
        ("maximum", 1e40),
    ],
)
def test_adaptive_entropy_rejects_fp32_underflow_and_overflow(name, value):
    with pytest.raises(ValueError, match=rf"adaptive_entropy\.{name}.*FP32"):
        AdaptiveEntropyConfig(**{"target": 0.3, name: value})


def test_adaptive_entropy_accepts_fp32_limits_and_zero_initial():
    limits = torch.finfo(torch.float32)
    settings = AdaptiveEntropyConfig(
        target=0.3, increment=limits.tiny, maximum=limits.max, initial=0.0
    )
    ctl = AdaptiveEntropy(settings)
    mask = torch.tensor([True])
    ctl.begin(mask.device)
    ctl.penalty(torch.tensor([0.1], requires_grad=True), mask, TokenMean(mask))
    assert ctl.advance(True)["entropy_alpha_next"].item() == limits.tiny


@pytest.mark.parametrize("maximum", [10**20, torch.finfo(torch.float32).max])
def test_entropy_large_coefficient_reports_finite_loss(maximum):
    ctl = AdaptiveEntropy(
        AdaptiveEntropyConfig(target=0.3, initial=maximum, maximum=maximum)
    )
    mask = torch.ones(4, dtype=torch.bool)
    ctl.begin(mask.device)
    loss = ctl.penalty(torch.full((4,), 0.5, requires_grad=True), mask, TokenMean(mask))
    assert torch.isfinite(loss)
    torch.testing.assert_close(ctl.advance(True)["entropy_loss"], loss, rtol=0, atol=0)


@pytest.mark.parametrize("initial", [0.0, 0.005])
def test_entropy_preserves_policy_denominator_and_masks(initial):
    ctl = AdaptiveEntropy(AdaptiveEntropyConfig(target=0.3, initial=initial))
    logits = torch.tensor([[[2.0, 0.0], [1.0, 0.0], [3.0, 0.0]]], requires_grad=True)
    logp = logits.log_softmax(-1)
    entropy = -(logp.exp() * logp).sum(-1)
    ctl.begin(logits.device)
    batch = {
        "logprobs": logp[..., 0].detach(),
        "loss_mask": torch.tensor([[True, True, False]]),
        "policy_version_mask": torch.tensor([[True, False, True]]),
        "advantages": torch.ones_like(entropy),
        "input_ids": torch.tensor([[1, 2, 3]]),
    }

    def compute(controller):
        with patch("areal.trainer.ppo.actor.stats_tracker"):
            return grpo_loss_fn(
                logp[..., 0],
                entropy,
                batch,
                eps_clip=0.2,
                eps_clip_higher=None,
                c_clip=None,
                use_decoupled_loss=True,
                prox_logp_method="reuse_train_logp",
                entropy_controller=controller,
            )

    diff = compute(ctl) - compute(None)
    expected = -initial * entropy[0, 0] / 2
    torch.testing.assert_close(diff, expected, atol=1e-7, rtol=1e-5)
    actual_grad = torch.autograd.grad(diff, logits, retain_graph=True)[0]
    torch.testing.assert_close(
        actual_grad, torch.autograd.grad(expected, logits)[0], atol=1e-7, rtol=1e-5
    )
    if initial:
        assert actual_grad[0, 0, 0] > 0
    stats = ctl.advance(True)
    torch.testing.assert_close(
        stats["entropy_accepted"], entropy[0, 0], atol=1e-7, rtol=1e-6
    )
    assert stats["entropy_accepted_tokens"] == 1


def test_entropy_adjusts_once_per_update_by_token_count():
    ctl = AdaptiveEntropy(AdaptiveEntropyConfig(target=0.3, maximum=0.01))
    for values, success, used, following in [
        ([[0.6], [0.1, 0.1, 0.1]], True, 0.0, 0.005),
        ([[0.0]], False, 0.005, 0.005),
        ([[]], True, 0.005, 0.005),
        ([[float("nan")]], True, 0.005, 0.005),
        ([[0.1]], True, 0.005, 0.01),
        ([[0.2]], True, 0.01, 0.01),
        ([[0.3]], True, 0.01, 0.0),
        ([[0.2]], True, 0.0, 0.01),
    ]:
        ctl.begin(torch.device("cpu"))
        for batch in values:
            h = torch.tensor(batch, requires_grad=True)
            mask = torch.ones_like(h, dtype=torch.bool)
            ctl.penalty(h, mask, TokenMean(mask))
        stats = ctl.advance(success)
        assert stats["entropy_alpha"].item() == pytest.approx(used)
        assert stats["entropy_alpha_next"].item() == pytest.approx(following)


def test_entropy_rejects_detached_input():
    ctl = AdaptiveEntropy(AdaptiveEntropyConfig(target=0.3))
    ctl.begin(torch.device("cpu"))
    mask = torch.tensor([True])
    with pytest.raises(RuntimeError, match="detached"):
        ctl.penalty(torch.tensor([0.1]), mask, TokenMean(mask))


@pytest.mark.parametrize("option", ["losses", "use_score_centering"])
def test_adaptive_entropy_rejects_incompatible_objectives(option):
    value = {"entropy": {"implementation": "entropy"}} if option == "losses" else True
    with pytest.raises(ValueError, match="named losses or score centering"):
        _actor_config(**{option: value})


def test_adaptive_entropy_threshold_applies_to_next_update():
    controller = AdaptiveEntropy(AdaptiveEntropyConfig(target=0.3, initial=0.02))
    mask = torch.tensor([True, True])
    entropy = torch.tensor([0.02, 1.0], requires_grad=True)
    controller.begin(entropy.device)
    loss = controller.penalty(entropy, mask, TokenMean(mask))
    (gradient,) = torch.autograd.grad(loss, entropy)
    torch.testing.assert_close(gradient, torch.tensor([-0.01, -0.01]))
    stats = controller.advance(True)
    assert stats["entropy_accepted"].item() == pytest.approx(0.51)
    assert stats["entropy_alpha_next"].item() == 0
    controller.begin(entropy.device)
    assert controller.penalty(entropy, mask, TokenMean(mask)).item() == 0


@pytest.mark.parametrize("kl_coef", [0.0, 0.4])
def test_entropy_rejection_mask_excludes_outliers_from_gradient_and_feedback(kl_coef):
    ctl = AdaptiveEntropy(AdaptiveEntropyConfig(target=0.3, initial=0.01))
    h = torch.tensor([[0.1, 1.0]], requires_grad=True)
    logp = torch.tensor([[-1.0, -4.0]], requires_grad=True)
    batch = {
        "logprobs": torch.tensor([[-1.0, -1.0]]),
        "loss_mask": torch.ones_like(h, dtype=torch.bool),
        "advantages": torch.zeros_like(h),
        "input_ids": torch.tensor([[1, 2]]),
        "versions": torch.zeros_like(h, dtype=torch.long),
    }
    if kl_coef:
        batch["ref_logp"] = torch.tensor([[-2.0, -2.0]])
    ctl.begin(h.device)
    with patch("areal.trainer.ppo.actor.stats_tracker") as tracker:
        loss = grpo_loss_fn(
            logp,
            h,
            batch,
            eps_clip=0.2,
            eps_clip_higher=None,
            c_clip=None,
            rejection_sampling=RejectionSamplingConfig(
                metric="ratio", level="token", action="mask", lower=0.5, upper=5.0
            ),
            use_decoupled_loss=True,
            prox_logp_method="reuse_train_logp",
            entropy_controller=ctl,
            use_kl_loss=bool(kl_coef),
            kl_loss_type="k2",
            kl_loss_coef=kl_coef,
        )
    # Only token 0 contributes to either term. Both keep the original denominator.
    assert loss.item() == pytest.approx((0.5 * kl_coef - 0.01 * 0.1) / 2)
    logged = [
        args
        for args, _ in tracker.weighted_mean.call_args_list
        if args[0] == "actor_loss/avg"
    ]
    assert len(logged) == 1
    torch.testing.assert_close(logged[0][1], loss, rtol=0, atol=0)
    assert logged[0][2] == 2
    grad, logp_grad = torch.autograd.grad(loss, (h, logp))
    torch.testing.assert_close(
        logp_grad, torch.tensor([[kl_coef / 2, 0.0]]), rtol=1e-6, atol=1e-8
    )
    torch.testing.assert_close(
        grad, torch.tensor([[-0.005, 0.0]]), rtol=1e-6, atol=1e-8
    )
    stats = ctl.advance(True)
    assert stats["entropy_accepted_tokens"].item() == 1
    assert stats["entropy_accepted"].item() == pytest.approx(0.1)
    assert stats["entropy_loss"].item() == pytest.approx(-0.0005)
    assert stats["entropy_alpha_next"].item() == pytest.approx(0.015)


def test_entropy_actor_opt_in_and_distillation_guard():
    config = _actor_config()
    actor = PPOActor(config, engine=None)
    assert actor._entropy_controller.target == 0.25
    with pytest.raises(ValueError, match="distillation"):
        actor.configure_mopd_loss(MOPDLossConfig())
    for field in ("teacher_logp", "mopd_teacher_logp_sum"):
        with pytest.raises(ValueError, match="distillation"):
            grpo_loss_fn(
                torch.zeros(1),
                torch.ones(1),
                {field: torch.ones(1)},
                eps_clip=0.2,
                eps_clip_higher=None,
                c_clip=None,
                entropy_controller=actor._entropy_controller,
            )


@pytest.mark.parametrize(
    "option,value",
    [
        ("entropy_requires_grad", False),
        ("mtp_only", True),
        ("is_critic", True),
        ("lm_head_loss_chunk_size", 1024),
        ("ppo_n_minibatches", 2),
        ("loss_aggregation", "seq_mean"),
        ("enable_tree_training", True),
    ],
)
def test_entropy_rejects_incompatible_update_paths(option, value):
    mcore = MegatronEngineConfig(entropy_requires_grad=True)
    kwargs = {}
    if hasattr(mcore, option):
        setattr(mcore, option, value)
    else:
        kwargs[option] = value
    with pytest.raises(ValueError, match="Adaptive entropy"):
        _actor_config(megatron=mcore, **kwargs)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
def test_zero_bonus_preserves_policy_loss_and_gradient(invalid):
    controller = AdaptiveEntropy(AdaptiveEntropyConfig(target=0.3))
    controller.sync_mask = Mock(
        side_effect=AssertionError("Inactive bonus must not broadcast")
    )
    logp = torch.tensor([[-1.0]], requires_grad=True)
    h = torch.tensor([[invalid]], requires_grad=True)
    controller.begin(h.device)
    batch = {
        "logprobs": logp.detach(),
        "loss_mask": torch.ones_like(logp, dtype=torch.bool),
        "advantages": torch.ones_like(logp),
        "input_ids": torch.tensor([[1]]),
        "versions": torch.zeros_like(logp, dtype=torch.long),
    }

    def compute(ctl):
        with patch("areal.trainer.ppo.actor.stats_tracker"):
            loss = grpo_loss_fn(
                logp,
                h,
                batch,
                eps_clip=0.2,
                eps_clip_higher=None,
                c_clip=None,
                use_decoupled_loss=True,
                prox_logp_method="reuse_train_logp",
                entropy_controller=ctl,
            )
        grad, entropy_grad = torch.autograd.grad(loss, (logp, h), allow_unused=True)
        assert entropy_grad is None
        return loss, grad

    torch.testing.assert_close(compute(controller), compute(None), rtol=0, atol=0)
    metrics = controller.advance(True)
    assert metrics["entropy_loss"] == 0
    assert metrics["entropy_accepted_tokens"] == 1
    assert metrics["entropy_alpha_next"] == 0


@pytest.mark.parametrize("cut", [1, 3, 4, 5])
def test_entropy_resume_matches_continuous_updates(tmp_path, cut):
    settings = AdaptiveEntropyConfig(
        target=0.3, initial=0.0005, increment=0.0005, maximum=0.002
    )
    mask = torch.tensor([True])

    def step(ctl, value):
        ctl.begin(mask.device)
        ctl.penalty(torch.tensor([value], requires_grad=True), mask, TokenMean(mask))
        return ctl.advance(True)

    feedback = [0.1, 0.2, 0.1, 0.31, 0.29, 0.35, 0.4, 0.2]
    continuous = AdaptiveEntropy(settings)
    for value in feedback[:cut]:
        step(continuous, value)
    path = tmp_path / "state.pt"
    torch.save(continuous.state_dict(), path)
    resumed = AdaptiveEntropy(settings)
    resumed.load_state_dict(torch.load(path, weights_only=True))
    for value in feedback[cut:]:
        torch.testing.assert_close(
            step(resumed, value), step(continuous, value), rtol=0, atol=0
        )
    resumed.load_state_dict({})
    assert resumed.state_dict() == AdaptiveEntropy(settings).state_dict()
