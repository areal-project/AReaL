from unittest.mock import MagicMock, patch

import pytest
import torch

from areal.api.cli_args import MOPDLossConfig, PPOActorConfig, RejectionSamplingConfig
from areal.trainer.ppo.actor import (
    PPOActor,
    _policy_version_loss_mask,
    grpo_loss_fn,
)
from areal.trainer.ppo.loss_functions import mopd_loss, reference_kl_loss
from areal.trainer.ppo.loss_reduction import prepare_policy_gradient_batch
from areal.utils.data import pack_tensor_dict
from areal.utils.stats_tracker import DistributedStatsTracker


def test_version_mask_preserves_fresh_tokens_in_mixed_concat_history():
    versions = torch.tensor([[-1, -1, 44, 48, -1, 49, -1]])
    mask = torch.tensor([[0, 1, 1, 0, 1, 0, 0]], dtype=torch.bool)
    original = versions.clone()
    keep, aligned = _policy_version_loss_mask(versions, mask, 49, 1)
    assert keep.tolist() == [[False, False, True, False, True, False, False]]
    assert aligned.tolist() == [[-1, 44, 48, -1, 49, -1, -1]]
    torch.testing.assert_close(versions, original, rtol=0, atol=0)
    assert mask.sum() == 3


def test_version_mask_zero_lag_keeps_only_current_targets():
    keep, _ = _policy_version_loss_mask(
        torch.tensor([[-1, 48, 49, -1]]),
        torch.tensor([[1, 1, 1, 0]], dtype=torch.bool),
        49,
        0,
    )
    assert keep.tolist() == [[False, True, False, False]]


@pytest.mark.parametrize("versions", [None, torch.ones(1, 2), torch.ones(1, 3)])
def test_version_mask_invalid_metadata_raises(versions):
    with pytest.raises(ValueError, match="versions"):
        _policy_version_loss_mask(versions, torch.ones(1, 3).bool(), 5, 1)


@pytest.mark.parametrize("mode", ["token_mean", "seq_mean", "prompt_mean", "constant"])
@pytest.mark.parametrize("all_expired", [False, True])
def test_expired_tokens_have_zero_gradient_without_dropping_trajectory(
    mode, all_expired
):
    original_mask = torch.ones((1, 3), dtype=torch.bool)
    version_mask = torch.tensor([[False, not all_expired, False]])
    data = {
        "loss_mask": original_mask,
        "policy_version_mask": version_mask,
        "logprobs": torch.zeros((1, 3)),
        "advantages": torch.ones((1, 3)),
        "input_ids": torch.tensor([[10, 11, 12]]),
    }
    prepared = prepare_policy_gradient_batch(
        data, mode=mode, divisor=3 if mode == "constant" else None, group_sizes=[1]
    )
    step = prepared.for_steps([data])[0]
    logits = torch.zeros((1, 3), requires_grad=True)
    with patch("areal.trainer.ppo.actor.stats_tracker", MagicMock()):
        loss = grpo_loss_fn(
            logprobs=logits,
            entropy=torch.zeros_like(logits),
            input_data=data,
            eps_clip=0.2,
            eps_clip_higher=None,
            c_clip=None,
            use_decoupled_loss=True,
            prox_logp_method="reuse_train_logp",
            loss_step=step,
        )
    loss.backward()
    expected = torch.tensor([[0.0, 0.0 if all_expired else -1 / 3, 0.0]])
    torch.testing.assert_close(logits.grad, expected, rtol=1e-6, atol=1e-7)
    assert step.loss_weight(data) > 0
    assert data["input_ids"].tolist() == [[10, 11, 12]]
    assert original_mask.all()
    assert torch.isfinite(loss)


@pytest.mark.parametrize("enabled", [False, True])
def test_actor_version_mask_is_opt_in_and_applied_before_packing(enabled):
    engine = MagicMock()
    engine.get_version.return_value = 49
    engine.train_batch.return_value = {}
    actor = PPOActor(PPOActorConfig(backend="fsdp:d1"), engine)
    shape = (1, 4)
    data = {
        "input_ids": torch.tensor([[10, 11, 12, 13]]),
        "attention_mask": torch.ones(shape, dtype=torch.bool),
        "loss_mask": torch.tensor([[1, 1, 1, 0]], dtype=torch.bool),
        "input_token_loss_mask": torch.tensor([[0, 1, 1, 1]], dtype=torch.bool),
        "versions": torch.tensor([[-1, 44, 48, 49]], dtype=torch.int32),
        "advantages": torch.ones(shape),
        "kl_rewards": torch.zeros(shape),
        "tot_rewards": torch.zeros(shape),
        "rewards": torch.ones(1),
        "is_truncated": torch.tensor([False]),
    }
    tracker = DistributedStatsTracker()
    with (
        patch("areal.trainer.ppo.actor.stats_tracker", tracker),
        patch("areal.trainer.ppo.actor.stage_batch_for_engine"),
        patch(
            "areal.trainer.ppo.actor.split_training_batch_into_microbatches",
            return_value=[data],
        ),
    ):
        actor._ppo_update(data, **({"max_head_offpolicyness": 1} if enabled else {}))
    assert engine.train_batch.call_count == 1
    assert data["input_token_loss_mask"].tolist() == [[False, True, True, True]]
    metrics = tracker.export()
    assert metrics["update/version_stats/sample_staleness_theta_max"] == 5
    for age in (0, 1, 5):
        assert metrics[f"update/version_stats/age_{age}_fraction"] == pytest.approx(
            1 / 3
        )
    assert "update/version_filtered/version_stats/age_0_fraction" not in metrics
    if not enabled:
        assert "policy_version_mask" not in data
        assert "mtp_version_mask" not in data
        assert "update/version_filtered_fraction" not in metrics
        assert data["loss_mask"].tolist() == [[True, True, True, False]]
        return
    assert data["policy_version_mask"].tolist() == [[False, True, True, False]]
    assert data["mtp_version_mask"].tolist() == [[False, False, True, True]]
    assert (
        metrics["update/version_filtered/version_stats/sample_staleness_theta_max"] == 1
    )
    assert metrics["update/version_filtered_fraction"] == pytest.approx(1 / 3)
    packed = pack_tensor_dict(data)
    assert packed["policy_version_mask"].tolist() == [False, True, True, False]
    assert packed["mtp_version_mask"].tolist() == [False, False, True, True]


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("method", ["loglinear", "metrics"])
def test_actor_proximal_approximation_uses_target_versions(packed, method):
    """Use the sampled target's version across turn and sequence boundaries."""
    engine = MagicMock()
    engine.get_version.return_value = 4
    actor = PPOActor(
        PPOActorConfig(
            backend="fsdp:d1",
            use_decoupled_loss=True,
            prox_logp_method=method,
            ppo_n_minibatches=1,
        ),
        engine,
    )
    versions = torch.tensor([[-1, -1, 2, 2, -1, 3, 3], [-1, 2, 3, 0, 0, 0, 0]])
    expected_versions = torch.tensor(
        [[-1, 2, 2, -1, 3, 3, -1], [2, 3, -1, -1, -1, -1, -1]]
    )
    raw_mask = torch.tensor(
        [[0, 0, 1, 1, 0, 1, 1], [0, 1, 1, 0, 0, 0, 0]], dtype=torch.bool
    )
    loss_mask = raw_mask.roll(-1, dims=-1)
    proximal = torch.where(expected_versions == 2, -1.9, -2.0)
    data = {
        "input_ids": torch.arange(14).reshape(2, 7),
        "attention_mask": torch.arange(7)[None, :] < torch.tensor([[7], [3]]),
        "loss_mask": loss_mask,
        "versions": versions.clone(),
        "logprobs": torch.where(loss_mask, -2.0, 0.0),
        "advantages": -torch.ones((2, 7)),
        "kl_rewards": torch.zeros((2, 7)),
        "tot_rewards": torch.zeros((2, 7)),
        "rewards": torch.ones(2),
    }
    if method == "metrics":
        data["prox_logp"] = proximal

    def train_batch(batch, *, loss_fn, loss_weight_fn):
        if packed:
            batch = pack_tensor_dict(batch)
        mask = batch["loss_mask"]
        logprobs = torch.full_like(batch["logprobs"], -1.8, requires_grad=True)
        loss = loss_fn(logprobs, torch.zeros_like(logprobs), batch)
        loss.backward()

        expected_ratios = (-1.8 - proximal.flatten()[batch["input_ids"][mask]]).exp()
        torch.testing.assert_close(loss, expected_ratios.mean(), rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(
            logprobs.grad[mask], expected_ratios / 6, rtol=1e-6, atol=1e-7
        )
        assert not logprobs.grad[~mask].any()
        return {}

    engine.train_batch.side_effect = train_batch
    tracker = DistributedStatsTracker()
    with (
        patch("areal.trainer.ppo.actor.stats_tracker", tracker),
        patch("areal.trainer.ppo.actor.stage_batch_for_engine"),
    ):
        actor._ppo_update(data)

    engine.train_batch.assert_called_once()
    torch.testing.assert_close(data["versions"], versions, rtol=0, atol=0)
    torch.testing.assert_close(
        data["prediction_versions"], expected_versions, rtol=0, atol=0
    )
    metrics = tracker.export()
    assert metrics["update/compute_logp/loglinear/approx_logp/avg"] == pytest.approx(
        -1.95
    )
    if method == "metrics":
        assert metrics["update/compute_logp/loglinear/abs_error/avg"] == pytest.approx(
            0.0, abs=1e-7
        )


@pytest.mark.parametrize("all_expired", [False, True])
def test_pure_distillation_masks_expired_tokens_with_original_denominator(all_expired):
    logits = torch.zeros((1, 3), requires_grad=True)
    mask = torch.tensor([[False, not all_expired, False]])
    data = {
        "loss_mask": torch.ones((1, 3), dtype=torch.bool),
        "policy_version_mask": mask,
        "logprobs": torch.zeros((1, 3)),
        "mopd_behavior_logprobs": torch.zeros((1, 3)),
        "mopd_teacher_logp_sum": torch.ones((1, 3)),
        "mopd_teacher_weight_sum": torch.ones((1, 3)),
    }
    with patch("areal.trainer.ppo.actor.stats_tracker", MagicMock()):
        loss = grpo_loss_fn(
            logprobs=logits,
            entropy=torch.zeros_like(logits),
            input_data=data,
            eps_clip=0.2,
            eps_clip_higher=None,
            c_clip=None,
            mopd_loss_config=MOPDLossConfig(),
        )
    loss.backward()
    expected = torch.tensor([[0.0, 0.0 if all_expired else -1 / 3, 0.0]])
    torch.testing.assert_close(logits.grad, expected, rtol=1e-6, atol=1e-7)
    assert torch.isfinite(loss)


def test_pure_distillation_rejects_using_target_version():
    """The target version makes this token exceed the behavior-ratio bound."""
    logprobs = torch.tensor([[-1.8, -1.8]], requires_grad=True)
    behavior_logprobs = torch.tensor([[-2.0, 0.0]])
    data = {
        "loss_mask": torch.tensor([[True, False]]),
        "versions": torch.tensor([[-1, 2]]),
        "prediction_versions": torch.tensor([[2, -1]]),
        "logprobs": behavior_logprobs,
        "mopd_behavior_logprobs": behavior_logprobs,
        "mopd_teacher_logp_sum": torch.tensor([[-1.0, 0.0]]),
        "mopd_teacher_weight_sum": torch.tensor([[1.0, 0.0]]),
    }
    with patch("areal.trainer.ppo.actor.stats_tracker", MagicMock()):
        loss = grpo_loss_fn(
            logprobs=logprobs,
            entropy=torch.zeros_like(logprobs),
            input_data=data,
            eps_clip=0.2,
            eps_clip_higher=None,
            c_clip=None,
            rejection_sampling=RejectionSamplingConfig(upper=1.05),
            current_version=4,
            prox_logp_method="loglinear",
            use_decoupled_loss=True,
            mopd_loss_config=MOPDLossConfig(),
        )
    loss.backward()
    torch.testing.assert_close(loss, torch.zeros_like(loss), rtol=0, atol=0)
    torch.testing.assert_close(
        logprobs.grad, torch.zeros_like(logprobs), rtol=0, atol=0
    )


@pytest.mark.parametrize("loss_fn", [mopd_loss, reference_kl_loss])
def test_named_loss_rejection_uses_target_versions(loss_fn):
    """At version 4 the target ratios are exp(0.1) and 1, so only the first is rejected."""
    logprobs = torch.full((1, 3), -1.8, requires_grad=True)
    behavior = torch.full_like(logprobs, -2.0)
    batch = {
        "current_version": 4,
        "versions": torch.tensor([[-1, 2, 3]]),
        "prediction_versions": torch.tensor([[2, 3, -1]]),
        "logprobs": behavior,
        "ref_logp": torch.full_like(logprobs, -1.0),
        "mopd_behavior_logprobs": behavior,
        "mopd_teacher_logp_sum": torch.full_like(logprobs, -1.0),
        "mopd_teacher_weight_sum": torch.ones_like(logprobs),
    }
    with patch("areal.trainer.ppo.loss_functions.stats_tracker"):
        loss = loss_fn(
            outputs={"logprobs": logprobs},
            batch=batch,
            mask=torch.tensor([[True, True, False]]),
            rejection_sampling=RejectionSamplingConfig(upper=1.05),
            prox_logp_method="loglinear",
        )
    loss.sum().backward()
    expected = torch.tensor([[False, True, False]])
    torch.testing.assert_close(loss != 0, expected, rtol=0, atol=0)
    torch.testing.assert_close(logprobs.grad != 0, expected, rtol=0, atol=0)
