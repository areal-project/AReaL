# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
import torch
from omegaconf import OmegaConf

from areal.api.cli_args import (
    DatasetSourceConfig,
    InferenceEngineConfig,
    MOPDConfig,
    MOPDLossConfig,
    MOPDTeacherEngineConfig,
    MOPDTeacherSpec,
    NormConfig,
    PPOActorConfig,
    PPOConfig,
    RejectionSamplingConfig,
    SchedulingSpec,
    SchedulingStrategy,
    TrainDatasetConfig,
)
from areal.trainer.mopd.execution import MOPDExecutionPlan
from areal.trainer.ppo.actor import PPOActor, grpo_loss_fn
from areal.trainer.ppo.loss import ActorLoss
from areal.trainer.ppo.loss_functions import reference_kl_loss
from areal.trainer.ppo.loss_reduction import (
    PG_TOKEN_WEIGHTS,
    prepare_policy_gradient_batch,
)
from areal.trainer.rl_trainer import _requires_reference_model
from areal.utils.data import TrajBatchMeta, pack_tensor_dict
from areal.utils.stats_tracker import DistributedStatsTracker

MEGATRON_BACKEND = "megatron:(attn:d1p1t2c2|ffn:d1p1e4)"
STUDENT = [[-1.0, -2.0, -0.5, -3.0]]
REF = [[-0.2, -3.5, -0.5, -1.5]]
TEACHER = [[-0.4, -1.0, -0.8, -0.9]]


def _tensor(values, *, dtype=torch.float64):
    if isinstance(values, torch.Tensor):
        return values.detach().clone().to(dtype=dtype)
    return torch.tensor(values, dtype=dtype)


def _rl_input_data(student, ref=REF, *, dtype=torch.float64, **overrides):
    detached = _tensor(student, dtype=dtype)
    data = {
        "logprobs": detached.clone(),
        "prox_logp": detached.clone(),
        "advantages": torch.zeros_like(detached),
        "loss_mask": torch.ones_like(detached, dtype=torch.bool),
    }
    if ref is not None:
        data["ref_logp"] = _tensor(ref, dtype=dtype)
    data.update(overrides)
    return data


@contextmanager
def _capture_loss_stats(tracker):
    with (
        patch("areal.trainer.ppo.actor.stats_tracker", tracker),
        patch("areal.trainer.ppo.loss.stats_tracker", tracker),
        patch("areal.trainer.ppo.loss_functions.stats_tracker", tracker),
    ):
        yield


def _loss_and_grad(
    student,
    input_data,
    *,
    dtype=torch.float64,
    eps_clip=0.2,
    eps_clip_higher=None,
    c_clip=None,
    **kwargs,
):
    logprobs = _tensor(student, dtype=dtype).requires_grad_()
    with _capture_loss_stats(MagicMock()):
        loss = grpo_loss_fn(
            logprobs=logprobs,
            entropy=torch.zeros_like(logprobs),
            input_data=input_data,
            eps_clip=eps_clip,
            eps_clip_higher=eps_clip_higher,
            c_clip=c_clip,
            **kwargs,
        )
    (grad,) = torch.autograd.grad(loss, logprobs)
    return loss.detach(), grad


def _mopd_config(**overrides) -> MOPDConfig:
    colocate = SchedulingStrategy(type="colocation", target="actor", fork=True)
    kwargs = {
        "teachers": {"t1": MOPDTeacherSpec(path="checkpoints/t1")},
        "teacher_groups": {"g1": {"t1": 1.0}},
        "teacher_engine": MOPDTeacherEngineConfig(
            backend=MEGATRON_BACKEND,
            optimizer=None,
            disable_dropout=True,
            scheduling_strategy=colocate,
        ),
    }
    kwargs.update(overrides)
    return MOPDConfig(**kwargs)


def _ppo_config(*, mopd: MOPDConfig | None = None, **overrides) -> PPOConfig:
    kwargs = {
        "experiment_name": "kl-loss-test",
        "trial_name": "trial0",
        **overrides,
    }
    if mopd is not None:
        colocate = SchedulingStrategy(type="colocation", target="actor", fork=True)
        kwargs.setdefault(
            "actor",
            PPOActorConfig(
                backend=MEGATRON_BACKEND,
                weight_update_mode="awex",
                scheduling_spec=(SchedulingSpec(port_count=3),),
            ),
        )
        kwargs.setdefault(
            "rollout",
            InferenceEngineConfig(
                backend="sglang:d4",
                scheduling_strategy=colocate,
            ),
        )
        kwargs["mopd"] = mopd
        kwargs.setdefault(
            "train_dataset",
            TrainDatasetConfig(
                sources=[
                    DatasetSourceConfig(
                        path="datasets/train",
                        type="rl",
                        teacher_group="g1",
                    )
                ]
            ),
        )
    return PPOConfig(**kwargs)


@pytest.mark.parametrize("kl_loss_type", ["low_var_kl", "k3"])
def test_explicit_kl_loss_k3_value_and_gradient(kl_loss_type):
    """low_var_kl/k3 computes Schulman non-negative k3 loss and exact gradient."""
    coef = 0.25
    data = _rl_input_data(STUDENT, REF)
    loss, grad = _loss_and_grad(
        STUDENT,
        data,
        use_kl_loss=True,
        kl_loss_coef=coef,
        kl_loss_type=kl_loss_type,
    )

    student = _tensor(STUDENT)
    ref = _tensor(REF)
    log_ratio = ref - student
    expected_token_kl = torch.exp(log_ratio) - log_ratio - 1.0
    expected_loss = coef * expected_token_kl.mean()
    expected_grad = (coef / student.numel()) * (1.0 - torch.exp(log_ratio))

    assert (expected_token_kl >= 0).all()
    torch.testing.assert_close(loss, expected_loss, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-12, atol=1e-12)
    assert torch.all(torch.sign(grad) == torch.sign(student - ref))


def test_k3_preserves_small_penalties_near_zero_in_float32():
    """Compare both signs of a small log-ratio against a float64 oracle."""
    x = torch.tensor([[-1.0, -1.0]], dtype=torch.float32, requires_grad=True)
    ref = x.detach() + torch.tensor([[1e-4, -1e-4]])
    with _capture_loss_stats(DistributedStatsTracker()):
        values = reference_kl_loss(
            outputs={"logprobs": x},
            batch={"ref_logp": ref},
            mask=torch.ones_like(x, dtype=torch.bool),
        )
    r = ref.double() - x.detach().double()
    expected = torch.exp(r) - r - 1.0
    torch.testing.assert_close(values.double(), expected, rtol=2e-3, atol=0)
    (grad,) = torch.autograd.grad(values.sum(), x)
    torch.testing.assert_close(grad.double(), 1.0 - torch.exp(r), rtol=2e-3, atol=0)


@pytest.mark.parametrize("kl_loss_type", ["k2", "mse"])
def test_explicit_kl_loss_k2_value_and_gradient(kl_loss_type):
    """k2/mse computes 0.5*(logp - ref)^2 with reverse-KL analytical gradient."""
    coef = 0.3
    data = _rl_input_data(STUDENT, REF)
    loss, grad = _loss_and_grad(
        STUDENT,
        data,
        use_kl_loss=True,
        kl_loss_coef=coef,
        kl_loss_type=kl_loss_type,
    )

    student = _tensor(STUDENT)
    ref = _tensor(REF)
    expected_loss = coef * (0.5 * (student - ref).square()).mean()
    expected_grad = (coef / student.numel()) * (student - ref)

    torch.testing.assert_close(loss, expected_loss, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kl_loss_type", ["k2", "mse"])
def test_k2_large_logprob_gap_preserves_quadratic_gradient(kl_loss_type):
    x = torch.tensor([[-26.0, -1.0]], requires_grad=True)
    with _capture_loss_stats(DistributedStatsTracker()):
        values = reference_kl_loss(
            outputs={"logprobs": x},
            batch={"ref_logp": x.detach().flip(-1)},
            mask=torch.ones_like(x, dtype=torch.bool),
            kl_loss_type=kl_loss_type,
        )
    torch.testing.assert_close(values, torch.full_like(x, 312.5))
    torch.testing.assert_close(
        torch.autograd.grad(values.sum(), x)[0], torch.tensor([[-25.0, 25.0]])
    )


@pytest.mark.parametrize("kl_loss_type", ["k2", "k3"])
@pytest.mark.parametrize("bad", [torch.inf, -torch.inf, torch.nan])
@pytest.mark.parametrize("field", ["logprobs", "ref_logp"])
def test_reference_kl_rejects_nonfinite_active_inputs(kl_loss_type, bad, field):
    inputs = {"logprobs": torch.tensor([-1.0]), "ref_logp": torch.tensor([-2.0])}
    inputs[field][0] = bad
    with (
        _capture_loss_stats(DistributedStatsTracker()),
        pytest.raises(RuntimeError, match="finite at active tokens"),
    ):
        reference_kl_loss(
            outputs={"logprobs": inputs["logprobs"]},
            batch={"ref_logp": inputs["ref_logp"]},
            mask=torch.tensor([True]),
            kl_loss_type=kl_loss_type,
        )


@pytest.mark.parametrize("kl_loss_type", ["low_var_kl", "k2"])
def test_explicit_kl_loss_zero_when_policy_matches_reference(kl_loss_type):
    data = _rl_input_data(STUDENT, STUDENT)
    loss, grad = _loss_and_grad(
        STUDENT,
        data,
        use_kl_loss=True,
        kl_loss_coef=0.5,
        kl_loss_type=kl_loss_type,
    )

    torch.testing.assert_close(loss, torch.tensor(0.0, dtype=torch.float64))
    torch.testing.assert_close(grad, torch.zeros_like(grad))


@pytest.mark.parametrize("kl_loss_type", ["low_var_kl", "k2"])
def test_explicit_kl_loss_sanitizes_masked_nonfinite_entries(kl_loss_type):
    """Masked NaN/Inf positions cannot poison explicit KL loss or gradients."""
    clean_student = [[-1.0, 0.0, -0.5, 0.0]]
    student = [[-1.0, float("nan"), -0.5, float("-inf")]]
    ref = [[-0.2, float("inf"), -0.7, float("nan")]]
    mask = torch.tensor([[True, False, True, False]])
    data = _rl_input_data(clean_student, ref, loss_mask=mask)

    loss, grad = _loss_and_grad(
        student,
        data,
        use_kl_loss=True,
        kl_loss_coef=0.4,
        kl_loss_type=kl_loss_type,
    )

    assert torch.isfinite(loss)
    assert torch.isfinite(grad).all()
    torch.testing.assert_close(grad[~mask], torch.zeros(2, dtype=torch.float64))

    clean_data = _rl_input_data(clean_student, [[-0.2, 0.0, -0.7, 0.0]], loss_mask=mask)
    clean_loss, clean_grad = _loss_and_grad(
        clean_student,
        clean_data,
        use_kl_loss=True,
        kl_loss_coef=0.4,
        kl_loss_type=kl_loss_type,
    )
    torch.testing.assert_close(loss, clean_loss, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(grad[mask], clean_grad[mask], rtol=1e-12, atol=1e-12)


def test_k3_internal_log_ratio_clamp_is_not_an_output_clip():
    x = torch.tensor([-1.0], requires_grad=True)
    tracker = DistributedStatsTracker()
    with _capture_loss_stats(tracker):
        values = reference_kl_loss(
            outputs={"logprobs": x},
            batch={"ref_logp": torch.tensor([-26.0])},
            mask=torch.tensor([True]),
            kl_loss_clip=20.0,
        )
    # r = -25 is clamped to -20 before exp. The resulting penalty is below 20.
    assert values.item() == pytest.approx(19.0)
    assert torch.autograd.grad(values.sum(), x)[0].item() == 0.0
    assert tracker.export()["explicit_kl_clip_ratio/avg"] == 0.0


@pytest.mark.parametrize("kl_loss_type", ["low_var_kl", "k2"])
@pytest.mark.parametrize("kl_loss_clip", [10.0, None])
def test_explicit_kl_loss_is_finite_at_large_log_ratios(kl_loss_type, kl_loss_clip):
    student = [[-100.0, 50.0]]
    ref = [[100.0, -50.0]]
    data = _rl_input_data(student, ref)

    loss, grad = _loss_and_grad(
        student,
        data,
        use_kl_loss=True,
        kl_loss_coef=0.1,
        kl_loss_type=kl_loss_type,
        kl_loss_clip=kl_loss_clip,
    )

    assert torch.isfinite(loss)
    assert torch.isfinite(grad).all()


@pytest.mark.parametrize("mode", ["token_mean", "seq_mean", "prompt_mean", "constant"])
@pytest.mark.parametrize("kl_loss_type", ["low_var_kl", "k2"])
def test_explicit_kl_loss_respects_loss_aggregation_and_packed_parity(
    mode, kl_loss_type
):
    """Explicit KL loss follows pg_reduction across modes and padded/packed layouts."""
    student = [[-1.0, -2.0, -0.5, 0.0], [-0.4, -1.5, -2.5, -0.2], [-1.2, 0.0, 0.0, 0.0]]
    ref = [[-0.2, -2.5, -0.4, 0.0], [-0.8, -1.0, -1.5, -0.6], [-0.2, 0.0, 0.0, 0.0]]
    mask = torch.tensor(
        [
            [True, True, True, False],
            [True, True, True, True],
            [True, False, False, False],
        ]
    )
    data = _rl_input_data(student, ref, dtype=torch.float32, loss_mask=mask)
    prepared = prepare_policy_gradient_batch(
        data,
        mode=mode,
        group_sizes=[2, 1],
        divisor=4.0 if mode == "constant" else None,
    )
    loss_step = prepared.for_steps([data])[0]
    padded_loss, padded_grad = _loss_and_grad(
        student,
        data,
        dtype=torch.float32,
        use_kl_loss=True,
        kl_loss_coef=0.2,
        kl_loss_type=kl_loss_type,
        loss_step=loss_step,
    )

    student_t = _tensor(student, dtype=torch.float32)
    ref_t = _tensor(ref, dtype=torch.float32)
    if kl_loss_type == "low_var_kl":
        ratio = torch.clamp(ref_t - student_t, min=-20.0, max=20.0)
        token_kl = torch.clamp(torch.exp(ratio) - ratio - 1.0, min=-10.0, max=10.0)
    else:
        ratio = student_t - ref_t
        token_kl = 0.5 * ratio.square()
    expected = 0.2 * loss_step.bind(data).aggregate(token_kl, mask)
    torch.testing.assert_close(padded_loss, expected, rtol=1e-5, atol=1e-6)

    packed_data = {
        "logprobs": data["logprobs"][mask],
        "prox_logp": data["prox_logp"][mask],
        "advantages": data["advantages"][mask],
        "ref_logp": data["ref_logp"][mask],
        "loss_mask": mask[mask],
        "cu_seqlens": torch.tensor([0, 3, 7, 8], dtype=torch.int32),
    }
    if PG_TOKEN_WEIGHTS in data:
        packed_data[PG_TOKEN_WEIGHTS] = data[PG_TOKEN_WEIGHTS][mask]
    packed_loss, packed_grad = _loss_and_grad(
        _tensor(student, dtype=torch.float32)[mask],
        packed_data,
        dtype=torch.float32,
        use_kl_loss=True,
        kl_loss_coef=0.2,
        kl_loss_type=kl_loss_type,
        loss_step=loss_step,
    )
    torch.testing.assert_close(packed_loss, padded_loss, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(packed_grad, padded_grad[mask], rtol=1e-5, atol=1e-6)


def test_explicit_kl_loss_keeps_original_denominator_with_version_mask():
    """policy_version_mask filters numerator tokens without shrinking denominator."""
    student = [[-1.0, -2.0, -0.5, -3.0]]
    ref = [[-0.2, -3.5, -0.5, -1.5]]
    version_mask = torch.tensor([[True, False, True, False]])
    data = _rl_input_data(student, ref, policy_version_mask=version_mask)

    loss, grad = _loss_and_grad(
        student,
        data,
        use_kl_loss=True,
        kl_loss_coef=0.4,
        kl_loss_type="k2",
    )

    student_t, ref_t = _tensor(student), _tensor(ref)
    expected_token_kl = torch.where(
        version_mask, 0.5 * (student_t - ref_t).square(), 0.0
    )
    expected_loss = 0.4 * expected_token_kl.sum() / 4
    expected_grad = torch.where(version_mask, 0.4 * (student_t - ref_t) / 4, 0.0)
    torch.testing.assert_close(loss, expected_loss, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-12, atol=1e-12)


def test_explicit_kl_loss_composes_with_joint_opd():
    """Explicit reference KL adds cleanly to Joint OPD (teacher_logp + RL)."""
    student_t = _tensor(STUDENT)
    ref_t = _tensor(REF)
    teacher_t = _tensor(TEACHER)
    data = _rl_input_data(
        STUDENT,
        REF,
        teacher_logp=teacher_t.clone(),
        rl_loss_weight=1.0,
        distill_loss_weight=0.5,
    )

    base_loss, base_grad = _loss_and_grad(STUDENT, data, use_kl_loss=False)
    kl_loss, kl_grad = _loss_and_grad(
        STUDENT,
        data,
        use_kl_loss=True,
        kl_loss_coef=0.2,
        kl_loss_type="low_var_kl",
    )

    log_ratio = ref_t - student_t
    expected_kl = 0.2 * (torch.exp(log_ratio) - log_ratio - 1.0).mean()
    expected_kl_grad = (0.2 / student_t.numel()) * (1.0 - torch.exp(log_ratio))
    torch.testing.assert_close(kl_loss, base_loss + expected_kl, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(
        kl_grad, base_grad + expected_kl_grad, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("rl_coefficient", [1.0, 0.0])
def test_explicit_kl_loss_composes_with_joint_and_pure_mopd(rl_coefficient):
    """Both Joint MOPD and Pure MOPD early-return paths add explicit reference KL loss."""
    mopd_cfg = MOPDLossConfig(
        rl_coefficient=rl_coefficient,
        distillation_coefficient=0.5,
    )
    student_t = _tensor(STUDENT)
    ref_t = _tensor(REF)
    data = _rl_input_data(
        STUDENT,
        REF,
        mopd_teacher_logp_sum=_tensor(TEACHER),
        mopd_teacher_weight_sum=torch.ones_like(student_t),
        mopd_behavior_logprobs=student_t.clone(),
    )

    base_loss, base_grad = _loss_and_grad(
        STUDENT,
        data,
        use_kl_loss=False,
        mopd_loss_config=mopd_cfg,
    )
    total_loss, total_grad = _loss_and_grad(
        STUDENT,
        data,
        use_kl_loss=True,
        kl_loss_coef=0.1,
        kl_loss_type="low_var_kl",
        mopd_loss_config=mopd_cfg,
    )

    log_ratio = ref_t - student_t
    expected_kl = 0.1 * (torch.exp(log_ratio) - log_ratio - 1.0).mean()
    expected_kl_grad = (0.1 / student_t.numel()) * (1.0 - torch.exp(log_ratio))
    torch.testing.assert_close(
        total_loss, base_loss + expected_kl, rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        total_grad, base_grad + expected_kl_grad, rtol=1e-12, atol=1e-12
    )


def test_explicit_kl_loss_validates_inputs():
    with pytest.raises(ValueError, match="requires 'ref_logp'"):
        _loss_and_grad(STUDENT, _rl_input_data(STUDENT, None), use_kl_loss=True)

    with pytest.raises(ValueError, match="ref_logp shape"):
        _loss_and_grad(
            STUDENT,
            _rl_input_data(STUDENT, [[-0.1, -0.2]]),
            use_kl_loss=True,
        )

    with pytest.raises(ValueError, match="Unsupported kl_loss_type"):
        _loss_and_grad(
            STUDENT,
            _rl_input_data(STUDENT, REF),
            use_kl_loss=True,
            kl_loss_type="k1",
        )

    for bad_clip in (0.0, -1.0, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="finite positive"):
            _loss_and_grad(
                STUDENT,
                _rl_input_data(STUDENT, REF),
                use_kl_loss=True,
                kl_loss_clip=bad_clip,
            )


def test_ppo_actor_and_ppo_config_explicit_kl_validation():
    default_actor = PPOActorConfig()
    assert default_actor.use_kl_loss is False
    assert default_actor.kl_loss_coef == 0.0
    assert default_actor.kl_loss_type == "low_var_kl"
    assert default_actor.kl_loss_clip == 10.0

    assert PPOActorConfig(kl_loss_clip=None).kl_loss_clip is None
    assert PPOActorConfig(kl_loss_clip=50.0).kl_loss_clip == 50.0
    for bad_clip in (0.0, -5.0, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="finite positive"):
            PPOActorConfig(kl_loss_clip=bad_clip)

    with pytest.raises(ValueError, match="explicit named actor.losses"):
        PPOActorConfig(
            kl_ctl=0.0,
            use_kl_loss=True,
            kl_loss_coef=0.001,
            losses={"policy": {"implementation": "policy"}},
        )

    for bad_kl_ctl in (
        0.1,
        -0.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
    ):
        with pytest.raises(ValueError, match="cannot be combined with actor.kl_ctl"):
            PPOActorConfig(kl_ctl=bad_kl_ctl, use_kl_loss=True, kl_loss_coef=0.001)

    with pytest.raises(ValueError, match="finite non-negative"):
        PPOActorConfig(kl_ctl=0.0, use_kl_loss=True, kl_loss_coef=-0.01)

    with pytest.raises(ValueError, match="finite non-negative"):
        PPOActorConfig(kl_ctl=0.0, use_kl_loss=True, kl_loss_coef=float("nan"))

    with pytest.raises(ValueError, match="finite non-negative"):
        PPOActorConfig(kl_ctl=0.0, use_kl_loss=True, kl_loss_coef=float("inf"))

    with pytest.raises(ValueError, match="finite non-negative"):
        PPOActorConfig(kl_ctl=0.0, use_kl_loss=True, kl_loss_coef=True)

    with pytest.raises(ValueError, match="kl_loss_type"):
        PPOActorConfig(kl_loss_type="k1")

    with patch("areal.api.cli_args.logger.warning") as mock_warn:
        cfg = PPOActorConfig(kl_ctl=0.0, use_kl_loss=True, kl_loss_coef=0.0)
        assert cfg.use_kl_loss is True
        mock_warn.assert_called_once()
        assert "kl_loss_coef=0.0" in mock_warn.call_args.args[0]

    with pytest.raises(ValueError, match="requires a reference model"):
        _ppo_config(
            actor=PPOActorConfig(kl_ctl=0.0, use_kl_loss=True, kl_loss_coef=0.001)
        )

    valid_ppo = _ppo_config(
        actor=PPOActorConfig(kl_ctl=0.0, use_kl_loss=True, kl_loss_coef=0.001),
        ref=PPOActorConfig(),
    )
    assert _requires_reference_model(valid_ppo) is True


@pytest.mark.parametrize(
    "implementation",
    ["reference_kl", "areal.trainer.ppo.loss_functions.reference_kl_loss"],
)
def test_named_reference_kl_requires_scoring_by_implementation(implementation):
    losses = {
        "policy": {},
        "anchor": {"implementation": implementation, "coefficient": 0.4},
    }
    with pytest.raises(ValueError, match="cannot be combined with actor.kl_ctl"):
        PPOActorConfig(losses=losses)
    with pytest.raises(ValueError, match="explicit named actor.losses"):
        PPOActorConfig(kl_ctl=0, use_kl_loss=True, losses=losses)
    actor = PPOActorConfig(kl_ctl=0, losses=losses)
    with pytest.raises(ValueError, match="requires a reference model"):
        _ppo_config(actor=actor)
    config = _ppo_config(actor=actor, ref=PPOActorConfig())
    assert _requires_reference_model(config)
    resolved = ActorLoss(OmegaConf.structured(actor))
    assert {term.name for term in resolved.terms} == {"policy", "anchor"}


@pytest.mark.parametrize(
    "spec", [{"enabled": False}, {"coefficient": 0}, {"implementation": "policy"}]
)
def test_inactive_named_reference_kl_skips_scoring(spec):
    actor = PPOActorConfig(
        kl_ctl=0,
        losses={"pg": {}, "reference_kl": {"implementation": "reference_kl", **spec}},
    )
    assert not _requires_reference_model(_ppo_config(actor=actor))
    assert not _requires_reference_model(_ppo_config(actor=actor, ref=PPOActorConfig()))


def test_named_reference_kl_reexport_cannot_bypass_scoring_validation():
    actor = PPOActorConfig(
        losses={"kl": {"implementation": "areal.trainer.ppo.loss.reference_kl_loss"}}
    )
    with pytest.raises(ValueError, match="implementation='reference_kl'"):
        ActorLoss(actor)


@pytest.mark.parametrize(
    "key,value", [("kl_loss_type", "k1"), ("kl_loss_clip", 0), ("kl_loss_clip", False)]
)
def test_named_reference_kl_validates_only_active_overrides(key, value):
    spec = {"implementation": "reference_kl", "kwargs": {key: value}}
    with pytest.raises(ValueError, match=key):
        PPOActorConfig(kl_ctl=0, losses={"anchor": spec})
    for disabled in ({"coefficient": 0}, {"enabled": False}):
        PPOActorConfig(losses={"pg": {}, "anchor": spec | disabled})


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("recompute", [False, True])
def test_non_decoupled_reference_kl_ignores_inherited_mask_and_rejects_explicit_mask(
    recompute,
    joint,
):
    opts = dict(
        backend=MEGATRON_BACKEND,
        weight_update_mode="awex",
        scheduling_spec=(SchedulingSpec(port_count=3),),
        kl_ctl=0,
        recompute_logprob=recompute,
        use_decoupled_loss=False,
        rejection_sampling=RejectionSamplingConfig(action="mask", upper=2),
    )

    def config(kwargs):
        losses = {"pg": {}, "kl": {"implementation": "reference_kl", "kwargs": kwargs}}
        mopd = None
        if joint:
            losses["distill"] = {
                "implementation": "mopd",
                "kwargs": {"rejection_sampling": None},
            }
            mopd = _mopd_config(loss=MOPDLossConfig(rl_coefficient=1))
        return _ppo_config(
            actor=PPOActorConfig(**opts, losses=losses),
            ref=PPOActorConfig(backend=MEGATRON_BACKEND),
            mopd=mopd,
        )

    inherited = ActorLoss(config({}).actor)
    kl = next(t for t in inherited.terms if t.name == "kl")
    assert kl.function.keywords["rejection_sampling"] is None
    with pytest.raises(ValueError, match="reference_kl.*rejection_sampling"):
        config({"rejection_sampling": {"action": "mask", "upper": 2}})
    config({"rejection_sampling": None})
    config({"rejection_sampling": {"action": "clamp", "upper": 2}})


@pytest.mark.parametrize("mode", ["inherit", "mapping", "explicit", "off"])
def test_pure_mopd_reference_kl_can_filter_with_recomputed_scores(mode):
    rejection = {"action": "mask", "upper": 2.0}
    kwargs = (
        {}
        if mode in ("inherit", "mapping")
        else {"rejection_sampling": rejection if mode == "explicit" else None}
    )
    actor = PPOActorConfig(
        backend=MEGATRON_BACKEND,
        weight_update_mode="awex",
        scheduling_spec=(SchedulingSpec(port_count=3),),
        kl_ctl=0,
        use_decoupled_loss=False,
        recompute_logprob=True,
        rejection_sampling=rejection
        if mode == "mapping"
        else RejectionSamplingConfig(**rejection),
        losses={
            "distill": {
                "implementation": "mopd",
                "kwargs": {"rejection_sampling": None},
            },
            "kl": {"implementation": "reference_kl", "kwargs": kwargs},
        },
    )
    config = _ppo_config(
        actor=actor, mopd=_mopd_config(), ref=PPOActorConfig(backend=MEGATRON_BACKEND)
    )
    plan = MOPDExecutionPlan.from_config(config)
    assert plan.requires_prox_logp is (mode != "off")
    worker = PPOActor(config.actor, engine=None)
    worker.configure_mopd_loss(config.mopd.loss)
    x = torch.tensor([[-1.0, -1.0]], requires_grad=True)
    data = dict(
        logprobs=torch.tensor([[-1.0, -4.0]]),
        ref_logp=x.detach() - 1,
        loss_mask=torch.tensor([[0, 1]]),
        mopd_teacher_logp_sum=x.detach() - 1,
        mopd_teacher_weight_sum=torch.ones_like(x),
    )
    if plan.requires_prox_logp:
        data["prox_logp"] = x.detach()
    data = worker._prepare_mopd_batch(data)
    step = worker.actor_loss.prepare(data).for_steps([data])[0]
    tracker = DistributedStatsTracker()
    with _capture_loss_stats(tracker):
        losses = step(x, x * 0, data)
    assert tracker.export()["kl/n_kl_tokens"] == (1 if mode == "off" else 0)
    assert (losses["kl"].item() > 0) == (mode == "off")


@pytest.mark.parametrize("action", ["mask", "clamp"])
def test_named_reference_kl_plans_pure_mopd_scoring_and_filter(action):
    actor = PPOActorConfig(
        backend=MEGATRON_BACKEND,
        weight_update_mode="awex",
        scheduling_spec=(SchedulingSpec(port_count=3),),
        use_decoupled_loss=True,
        kl_ctl=0,
        losses={
            "distill": {"implementation": "mopd"},
            "anchor": {
                "implementation": "reference_kl",
                "kwargs": {"rejection_sampling": {"action": action, "upper": 2.0}},
            },
        },
    )
    mopd = _mopd_config(
        loss=MOPDLossConfig(rl_coefficient=0, distillation_coefficient=1)
    )
    with pytest.raises(ValueError, match="ref._version"):
        _ppo_config(
            actor=actor,
            mopd=mopd,
            ref=PPOActorConfig(backend=MEGATRON_BACKEND, _version="v2"),
        )
    config = _ppo_config(
        actor=actor, mopd=mopd, ref=PPOActorConfig(backend=MEGATRON_BACKEND)
    )
    plan = MOPDExecutionPlan.from_config(config)
    assert plan.requires_ref and not plan.requires_rl
    assert plan.requires_prox_logp is (action == "mask")


@pytest.mark.parametrize("kl_loss_type", ["k2", "k3"])
@pytest.mark.parametrize(
    "mode", ["token_mean", "seq_mean", "constant", "prompt_mean", "turn_mean"]
)
@pytest.mark.parametrize("packed", [False, True])
def test_named_reference_kl_matches_legacy_loss_grad_and_stats(
    kl_loss_type, mode, packed
):
    rejection = RejectionSamplingConfig(action="mask", upper=2.0)
    actor = PPOActorConfig(
        kl_ctl=0,
        kl_loss_type=kl_loss_type,
        kl_loss_clip=0.1,
        use_decoupled_loss=True,
        rejection_sampling=rejection,
        loss_aggregation=mode,
        loss_aggregation_divisor=4 if mode == "constant" else None,
        losses={
            "pg": {},
            "anchor": {"implementation": "reference_kl", "coefficient": 0.4},
        },
    )
    student = _tensor(
        [[-1, -2, -0.5, 0], [-1, -1, -1, 0], [-1, -2, 0, 0]], dtype=torch.float32
    )
    data = _rl_input_data(
        student,
        [[-0.2, -3.5, -0.5, 0], [-1.1, -2, -1, 0], [-1.3, -1.5, 0, 0]],
        dtype=torch.float32,
        advantages=torch.ones_like(student),
        attention_mask=torch.tensor(
            [[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 1, 0]], dtype=torch.bool
        ),
        loss_mask=torch.tensor(
            [[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 0, 0]], dtype=torch.bool
        ),
        policy_version_mask=torch.tensor(
            [[1, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 0]], dtype=torch.bool
        ),
        turn_ids=torch.tensor([[-1, 0, 0, 1], [-1, 0, 1, -1], [-1, 0, 0, -1]]),
        prox_logp=student + torch.tensor([[0, 2, 0, 0], [0, 0, 0, 0], [0, 2, 0, 0]]),
    )
    # Split the second prompt across optimizer steps after preparing both losses.
    legacy = prepare_policy_gradient_batch(
        data, mode=mode, group_sizes=[1, 2], divisor=actor.loss_aggregation_divisor
    )
    named = ActorLoss(actor).prepare(data, [1, 2])
    batches = [
        {key: value[rows] for key, value in data.items()}
        for rows in (slice(0, 2), slice(2, 3))
    ]
    tracker = DistributedStatsTracker()
    for batch, legacy_step, named_step in zip(
        batches, legacy.for_steps(batches), named.for_steps(batches), strict=True
    ):
        if packed:
            batch = pack_tensor_dict(batch)
        x = batch["logprobs"].clone().requires_grad_()
        with _capture_loss_stats(tracker):
            expected = grpo_loss_fn(
                x,
                x * 0,
                batch,
                eps_clip=0.2,
                eps_clip_higher=None,
                c_clip=None,
                loss_step=legacy_step,
                use_kl_loss=True,
                kl_loss_type=kl_loss_type,
                kl_loss_coef=0.4,
                kl_loss_clip=0.1,
                use_decoupled_loss=True,
                rejection_sampling=rejection,
            )
            numerators = named_step(x, x * 0, batch)
        weights = named_step.loss_weight(batch)
        actual = sum(value / weights[key] for key, value in numerators.items())
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0]
        )
    stats = tracker.export()
    assert stats["anchor/loss/avg"] == pytest.approx(
        stats["weighted_explicit_kl_loss/avg"]
    )
    for key in ("explicit_kl_loss/avg", "explicit_kl_clip_ratio/avg"):
        assert stats[f"anchor/{key}"] == pytest.approx(stats[key])


def test_named_reference_kl_uses_term_mask_and_overrides_actor_defaults():
    actor = PPOActorConfig(
        kl_ctl=0,
        kl_loss_type="k3",
        kl_loss_coef=0.9,
        losses={
            "anchor": {
                "implementation": "reference_kl",
                "coefficient": 0.4,
                "mask_key": "anchor_mask",
                "kwargs": {"kl_loss_type": "k2"},
            }
        },
    )
    x = torch.tensor([[-1.0, -1.0, -1.0]], requires_grad=True)
    ref = torch.tensor([[-2.0, float("nan"), -1.0]], requires_grad=True)
    data = {
        "loss_mask": torch.ones_like(x, dtype=torch.bool),
        "ref_logp": ref,
        "anchor_mask": torch.tensor([[1, 0, 1]], dtype=torch.bool),
    }
    step = ActorLoss(actor).prepare(data).for_steps([data])[0]
    tracker = DistributedStatsTracker()
    with _capture_loss_stats(tracker):
        loss = step(x, x * 0, data)["anchor"] / step.loss_weight(data)["anchor"]
    loss.backward()
    assert ref.grad is None
    torch.testing.assert_close(x.grad, torch.tensor([[0.2, 0.0, 0.0]]))
    assert tracker.export()["anchor/loss/avg"] == pytest.approx(0.1)


@pytest.mark.parametrize("enabled", [False, True])
def test_explicit_kl_contribution_only_logged_when_enabled(enabled):
    tracker = DistributedStatsTracker()
    x = _tensor(STUDENT, dtype=torch.float32)
    with _capture_loss_stats(tracker):
        grpo_loss_fn(
            x,
            x * 0,
            _rl_input_data(x, dtype=x.dtype),
            eps_clip=0.2,
            eps_clip_higher=None,
            c_clip=None,
            use_kl_loss=enabled,
            kl_loss_coef=0.0,
        )
    stats = tracker.export()
    if enabled:
        assert stats["weighted_explicit_kl_loss/avg"] == 0.0
    else:
        assert "weighted_explicit_kl_loss/avg" not in stats


def test_requires_reference_model_and_mopd_plan():
    no_ref = _ppo_config(actor=PPOActorConfig(kl_ctl=0.1, use_kl_loss=False), ref=None)
    assert _requires_reference_model(no_ref) is False

    kl_ctl_only = _ppo_config(
        actor=PPOActorConfig(kl_ctl=0.001, use_kl_loss=False), ref=PPOActorConfig()
    )
    assert _requires_reference_model(kl_ctl_only) is True

    kl_loss_only = _ppo_config(
        actor=PPOActorConfig(kl_ctl=0.0, use_kl_loss=True, kl_loss_coef=0.001),
        ref=PPOActorConfig(),
    )
    assert _requires_reference_model(kl_loss_only) is True

    pure_mopd_default = _ppo_config(
        mopd=_mopd_config(
            loss=MOPDLossConfig(rl_coefficient=0.0, distillation_coefficient=1.0)
        ),
        ref=PPOActorConfig(backend=MEGATRON_BACKEND),
    )
    plan_default = MOPDExecutionPlan.from_config(pure_mopd_default)
    assert plan_default is not None
    assert plan_default.requires_ref is False

    pure_mopd_with_kl_loss = _ppo_config(
        mopd=_mopd_config(
            loss=MOPDLossConfig(rl_coefficient=0.0, distillation_coefficient=1.0)
        ),
        actor=PPOActorConfig(
            backend=MEGATRON_BACKEND,
            weight_update_mode="awex",
            scheduling_spec=(SchedulingSpec(port_count=3),),
            kl_ctl=0.0,
            use_kl_loss=True,
            kl_loss_coef=0.01,
        ),
        ref=PPOActorConfig(backend=MEGATRON_BACKEND),
    )
    plan_kl_loss = MOPDExecutionPlan.from_config(pure_mopd_with_kl_loss)
    assert plan_kl_loss is not None
    assert plan_kl_loss.requires_ref is True

    # MOPD with both teacher scoring and reference scoring requires v1 ref.
    with pytest.raises(ValueError, match="requires ref._version='v1'"):
        _ppo_config(
            mopd=_mopd_config(
                loss=MOPDLossConfig(rl_coefficient=0.0, distillation_coefficient=1.0)
            ),
            actor=PPOActorConfig(
                backend=MEGATRON_BACKEND,
                weight_update_mode="awex",
                scheduling_spec=(SchedulingSpec(port_count=3),),
                kl_ctl=0.0,
                use_kl_loss=True,
                kl_loss_coef=0.01,
            ),
            ref=PPOActorConfig(backend=MEGATRON_BACKEND, _version="v2"),
        )

    with pytest.raises(ValueError, match="requires ref._version='v1'"):
        _ppo_config(
            mopd=_mopd_config(
                loss=MOPDLossConfig(rl_coefficient=1.0, distillation_coefficient=1.0)
            ),
            actor=PPOActorConfig(
                backend=MEGATRON_BACKEND,
                weight_update_mode="awex",
                scheduling_spec=(SchedulingSpec(port_count=3),),
                kl_ctl=0.01,
            ),
            ref=PPOActorConfig(backend=MEGATRON_BACKEND, _version="v2"),
        )

    # Inactive ref (Pure MOPD without explicit KL) or inactive teacher (pure RL)
    # should still allow a v2 ref config.
    pure_mopd_unused_v2_ref = _ppo_config(
        mopd=_mopd_config(
            loss=MOPDLossConfig(rl_coefficient=0.0, distillation_coefficient=1.0)
        ),
        ref=PPOActorConfig(backend=MEGATRON_BACKEND, _version="v2"),
    )
    assert MOPDExecutionPlan.from_config(pure_mopd_unused_v2_ref).requires_ref is False

    pure_rl_mopd_v2_ref = _ppo_config(
        mopd=_mopd_config(
            loss=MOPDLossConfig(rl_coefficient=1.0, distillation_coefficient=0.0)
        ),
        actor=PPOActorConfig(
            backend=MEGATRON_BACKEND,
            weight_update_mode="awex",
            scheduling_spec=(SchedulingSpec(port_count=3),),
            kl_ctl=0.0,
            use_kl_loss=True,
            kl_loss_coef=0.01,
        ),
        ref=PPOActorConfig(backend=MEGATRON_BACKEND, _version="v2"),
    )
    plan_pure_rl = MOPDExecutionPlan.from_config(pure_rl_mopd_v2_ref)
    assert plan_pure_rl is not None
    assert plan_pure_rl.requires_teacher_scoring is False
    assert plan_pure_rl.requires_ref is True


@pytest.mark.parametrize("named", [False, True])
def test_advantage_pipeline_with_kl_ctl_zero_preserves_ref_logp(named):
    """Keep finite reference scores and sanitize non-finite padding before validation."""
    seq_len = 9
    ref_logp = torch.full((2, seq_len), -0.4)
    ref_logp[1, -1] = -torch.inf  # masked after next-token alignment
    ref_copy = ref_logp.clone()
    data = {
        "input_ids": torch.ones(2, seq_len, dtype=torch.long),
        "attention_mask": torch.ones(2, seq_len, dtype=torch.bool),
        "loss_mask": torch.tensor(
            [[0, 1, 1, 1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1, 1, 1, 1]]
        ),
        "logprobs": torch.full((2, seq_len), -0.8),
        "ref_logp": ref_logp,
        "rewards": torch.tensor([1.0, 0.0]),
        "is_truncated": torch.zeros(2, dtype=torch.bool),
    }
    meta = TrajBatchMeta(
        n_trajs=1,
        traj_group_sizes=[2],
        traj_seqlens=[seq_len],
    )
    cfg = PPOActorConfig(
        kl_ctl=0.0,
        use_kl_loss=not named,
        kl_loss_coef=0.001 if not named else 0.0,
        losses={"pg": {}, "kl": {"implementation": "reference_kl"}} if named else {},
        reward_norm=NormConfig(mean_level="group", std_level="group", group_size=2),
        adv_norm=None,
    )
    out = PPOActor(cfg, engine=None)._compute_advantages(data, meta=meta)

    torch.testing.assert_close(ref_logp, ref_copy, rtol=0, atol=0)
    ref_copy[1, -1] = 0.0
    torch.testing.assert_close(out["ref_logp"], ref_copy, rtol=0, atol=0)
    assert out["kl_rewards"].dtype == torch.float32
    torch.testing.assert_close(
        out["kl_rewards"], torch.zeros_like(out["kl_rewards"]), rtol=0, atol=0
    )
    active = out["loss_mask"].bool()
    assert abs(out["advantages"][active].mean().item()) < 1e-6


@pytest.mark.parametrize("pure_mopd", [False, True])
def test_grpo_loss_fn_logs_explicit_kl_stats(pure_mopd):
    """stats_tracker records explicit_kl_loss and kl_loss_coef on both RL and Pure MOPD paths."""
    tracker = DistributedStatsTracker()
    student_t = _tensor(STUDENT, dtype=torch.float32)
    ref_t = _tensor(REF, dtype=torch.float32)
    data = _rl_input_data(STUDENT, REF, dtype=torch.float32)
    kwargs = {}
    if pure_mopd:
        data.update(
            mopd_teacher_logp_sum=_tensor(TEACHER, dtype=torch.float32),
            mopd_teacher_weight_sum=torch.ones_like(student_t),
            mopd_behavior_logprobs=student_t.clone(),
        )
        kwargs["mopd_loss_config"] = MOPDLossConfig(
            rl_coefficient=0.0, distillation_coefficient=1.0
        )

    with _capture_loss_stats(tracker):
        grpo_loss_fn(
            logprobs=student_t.clone().requires_grad_(),
            entropy=torch.zeros_like(student_t),
            input_data=data,
            eps_clip=0.2,
            eps_clip_higher=None,
            c_clip=None,
            use_kl_loss=True,
            kl_loss_coef=0.02,
            kl_loss_type="low_var_kl",
            **kwargs,
        )

    stats = tracker.export(reset=True)
    log_ratio = ref_t - student_t
    expected_avg = (torch.exp(log_ratio) - log_ratio - 1.0).mean().item()
    assert stats["explicit_kl_loss/avg"] == pytest.approx(expected_avg, rel=1e-5)
    assert stats["weighted_explicit_kl_loss/avg"] == pytest.approx(0.02 * expected_avg)
    assert stats["kl_loss_coef"] == pytest.approx(0.02, rel=1e-6)


@pytest.mark.parametrize("mode,denominator", [("token_mean", 5), ("seq_mean", 3)])
def test_weighted_explicit_kl_across_unequal_microbatches(mode, denominator):
    """Only the first response contributes KL across five tokens in three responses."""
    student = [[-1.0, -1.0], [-1.0, -1.0], [-1.0, -1.0]]
    ref = [[-2.0, -1.0], [-1.0, -1.0], [-1.0, -1.0]]
    mask = torch.tensor([[1, 0], [1, 1], [1, 1]], dtype=torch.bool)
    data = _rl_input_data(student, ref, dtype=torch.float32, loss_mask=mask)
    prepared = prepare_policy_gradient_batch(data, mode=mode)
    step = prepared.for_steps([data])[0]
    actor = PPOActorConfig(
        kl_ctl=0,
        kl_loss_type="k2",
        loss_aggregation=mode,
        losses={"anchor": {"implementation": "reference_kl", "coefficient": 0.4}},
    )
    named = ActorLoss(actor).prepare(data).for_steps([data])[0]
    tracker = DistributedStatsTracker()
    with _capture_loss_stats(tracker):
        for rows in (slice(0, 1), slice(1, 3)):
            batch = {key: value[rows] for key, value in data.items()}
            grpo_loss_fn(
                logprobs=batch["logprobs"],
                entropy=torch.zeros_like(batch["logprobs"]),
                input_data=batch,
                eps_clip=0.2,
                eps_clip_higher=None,
                c_clip=None,
                use_kl_loss=True,
                kl_loss_coef=0.4,
                kl_loss_type="k2",
                loss_step=step,
            )
            named(batch["logprobs"], torch.zeros_like(batch["logprobs"]), batch)
    for prefix in ("", "anchor/"):
        for key in ("explicit_kl_loss", "explicit_kl_clip_ratio", "n_kl_tokens"):
            assert prefix + key in tracker.compact_keys
    stats = tracker.export()
    assert stats["n_kl_tokens"] == stats["anchor/n_kl_tokens"] == 5
    assert stats["anchor/loss/avg"] == pytest.approx(0.4 * 0.5 / denominator)
    assert stats["explicit_kl_loss/avg"] == pytest.approx(0.5 / 5)
    assert stats["weighted_explicit_kl_loss/avg"] == pytest.approx(
        0.4 * 0.5 / denominator
    )


@pytest.mark.parametrize("cispo", [False, True])
@pytest.mark.parametrize(
    "action,upper_only", [("mask", True), ("clamp", True), ("mask", False)]
)
def test_reference_kl_uses_rejection_decision_not_underflowed_weight(
    cispo, action, upper_only
):
    # exp(-110) underflows to zero. Only a mask with a lower bound rejects it.
    x = torch.tensor([[-111.0]], requires_grad=True)
    rejection = RejectionSamplingConfig(
        action=action, upper=2.0, lower=None if upper_only else 0.5
    )
    data = _rl_input_data([[-1.0]], [[-110.0]], dtype=x.dtype, prox_logp=x.detach())
    common = dict(
        kl_loss_type="k2",
        use_decoupled_loss=True,
        rejection_sampling=rejection,
        use_cispo_loss=cispo,
        eps_clip_higher=2.0,
    )
    cfg = PPOActorConfig(
        kl_ctl=0.0,
        losses={"pg": {}, "kl": {"implementation": "reference_kl"}},
        **common,
    )
    named = ActorLoss(cfg).prepare(data).for_steps([data])[0]
    tracker = DistributedStatsTracker()
    with _capture_loss_stats(tracker):
        loss = grpo_loss_fn(
            x,
            x * 0,
            data,
            eps_clip=0.2,
            c_clip=None,
            use_kl_loss=True,
            kl_loss_coef=1.0,
            **common,
        )
        named_kl = named(x, x * 0, data)["kl"]
    expected = 0.5 if upper_only else 0.0
    for value in (loss, named_kl):
        assert value.item() == expected
        assert torch.autograd.grad(value, x)[0].item() == -2 * expected
    stats = tracker.export()
    assert stats["weighted_explicit_kl_loss/avg"] == stats["kl/loss/avg"] == expected
    for prefix in ("", "kl/"):
        assert stats[prefix + "n_kl_tokens"] == int(upper_only)
        for key in ("explicit_kl_loss", "explicit_kl_clip_ratio"):
            for suffix in ("avg", "min", "max"):
                assert (f"{prefix}{key}/{suffix}" in stats) == upper_only


@pytest.mark.parametrize("decoupled", [False, True])
@pytest.mark.parametrize("path", ["ppo", "cispo", "joint_mopd"])
def test_reference_kl_follows_decoupled_filtering_with_reused_logp(path, decoupled):
    """Only decoupled KL inherits rejection. Version masking always applies."""
    x = torch.tensor([[-1.0, -1.0]], requires_grad=True)
    data = _rl_input_data(
        [[-3.0, -3.0]],
        [[-2.0, -2.0]],
        dtype=x.dtype,
        policy_version_mask=torch.tensor([[True, False]]),
    )
    common = dict(
        kl_loss_type="k2",
        prox_logp_method="reuse_train_logp",
        use_decoupled_loss=decoupled,
        rejection_sampling=RejectionSamplingConfig(action="mask", upper=2.0),
        use_cispo_loss=path == "cispo",
        eps_clip_higher=2.0,
    )
    mopd = None
    if path == "joint_mopd":
        mopd = MOPDLossConfig(rl_coefficient=1.0)
        data.update(
            mopd_teacher_logp_sum=x.detach(),
            mopd_teacher_weight_sum=torch.ones_like(x),
            mopd_behavior_logprobs=data["logprobs"],
        )
    cfg = PPOActorConfig(
        kl_ctl=0.0,
        ppo_n_minibatches=1,
        recompute_logprob=False,
        losses={"kl": {"implementation": "reference_kl"}},
        **common,
    )
    named = ActorLoss(cfg).prepare(data).for_steps([data])[0]
    tracker = DistributedStatsTracker()
    with _capture_loss_stats(tracker):
        loss = grpo_loss_fn(
            x,
            x * 0,
            data,
            eps_clip=0.2,
            c_clip=None,
            use_kl_loss=True,
            kl_loss_coef=1.0,
            mopd_loss_config=mopd,
            **common,
        )
        named_kl = named(x, x * 0, data)["kl"] / named.loss_weight(data)["kl"]

    # exp(-1 - (-3)) exceeds 2. The original denominator counts both tokens.
    expected = 0.0 if decoupled else 0.25
    for value in (loss, named_kl):
        assert value.item() == expected
        (grad,) = torch.autograd.grad(value, x)
        torch.testing.assert_close(grad, torch.tensor([[2 * expected, 0.0]]))
    stats = tracker.export()
    assert stats["n_kl_tokens"] == stats["kl/n_kl_tokens"] == int(not decoupled)
    assert stats["weighted_explicit_kl_loss/avg"] == stats["kl/loss/avg"] == expected


@pytest.mark.parametrize("path", ["ppo", "cispo", "pure_mopd"])
def test_explicit_kl_loss_respects_rejection_sampling_mask(path):
    """Rejected tokens are excluded from both explicit KL numerator and logged avg."""
    student_t = _tensor(STUDENT, dtype=torch.float32)
    ref_t = _tensor(REF, dtype=torch.float32)
    # exp(prox_logp - old_logp) = [1.0, e^2, 1.0, e^2] -> tokens 1 and 3 rejected.
    prox_logp = student_t + _tensor([[0.0, 2.0, 0.0, 2.0]], dtype=torch.float32)
    expected_mask = torch.tensor([[True, False, True, False]])
    rejection_cfg = RejectionSamplingConfig(
        level="token",
        action="mask",
        metric="ratio",
        upper=2.0,
    )
    data = _rl_input_data(STUDENT, REF, dtype=torch.float32, prox_logp=prox_logp)
    kwargs = {
        "rejection_sampling": rejection_cfg,
        "use_decoupled_loss": path != "pure_mopd",
    }
    if path == "cispo":
        kwargs.update(use_cispo_loss=True, eps_clip=1.0, eps_clip_higher=4.0)
    elif path == "pure_mopd":
        data.update(
            mopd_teacher_logp_sum=_tensor(TEACHER, dtype=torch.float32),
            mopd_teacher_weight_sum=torch.ones_like(student_t),
            mopd_behavior_logprobs=student_t.clone(),
        )
        kwargs["mopd_loss_config"] = MOPDLossConfig(
            rl_coefficient=0.0, distillation_coefficient=1.0
        )

    base_loss, base_grad = _loss_and_grad(
        STUDENT, data, dtype=torch.float32, use_kl_loss=False, **kwargs
    )

    tracker = DistributedStatsTracker()
    logprobs = student_t.clone().requires_grad_()
    with _capture_loss_stats(tracker):
        total_loss = grpo_loss_fn(
            logprobs=logprobs,
            entropy=torch.zeros_like(logprobs),
            input_data=data,
            eps_clip=kwargs.pop("eps_clip", 0.2),
            eps_clip_higher=kwargs.pop("eps_clip_higher", None),
            c_clip=None,
            use_kl_loss=True,
            kl_loss_coef=0.4,
            kl_loss_type="k2",
            **kwargs,
        )
    (total_grad,) = torch.autograd.grad(total_loss, logprobs)

    expected_token_kl = torch.where(
        expected_mask, 0.5 * (student_t - ref_t).square(), 0.0
    )
    expected_kl_loss = 0.4 * expected_token_kl.sum() / 4
    expected_kl_grad = torch.where(expected_mask, 0.4 * (student_t - ref_t) / 4, 0.0)
    torch.testing.assert_close(
        total_loss.detach() - base_loss, expected_kl_loss, rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        total_grad - base_grad, expected_kl_grad, rtol=1e-5, atol=1e-6
    )

    stats = tracker.export(reset=True)
    expected_stat_avg = (
        (0.5 * (student_t - ref_t).square())[expected_mask].mean().item()
    )
    assert stats["explicit_kl_loss/avg"] == pytest.approx(expected_stat_avg, rel=1e-5)
    assert stats["weighted_explicit_kl_loss/avg"] == pytest.approx(
        expected_kl_loss.item()
    )
    assert stats["explicit_kl_clip_ratio/avg"] == pytest.approx(0.0, abs=1e-7)
    assert stats["kl_loss_coef"] == pytest.approx(0.4, rel=1e-6)


@pytest.mark.parametrize("pure_mopd", [False, True])
def test_explicit_kl_loss_k3_clip_config_and_clip_ratio(pure_mopd):
    """kl_loss_clip caps k3 output/gradient, None disables capping, and clip ratio ignores masked tokens."""
    # r = ref - student = [0.2, 1.0, 3.0, 5.0]:
    # token 2 has k3 = exp(3) - 4 ~= 16.086 > 10.0; token 3 is masked out.
    student = [[-1.0, -2.0, -4.0, -6.0]]
    ref = [[-0.8, -1.0, -1.0, -1.0]]
    mask = torch.tensor([[True, True, True, False]])
    student_t = _tensor(student, dtype=torch.float32)
    ref_t = _tensor(ref, dtype=torch.float32)
    data = _rl_input_data(student, ref, dtype=torch.float32, loss_mask=mask)
    kwargs = {}
    if pure_mopd:
        data.update(
            mopd_teacher_logp_sum=_tensor(TEACHER, dtype=torch.float32),
            mopd_teacher_weight_sum=torch.ones_like(student_t),
            mopd_behavior_logprobs=student_t.clone(),
        )
        kwargs["mopd_loss_config"] = MOPDLossConfig(
            rl_coefficient=0.0, distillation_coefficient=1.0
        )

    base_loss, base_grad = _loss_and_grad(
        student, data, dtype=torch.float32, use_kl_loss=False, **kwargs
    )

    def _run(kl_loss_clip):
        tracker = DistributedStatsTracker()
        logprobs = student_t.clone().requires_grad_()
        with _capture_loss_stats(tracker):
            total_loss = grpo_loss_fn(
                logprobs=logprobs,
                entropy=torch.zeros_like(logprobs),
                input_data=data,
                eps_clip=0.2,
                eps_clip_higher=None,
                c_clip=None,
                use_kl_loss=True,
                kl_loss_coef=0.3,
                kl_loss_type="low_var_kl",
                kl_loss_clip=kl_loss_clip,
                **kwargs,
            )
        (total_grad,) = torch.autograd.grad(total_loss, logprobs)
        return total_loss.detach() - base_loss, total_grad - base_grad, tracker.export()

    r = ref_t - student_t
    raw_k3 = torch.exp(r) - r - 1.0
    raw_grad = (0.3 / 3.0) * (1.0 - torch.exp(r))

    # Default clip=10.0: token 2 is capped at 10.0 and receives zero KL gradient.
    loss_capped, grad_capped, stats_capped = _run(10.0)
    expected_capped = torch.where(mask, torch.clamp(raw_k3, max=10.0), 0.0)
    expected_grad_capped = torch.where(
        mask & (raw_k3 <= 10.0), raw_grad, torch.zeros_like(raw_grad)
    )
    torch.testing.assert_close(
        loss_capped, 0.3 * expected_capped.sum() / 3.0, rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(grad_capped, expected_grad_capped, rtol=1e-5, atol=1e-6)
    assert grad_capped[0, 2].item() == 0.0
    assert stats_capped["explicit_kl_clip_ratio/avg"] == pytest.approx(
        1.0 / 3.0, rel=1e-5
    )

    # clip=None: output cap is disabled, token 2 keeps full k3 value and gradient.
    loss_uncapped, grad_uncapped, stats_uncapped = _run(None)
    expected_uncapped = torch.where(mask, raw_k3, 0.0)
    expected_grad_uncapped = torch.where(mask, raw_grad, torch.zeros_like(raw_grad))
    torch.testing.assert_close(
        loss_uncapped, 0.3 * expected_uncapped.sum() / 3.0, rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        grad_uncapped, expected_grad_uncapped, rtol=1e-5, atol=1e-6
    )
    assert grad_uncapped[0, 2].item() < -1.0
    assert stats_uncapped["explicit_kl_clip_ratio/avg"] == pytest.approx(0.0, abs=1e-7)

    # clip=20.0: above token 2's 16.086, so nothing clips.
    loss_high, grad_high, stats_high = _run(20.0)
    torch.testing.assert_close(loss_high, loss_uncapped, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(grad_high, grad_uncapped, rtol=1e-5, atol=1e-6)
    assert stats_high["explicit_kl_clip_ratio/avg"] == pytest.approx(0.0, abs=1e-7)
