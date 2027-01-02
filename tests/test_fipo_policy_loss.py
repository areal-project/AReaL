# SPDX-License-Identifier: Apache-2.0

"""CPU checks for FIPO credit assignment, PPO gradients and actor integration."""

import math
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf

from areal.api.cli_args import (
    GRPOConfig,
    LossTermConfig,
    PPOActorConfig,
    RejectionSamplingConfig,
    parse_cli_args,
    to_structured_cfg,
)
from areal.trainer.ppo.actor import grpo_loss_fn
from areal.trainer.ppo.fipo import (
    FipoConfig,
    compute_discounted_future_kl,
    compute_fipo_influence,
    fipo_loss_fn,
)
from areal.trainer.ppo.loss import ActorLoss
from areal.trainer.ppo.loss_reduction import prepare_policy_gradient_batch
from areal.trainer.ppo.policy_loss import compute_policy_surrogate
from areal.trainer.ppo.stats import log_fipo_stats
from areal.utils.data import pack_tensor_dict
from areal.utils.functional import ppo_actor_loss_fn
from areal.utils.functional.loss_aggregation import TokenMean
from areal.utils.stats_tracker import DistributedStatsTracker


def _reference(x: torch.Tensor, mask: torch.Tensor, tau: float) -> torch.Tensor:
    """Evaluate the full quadratic sum in double precision, independently of chunks."""
    positions = torch.arange(x.size(-1), dtype=torch.float64)
    distance = positions[None, :] - positions[:, None]
    discounts = torch.where(distance >= 0, 2.0 ** (-distance / tau), 0.0)
    terms = torch.where(mask, x.double(), 0.0).unsqueeze(-2) * discounts
    return torch.where(mask, terms.sum(-1), 0.0).to(x.dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "length,chunk",
    [(n, 8) for n in (1, 2, 5, 7, 8, 9, 16, 19)]
    + [(19, 1), (513, 16), (513, 64), (513, 128)],
)
def test_padded_suffix_sum(length: int, chunk: int, dtype: torch.dtype) -> None:
    rng = torch.Generator().manual_seed(13)
    x = torch.randn(3, length, dtype=dtype, generator=rng)
    mask = torch.ones_like(x, dtype=torch.bool)
    mask[1, ::3] = False
    mask[1, -1] = False
    mask[2] = False
    x[~mask] = math.nan
    actual = compute_discounted_future_kl(x, mask, 21.5, chunk_size=chunk)
    tol = 1e-12 if dtype == torch.float64 else 4e-6
    torch.testing.assert_close(actual, _reference(x, mask, 21.5), rtol=tol, atol=tol)
    assert not actual[~mask].any()


@pytest.mark.parametrize("chunk", [1, 4, 8, 128])
@pytest.mark.parametrize("lengths", [[0, 5, 0, 6], [1, 2, 1, 27, 3, 0, 1, 0]])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_packed_matches_padded(
    lengths: list[int], chunk: int, dtype: torch.dtype
) -> None:
    cu = torch.tensor([0, *lengths]).cumsum(0).int()
    x = torch.randn(
        len(lengths),
        max(lengths),
        dtype=dtype,
        generator=torch.Generator().manual_seed(17),
    )
    present = torch.arange(x.size(1)) < torch.tensor(lengths)[:, None]
    mask = present.clone()
    mask[:, 2::5] = False
    padded = compute_discounted_future_kl(x, mask, 3, chunk_size=chunk)
    packed = compute_discounted_future_kl(
        x[present], mask[present], 3, cu_seqlens=cu, chunk_size=chunk
    )
    tol = 1e-12 if dtype == torch.float64 else 1e-6
    torch.testing.assert_close(packed, padded[present], rtol=tol, atol=tol)


@pytest.mark.parametrize("end", [1, 7, 8, 9, 19])
def test_next_sequence_cannot_influence_prefix(end: int) -> None:
    x = torch.linspace(-1, 1, 29)
    mask = torch.ones_like(x, dtype=torch.bool)
    cu = torch.tensor([0, end, end, x.numel()])
    before = compute_discounted_future_kl(x, mask, 32, cu_seqlens=cu, chunk_size=8)
    x[end] = 1e4
    after = compute_discounted_future_kl(x, mask, 32, cu_seqlens=cu, chunk_size=8)
    assert torch.equal(before[:end], after[:end])
    assert after[end] > 9000


@pytest.mark.parametrize("offset_dtype", [None, torch.int32, torch.int64])
@pytest.mark.parametrize("chunk", [3, 4])
def test_noncontiguous_inputs_and_offsets(
    offset_dtype: torch.dtype | None, chunk: int
) -> None:
    x = torch.linspace(-0.3, 0.3, 18).reshape(6, 3).T
    mask = torch.arange(18).reshape(6, 3).T % 5 != 0
    expected = _reference(x, mask, 2)
    cu = None
    if offset_dtype is not None:
        cu = torch.tensor([0, -1, 6, -1, 6, -1, 12, -1, 18], dtype=offset_dtype)[::2]
        assert not cu.is_contiguous()
        x = x.flatten().repeat_interleave(2)[::2]
        mask = mask.flatten().repeat_interleave(2)[::2]
        expected = expected.flatten()
    assert not x.is_contiguous() and not mask.is_contiguous()
    actual = compute_discounted_future_kl(x, mask, 2, cu_seqlens=cu, chunk_size=chunk)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    x.requires_grad_()
    zeros = torch.zeros_like(x)
    loss, stats = fipo_loss_fn(
        x,
        zeros,
        zeros,
        -torch.ones_like(x),
        0.2,
        mask,
        cu_seqlens=cu,
        fipo_config=FipoConfig(decay_rate=2, chunk_size=chunk),
        rejection_sampling=RejectionSamplingConfig(level="sequence"),
    )
    torch.testing.assert_close(stats["fipo_future_kl"], expected, atol=1e-6, rtol=1e-6)
    assert torch.isfinite(torch.autograd.grad(loss, x)[0]).all()


@pytest.mark.parametrize("end", [2, 4])
def test_packed_skips_empty_matrix_products(end: int) -> None:
    x = torch.arange(4).float()
    cu = torch.tensor([0, end, 4])
    unused = "torch.bmm" if end == 4 else "torch.Tensor.__matmul__"
    with patch(unused, side_effect=AssertionError("empty product")):
        actual = compute_discounted_future_kl(
            x, x.bool(), 1, cu_seqlens=cu, chunk_size=4
        )
    assert actual[1] == (1 if end == 2 else 2.75)


def test_autocast_unavailable() -> None:
    x = torch.tensor([[1.0, 2.0]])
    with patch("torch.amp.autocast_mode.is_autocast_available", return_value=False):
        result = compute_fipo_influence(
            x, torch.zeros_like(x), x, x.bool(), FipoConfig(decay_rate=1)
        )
    torch.testing.assert_close(result.future_kl, torch.tensor([[2.0, 2.0]]))


def test_strided_mask_with_m2_selection() -> None:
    x = torch.zeros(3, 2).T.requires_grad_()
    mask = torch.ones(3, 2, dtype=torch.bool).T
    old = torch.zeros_like(x)
    old[0, 1] = -3
    loss, stat, active, _ = compute_policy_surrogate(
        x,
        dict(
            logprobs=old, prox_logp=torch.zeros_like(x), advantages=torch.ones_like(x)
        ),
        mask,
        TokenMean(mask),
        eps_clip=0.2,
        eps_clip_higher=None,
        c_clip=None,
        use_fipo_loss=True,
        m2_threshold=0.5,
    )
    assert torch.equal(active, old == 0)
    assert torch.equal(stat["fipo_participation_mask"], active)
    torch.testing.assert_close(torch.autograd.grad(loss, x)[0], -active.float() / 6)


def test_tiny_half_life_and_empty_inputs() -> None:
    x = torch.arange(12).reshape(2, 6).float()
    assert torch.equal(
        compute_discounted_future_kl(x, x.bool(), 5e-324, chunk_size=3), x
    )
    for shape, cu in [
        ((0,), torch.tensor([0])),
        ((0,), torch.tensor([0, 0])),
        ((2, 0), None),
        ((0, 4), None),
    ]:
        empty = torch.empty(shape)
        result = compute_fipo_influence(
            empty, empty, empty, empty.bool(), cu_seqlens=cu
        )
        assert result.future_kl.shape == result.influence_weight.shape == shape
        assert result.fipo_safety_keep_ratio == 1.0


@pytest.mark.parametrize("packed", [False, True])
def test_analytical_policy_gradient(packed: bool) -> None:
    shape = (8,) if packed else (2, 4)
    cu = torch.tensor([0, 4, 8]) if packed else None
    ratios = torch.tensor(
        [1.1, 1.25, 1.4, 0.6, 4.0, 1.7, 0.7, 1.0], dtype=torch.float64
    ).view(shape)
    adv = (
        torch.tensor([1.0, 2.0, 3.0, -1.0, -2.0, -3.0, 1.0, 2.0], dtype=torch.float64)
        .view(shape)
        .requires_grad_()
    )
    prox = torch.full_like(ratios, -2, requires_grad=True)
    old = prox.detach().clone().requires_grad_()
    x = (ratios.log() - 2).requires_grad_()
    mask = torch.ones_like(x, dtype=torch.bool)
    mask.view(-1)[-1] = False
    config = FipoConfig(decay_rate=2, clip_range=None, chunk_size=3)
    loss, stat = fipo_loss_fn(
        x,
        prox,
        old,
        adv,
        0.2,
        mask,
        eps_clip_higher=0.28,
        c_clip=3,
        rejection_sampling=RejectionSamplingConfig(action="clamp"),
        cu_seqlens=cu,
        fipo_config=config,
    )
    grad, *other = torch.autograd.grad(loss, (x, prox, old, adv), allow_unused=True)
    assert other == [None, None, None]
    assert all(not v.requires_grad for v in stat.values() if torch.is_tensor(v))
    assert stat["clip_mask"].flatten().nonzero().flatten().tolist() == [2, 3]
    assert stat["dual_clip_mask"].flatten().nonzero().flatten().tolist() == [4]
    # Token 4 is dual-clipped. Only 0, 1, 5 and 6 have nonzero derivatives.
    contributing = ratios.log().masked_fill(ratios > 3, 0)
    weight = (
        _reference(contributing.reshape(2, 4), mask.reshape(2, 4), 2).exp().view(shape)
    )
    expected = -adv.detach() * ratios * weight / 7
    expected.view(-1)[[2, 3, 4, 7]] = 0
    torch.testing.assert_close(grad, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("on_policy", [True, False])
def test_unit_influence_and_disabled_path_equal_ppo(on_policy: bool) -> None:
    x = torch.tensor([[-0.1, -1.0, -2.0, -0.4]], requires_grad=True)
    prox = x.detach() if on_policy else torch.tensor([[-2.0, -0.9, -0.2, -3.0]])
    adv = torch.tensor([[-1.0, 2.0, -1.0, 1.0]])
    mask = torch.tensor([[True, True, True, False]])
    baseline, stats = ppo_actor_loss_fn(x, prox, prox, adv, 0.2, mask, c_clip=3)
    expected_grad = torch.autograd.grad(baseline, x)[0]
    for enabled in (True, False):
        actual, stat, _, _ = compute_policy_surrogate(
            x,
            dict(logprobs=prox, prox_logp=prox, advantages=adv),
            mask,
            TokenMean(mask),
            eps_clip=0.2,
            eps_clip_higher=None,
            c_clip=3,
            use_fipo_loss=enabled,
            fipo=FipoConfig(clip_range=0)
            if enabled and not on_policy
            else FipoConfig(),
        )
        assert torch.equal(actual, baseline)
        assert torch.equal(torch.autograd.grad(actual, x)[0], expected_grad)
        if enabled:
            assert (stat["fipo_influence_weight"][mask] == 1).all()
            if on_policy:
                assert stat["fipo_clipfrac"] == 0
        else:
            assert set(stat) == set(stats) | {"prox_logp"}
            for name, value in stats.items():
                assert (
                    torch.equal(stat[name], value)
                    if torch.is_tensor(value)
                    else stat[name] == value
                )


@pytest.mark.parametrize(
    "high_only,width,expected,clips",
    [
        (True, 0.2, [1.0, 1.0, 1.0, 1.2], [1, 1, 0, 1]),
        (False, 0.2, [0.8, 0.9, 1.0, 1.2], [1, 0, 0, 1]),
        (False, 2.0, [0.5, 0.9, 1.0, 2.0], [0, 0, 0, 0]),
        (True, None, [0.5, 0.9, 1.0, 2.0], [0, 0, 0, 0]),
    ],
)
def test_weight_clipping(
    high_only: bool, width: float | None, expected: list[float], clips: list[int]
) -> None:
    x = torch.tensor([[0.5], [0.9], [1.0], [2.0], [9.0]]).log()
    mask = torch.arange(5)[:, None] < 4
    result = compute_fipo_influence(
        x,
        torch.zeros_like(x),
        torch.ones_like(x),
        mask,
        FipoConfig(clip_range=width, clip_high_only=high_only),
    )
    torch.testing.assert_close(
        result.influence_weight.flatten(), torch.tensor([*expected, 0.0])
    )
    assert result.clip_mask.flatten().tolist() == [*clips, False]
    assert result.fipo_clipfrac == sum(clips) / 4
    assert result.fipo_future_kl_mean == pytest.approx(x[:4].mean().item())
    assert result.fipo_influence_weight_mean == pytest.approx(sum(expected) / 4)


@pytest.mark.parametrize("exclude", [True, False])
def test_outlier_still_receives_later_influence(exclude: bool) -> None:
    x = torch.tensor([[0.0, 2.0, 0.4]])
    result = compute_fipo_influence(
        x,
        torch.zeros_like(x),
        torch.ones_like(x),
        torch.ones_like(x).bool(),
        FipoConfig(decay_rate=1, dual_clip_participation_mask=exclude, chunk_size=2),
        c_clip=3,
    )
    assert result.participation_mask.tolist() == [[True, not exclude, True]]
    expected = [[0.1, 0.2, 0.4]] if exclude else [[1.1, 2.2, 0.4]]
    torch.testing.assert_close(result.future_kl, torch.tensor(expected))


@pytest.mark.parametrize("threshold", [2.0, None])
def test_safety_applies_after_influence_clipping(threshold: float | None) -> None:
    x = torch.tensor([[1.0, -6.0], [1.0, 0.0], [1.0, 0.0], [math.log(2.0), 0.0]])
    adv = -torch.ones_like(x)
    adv[2] = 1
    result = compute_fipo_influence(
        x,
        torch.zeros_like(x),
        adv,
        torch.ones_like(x).bool(),
        FipoConfig(
            decay_rate=1,
            safety_threshold=threshold,
            clip_high_only=False,
            clip_range=0.9,
        ),
    )
    expected = [0.8, 1.0, 1.9, 1.9] if threshold else [math.exp(-2), 1.9, 1.9, 1.9]
    torch.testing.assert_close(result.influence_weight[:, 0], torch.tensor(expected))
    assert result.safety_mask[:, 0].tolist() == [
        bool(threshold),
        bool(threshold),
        False,
        False,
    ]
    assert result.fipo_safety_keep_ratio == (0.75 if threshold else 1.0)


def test_overflow_guard_bounds_terms_and_exponential_separately() -> None:
    x = torch.tensor([[1e4] * 80, [-1e4] * 80])
    result = compute_fipo_influence(
        x,
        torch.zeros_like(x),
        x,
        x.bool(),
        FipoConfig(clip_range=None, max_future_kl=15, chunk_size=8),
    )
    assert result.future_kl[:, -1].tolist() == [15, -15]
    assert result.future_kl[0, 0] > 100
    torch.testing.assert_close(result.influence_weight, x.sign().mul(15).exp())
    assert torch.isfinite(result.influence_weight).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_unclipped_weights_near_dtype_limit(dtype: torch.dtype) -> None:
    x = torch.full((8, 1), 1000.0, dtype=dtype)
    x[0] = math.log(torch.finfo(dtype).max) - 0.1
    result = compute_fipo_influence(
        x,
        torch.zeros_like(x),
        x,
        x.bool(),
        FipoConfig(max_future_kl=1000, clip_range=None),
    )
    torch.testing.assert_close(result.influence_weight[0], x[0].exp())
    assert torch.isfinite(result.influence_weight).all()
    assert math.isfinite(result.fipo_influence_weight_mean)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_small_bound_does_not_change_ratio_guards(dtype: torch.dtype) -> None:
    x = torch.tensor(
        [[math.log(2)], [math.log(2.5)], [math.log(3)], [math.log(4)], [500], [500]],
        dtype=dtype,
    )
    adv = -torch.ones_like(x)
    adv[-1] = 1
    result = compute_fipo_influence(
        x,
        torch.zeros_like(x),
        adv,
        x.bool(),
        FipoConfig(max_future_kl=0.5, clip_range=None, safety_threshold=2),
        c_clip=3,
    )
    assert result.participation_mask[:, 0].tolist() == [
        True,
        True,
        True,
        False,
        False,
        False,
    ]
    assert result.safety_mask[:, 0].tolist() == [False, True, True, True, True, False]
    assert result.future_kl[:, 0].tolist() == [0.5, 0.5, 0.5, 0, 0, 0]
    torch.testing.assert_close(
        result.influence_weight[:, 0], x.new_tensor([math.exp(0.5), 1, 1, 1, 1, 1])
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_extreme_policy_ratios_have_finite_clipped_gradients(
    dtype: torch.dtype,
) -> None:
    x = torch.zeros(3, 1, dtype=dtype, requires_grad=True)
    prox = x.new_tensor([[-500], [-500], [-12]])
    adv = x.new_tensor([[-1], [1], [-1]])
    loss, stat = fipo_loss_fn(
        x,
        prox,
        prox,
        adv,
        0.2,
        adv.bool(),
        c_clip=3,
        fipo_config=FipoConfig(max_future_kl=0.5),
    )
    assert all(torch.isfinite(v).all() for v in stat.values() if torch.is_tensor(v))
    torch.testing.assert_close(stat["approx_kl"], -prox.float())
    torch.testing.assert_close(loss, torch.tensor((3 - 1.2 + 3) / 3))
    assert torch.equal(torch.autograd.grad(loss, x)[0], torch.zeros_like(x))


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("action", ["mask", "clamp"])
def test_rejection_precedes_scan_and_preserves_normalization(
    packed: bool, action: str
) -> None:
    shape = (6,) if packed else (2, 3)
    cu = torch.tensor([0, 3, 6]) if packed else None
    x = torch.tensor([0.0, 0.8, 0.1] * 2).view(shape).requires_grad_()
    prox = torch.zeros_like(x)
    old = -torch.tensor([1.5, 4.0, 0.5] * 2).log().view(shape)
    mask = torch.ones_like(x, dtype=torch.bool)
    loss, stat = fipo_loss_fn(
        x,
        prox,
        old,
        -torch.ones_like(x),
        0.2,
        mask,
        cu_seqlens=cu,
        rejection_sampling=RejectionSamplingConfig(action=action, upper=2.0),
        fipo_config=FipoConfig(
            decay_rate=1, clip_range=None, safety_threshold=None, chunk_size=2
        ),
    )
    rejected = action == "mask"
    future = [0.025, 0.0, 0.1] if rejected else [0.425, 0.85, 0.1]
    future = torch.tensor(future * 2).view(shape)
    behavior = torch.tensor([1.5, 0.0 if rejected else 2.0, 0.5] * 2).view(shape)
    expected = x.detach().exp() * future.exp() * behavior
    torch.testing.assert_close(stat["fipo_future_kl"], future)
    torch.testing.assert_close(stat["behave_imp_weight"], behavior)
    torch.testing.assert_close(stat["importance_weight"], x.detach().exp())
    assert torch.equal(stat["behave_mask"], behavior > 0)
    assert torch.equal(stat["fipo_participation_mask"], behavior > 0)
    assert stat["n_valid_tokens"] == 6
    assert stat["filtered_fraction"] == pytest.approx(1 / 3)
    assert stat["fipo_future_kl_mean"] == pytest.approx(
        future[behavior > 0].mean().item()
    )
    torch.testing.assert_close(loss, expected.sum() / 6)
    torch.testing.assert_close(torch.autograd.grad(loss, x)[0], expected / 6)


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("action", [None, "mask", "clamp"])
def test_nonfinite_padding_and_empty_support(empty: bool, action: str | None) -> None:
    x = torch.tensor([[-0.2, math.nan, math.inf, -math.inf]], requires_grad=True)
    prox = x.detach().clone()
    old = prox.clone()
    adv = torch.tensor([[1.0, math.inf, -math.inf, math.nan]])
    mask = torch.tensor([[not empty, False, False, False]])
    rs = RejectionSamplingConfig(action=action) if action else None
    loss, stat = fipo_loss_fn(x, prox, old, adv, 0.2, mask, rejection_sampling=rs)
    assert loss.requires_grad and loss.item() == (0.0 if empty else -1.0)
    loss.backward()
    torch.testing.assert_close(x.grad, -mask.float())
    assert all(torch.isfinite(v).all() for v in stat.values() if torch.is_tensor(v))
    assert stat["fipo_safety_keep_ratio"] == 1.0
    assert stat["fipo_clipfrac"] == stat["fipo_future_kl_mean"] == 0.0
    assert stat["fipo_influence_weight_mean"] == (0.0 if empty else 1.0)
    assert not stat["fipo_influence_weight"][~mask].any()
    policy, _, _, _ = compute_policy_surrogate(
        x,
        dict(logprobs=old, prox_logp=prox, advantages=adv),
        mask,
        TokenMean(mask),
        eps_clip=0.2,
        eps_clip_higher=None,
        c_clip=None,
        use_fipo_loss=True,
        rejection_sampling=rs,
    )
    assert torch.equal(loss, policy)
    torch.testing.assert_close(torch.autograd.grad(policy, x)[0], -mask.float())


def test_entire_batch_rejected_has_zero_gradient() -> None:
    x = torch.ones(2, 3, requires_grad=True)
    loss, stat = fipo_loss_fn(
        x,
        x.detach(),
        -x.detach(),
        x.detach(),
        0.2,
        x.bool(),
        rejection_sampling=RejectionSamplingConfig(upper=2.0),
    )
    assert loss.item() == 0 and stat["filtered_fraction"] == 1.0
    assert stat["fipo_safety_keep_ratio"] == 1.0
    assert torch.equal(torch.autograd.grad(loss, x)[0], torch.zeros_like(x))


def test_fipo_metrics_use_retained_token_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker = DistributedStatsTracker()
    monkeypatch.setattr("areal.trainer.ppo.stats.stats_tracker", tracker)
    mask = torch.ones(1, 3, dtype=torch.bool)
    for x, old in [
        (torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[0.0, -3.0, -3.0]])),
        (torch.zeros(1, 3), torch.zeros(1, 3)),
    ]:
        _, stat = fipo_loss_fn(
            x,
            torch.zeros_like(x),
            old,
            -torch.ones_like(x),
            0.2,
            mask,
            rejection_sampling=RejectionSamplingConfig(action="mask", upper=2),
        )
        log_fipo_stats(stat, mask)
    metrics = tracker.export()
    assert metrics["fipo_clipfrac"] == pytest.approx(0.25)
    assert metrics["fipo_safety_keep_ratio"] == pytest.approx(0.75)
    assert metrics["fipo_future_kl_mean"] == pytest.approx(0.25)
    assert metrics["fipo_influence_weight_mean"] == pytest.approx(1.0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_low_precision_autocast_uses_fp32_scan(dtype: torch.dtype) -> None:
    x = torch.linspace(-0.15, 0.15, 66, dtype=dtype).reshape(2, 33).requires_grad_()
    mask = torch.ones_like(x, dtype=torch.bool)
    zeros = torch.zeros_like(x)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, stat = fipo_loss_fn(
            x,
            zeros,
            zeros,
            torch.ones_like(x),
            0.2,
            mask,
            fipo_config=FipoConfig(chunk_size=8),
        )
    assert stat["fipo_influence_weight"].dtype == torch.float32
    torch.testing.assert_close(
        stat["fipo_future_kl"], _reference(x.float(), mask, 32), atol=1e-6, rtol=1e-6
    )
    assert torch.isfinite(loss)
    assert torch.isfinite(torch.autograd.grad(loss, x)[0]).all()


@pytest.mark.parametrize(
    "mode", ["token_mean", "seq_mean", "prompt_mean", "constant", "turn_mean"]
)
@pytest.mark.parametrize("override", [True, False])
@pytest.mark.parametrize("packed", [True, False])
def test_named_and_legacy_actor_losses(
    mode: str, override: bool, packed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracker = DistributedStatsTracker()
    for module in ("actor", "loss", "loss_functions", "stats"):
        monkeypatch.setattr(f"areal.trainer.ppo.{module}.stats_tracker", tracker)
    mask = torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0], [1, 1, 0, 0]], dtype=torch.bool)
    x = torch.tensor(
        [[0.05, 0.5, 0.1, 0.0], [0.1, 0.0, 0.0, 0.0], [0.2, 0.05, 0.0, 0.0]],
        requires_grad=True,
    )
    data = dict(
        input_ids=torch.arange(12).view_as(x),
        attention_mask=torch.ones_like(mask),
        loss_mask=mask,
        turn_ids=torch.tensor([[-1, 0, 0, 1]] * 3),
        logprobs=torch.zeros_like(x),
        prox_logp=torch.zeros_like(x),
        advantages=torch.ones_like(x),
    )
    options = dict(
        use_fipo_loss=True, fipo=dict(decay_rate=1.0, clip_range=None, chunk_size=2)
    )
    config = PPOActorConfig(
        **({} if override else options),
        loss_aggregation=mode,
        loss_aggregation_divisor=4 if mode == "constant" else None,
        losses={
            "objective": LossTermConfig(
                implementation="policy", kwargs=options if override else {}
            )
        },
    )
    legacy = prepare_policy_gradient_batch(
        data, mode=mode, divisor=config.loss_aggregation_divisor, group_sizes=[2, 1]
    ).for_steps([data])[0]
    named = ActorLoss(config).prepare(data, [2, 1]).for_steps([data])[0]
    weights = _reference(x.detach(), mask, 1.0).exp()
    oracle = legacy.bind(data).aggregate(
        -x.detach().exp().clamp(max=1.2) * weights, mask
    )
    if packed:
        data = pack_tensor_dict(data)
        x = x.flatten()
    expected = grpo_loss_fn(
        x,
        torch.zeros_like(x),
        data,
        0.2,
        None,
        None,
        loss_step=legacy,
        use_fipo_loss=True,
        fipo=FipoConfig(**options["fipo"]),
    )
    numerator = named(x, torch.zeros_like(x), data)["objective"]
    actual = numerator / named.loss_weight(data)["objective"]
    torch.testing.assert_close(actual, oracle, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0]
    )
    metrics = tracker.export()
    for prefix in ("", "objective/"):
        assert metrics[prefix + "clip_ratio/avg"] == pytest.approx(1 / 3)
        assert metrics[prefix + "fipo_influence_weight/avg"] == pytest.approx(
            weights[mask].mean().item()
        )
        assert metrics[prefix + "fipo_clipfrac"] == 0.0
        assert metrics[prefix + "fipo_safety_keep_ratio"] == 1.0


def test_split_microbatches_preserve_loss_and_gradient() -> None:
    x = torch.linspace(-0.4, 0.4, 12).reshape(3, 4).requires_grad_()
    mask = torch.tensor([[1, 1, 1, 0], [0, 0, 0, 0], [1, 0, 0, 0]], dtype=torch.bool)

    def evaluate(current: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
        prox = torch.zeros_like(current)
        return fipo_loss_fn(
            current, prox, prox, torch.ones_like(current), 0.2, support
        )[0]

    whole = evaluate(x, mask)
    split = (
        sum(
            evaluate(row, valid) * valid.sum()
            for row, valid in zip(x.split(1), mask.split(1), strict=True)
        )
        / mask.sum()
    )
    torch.testing.assert_close(whole, split)
    torch.testing.assert_close(
        torch.autograd.grad(whole, x)[0], torch.autograd.grad(split, x)[0]
    )


@pytest.mark.parametrize("packed", [False, True])
def test_named_fipo_reference_and_entropy_with_rejection(
    packed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracker = DistributedStatsTracker()
    for module in ("loss", "loss_functions", "stats"):
        monkeypatch.setattr(f"areal.trainer.ppo.{module}.stats_tracker", tracker)
    config = PPOActorConfig(
        kl_ctl=0.0,
        kl_loss_type="k2",
        use_decoupled_loss=True,
        rejection_sampling=RejectionSamplingConfig(action="mask", upper=2),
        fipo=FipoConfig(decay_rate=1, chunk_size=2),
        losses={
            "pg": LossTermConfig(
                kwargs={"use_fipo_loss": True, "fipo": {"clip_range": None}}
            ),
            "kl": LossTermConfig(implementation="reference_kl", coefficient=0.4),
            "explore": LossTermConfig(implementation="entropy", coefficient=0.1),
        },
    )
    x = torch.tensor([[0.0, 0.8, 0.4], [0.1, 0.0, 0.0]])
    entropy = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    mask = torch.tensor([[True, True, True], [True, False, False]])
    data = dict(
        input_ids=torch.arange(6).reshape_as(x),
        attention_mask=torch.ones_like(mask),
        loss_mask=mask,
        advantages=-torch.ones_like(x),
        prox_logp=torch.zeros_like(x),
        logprobs=torch.tensor([[0.0, -3.0, 0.0], [0.0, 0.0, 0.0]]),
        ref_logp=torch.tensor([[-0.2, math.nan, -0.1], [-0.3, math.nan, math.nan]]),
    )
    step = ActorLoss(config).prepare(data, [1, 1]).for_steps([data])[0]
    # The rejected middle token consumes one discount step and still earns entropy.
    active = mask & (data["logprobs"] == 0)
    future = torch.tensor([[0.1, 0.0, 0.4], [0.1, 0.0, 0.0]])
    pg = torch.where(active, (x + future).exp(), 0.0)
    delta = torch.where(active, x - data["ref_logp"], 0.0)
    if packed:
        data = pack_tensor_dict(data)
        x, entropy = x.flatten(), entropy.flatten()
    x.requires_grad_()
    entropy.requires_grad_()
    terms = step(x, entropy, data)
    assert all(mass == 4 for mass in step.loss_weight(data).values())
    torch.testing.assert_close(terms["pg"], pg.sum())
    torch.testing.assert_close(terms["kl"], 0.2 * delta.square().sum())
    torch.testing.assert_close(terms["explore"], torch.tensor(-1.0))
    dx, dh = torch.autograd.grad(sum(terms.values()) / 4, (x, entropy))
    torch.testing.assert_close(dx.reshape_as(pg), (pg + 0.4 * delta) / 4)
    torch.testing.assert_close(dh.reshape_as(mask), -0.1 * mask.float() / 4)
    assert tracker.export()["pg/fipo_future_kl_mean"] == pytest.approx(0.2)


@pytest.mark.parametrize(
    "name,invalid",
    [
        ("decay_rate", [True, 0, -1, math.nan, math.inf, "x", None]),
        ("clip_range", [False, -0.1, math.nan, math.inf, "x"]),
        ("safety_threshold", [True, 0, -1, math.nan, math.inf, "x"]),
        ("safety_min_weight", [False, -0.01, 1.01, math.nan, math.inf, None]),
        ("max_future_kl", [False, 0, -1, math.nan, math.inf, None]),
        ("clip_high_only", [0, 1, "true", None]),
        ("dual_clip_participation_mask", [0, 1, "false", None]),
        ("chunk_size", [True, 0, -1, 1.5, math.nan, math.inf, None]),
    ],
)
def test_invalid_settings(name: str, invalid: list[object]) -> None:
    for value in invalid:
        with pytest.raises(ValueError, match=name):
            FipoConfig(**{name: value})
        if name in ("decay_rate", "chunk_size"):
            options = {"decay_rate": 1.0, name: value}
            with pytest.raises(ValueError, match=name):
                compute_discounted_future_kl(
                    torch.ones(1, 2), torch.ones(1, 2), **options
                )


@pytest.mark.parametrize("bad", [0.0, -1.0, 1.0, math.inf, math.nan, True, "3"])
def test_invalid_dual_clip(bad: object) -> None:
    x = torch.zeros(1, 2)
    with pytest.raises(ValueError, match="c_clip"):
        compute_fipo_influence(x, x, x, x.bool(), c_clip=bad)
    with pytest.raises(ValueError, match="c_clip"):
        fipo_loss_fn(x, x, x, x, 0.2, x.bool(), c_clip=bad)
    with pytest.raises(ValueError, match="c_clip"):
        PPOActorConfig(use_fipo_loss=True, c_clip=bad)


@pytest.mark.parametrize(
    "cu",
    [
        None,
        [0, 3],
        torch.tensor([]).long(),
        torch.tensor([[0, 3]]),
        torch.tensor([0.0, 3.0]),
        torch.tensor([False, True]),
        torch.tensor([1, 3]),
        torch.tensor([0]),
        torch.tensor([0, 2]),
        torch.tensor([0, 4, 3]),
    ],
)
def test_invalid_packed_offsets(cu: object) -> None:
    x = torch.ones(3)
    with pytest.raises(ValueError, match="cu_seqlens"):
        compute_discounted_future_kl(x, x.bool(), 32.0, cu_seqlens=cu)
    with pytest.raises(ValueError, match="cu_seqlens"):
        fipo_loss_fn(
            x,
            x,
            x,
            x,
            0.2,
            x.bool(),
            cu_seqlens=cu,
            rejection_sampling=RejectionSamplingConfig(level="sequence"),
        )


def test_invalid_shapes_and_direct_options() -> None:
    x = torch.ones(2, 3)
    for bad in (x.flatten(), x[None], x[:, :1], x[0, 0]):
        with pytest.raises(ValueError, match="shape"):
            compute_discounted_future_kl(x, bad, 1.0)
        with pytest.raises(ValueError, match="shape"):
            compute_fipo_influence(x, x, bad, x.bool())
    for bad in (x[None], x[0, 0]):
        with pytest.raises(ValueError, match="shape"):
            compute_discounted_future_kl(bad, bad, 1.0)
        with pytest.raises(ValueError, match="shape"):
            compute_fipo_influence(bad, bad, bad, bad)
    with pytest.raises(ValueError, match="FipoConfig"):
        compute_fipo_influence(x, x, x, x.bool(), config=1)
    with pytest.raises(ValueError, match="importance_sampling_level"):
        fipo_loss_fn(x, x, x, x, 0.2, x.bool(), importance_sampling_level="sequence")


@pytest.mark.parametrize(
    "other,match",
    [
        ({"use_fipo_loss": 1}, "boolean"),
        ({"use_sapo_loss": True}, "mutually exclusive"),
        ({"use_cispo_loss": True}, "mutually exclusive"),
        ({"use_score_centering": True}, "Score centering"),
        ({"importance_sampling_level": "sequence"}, "importance_sampling_level"),
    ],
)
def test_invalid_surrogate_combinations(other: dict, match: str) -> None:
    options = {"use_fipo_loss": True, **other}
    actor = {"backend": "fsdp:d1p1t1", "recompute_logprob": False}
    with pytest.raises(ValueError, match=match):
        PPOActorConfig(**actor, **options)
    config = PPOActorConfig(
        **actor,
        use_score_centering=other.get("use_score_centering", False),
        losses={"policy": LossTermConfig(implementation="policy", kwargs=options)},
    )
    with pytest.raises(ValueError, match=match):
        ActorLoss(config)
    x = torch.zeros(1, 1)
    with pytest.raises(ValueError, match=match):
        compute_policy_surrogate(
            x,
            {},
            x.bool(),
            TokenMean(x.bool()),
            eps_clip=0.2,
            eps_clip_higher=None,
            c_clip=None,
            **options,
        )


@pytest.mark.parametrize("bad", [None, 0, "fipo", [], {"decay_rate": 0}])
def test_bad_nested_actor_and_term_config(bad: object) -> None:
    with pytest.raises(ValueError):
        PPOActorConfig(fipo=bad)
    config = PPOActorConfig(losses={"policy": LossTermConfig(kwargs={"fipo": bad})})
    with pytest.raises(ValueError):
        ActorLoss(config)


@pytest.mark.parametrize("nested", [False, True])
def test_partial_fipo_override_preserves_actor_settings(nested: bool) -> None:
    override = {"chunk_size": 5}
    config = PPOActorConfig(
        fipo=FipoConfig(decay_rate=7, clip_range=None),
        losses={
            "pg": LossTermConfig(
                kwargs={
                    "use_fipo_loss": True,
                    "fipo": OmegaConf.create(override) if nested else override,
                }
            )
        },
    )
    for source in (config, OmegaConf.structured(config)):
        bound = ActorLoss(source).terms[0].function.keywords["fipo"]
        assert bound == FipoConfig(decay_rate=7, clip_range=None, chunk_size=5)
    assert config.fipo == FipoConfig(decay_rate=7, clip_range=None)


@pytest.mark.parametrize("bad", [None, {"bogus": 1}, {"decay_rate": -1}])
def test_invalid_enabled_fipo_override(bad: object) -> None:
    config = PPOActorConfig(
        losses={
            "pg": LossTermConfig(
                implementation="policy", kwargs={"use_fipo_loss": True, "fipo": bad}
            )
        }
    )
    with pytest.raises(ValueError, match="(?i)fipo"):
        ActorLoss(config)


def test_tree_batches_require_fipo_sequence_boundaries() -> None:
    with pytest.raises(ValueError, match="FIPO.*boundaries"):
        PPOActorConfig(enable_tree_training=True, use_fipo_loss=True)
    cfg = PPOActorConfig(
        enable_tree_training=True,
        losses={
            "pg": LossTermConfig(kwargs={"use_fipo_loss": True}),
        },
    )
    with pytest.raises(ValueError, match="FIPO.*boundaries"):
        ActorLoss(cfg)


def test_config_round_trip_and_gsm8k_recipes() -> None:
    assert FipoConfig(decay_rate=1, safety_min_weight=0).gamma == 0.5
    config = PPOActorConfig(
        use_fipo_loss=True,
        fipo=OmegaConf.create({"chunk_size": 7}),
        losses={"policy": LossTermConfig(implementation="policy")},
    )
    assert config.fipo == FipoConfig(chunk_size=7)
    restored = ActorLoss(OmegaConf.structured(config))
    assert restored.terms[0].function.keywords["fipo"] == config.fipo
    recipes = Path(__file__).resolve().parents[1] / "examples" / "math"
    for name in ("grpo", "fipo"):
        recipe = recipes / f"gsm8k_{name}.yaml"
        raw, _ = parse_cli_args(["--config", str(recipe)])
        actor = OmegaConf.to_object(to_structured_cfg(raw, GRPOConfig)).actor
        assert isinstance(actor, PPOActorConfig)
        assert actor.use_fipo_loss is (name == "fipo")
        assert actor.fipo == FipoConfig()
        if name == "fipo":
            assert (actor.eps_clip, actor.eps_clip_higher, actor.c_clip) == (
                0.2,
                0.28,
                10.0,
            )
    raw, _ = parse_cli_args(
        ["--config", str(recipes / "gsm8k_fipo.yaml"), "actor.fipo.decay_rate=8.0"]
    )
    assert (
        OmegaConf.to_object(to_structured_cfg(raw, GRPOConfig)).actor.fipo.decay_rate
        == 8.0
    )
