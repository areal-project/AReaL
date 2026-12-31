# SPDX-License-Identifier: Apache-2.0

"""Plugin contracts, configuration transport, and logical reward normalization."""

import copy
import math
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf

from areal.api.cli_args import (
    AdvantageConfig,
    AdvantageFunctionConfig,
    GRPOConfig,
    NormConfig,
    PPOActorConfig,
    parse_cli_args,
    to_structured_cfg,
)
from areal.infra.rpc.serialization import deserialize_value, serialize_value
from areal.trainer.ppo.actor import PPOActor
from areal.trainer.ppo.advantage import (
    AdvantageInputs,
    OutcomeResult,
    compute_advantages,
    validate_advantage_result,
)
from areal.trainer.ppo.advantage_algorithms import token_gae
from areal.utils.data import RolloutGroup, TrajBatchMeta

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
REINFORCE_BASELINE_CONFIG = EXAMPLES_DIR / "math/gsm8k_reinforce_baseline.yaml"


def scale_outcome(inputs, *, scale=2.0, references=None):
    return OutcomeResult(
        inputs.data["rewards"] * scale,
        None if references is None else inputs.data["rewards"].new_tensor(references),
    )


def offset_process(inputs, *, offset):
    return inputs.advantages + offset * inputs.loss_mask


def offset_compute(inputs, *, offset):
    result = compute_advantages(replace(inputs, config=PPOActorConfig(kl_ctl=0)))
    return replace(result, advantages=result.advantages + offset * result.loss_mask)


def invalid_estimator(inputs, *, field, kind):
    result = token_gae(inputs)
    tensor = getattr(result, field)
    value = {
        "shape": lambda: tensor[:, :-1],
        "dtype": lambda: tensor.long(),
        "type": lambda: tensor.tolist(),
        "device": lambda: tensor.to("meta"),
        "nan": lambda: torch.full_like(tensor, float("nan")),
    }[kind]()
    return replace(result, **{field: value})


def invalid_process(inputs):
    return inputs.advantages.long()


def invalid_outcome(inputs):
    return OutcomeResult(inputs.data["rewards"].long())


def length_lambda(context):
    return 1.0 / context["timestep_lengths"].clamp_min(1).float()


def _spec(name, **kwargs):
    return AdvantageFunctionConfig(implementation=f"{__name__}.{name}", kwargs=kwargs)


def _batch(rewards=(1.0, 2.0)):
    n = len(rewards)
    return {
        "input_ids": torch.ones(n, 5, dtype=torch.long),
        "attention_mask": torch.ones(n, 5, dtype=torch.bool),
        "loss_mask": torch.tensor([[0, 1, 1, 1, 1]]).expand(n, -1).clone(),
        "turn_ids": torch.tensor([[-1, 0, 0, 1, 1]]).expand(n, -1).clone(),
        "logprobs": torch.zeros(n, 5),
        "rewards": torch.tensor(rewards),
        "is_truncated": torch.zeros(n, dtype=torch.bool),
    }


def _actor(**kwargs):
    kwargs.setdefault("kl_ctl", 0)
    return PPOActor(PPOActorConfig(**kwargs), engine=None)


def test_stage_plugins_compose_in_order_and_preserve_returns():
    """Outcome scaling precedes GAE; process shaping does not change returns."""
    actor = _actor(
        advantage=AdvantageConfig(
            outcome_reward_shaping=_spec("scale_outcome", scale=2.0),
            process_adv_shaping=_spec("offset_process", offset=3.0),
        )
    )
    result = actor._compute_advantages(_batch())
    baseline = _actor()._compute_advantages(_batch((2.0, 4.0)))
    torch.testing.assert_close(result["returns"], baseline["returns"], rtol=0, atol=0)
    torch.testing.assert_close(
        result["advantages"],
        baseline["advantages"] + 3 * baseline["loss_mask"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        result["rewards"], torch.tensor([2.0, 4.0]), rtol=0, atol=0
    )


def test_full_compute_plugin_receives_kwargs():
    """A full override returns the same validated result contract."""
    result = _actor(
        advantage=AdvantageConfig(compute=_spec("offset_compute", offset=3.0))
    )._compute_advantages(_batch())
    baseline = _actor()._compute_advantages(_batch())
    torch.testing.assert_close(
        result["advantages"],
        baseline["advantages"] + 3 * baseline["loss_mask"],
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "stage", ["estimator", "outcome_reward_shaping", "process_adv_shaping"]
)
def test_full_compute_rejects_stage_override(stage):
    """Stage settings must not silently disappear under a full override."""
    with pytest.raises(ValueError, match="cannot be combined"):
        _actor(
            advantage=AdvantageConfig(
                compute=_spec("offset_compute", offset=1),
                **{stage: AdvantageFunctionConfig()},
            )
        )


@pytest.mark.parametrize("unit,override", [("token", "turn"), ("turn", "token")])
def test_explicit_estimator_uses_its_own_lambda_timestep_unit(unit, override):
    """Estimator overrides also change the lengths seen by lambda functions."""
    cfg = dict(gae_lambda=f"{__name__}.length_lambda")
    actual = _actor(
        gae_timestep_unit=unit,
        advantage=AdvantageConfig(
            estimator=AdvantageFunctionConfig(implementation=f"{override}_gae")
        ),
        **cfg,
    )._compute_advantages(_batch())
    expected = _actor(gae_timestep_unit=override, **cfg)._compute_advantages(_batch())
    for key in ("advantages", "returns", "tot_rewards"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


def test_explicit_process_selection_and_kwargs_override_legacy_values():
    """Configured GVPO kwargs win; missing kwargs inherit call-local settings."""
    data = _batch((-1.0, 0.0))
    data["token_rewards"] = -torch.ones(2, 5)
    actor = _actor(
        token_rewards_as_adv=True,
        advantage=AdvantageConfig(
            process_adv_shaping=AdvantageFunctionConfig(
                implementation="gvpo", kwargs={"negative_scale": 0.5}
            )
        ),
    )
    result = actor._compute_advantages(
        copy.deepcopy(data),
        advantage_shaping_mode="additive",
        gvpo_negative_scale=10,
        gvpo_zero_penalty=0.7,
    )
    baseline = _actor(token_rewards_as_adv=True)._compute_advantages(
        data,
        advantage_shaping_mode="gvpo",
        gvpo_negative_scale=0.5,
        gvpo_zero_penalty=0.7,
    )
    torch.testing.assert_close(
        result["advantages"], baseline["advantages"], rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "mode,kwargs", [("gvpo", {"negative_scale": -1}), ("process_weighted", {})]
)
def test_process_settings_validated_without_process_rewards(mode, kwargs):
    """Absent PRM tensors must not conceal an invalid selected composition."""
    with pytest.raises(ValueError):
        _actor(
            token_rewards_as_adv=True,
            mask_no_eos_with_zero=True,
            advantage=AdvantageConfig(
                process_adv_shaping=AdvantageFunctionConfig(
                    implementation=mode, kwargs=kwargs
                )
            ),
        )._compute_advantages(_batch())


@pytest.mark.parametrize("field", ["advantages", "returns", "total_rewards"])
@pytest.mark.parametrize("kind", ["shape", "dtype", "type", "device", "nan"])
def test_invalid_estimator_outputs_rejected(field, kind):
    """Plugin tensors must be aligned, floating-point and finite."""
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        _actor(
            advantage=AdvantageConfig(
                estimator=_spec("invalid_estimator", field=field, kind=kind)
            )
        )._compute_advantages(_batch())


@pytest.mark.parametrize(
    "stage,fn",
    [
        ("outcome_reward_shaping", "invalid_outcome"),
        ("process_adv_shaping", "invalid_process"),
    ],
)
def test_invalid_stage_dtype_rejected(stage, fn):
    """Stages cannot return integer learning targets."""
    with pytest.raises(TypeError, match="floating-point"):
        _actor(advantage=AdvantageConfig(**{stage: _spec(fn)}))._compute_advantages(
            _batch()
        )


@pytest.mark.parametrize(
    "name", ["input_ids", "values", "advantages", "original_rewards"]
)
def test_full_compute_extras_cannot_overwrite_rollout_fields(name):
    """Custom result extras may update only documented derived fields."""
    data = _batch()
    result = compute_advantages(AdvantageInputs(data, PPOActorConfig(kl_ctl=0)))
    with pytest.raises(ValueError, match="Unsupported advantage extra"):
        validate_advantage_result(
            replace(result, extras={name: torch.zeros(2, 5)}), data
        )


def test_config_survives_omegaconf_and_rpc_roundtrip():
    """Only paths and serializable kwargs cross the worker boundary."""
    config = PPOActorConfig(
        advantage=AdvantageConfig(
            process_adv_shaping=_spec("offset_process", offset=2.0)
        )
    )
    restored = deserialize_value(serialize_value(config))
    assert asdict(restored.advantage) == asdict(config.advantage)
    plain = OmegaConf.to_container(OmegaConf.structured(config.advantage), resolve=True)
    assert asdict(AdvantageConfig(**plain)) == asdict(config.advantage)
    result = PPOActor(restored, engine=None)._compute_advantages(_batch())
    assert torch.isfinite(result["advantages"]).all()


@pytest.mark.parametrize(
    "spec",
    [
        dict(implementation=""),
        dict(implementation=1),
        dict(kwargs=[]),
        dict(kwargs={"bad": object()}),
    ],
)
def test_invalid_function_config_rejected(spec):
    """Function references must contain a nonempty path and serializable kwargs."""
    with pytest.raises((TypeError, ValueError)):
        AdvantageFunctionConfig(**spec)


def test_functions_resolved_once_per_actor(monkeypatch):
    """Batch computation does not repeatedly import configured plugins."""
    actor = _actor(
        advantage=AdvantageConfig(process_adv_shaping=_spec("offset_process", offset=1))
    )

    def fail_import(*args):
        raise AssertionError("unexpected repeated import")

    monkeypatch.setattr("areal.trainer.ppo.advantage.import_from_string", fail_import)
    actor._compute_advantages(_batch())
    actor._compute_advantages(_batch())


@pytest.mark.parametrize("explicit", [False, True])
def test_shaped_logical_rewards_use_shaped_reference_units(explicit):
    """Multiple tensor rows must not reweight logical rollout statistics."""
    meta = TrajBatchMeta(
        1, [3], [5], [RolloutGroup((2, 1), (1.0, 3.0) if explicit else ())]
    )
    references = [2.0, 6.0] if explicit else None
    actor = _actor(
        reward_norm=NormConfig(
            group_size=2,
            mean_level="group",
            std_level="group",
            std_unbiased=False,
            eps=0,
        ),
        advantage=AdvantageConfig(
            outcome_reward_shaping=_spec("scale_outcome", references=references)
        ),
    )
    result = actor._compute_advantages(_batch((1.0, 1.0, 3.0)), meta)
    torch.testing.assert_close(
        result["advantages"][:, 0], torch.tensor([-1.0, -1.0, 1.0]), rtol=0, atol=0
    )


@pytest.mark.parametrize("has_original_rewards", [False, True])
@pytest.mark.parametrize("apply_length_penalty", [False, True])
def test_custom_outcome_preserves_original_task_rewards(
    has_original_rewards, apply_length_penalty
):
    """Task diagnostics keep pre-penalty scores while the plugin uses penalized input."""
    actor = _actor(
        advantage=AdvantageConfig(outcome_reward_shaping=_spec("scale_outcome")),
        max_new_tokens=4,
        overlong_reward_penalty=apply_length_penalty,
        overlong_tokens=1,
        overlong_penalty_factor=1.0,
    )
    data = _batch()
    task_rewards = data["rewards"]
    raw_rewards = task_rewards.clone()
    original = raw_rewards + 0.5 if has_original_rewards else raw_rewards
    if has_original_rewards:
        data["original_rewards"] = original

    result = actor._compute_advantages(data)

    expected = (raw_rewards - float(apply_length_penalty)) * 2
    torch.testing.assert_close(result["rewards"], expected, rtol=0, atol=0)
    torch.testing.assert_close(task_rewards, raw_rewards, rtol=0, atol=0)
    torch.testing.assert_close(result["original_rewards"], original, rtol=0, atol=0)


def test_custom_shaping_rejects_untransformed_explicit_references():
    """Raw references cannot silently normalize rewards in different units."""
    meta = TrajBatchMeta(1, [3], [5], [RolloutGroup((2, 1), (1.0, 3.0))])
    actor = _actor(
        reward_norm=NormConfig(group_size=2, mean_level="group"),
        advantage=AdvantageConfig(outcome_reward_shaping=_spec("scale_outcome")),
    )
    with pytest.raises(RuntimeError, match="requires normalization_rewards"):
        actor._compute_advantages(_batch((1.0, 1.0, 3.0)), meta)


def test_shaping_without_references_still_rejects_unequal_logical_rows():
    """The existing logical reward consistency check must survive extraction."""
    meta = TrajBatchMeta(1, [3], [5], [RolloutGroup((2, 1))])
    actor = _actor(
        reward_norm=NormConfig(group_size=2, mean_level="group"),
        advantage=AdvantageConfig(outcome_reward_shaping=_spec("scale_outcome")),
    )
    with pytest.raises(RuntimeError, match="Split rollout row rewards differ"):
        actor._compute_advantages(_batch((1.0, 2.0, 3.0)), meta)


@pytest.mark.parametrize("decoupled", [False, True])
def test_optional_logprob_none_remains_supported(decoupled):
    """Missing optional logprobs must not become invalid custom result extras."""
    data = _batch()
    data.update(ref_logp=None, prox_logp=None)
    result = _actor(use_decoupled_loss=decoupled)._compute_advantages(data)
    assert torch.isfinite(result["advantages"]).all()


@pytest.mark.parametrize("reference_state", ["missing", "none"])
def test_missing_reference_logprobs_do_not_add_surprisal_reward(reference_state):
    """No reference policy means the KL reward stays zero, even with positive kl_ctl."""
    data = _batch()
    data["logprobs"] = torch.full_like(data["logprobs"], -2.0)
    if reference_state == "none":
        data["ref_logp"] = None

    actual_data = copy.deepcopy(data)
    expected_data = copy.deepcopy(data)
    actual = PPOActor(PPOActorConfig(kl_ctl=0.1), engine=None)._compute_advantages(
        actual_data
    )
    expected = _actor()._compute_advantages(expected_data)

    assert actual["kl_rewards"].dtype == torch.float32
    torch.testing.assert_close(
        actual["kl_rewards"], torch.zeros_like(actual["kl_rewards"])
    )
    torch.testing.assert_close(actual["advantages"], expected["advantages"])


def test_explicit_zero_reference_logprobs_still_add_kl_reward():
    """An explicit zero-valued reference tensor remains distinct from no reference."""
    data = _batch()
    data["logprobs"] = torch.full_like(data["logprobs"], -2.0)
    data["ref_logp"] = torch.zeros_like(data["logprobs"])

    result = PPOActor(PPOActorConfig(kl_ctl=0.1), engine=None)._compute_advantages(data)

    assert torch.any(result["kl_rewards"] != 0)


@pytest.mark.parametrize("name", ["loss_mask", "is_truncated", "input_token_loss_mask"])
def test_plugin_masks_must_be_binary(name):
    """Fractional masks would disagree with downstream boolean support tests."""
    data = _batch()
    result = compute_advantages(AdvantageInputs(data, PPOActorConfig(kl_ctl=0)))
    value = torch.full_like(
        data["rewards"] if name == "is_truncated" else data["loss_mask"],
        0.5,
        dtype=torch.float32,
    )
    result = (
        replace(result, loss_mask=value)
        if name == "loss_mask"
        else replace(result, extras={name: value})
    )
    with pytest.raises(RuntimeError, match="must be binary"):
        validate_advantage_result(result, data)


@pytest.mark.parametrize("references", [[2.0], [float("nan"), 6.0]])
def test_invalid_shaped_reference_rejected(references):
    """Reference vectors must match logical rollouts and contain finite scores."""
    meta = TrajBatchMeta(1, [3], [5], [RolloutGroup((2, 1), (1.0, 3.0))])
    actor = _actor(
        reward_norm=NormConfig(group_size=2, mean_level="group"),
        advantage=AdvantageConfig(
            outcome_reward_shaping=_spec("scale_outcome", references=references)
        ),
    )
    with pytest.raises((ValueError, RuntimeError)):
        actor._compute_advantages(_batch((1.0, 1.0, 3.0)), meta)


def test_shaped_references_allow_distinct_rows_in_one_logical_rollout():
    """Explicit shaped references retain per-row rewards without reweighting them."""
    meta = TrajBatchMeta(1, [3], [5], [RolloutGroup((2, 1), (1.0, 3.0))])
    actor = _actor(
        reward_norm=NormConfig(
            group_size=2,
            mean_level="group",
            std_level="group",
            std_unbiased=False,
            eps=0,
        ),
        advantage=AdvantageConfig(
            outcome_reward_shaping=_spec("scale_outcome", references=[2.0, 6.0])
        ),
    )
    result = actor._compute_advantages(_batch((1.0, 2.0, 3.0)), meta)
    torch.testing.assert_close(
        result["advantages"][:, 0], torch.tensor([-1.0, 0.0, 1.0]), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "stage,key",
    [
        ("estimator", "unknown"),
        ("process_adv_shaping", "unknown"),
        ("outcome_reward_shaping", "unknown"),
        ("compute", "unknown"),
    ],
)
def test_unknown_builtin_rejected_at_initialization(stage, key):
    """Typos fail before rollout or training starts."""
    with pytest.raises(ValueError, match="Unknown"):
        _actor(
            advantage=AdvantageConfig(
                **{stage: AdvantageFunctionConfig(implementation=key)}
            )
        )


def test_default_pipeline_preserves_integer_outcome_rewards():
    """Legacy custom workflows may supply integer task rewards."""
    data = _batch()
    data["rewards"] = data["rewards"].long()
    actual = _actor()._compute_advantages(data)
    expected = _actor()._compute_advantages(_batch())
    assert actual["rewards"].dtype == torch.int64
    torch.testing.assert_close(
        actual["advantages"], expected["advantages"], rtol=0, atol=0
    )


def test_shaped_references_require_complete_group_metadata():
    """Manually incomplete metadata cannot change distributed normalization paths."""
    meta = TrajBatchMeta(1, [2], [5])
    actor = _actor(
        advantage=AdvantageConfig(
            outcome_reward_shaping=_spec("scale_outcome", references=[2.0, 4.0])
        )
    )
    with pytest.raises(ValueError, match="complete trajectory metadata"):
        actor._compute_advantages(_batch(), meta)


@pytest.mark.parametrize("with_rollout_groups", [False, True])
def test_actor_forwards_data_parallel_group_to_batch_normalizers(with_rollout_groups):
    """Batch reward/advantage norms must reduce over engine.data_parallel_group."""
    dp_group = object()
    norm = NormConfig(mean_level="batch", std_level="batch")
    actor = PPOActor(
        PPOActorConfig(kl_ctl=0, reward_norm=norm, adv_norm=norm),
        engine=SimpleNamespace(data_parallel_group=dp_group),
    )
    meta = (
        TrajBatchMeta(1, [2], [5], [RolloutGroup((1, 1), (1.0, 2.0))])
        if with_rollout_groups
        else None
    )
    seen = []

    def record(tensor, op=None, group=None, async_op=False):
        seen.append(group)

    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.all_reduce", side_effect=record),
    ):
        result = actor._compute_advantages(_batch(), meta)

    assert seen and all(g is dp_group for g in seen)
    assert torch.isfinite(result["advantages"]).all()


@pytest.mark.parametrize("use_decoupled_loss", [False, True])
def test_advantage_pipeline_and_mopd_sanitize_nonfinite_masked_logprobs(
    use_decoupled_loss,
):
    """Non-finite logprobs on masked positions must not turn into NaN."""
    mask = torch.tensor([[0, 1, 1, 1, 0]]).expand(2, -1).clone()
    logprobs = torch.full((2, 5), -0.5)
    logprobs[:, [0, 4]] = float("-inf")
    prox_logp = torch.full((2, 5), -0.4)
    prox_logp[:, 3:] = float("-inf")
    ref_logp = torch.full((2, 5), -0.6)
    ref_logp[:, 3:] = float("-inf")

    data = _batch()
    data.update(
        loss_mask=mask.clone(),
        logprobs=logprobs.clone(),
        prox_logp=prox_logp,
        ref_logp=ref_logp,
        mopd_teacher_logp_sum=torch.zeros(2, 5),
    )
    result = _actor(
        kl_ctl=0.1,
        recompute_logprob=not use_decoupled_loss,
        use_decoupled_loss=use_decoupled_loss,
    )._compute_advantages(data)
    masked_keys = ("logprobs", "prox_logp", "ref_logp", "mopd_behavior_logprobs")
    for key in ("advantages", "returns", "kl_rewards", *masked_keys):
        assert torch.isfinite(result[key]).all()
    for key in masked_keys:
        assert torch.all(result[key][:, 3:] == 0.0)

    mopd_actor = _actor()
    mopd_actor._mopd_loss_config = SimpleNamespace(rl_coefficient=0)
    prepared = mopd_actor._prepare_mopd_batch(
        {
            "loss_mask": mask,
            "logprobs": logprobs,
            "mopd_teacher_logp_sum": torch.zeros(2, 5),
        }
    )
    assert torch.isfinite(prepared["logprobs"]).all()
    assert torch.all(prepared["mopd_behavior_logprobs"][:, 3:] == 0.0)


def _load_example(path: Path) -> DictConfig:
    cfg = OmegaConf.load(path)
    if isinstance(cfg, DictConfig) and "defaults" in cfg:
        # Resolve inherited actor settings with the same search path as training.
        try:
            cfg, _ = parse_cli_args(["--config", str(path)])
        finally:
            GlobalHydra.instance().clear()
    return cfg


def test_group_centered_examples_disable_adv_norm(monkeypatch):
    """Check the effective settings, including recipes inheriting reward_norm."""
    # The SWE efficiency profile locates its parent via this Hydra search path.
    monkeypatch.setenv("QWEN_REPO", str(EXAMPLES_DIR.parent))
    for path in sorted(EXAMPLES_DIR.rglob("*.yaml")):
        if path == REINFORCE_BASELINE_CONFIG:
            # REINFORCE++-baseline intentionally whitens advantages after centering.
            continue
        cfg = _load_example(path)
        if OmegaConf.select(cfg, "actor.reward_norm.mean_level") != "group":
            continue
        adv_norm = OmegaConf.select(cfg, "actor.adv_norm")
        if adv_norm is not None:
            # An empty mapping defaults to batch/batch. Explicit null/null is valid.
            norm = OmegaConf.merge(OmegaConf.structured(NormConfig), adv_norm)
            assert norm.mean_level is None and norm.std_level is None, path


def test_reinforce_baseline_centers_by_group_then_normalizes_by_batch():
    """REINFORCE++-baseline uses a group baseline and global normalization."""
    cfg = _load_example(REINFORCE_BASELINE_CONFIG)
    actor = OmegaConf.to_object(to_structured_cfg(cfg, GRPOConfig)).actor
    assert actor.reward_norm is not None
    assert actor.reward_norm.mean_level == "group"
    assert not actor.reward_norm.mean_leave1out
    assert actor.reward_norm.std_level is None
    assert actor.adv_norm is not None
    assert actor.adv_norm.mean_level == "batch"
    assert actor.adv_norm.std_level == "batch"


@pytest.mark.parametrize(
    "recipe, std_level, leave_one_out",
    [("grpo", "group", False), ("drgrpo", None, False), ("rloo", None, True)],
)
def test_gsm8k_null_adv_norm_deserializes_to_none(recipe, std_level, leave_one_out):
    """Check the actor settings after merging the training configuration schema."""
    cfg = _load_example(EXAMPLES_DIR / f"math/gsm8k_{recipe}.yaml")
    assert cfg.actor.adv_norm is None
    actor = OmegaConf.to_object(to_structured_cfg(cfg, GRPOConfig)).actor
    assert isinstance(actor, PPOActorConfig)
    assert actor.adv_norm is None
    assert actor.reward_norm is not None
    assert actor.reward_norm.mean_level == "group"
    assert actor.reward_norm.std_level == std_level
    assert actor.reward_norm.mean_leave1out is leave_one_out
    if std_level is None:
        assert actor.reward_scaling == 1.0
        assert actor.reward_bias == 0.0


@pytest.mark.parametrize("std_level", [None, "group"])
def test_group_reward_norm_preserves_zero_advantages_with_unequal_lengths(std_level):
    """Response lengths in one prompt must not shift another prompt's baseline."""
    data = _batch((1.0, 0.0, 0.0, 0.0))
    # A short correct and a long wrong response, then two equally wrong responses.
    data["loss_mask"] = torch.tensor(
        [
            [0, 0, 0, 0, 1],
            [0, 1, 1, 1, 1],
            [0, 0, 0, 1, 1],
            [0, 0, 0, 1, 1],
        ]
    )
    norm = NormConfig(mean_level="group", std_level=std_level, group_size=2)
    actor = _actor(reward_norm=norm, adv_norm=None)
    result = actor._compute_advantages(data)

    # The sample variance of [1, 0] is 0.5.
    magnitude = 0.5 if std_level is None else 0.5 / (math.sqrt(0.5) + norm.eps)
    expected = torch.tensor([magnitude] + [-magnitude] * 4 + [0.0] * 4)
    active = result["advantages"][result["loss_mask"].bool()]
    torch.testing.assert_close(active, expected, rtol=1e-6, atol=0)
