# SPDX-License-Identifier: Apache-2.0
"""Guards that v1 AWEX colocation never activates for controller v2."""

from unittest.mock import Mock

import pytest
from transformers import PretrainedConfig

from areal.api.cli_args import SchedulingStrategy
from areal.trainer.rl_trainer import PPOTrainer


def _config(version: str, mode: str, colocated: bool, use_lora: bool = False):
    actor = type(
        "Actor",
        (),
        {
            "_version": version,
            "weight_update_mode": mode,
            "use_lora": use_lora,
            "scheduling_strategy": SchedulingStrategy(
                type="colocation" if colocated else "separation",
                target="rollout" if colocated else "",
            ),
        },
    )()
    rollout = type("Rollout", (), {"scheduling_strategy": None})()
    return type("Cfg", (), {"actor": actor, "rollout": rollout})()


class TestV1AwexColocateGate:
    @pytest.mark.parametrize(
        "version,mode,colocated,expected",
        [
            ("v1", "awex", True, True),
            ("v1", "awex", False, True),
            ("v2", "awex", True, False),
            ("v2", "awex", False, False),
            ("v1", "xccl", True, False),
            ("v1", "disk", True, False),
        ],
    )
    def test_gate_selects_v1_awex_whatever_the_strategy(
        self, version, mode, colocated, expected
    ):
        trainer = object.__new__(PPOTrainer)
        cfg = _config(version, mode, colocated)

        assert PPOTrainer._is_v1_awex_colocate(trainer, cfg) is expected

    def test_the_default_separation_strategy_still_selects_v1_awex(self):
        """AWEX runs opt in with weight_update_mode, not with a strategy.

        examples/math/gsm8k_grpo.yaml leaves actor and rollout on the dataclass
        default, so requiring colocation here skips the meta-server handoff and
        every worker starts its own; the run then waits on 'infer_conf' forever.
        """
        trainer = object.__new__(PPOTrainer)
        default = SchedulingStrategy()

        assert default.type == "separation"
        assert (
            PPOTrainer._is_v1_awex_colocate(
                trainer, _config("v1", "awex", colocated=False)
            )
            is True
        )


class TestQwen2WeightUpdateGuard:
    @pytest.mark.parametrize(
        "model_config",
        [
            {"model_type": "qwen2"},
            {"architectures": ["Qwen2ForCausalLM"]},
        ],
    )
    @pytest.mark.parametrize(
        "version,mode",
        [
            ("v1", "awex"),
            ("v2", "awex"),
            ("v2", "xccl"),
        ],
    )
    def test_qwen2_rejects_unsupported_weight_update(
        self, monkeypatch, model_config, version, mode
    ):
        trainer = object.__new__(PPOTrainer)
        trainer.config = _config(version, mode, colocated=False)
        trainer.actor_alloc = Mock(backend="megatron")
        trainer.rollout_alloc = Mock(backend="sglang")
        trainer.config.actor.path = "renamed-checkpoint"
        load_config = Mock(return_value=(model_config, {}))
        monkeypatch.setattr(PretrainedConfig, "get_config_dict", load_config)

        with pytest.raises(
            ValueError, match="Qwen2/Qwen2.5 text models do not support Megatron AWEX"
        ):
            trainer._validate_weight_update_model()

        load_config.assert_called_once_with("renamed-checkpoint")

    @pytest.mark.parametrize(
        "version,mode,use_lora",
        [
            ("v1", "xccl", False),
            ("v1", "disk", False),
            ("v2", "disk", False),
            ("v2", "xccl", True),
            ("v2", "awex", True),
            ("v2", "disk", True),
        ],
    )
    def test_supported_modes_do_not_load_model_config(
        self, monkeypatch, version, mode, use_lora
    ):
        trainer = object.__new__(PPOTrainer)
        trainer.config = _config(version, mode, colocated=False, use_lora=use_lora)
        trainer.actor_alloc = Mock(backend="megatron")
        load_config = Mock(side_effect=AssertionError("must not load model config"))
        monkeypatch.setattr(PretrainedConfig, "get_config_dict", load_config)

        trainer._validate_weight_update_model()

        load_config.assert_not_called()

    def test_v2_fsdp_qwen2_does_not_require_megatron_converter(self, monkeypatch):
        trainer = object.__new__(PPOTrainer)
        trainer.config = _config("v2", "xccl", colocated=False)
        trainer.actor_alloc = Mock(backend="fsdp")
        load_config = Mock(side_effect=AssertionError("must not load model config"))
        monkeypatch.setattr(PretrainedConfig, "get_config_dict", load_config)

        trainer._validate_weight_update_model()

        load_config.assert_not_called()

    @pytest.mark.parametrize(
        "model_type,architecture",
        [
            ("qwen3", "Qwen3ForCausalLM"),
            ("qwen3_5", "Qwen3_5ForConditionalGeneration"),
            ("qwen2_5_vl", "Qwen2_5_VLForConditionalGeneration"),
        ],
    )
    def test_other_architectures_are_not_rejected(
        self, monkeypatch, model_type, architecture
    ):
        trainer = object.__new__(PPOTrainer)
        trainer.config = _config("v2", "awex", colocated=False)
        trainer.actor_alloc = Mock(backend="megatron")
        trainer.rollout_alloc = Mock(backend="sglang")
        trainer.config.actor.path = "checkpoint"
        monkeypatch.setattr(
            PretrainedConfig,
            "get_config_dict",
            Mock(
                return_value=(
                    {"model_type": model_type, "architectures": [architecture]},
                    {},
                )
            ),
        )

        trainer._validate_weight_update_model()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@pytest.mark.parametrize("inherited", [True, False])
@pytest.mark.parametrize(
    "key,value",
    [
        ("weight_update_mode", "xccl"),
        ("_version", "v2"),
        ("enable_delta_weight_update", True),
        ("use_lora", True),
    ],
)
def test_weftmoe_rejects_unsupported_train_config(monkeypatch, inherited, key, value):
    from areal.api.cli_args import SchedulingSpec, TrainEngineConfig

    monkeypatch.setenv("AREAL_USE_WEFTMOE", "1" if inherited else "0")
    spec = SchedulingSpec(env_vars={} if inherited else {"AREAL_USE_WEFTMOE": "1"})
    kwargs = dict(
        backend="megatron:d1", scheduling_spec=[spec], weight_update_mode="awex"
    )
    TrainEngineConfig(**kwargs)
    with pytest.raises(ValueError, match=key):
        TrainEngineConfig(**{**kwargs, key: value})


@pytest.mark.parametrize(
    "driver,worker,expected",
    [("1", None, "1"), ("0", "1", "1"), ("1", "0", "0"), ("0", None, "0")],
)
def test_weftmoe_actor_cumem_inherits_driver(monkeypatch, driver, worker, expected):
    from areal.api.cli_args import SchedulingSpec

    monkeypatch.setattr("areal.trainer.rl_trainer.is_single_controller", lambda: True)
    monkeypatch.setenv("AREAL_USE_WEFTMOE", driver)
    spec = SchedulingSpec(env_vars={"NCCL_CUMEM_ENABLE": "1"})
    if worker is not None:
        spec.env_vars["AREAL_USE_WEFTMOE"] = worker
    trainer = object.__new__(PPOTrainer)
    trainer.rollout_alloc = Mock(backend="sglang")
    trainer.config = Mock(actor=Mock(scheduling_spec=[spec]))
    trainer._amend_xccl_weight_update_envvar()
    assert spec.env_vars["NCCL_CUMEM_ENABLE"] == expected
