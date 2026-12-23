"""Tests for Megatron-Bridge deterministic provider configuration."""

import sys
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import torch

from areal.api.cli_args import FP8EngineConfig, MegatronEngineConfig


class _FinalizeReached(RuntimeError):
    pass


class _FakeProvider(SimpleNamespace):
    def register_pre_wrap_hook(self, hook) -> None:
        self.pre_wrap_hook = hook

    def finalize(self) -> None:
        self.vision_flags_at_finalize = {
            name: getattr(self, name, None)
            for name in ("freeze_vision_model", "freeze_vision_projection")
        }
        self.config_at_finalize = (
            self.deterministic_mode,
            self.attention_backend,
            self.cross_entropy_loss_fusion,
            self.bias_dropout_fusion,
        )
        raise _FinalizeReached


class _FakeBridge:
    def __init__(self, provider: _FakeProvider) -> None:
        self.provider = provider

    def to_megatron_provider(self, *, load_weights: bool) -> _FakeProvider:
        assert load_weights is False
        return self.provider


@pytest.fixture(autouse=True)
def _restore_global_deterministic_state(monkeypatch):
    monkeypatch.delenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", raising=False)
    monkeypatch.delenv("NCCL_ALGO", raising=False)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    previous_enabled = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()

    yield

    torch.use_deterministic_algorithms(
        previous_enabled,
        warn_only=previous_warn_only,
    )


def _make_mcore_config(*, deterministic: bool) -> MegatronEngineConfig:
    return MegatronEngineConfig(
        cross_entropy_loss_fusion=True,
        use_deterministic_algorithms=deterministic,
    )


def _make_provider(attention_backend) -> _FakeProvider:
    return _FakeProvider(
        deterministic_mode=False,
        attention_backend=attention_backend,
        cross_entropy_loss_fusion=True,
        bias_dropout_fusion=True,
        mtp_num_layers=None,
        gradient_accumulation_fusion=False,
    )


def _run_until_provider_finalize(
    provider: _FakeProvider,
    *,
    deterministic: bool,
    freeze_vision_model: bool | None = None,
    freeze_vision_projection: bool | None = None,
    model_type: str | None = None,
    dispatcher: str = "alltoall",
    deepep: bool = False,
    attention_backend: str | None = None,
    fp8_config: FP8EngineConfig | None = None,
) -> None:
    pytest.importorskip("mbridge")
    pytest.importorskip("megatron.core")
    from areal.models.mcore.registry import make_mcore_model

    tf_config = SimpleNamespace(params_dtype=None)
    mcore_config = _make_mcore_config(deterministic=deterministic)
    mcore_config.attention_backend = attention_backend
    mcore_config.moe_token_dispatcher_type = dispatcher
    mcore_config.moe_enable_deepep = deepep
    mcore_config.freeze_vision_model = freeze_vision_model
    mcore_config.freeze_vision_projection = freeze_vision_projection
    mcore_config.fp8_config = fp8_config

    with (
        mock.patch.multiple(
            "areal.models.mcore.registry.mpu",
            get_tensor_model_parallel_world_size=mock.DEFAULT,
            get_pipeline_model_parallel_world_size=mock.DEFAULT,
            get_context_parallel_world_size=mock.DEFAULT,
            get_expert_model_parallel_world_size=mock.DEFAULT,
            get_expert_tensor_parallel_world_size=mock.DEFAULT,
        ) as mpu_mocks,
        pytest.raises(_FinalizeReached),
    ):
        for getter in mpu_mocks.values():
            getter.return_value = 1
        make_mcore_model(
            hf_config=SimpleNamespace(model_type=model_type),
            tf_config=tf_config,
            mcore_config=mcore_config,
            bridge=_FakeBridge(provider),
            bridge_type="megatron-bridge",
        )
    assert tf_config.attention_backend == provider.attention_backend


@pytest.mark.parametrize("freeze_encoder", [False, True])
@pytest.mark.parametrize("freeze_projection", [False, True])
def test_megatron_bridge_vision_freezing_reaches_provider_before_finalize(
    freeze_encoder, freeze_projection
):
    provider = _make_provider(attention_backend=object())
    provider.freeze_vision_model = False
    provider.freeze_vision_projection = False

    _run_until_provider_finalize(
        provider,
        deterministic=False,
        freeze_vision_model=freeze_encoder,
        freeze_vision_projection=freeze_projection,
    )

    assert provider.vision_flags_at_finalize == {
        "freeze_vision_model": freeze_encoder,
        "freeze_vision_projection": freeze_projection,
    }


def test_megatron_bridge_default_does_not_unfreeze_provider():
    provider = _make_provider(attention_backend=object())
    provider.freeze_vision_model = True
    provider.freeze_vision_projection = True

    _run_until_provider_finalize(provider, deterministic=False)

    assert all(provider.vision_flags_at_finalize.values())


@pytest.mark.parametrize(
    "model_type", ["qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe"]
)
def test_megatron_bridge_qwen_vision_is_frozen_by_default(model_type):
    provider = _make_provider(attention_backend=object())
    provider.freeze_vision_model = False
    provider.freeze_vision_projection = False
    _run_until_provider_finalize(provider, deterministic=False, model_type=model_type)
    assert all(provider.vision_flags_at_finalize.values())


def test_megatron_bridge_qwen_vision_can_be_explicitly_unfrozen():
    provider = _make_provider(attention_backend=object())
    provider.freeze_vision_model = True
    provider.freeze_vision_projection = True
    _run_until_provider_finalize(
        provider,
        deterministic=False,
        model_type="qwen3_5",
        freeze_vision_model=False,
        freeze_vision_projection=False,
    )
    assert not any(provider.vision_flags_at_finalize.values())


@pytest.mark.parametrize("option", ["freeze_vision_model", "freeze_vision_projection"])
def test_megatron_bridge_rejects_unsupported_vision_freezing(option):
    provider = _make_provider(attention_backend=object())

    with pytest.raises(ValueError, match=f"does not support {option}"):
        _run_until_provider_finalize(provider, deterministic=False, **{option: True})


def test_megatron_bridge_provider_applies_determinism_before_finalize():
    """Deterministic settings reach the actual provider before finalization."""
    enums = pytest.importorskip("megatron.core.transformer.enums")
    provider = _make_provider(enums.AttnBackend.auto)

    _run_until_provider_finalize(provider, deterministic=True)

    assert provider.config_at_finalize == (
        True,
        enums.AttnBackend.flash,
        False,
        False,
    )


def test_megatron_bridge_provider_applies_fusion_config_when_nondeterministic():
    """The engine fusion setting still applies without deterministic mode."""
    attention_backend = object()
    provider = _make_provider(attention_backend)

    _run_until_provider_finalize(provider, deterministic=False)

    assert provider.config_at_finalize == (
        False,
        attention_backend,
        True,
        True,
    )


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_text"])
def test_megatron_bridge_bf16_does_not_import_fp8_training_hook(
    monkeypatch, model_type
):
    """BF16 training must not depend on the optional GDN FP8 recipe APIs."""
    monkeypatch.setitem(sys.modules, "areal.engine.megatron_utils.qwen3_5_fp8", None)
    provider = _make_provider(attention_backend=object())
    provider.fp8 = None
    provider.freeze_vision_model = False
    provider.freeze_vision_projection = False

    _run_until_provider_finalize(
        provider,
        deterministic=False,
        model_type=model_type,
        fp8_config=None,
    )

    assert provider.fp8 is None
    assert not hasattr(provider, "pre_wrap_hook")


def test_megatron_bridge_fp8_reaches_provider_before_finalize():
    """FP8 must reach the fresh provider used to build the actual TE modules."""
    provider = _make_provider(attention_backend=object())
    provider.fp8 = None
    provider.fp8_recipe = "delayed"
    provider.fp8_param = True
    provider.freeze_vision_model = False
    provider.freeze_vision_projection = False
    _run_until_provider_finalize(
        provider,
        deterministic=False,
        fp8_config=FP8EngineConfig(recipe="blockwise", param=False),
        model_type="qwen3_5",
    )
    assert provider.fp8 == "e4m3"
    assert provider.fp8_recipe == "blockwise"
    assert provider.fp8_param is False
    assert all(provider.vision_flags_at_finalize.values())
    from areal.engine.megatron_utils.qwen3_5_fp8 import Qwen35FP8Training

    assert provider.pre_wrap_hook is Qwen35FP8Training.prepare_model


@pytest.mark.parametrize("fusion_enabled", [False, True])
@pytest.mark.parametrize("extension_available", [False, True])
def test_megatron_bridge_fusion_requires_native_output_extension(
    monkeypatch, fusion_enabled, extension_available
):
    """Provider fusion must support the native output head before construction."""
    provider = _make_provider(attention_backend=object())
    provider.gradient_accumulation_fusion = fusion_enabled
    extension = (
        ModuleType("fused_weight_gradient_mlp_cuda") if extension_available else None
    )
    monkeypatch.setitem(sys.modules, "fused_weight_gradient_mlp_cuda", extension)

    _run_until_provider_finalize(provider, deterministic=False)

    assert provider.gradient_accumulation_fusion == (
        fusion_enabled and extension_available
    )


def test_megatron_bridge_rejects_multilayer_mtp_training():
    """AReaL currently supports training one MTP prediction layer."""
    pytest.importorskip("mbridge")
    pytest.importorskip("megatron.core")
    from areal.models.mcore.registry import make_mcore_model

    provider = _make_provider(attention_backend=object())
    provider.mtp_num_layers = 2
    mcore_config = _make_mcore_config(deterministic=False)
    mcore_config.enable_mtp = True
    mcore_config.enable_mtp_training = True
    mcore_config.mtp_loss_scaling_factor = 0.1

    with (
        mock.patch.multiple(
            "areal.models.mcore.registry.mpu",
            get_tensor_model_parallel_world_size=mock.DEFAULT,
            get_pipeline_model_parallel_world_size=mock.DEFAULT,
            get_context_parallel_world_size=mock.DEFAULT,
            get_expert_model_parallel_world_size=mock.DEFAULT,
            get_expert_tensor_parallel_world_size=mock.DEFAULT,
        ) as mpu_mocks,
        pytest.raises(ValueError, match="supports exactly one prediction layer"),
    ):
        for getter in mpu_mocks.values():
            getter.return_value = 1
        make_mcore_model(
            hf_config=SimpleNamespace(),
            tf_config=SimpleNamespace(params_dtype=None),
            mcore_config=mcore_config,
            bridge=_FakeBridge(provider),
            bridge_type="megatron-bridge",
        )


def test_megatron_bridge_enables_native_mtp_gradient_isolation():
    """MCore's native detach path must be configured before provider finalize."""
    pytest.importorskip("mbridge")
    pytest.importorskip("megatron.core")
    from areal.models.mcore.registry import make_mcore_model

    provider = _make_provider(attention_backend=object())
    provider.mtp_num_layers = 1
    provider.mtp_detach_heads = False
    mcore_config = _make_mcore_config(deterministic=False)
    mcore_config.enable_mtp = True
    mcore_config.enable_mtp_training = True
    mcore_config.mtp_loss_scaling_factor = 0.1

    with (
        mock.patch.multiple(
            "areal.models.mcore.registry.mpu",
            get_tensor_model_parallel_world_size=mock.DEFAULT,
            get_pipeline_model_parallel_world_size=mock.DEFAULT,
            get_context_parallel_world_size=mock.DEFAULT,
            get_expert_model_parallel_world_size=mock.DEFAULT,
            get_expert_tensor_parallel_world_size=mock.DEFAULT,
        ) as mpu_mocks,
        pytest.raises(_FinalizeReached),
    ):
        for getter in mpu_mocks.values():
            getter.return_value = 1
        make_mcore_model(
            hf_config=SimpleNamespace(),
            tf_config=SimpleNamespace(params_dtype=None),
            mcore_config=mcore_config,
            bridge=_FakeBridge(provider),
            bridge_type="megatron-bridge",
        )

    assert provider.mtp_detach_heads is True


@pytest.mark.parametrize(
    "dispatcher,deepep,expected",
    [
        ("alltoall", False, "alltoall"),
        ("flex", True, "flex"),
        ("flex", False, "alltoall"),
        ("allgather", False, "alltoall"),
    ],
)
def test_megatron_bridge_honors_expert_dispatcher(dispatcher, deepep, expected):
    MegatronEngineConfig(
        bridge_type="megatron-bridge",
        moe_token_dispatcher_type=dispatcher,
        moe_enable_deepep=deepep,
    )
    pytest.importorskip("mbridge")
    pytest.importorskip("megatron.core")
    provider = _make_provider(attention_backend=object())
    with mock.patch("areal.models.mcore.registry.logger.warning") as warning:
        _run_until_provider_finalize(
            provider, deterministic=False, dispatcher=dispatcher, deepep=deepep
        )
    if dispatcher != expected:
        warning.assert_called_once()
        assert dispatcher in warning.call_args.args
        assert expected in warning.call_args.args[0]
    else:
        warning.assert_not_called()
    assert provider.moe_token_dispatcher_type == expected
    assert provider.moe_enable_deepep is deepep


@pytest.mark.parametrize("backend", ["auto", "flash", "fused", "unfused"])
def test_explicit_attention_backend_reaches_provider_before_finalize(backend):
    enums = pytest.importorskip("megatron.core.transformer.enums")
    provider = _make_provider(enums.AttnBackend.auto)
    _run_until_provider_finalize(
        provider, deterministic=False, attention_backend=backend
    )
    assert provider.config_at_finalize == (
        False,
        enums.AttnBackend[backend],
        True,
        True,
    )


def _run_megatron_bridge_with_mocks(
    provider: _FakeProvider,
    mcore_config: MegatronEngineConfig,
    tf_config: SimpleNamespace,
    *,
    tp_size: int = 1,
) -> None:
    pytest.importorskip("mbridge")
    pytest.importorskip("megatron.core")
    from areal.models.mcore.registry import make_mcore_model

    with mock.patch.multiple(
        "areal.models.mcore.registry.mpu",
        get_tensor_model_parallel_world_size=mock.DEFAULT,
        get_pipeline_model_parallel_world_size=mock.DEFAULT,
        get_context_parallel_world_size=mock.DEFAULT,
        get_expert_model_parallel_world_size=mock.DEFAULT,
        get_expert_tensor_parallel_world_size=mock.DEFAULT,
    ) as mpu_mocks:
        for getter in mpu_mocks.values():
            getter.return_value = 1
        mpu_mocks["get_tensor_model_parallel_world_size"].return_value = tp_size
        make_mcore_model(
            hf_config=SimpleNamespace(),
            tf_config=tf_config,
            mcore_config=mcore_config,
            bridge=_FakeBridge(provider),
            bridge_type="megatron-bridge",
        )


@pytest.mark.parametrize("tp_size", [1, 4])
def test_megatron_bridge_syncs_sequence_parallel_to_tf_config(tp_size):
    """tf_config.sequence_parallel must match provider.sequence_parallel."""
    provider = _make_provider(attention_backend=object())
    tf_config = SimpleNamespace(params_dtype=None, sequence_parallel=False)
    cfg = _make_mcore_config(deterministic=False)
    with pytest.raises(_FinalizeReached):
        _run_megatron_bridge_with_mocks(provider, cfg, tf_config, tp_size=tp_size)
    assert provider.sequence_parallel is (tp_size > 1)
    assert tf_config.sequence_parallel is (tp_size > 1)


def test_megatron_bridge_forwards_moe_overrides_and_preserves_none_defaults():
    """MoE overrides reach provider and tf_config while None preserves defaults."""
    provider = _make_provider(attention_backend=object())
    provider.__dict__.update(
        moe_permute_fusion=False,
        moe_router_fusion=False,
        moe_shared_expert_overlap=True,
        moe_router_bias_update_rate=1e-4,
        moe_router_dtype="fp32",
        moe_z_loss_coeff=None,
    )
    tf_config = SimpleNamespace(params_dtype=None)
    cfg = MegatronEngineConfig(
        moe_permute_fusion=True,
        moe_router_fusion=False,
        moe_shared_expert_overlap=None,
        moe_router_bias_update_rate=None,
        moe_router_dtype=None,
        moe_z_loss_coeff=1e-3,
    )
    with pytest.raises(_FinalizeReached):
        _run_megatron_bridge_with_mocks(provider, cfg, tf_config)

    expected = {
        "moe_permute_fusion": True,
        "moe_router_fusion": False,
        "moe_shared_expert_overlap": True,
        "moe_router_bias_update_rate": pytest.approx(1e-4),
        "moe_router_dtype": "fp32",
        "moe_z_loss_coeff": pytest.approx(1e-3),
    }
    for target in (provider, tf_config):
        for name, value in expected.items():
            assert getattr(target, name) == value


def test_megatron_bridge_forwards_default_fp32_router_and_falsy_moe_overrides():
    """Default fp32 router dtype and explicit falsy MoE overrides must take effect."""
    provider = _make_provider(attention_backend=object())
    provider.__dict__.update(
        moe_router_dtype=None,
        moe_shared_expert_overlap=True,
        moe_router_bias_update_rate=1e-4,
        moe_z_loss_coeff=1e-3,
    )
    tf_config = SimpleNamespace(params_dtype=None)
    cfg = MegatronEngineConfig(
        moe_shared_expert_overlap=False,
        moe_router_bias_update_rate=0.0,
        moe_z_loss_coeff=0.0,
    )
    with pytest.raises(_FinalizeReached):
        _run_megatron_bridge_with_mocks(provider, cfg, tf_config)

    for target in (provider, tf_config):
        assert target.moe_router_dtype == "fp32"
        assert target.moe_shared_expert_overlap is False
        assert target.moe_router_bias_update_rate == 0.0
        assert target.moe_z_loss_coeff == 0.0


def test_megatron_bridge_rejects_deepep_with_forced_alltoall_dispatcher():
    """DeepEP fails fast in config __post_init__ and before provider creation."""
    with pytest.raises(ValueError, match="moe_enable_deepep=True is not supported"):
        MegatronEngineConfig(bridge_type="megatron-bridge", moe_enable_deepep=True)

    pytest.importorskip("mbridge")
    pytest.importorskip("megatron.core")
    from areal.models.mcore.registry import make_mcore_model

    bridge = mock.Mock()
    with pytest.raises(ValueError, match="moe_enable_deepep=True is not supported"):
        make_mcore_model(
            hf_config=SimpleNamespace(),
            tf_config=SimpleNamespace(params_dtype=None),
            mcore_config=MegatronEngineConfig(moe_enable_deepep=True),
            bridge=bridge,
            bridge_type="megatron-bridge",
        )
    bridge.to_megatron_provider.assert_not_called()


@pytest.mark.parametrize(
    "provider_fusion,config_fusion,expect_error",
    [(True, False, False), (False, True, True)],
)
def test_megatron_bridge_router_fusion_override_applies_before_router_replay(
    provider_fusion, config_fusion, expect_error
):
    """Router fusion overrides must take effect before router replay validation."""
    provider = _make_provider(attention_backend=object())
    provider.moe_router_fusion = provider_fusion
    tf_config = SimpleNamespace(params_dtype=None, moe_router_fusion=provider_fusion)
    cfg = _make_mcore_config(deterministic=False)
    cfg.moe_router_fusion = config_fusion
    cfg.enable_router_replay = True

    expected_exc = (
        pytest.raises(ValueError, match="moe_router_fusion=True")
        if expect_error
        else pytest.raises(_FinalizeReached)
    )
    with expected_exc:
        _run_megatron_bridge_with_mocks(provider, cfg, tf_config)

    if not expect_error:
        assert provider.moe_router_fusion is False
        assert tf_config.moe_router_fusion is False
        assert provider.moe_enable_routing_replay is True
        assert tf_config.moe_enable_routing_replay is True
