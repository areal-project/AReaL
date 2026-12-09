# SPDX-License-Identifier: Apache-2.0

import dataclasses
import enum
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from areal.models.mcore.mcore_bridge_adapter import (
    MEGATRON_ATTENTION_BACKEND_ENV,
    MCoreBridgeAdapter,
    resolve_attention_backend_from_env,
)


class _FakeAttnBackend(enum.Enum):
    flash = 1
    fused = 2
    unfused = 3
    local = 4
    auto = 5


def _install_fake_attn_backend(monkeypatch):
    megatron_pkg = ModuleType("megatron")
    core_pkg = ModuleType("megatron.core")
    transformer_pkg = ModuleType("megatron.core.transformer")
    enums_mod = ModuleType("megatron.core.transformer.enums")
    enums_mod.AttnBackend = _FakeAttnBackend

    for name, mod in (
        ("megatron", megatron_pkg),
        ("megatron.core", core_pkg),
        ("megatron.core.transformer", transformer_pkg),
        ("megatron.core.transformer.enums", enums_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)


def test_resolve_attention_backend_from_env_unset_returns_none(monkeypatch):
    monkeypatch.delenv(MEGATRON_ATTENTION_BACKEND_ENV, raising=False)
    assert resolve_attention_backend_from_env() is None

    monkeypatch.setenv(MEGATRON_ATTENTION_BACKEND_ENV, "   ")
    assert resolve_attention_backend_from_env() is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("flash", _FakeAttnBackend.flash),
        ("FLASH", _FakeAttnBackend.flash),
        ("fused", _FakeAttnBackend.fused),
        ("unfused", _FakeAttnBackend.unfused),
        ("local", _FakeAttnBackend.local),
        ("auto", _FakeAttnBackend.auto),
    ],
)
def test_resolve_attention_backend_from_env_valid(monkeypatch, raw, expected):
    _install_fake_attn_backend(monkeypatch)
    monkeypatch.setenv(MEGATRON_ATTENTION_BACKEND_ENV, raw)
    assert resolve_attention_backend_from_env() is expected


def test_resolve_attention_backend_from_env_invalid_raises(monkeypatch):
    monkeypatch.setenv(MEGATRON_ATTENTION_BACKEND_ENV, "invalid_backend")
    with pytest.raises(ValueError, match=MEGATRON_ATTENTION_BACKEND_ENV):
        resolve_attention_backend_from_env()


def test_mcore_bridge_adapter_applies_env_attention_backend(monkeypatch):
    _install_fake_attn_backend(monkeypatch)

    @dataclasses.dataclass
    class _FakeModelConfig:
        params_dtype: object = None
        pipeline_dtype: object = None
        bf16: bool = False
        fp16: bool = False
        tensor_model_parallel_size: int = 1
        pipeline_model_parallel_size: int = 1
        context_parallel_size: int = 1
        expert_model_parallel_size: int = 1
        expert_tensor_parallel_size: int = 1
        sequence_parallel: bool = False
        virtual_pipeline_model_parallel_size: int | None = None
        variable_seq_lengths: bool = True
        language_model_only: bool = False
        batch_p2p_comm: bool = False
        overlap_p2p_comm: bool = False
        attention_backend: object = _FakeAttnBackend.auto
        bridge: object = None

    mcore_bridge_mod = ModuleType("mcore_bridge")
    mcore_bridge_mod.ModelConfig = _FakeModelConfig
    mcore_bridge_mod.hf_to_mcore_config = lambda _cfg: {}
    monkeypatch.setitem(sys.modules, "mcore_bridge", mcore_bridge_mod)

    import transformers

    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        staticmethod(lambda *_args, **_kwargs: SimpleNamespace(model_type="qwen3")),
    )

    # Env var overrides default attention_backend when not explicitly provided.
    monkeypatch.setenv(MEGATRON_ATTENTION_BACKEND_ENV, "flash")
    adapter = MCoreBridgeAdapter(
        "dummy/model",
        dtype=torch.bfloat16,
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=2,
        context_parallel_size=1,
        expert_model_parallel_size=4,
        expert_tensor_parallel_size=1,
        virtual_pipeline_model_parallel_size=None,
        gradient_checkpointing=False,
        recompute_granularity=None,
        recompute_method=None,
        recompute_num_layers=None,
        distribute_saved_activations=None,
        recompute_modules=None,
        language_model_only=False,
    )
    assert adapter.config.attention_backend is _FakeAttnBackend.flash

    # Explicit transformer_config_overrides takes precedence over env var.
    adapter_explicit = MCoreBridgeAdapter(
        "dummy/model",
        dtype=torch.bfloat16,
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=2,
        context_parallel_size=1,
        expert_model_parallel_size=4,
        expert_tensor_parallel_size=1,
        virtual_pipeline_model_parallel_size=None,
        gradient_checkpointing=False,
        recompute_granularity=None,
        recompute_method=None,
        recompute_num_layers=None,
        distribute_saved_activations=None,
        recompute_modules=None,
        language_model_only=False,
        transformer_config_overrides={"attention_backend": _FakeAttnBackend.fused},
    )
    assert adapter_explicit.config.attention_backend is _FakeAttnBackend.fused
