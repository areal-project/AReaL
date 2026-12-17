# SPDX-License-Identifier: Apache-2.0

"""CPU regression tests for Megatron critic HF export."""

import json
import os
import sys
from importlib import import_module
from importlib.util import find_spec
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import load_file


class _TinyGPT(torch.nn.Module):
    def __init__(self, *, critic: bool):
        from areal.models.mcore.registry import ValueHead

        super().__init__()
        self.embedding = torch.nn.Module()
        self.embedding.word_embeddings = torch.nn.Embedding(8, 4)
        self.output_layer = (
            ValueHead(4, config=SimpleNamespace(sequence_parallel=False))
            if critic
            else torch.nn.Linear(4, 8, bias=False)
        )
        with torch.no_grad():
            self.output_layer.weight.fill_(2.0)


def _make_engine(monkeypatch, *, critic: bool, tied: bool, native: bool):
    from mbridge.models.qwen2 import Qwen2Bridge

    from areal.engine.megatron_engine import MegatronEngine
    from areal.models.mcore import registry

    # Exercise the pinned bridge's actual name mapping without building Megatron.
    bridge = Qwen2Bridge.__new__(Qwen2Bridge)
    bridge._DIRECT_MAPPING = {
        **bridge._DIRECT_MAPPING,
        "output_layer.weight": "lm_head.weight",
    }
    bridge.hf_config = SimpleNamespace(tie_word_embeddings=tied, save_pretrained=Mock())
    bridge._adjust_mapping_for_shared_weights()
    bridge.mpu = SimpleNamespace(ep_size=1)
    bridge.config = SimpleNamespace(fp8=None)
    bridge.dtype = torch.float32
    bridge.make_vocab_size_divisible_by = None
    bridge._get_actual_hf_path = lambda path: path
    bridge.safetensor_io = Mock()
    bridge.save_weights = Mock()

    monkeypatch.setattr(registry, "GPTModel", _TinyGPT)
    engine = MegatronEngine.__new__(MegatronEngine)
    engine.model = [_TinyGPT(critic=critic)]
    engine.bridge_cls = "mbridge"
    engine.bridge = bridge
    engine.config = SimpleNamespace(is_critic=critic, use_merged_lora=False)
    engine.mcore_config = SimpleNamespace(use_mbridge_save=native)
    engine.fp8_direct_convert = False
    engine.process_group_initialized = True
    engine._cpu_group = object()
    engine.logger = Mock()
    return engine


@pytest.fixture
def single_rank(monkeypatch):
    """Run the real shard writer on CPU with single-rank collectives."""
    if not os.getenv("AREAL_IS_IN_CI") and (
        find_spec("megatron") is None or find_spec("mbridge") is None
    ):
        pytest.skip("Megatron Core and mbridge are optional outside CPU CI")

    from areal.utils import torch_npu_compat

    # Other tests may have installed the mbridge TE stub during collection.
    # Core must take its CPU fallback before mbridge imports the shim.
    with monkeypatch.context() as core_import:
        core_import.setitem(sys.modules, "transformer_engine", None)
        import_module("megatron.core")
    import_module("areal.utils.mbridge_compat")

    # These training-only patches import MindSpeed on engine startup.
    prefix = "areal.engine.megatron_utils."
    triton = ModuleType(prefix + "triton_l2norm_patch")
    args = ModuleType(prefix + "mindspeed_args_patch")
    args.ensure_mindspeed_args_sanitized = lambda: None
    monkeypatch.setitem(sys.modules, triton.__name__, triton)
    monkeypatch.setitem(sys.modules, args.__name__, args)
    monkeypatch.setattr(torch_npu_compat, "import_mindspeed_adaptor", lambda: None)
    assert torch.get_default_device().type == "cpu"
    from areal.engine import megatron_engine
    from areal.models.mcore import hf_save

    mpu = Mock()
    mpu.get_pipeline_model_parallel_world_size.return_value = 1
    mpu.get_pipeline_model_parallel_rank.return_value = 0
    mpu.get_expert_model_parallel_world_size.return_value = 1
    mpu.get_tensor_model_parallel_world_size.return_value = 1
    mpu.get_tensor_model_parallel_rank.return_value = 0
    mpu.get_data_parallel_rank.return_value = 0
    mpu.is_pipeline_last_stage.return_value = True
    dist = Mock()
    dist.get_world_size.return_value = 1
    dist.get_rank.return_value = 0
    dist.all_gather.side_effect = lambda out, x, group: out[0].copy_(x)
    dist.all_gather_object.side_effect = lambda out, x, group: out.__setitem__(0, x)
    for module in (hf_save, megatron_engine):
        monkeypatch.setattr(module, "dist", dist)
        monkeypatch.setattr(module, "mpu", mpu)
        monkeypatch.setattr(module, "current_platform", Mock(), raising=False)


@pytest.mark.parametrize("tied,native", [(True, False), (False, False), (True, True)])
def test_critic_hf_export(single_rank, monkeypatch, tmp_path, tied, native):
    """Keep the real embedding in HF shards and the critic head only in value_head.pt."""
    engine = _make_engine(monkeypatch, critic=True, tied=tied, native=native)
    model = engine.model[0]
    expected = {k: v.clone() for k, v in model.state_dict().items()}

    engine._save_model_to_hf(str(tmp_path))

    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    key = "model.embed_tokens.weight"
    assert set(index["weight_map"]) == {key}
    embedding = expected["embedding.word_embeddings.weight"]
    assert index["metadata"]["total_size"] == embedding.nbytes
    shard = load_file(tmp_path / index["weight_map"][key])
    torch.testing.assert_close(shard, {key: embedding}, rtol=0, atol=0)
    head = torch.load(tmp_path / "value_head.pt", weights_only=True)
    torch.testing.assert_close(
        head, {"weight": expected["output_layer.weight"]}, rtol=0, atol=0
    )
    if native:
        engine.bridge.save_weights.assert_not_called()
        engine.logger.warning.assert_called_once()


def test_actor_hf_export_keeps_lm_head(single_rank, monkeypatch, tmp_path):
    """An untied actor still exports its language-model head in the HF shard."""
    engine = _make_engine(monkeypatch, critic=False, tied=False, native=False)
    engine._save_model_to_hf(str(tmp_path))
    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    shard = load_file(tmp_path / index["weight_map"]["lm_head.weight"])
    torch.testing.assert_close(
        shard["lm_head.weight"], engine.model[0].output_layer.weight, rtol=0, atol=0
    )
    assert not (tmp_path / "value_head.pt").exists()
