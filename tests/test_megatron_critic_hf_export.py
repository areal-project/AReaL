# SPDX-License-Identifier: Apache-2.0

"""CPU regression tests for Megatron critic HF export and reload."""

import json
from types import SimpleNamespace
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


def _make_engine(
    monkeypatch, *, critic: bool, tied: bool, native: bool, vlm: bool = False
):
    from mbridge.models.qwen2 import Qwen2Bridge

    from areal.engine.megatron_engine import MegatronEngine
    from areal.models.mcore import registry

    # Exercise the pinned bridge's actual name mapping without building Megatron.
    if vlm:
        from mbridge.models.qwen2_5_vl import Qwen2_5VLBridge

        bridge = Qwen2_5VLBridge.__new__(Qwen2_5VLBridge)
    else:
        bridge = Qwen2Bridge.__new__(Qwen2Bridge)
    output_key = "language_model.output_layer.weight" if vlm else "output_layer.weight"
    bridge._DIRECT_MAPPING = {**bridge._DIRECT_MAPPING, output_key: "lm_head.weight"}
    bridge.hf_config = SimpleNamespace(tie_word_embeddings=tied)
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
    engine.config = SimpleNamespace(is_critic=critic)
    engine.mcore_config = SimpleNamespace(use_mbridge_save=native)
    engine.fp8_direct_convert = False
    engine.process_group_initialized = True
    engine._cpu_group = object()
    engine.logger = Mock()
    return engine


@pytest.fixture
def single_rank(monkeypatch):
    """Run the real shard writer and loader with single-rank collectives."""
    pytest.importorskip("megatron.core")
    pytest.importorskip("mbridge")
    from areal.engine import megatron_engine
    from areal.models.mcore import hf_load, hf_save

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
    for module in (hf_save, hf_load, megatron_engine):
        monkeypatch.setattr(module, "dist", dist)
        monkeypatch.setattr(module, "mpu", mpu)
        monkeypatch.setattr(module, "current_platform", Mock())
    monkeypatch.setattr(hf_save, "finalize_hf_export", Mock())


@pytest.mark.parametrize("tied,native", [(True, False), (False, False), (True, True)])
def test_critic_hf_export_round_trip(single_rank, monkeypatch, tmp_path, tied, native):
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

    restored = _TinyGPT(critic=True)
    with torch.no_grad():
        restored.output_layer.weight.zero_()
    engine.model = [restored]
    engine._load_model_from_hf(str(tmp_path))
    torch.testing.assert_close(restored.state_dict(), expected, rtol=0, atol=0)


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


def test_critic_last_stage_exports_norm_without_embedding(
    single_rank, monkeypatch, tmp_path
):
    """A stage without the embedding must not publish the head under its key."""
    engine = _make_engine(monkeypatch, critic=True, tied=True, native=False)
    model = engine.model[0]
    del model.embedding
    model.decoder = torch.nn.Module()
    model.decoder.layers = torch.nn.ModuleList()
    model.decoder.final_layernorm = torch.nn.RMSNorm(4)

    engine._save_model_to_hf(str(tmp_path))

    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == {"model.norm.weight"}
    assert (tmp_path / "value_head.pt").exists()


def test_critic_hf_export_wrapped_vpp_chunks(single_rank, monkeypatch, tmp_path):
    """Export both local VPP chunks and take the head only from the final chunk."""
    from megatron.core.distributed import DistributedDataParallel as DDP

    engine = _make_engine(monkeypatch, critic=True, tied=True, native=False, vlm=True)
    first, last = engine.model[0], _TinyGPT(critic=True)
    del first.output_layer
    engine.model = []
    expected = {}
    # On the last PP rank both chunks have a local layer 0, with different
    # global numbers. Neither chunk owns the embedding.
    for chunk, number in ((first, 2), (last, 4)):
        del chunk.embedding
        layer = torch.nn.Module()
        layer.layer_number = number
        layer.self_attention = torch.nn.Module()
        proj = torch.nn.Linear(4, 4, bias=False)
        layer.self_attention.linear_proj = proj
        chunk.decoder = torch.nn.Module()
        chunk.decoder.layers = torch.nn.ModuleList([layer])
        expected[f"model.layers.{number - 1}.self_attn.o_proj.weight"] = (
            proj.weight.detach().clone()
        )

        # Use the wrapper type recognized by mbridge without building GPU buffers.
        ddp = DDP.__new__(DDP)
        torch.nn.Module.__init__(ddp)
        ddp.module = torch.nn.Module()
        ddp.module.language_model = chunk
        engine.model.append(ddp)

    engine._save_model_to_hf(str(tmp_path))

    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == set(expected)
    (filename,) = set(index["weight_map"].values())
    shard = load_file(tmp_path / filename)
    torch.testing.assert_close(shard, expected, rtol=0, atol=0)
    head = torch.load(tmp_path / "value_head.pt", weights_only=True)
    torch.testing.assert_close(head, last.output_layer.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("has_draft", [True, False])
def test_ling_fast_export_preserves_only_restored_mtp(
    single_rank, monkeypatch, tmp_path, has_draft
):
    """An unbuilt Ling head may still be restored from the frozen HF source."""
    from safetensors.torch import save_file

    from areal.models.mcore import hf_save
    from areal.models.mcore.bailing_v3_bridge import BailingV3Bridge

    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    text = dict(num_hidden_layers=2, num_nextn_predict_layers=1)
    config = dict(model_type="bailing_moe_v3_vl", text_config=text)
    (source / "config.json").write_text(json.dumps(config))
    draft = "model.layers.2.eh_proj.weight"
    original = {"lm_head.weight": torch.zeros(8, 4)}
    if has_draft:
        original[draft] = torch.arange(4).float()
    save_file(original, source / "model.safetensors")

    engine = _make_engine(monkeypatch, critic=False, tied=False, native=False)
    engine.config.use_lora = False
    engine.bridge = BailingV3Bridge.__new__(BailingV3Bridge)
    engine.bridge.hf_config = SimpleNamespace(**text)
    engine.bridge.mpu = SimpleNamespace(ep_size=1)
    engine.bridge.make_vocab_size_divisible_by = None
    engine.bridge.config = SimpleNamespace(fp8=None)
    engine.bridge.vl_config = engine.hf_config = SimpleNamespace(
        model_type=config["model_type"],
        name_or_path=str(source),
        text_config=engine.bridge.hf_config,
    )

    def export_config(cfg, path, **kwargs):
        assert cfg is engine.hf_config
        (output / "config.json").write_text(json.dumps(config))

    monkeypatch.setattr(hf_save, "finalize_hf_export", export_config)
    assert engine._mtp_head_dropped
    engine._save_model_to_hf(str(output))
    exported = json.loads((output / "config.json").read_text())
    index = json.loads((output / "model.safetensors.index.json").read_text())
    names = index["weight_map"]
    assert (draft in names) == has_draft
    assert exported["text_config"]["num_nextn_predict_layers"] == int(has_draft)
    if has_draft:
        torch.testing.assert_close(
            load_file(output / names[draft])[draft], original[draft]
        )
    torch.testing.assert_close(
        load_file(output / names["lm_head.weight"])["lm_head.weight"],
        engine.model[0].output_layer.weight,
    )
