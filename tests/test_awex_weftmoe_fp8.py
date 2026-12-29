# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from areal.engine.awex.adapters.weftmoe_fp8 import convert_fp8

pytestmark = pytest.mark.sglang


@pytest.mark.parametrize("tp,block", [(2, 128), (1, 32)])
def test_qwen35_fp8_train_and_infer_byte_scale_mapping(tp, block):
    from awex.models.registry import (
        get_infer_weights_converter,
        get_train_weights_converter,
    )
    from awex.sharding.mcore_sharding import get_mcore_sharding_strategy
    from awex.sharding.rank_info import RankInfo
    from awex.sharding.sglang_sharding import get_sglang_sharding_strategy

    config = SimpleNamespace(
        num_experts=16,
        hidden_size=256,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_hidden_layers=2,
        moe_intermediate_size=128,
        tie_word_embeddings=False,
    )
    train_rank = RankInfo(
        tp_rank=0,
        tp_size=tp,
        pp_rank=0,
        pp_size=1,
        dp_rank=6 // tp,
        dp_size=8 // tp,
        ep_rank=6,
        ep_size=8,
        ep_tp_rank=0,
        ep_tp_size=1,
        attn_tp_rank=0,
        attn_tp_size=tp,
        attn_dp_rank=6 // tp,
        world_size=8,
        global_rank=6,
        local_rank=6,
        engine_rank=0,
        is_infer=False,
    )
    infer_rank = replace(
        train_rank,
        tp_rank=6,
        tp_size=8,
        attn_tp_size=1,
        attn_dp_rank=6,
        dp_size=8,
        dp_rank=6,
        is_infer=True,
    )
    args = SimpleNamespace(
        tp_size=8,
        ep_size=8,
        dp_size=8,
        enable_dp_attention=True,
        enable_dp_lm_head=False,
        moe_dense_tp_size=None,
    )
    architecture = "Qwen3_5MoeForConditionalGeneration"
    train = get_train_weights_converter(
        "mcore",
        architecture,
        config,
        train_rank,
        dict(infer_atten_tp_size=1),
        tf_config=config,
    )
    infer = get_infer_weights_converter(
        "sglang", architecture, config, infer_rank, args
    )
    train_sharding = get_mcore_sharding_strategy(architecture, train_rank)
    infer_sharding = get_sglang_sharding_strategy(architecture, args, infer_rank)
    for fc, sg, shape in (
        ("linear_fc1", "w13_weight", (2, 256, 256)),
        ("linear_fc2", "w2_weight", (2, 256, 128)),
    ):
        data = (
            torch.arange(torch.tensor(shape).prod().item()).to(torch.uint8).view(shape)
        )
        scales = (
            torch.arange(
                shape[0] * (shape[1] // block) * (shape[2] // block),
                dtype=torch.float32,
            ).view(shape[0], shape[1] // block, shape[2] // block)
            + 1
        )
        source = {}
        for expert in range(2):
            source.update(
                convert_fp8(
                    train,
                    f"decoder.layers.0.mlp.experts.{fc}.weight{expert}",
                    data[expert],
                    scales[expert],
                    vp_stage=0,
                )
            )
        target = dict(
            convert_fp8(infer, f"model.layers.0.mlp.experts.{sg}", data, scales)
        )
        assert source.keys() == target.keys()
        assert any("experts.12." in name for name in target)
        assert any("experts.13." in name for name in target)
        for name, tensor in source.items():
            torch.testing.assert_close(tensor, target[name], rtol=0, atol=0)
            assert tensor.dtype == (
                torch.float32 if name.endswith("_scale_inv") else torch.uint8
            )
            meta = dict(
                shape=tuple(tensor.shape), dtype=tensor.dtype, numel=tensor.numel()
            )
            left = train_sharding.get_sharding_strategy(
                name, rank_info=train_rank, param_meta=meta
            )
            right = infer_sharding.get_sharding_strategy(
                name, rank_info=infer_rank, param_meta=meta
            )
            assert left == right


@pytest.mark.parametrize("failure", [None, "transfer", "commit"])
def test_fp8_reader_rebinds_after_offload_before_publishing(monkeypatch, failure):
    import sys

    from areal.engine.awex.adapters.sglang_adapter import AwexSGLangAdapter

    monkeypatch.setenv("AREAL_USE_WEFTMOE", "1")
    monkeypatch.setenv("WEFTMOE_FP8", "1")
    events = []
    current = {"expert.weight": torch.zeros(4, dtype=torch.uint8)}

    def receive(*, step_id):
        assert reader.parameters["expert.weight"] is current["expert.weight"]
        if failure == "transfer":
            raise RuntimeError("transfer failed")
        reader.parameters["expert.weight"].fill_(step_id)
        events.append(("receive", step_id))

    def commit(version):
        assert current["expert.weight"].tolist() == [version] * 4
        if failure == "commit":
            raise RuntimeError("commit failed")
        events.append(("commit", version))

    monkeypatch.setitem(
        sys.modules, "weftmoe.sglang", SimpleNamespace(commit_fp8_weights=commit)
    )

    def bind():
        adapter._parameters = dict(current)
        return dict(current)

    reader = SimpleNamespace(
        parameters=dict(current),
        wire_parameter_provider=bind,
        update_weights=receive,
    )
    adapter = AwexSGLangAdapter(SimpleNamespace())
    adapter._initialized = True
    adapter._legacy_reader = reader
    adapter._parameters = dict(current)
    adapter._rebuild_derived_weights = lambda: events.append(("rebuild", None))
    stale = current["expert.weight"]
    adapter.release_fp8_bindings()
    assert not reader.parameters and not adapter._parameters
    current = {"expert.weight": torch.empty(4, dtype=torch.uint8)}
    if failure:
        with pytest.raises(RuntimeError, match=f"{failure} failed"):
            adapter.update_weights(2)
        assert events == ([] if failure == "transfer" else [("receive", 2)])
    else:
        adapter.update_weights(2)
        assert events == [("receive", 2), ("commit", 2), ("rebuild", None)]
        assert not reader.parameters and not adapter._parameters
        current = {"expert.weight": torch.empty(4, dtype=torch.uint8)}
        adapter.update_weights(3)
        assert events[-3:] == [("receive", 3), ("commit", 3), ("rebuild", None)]
    assert not reader.parameters and not adapter._parameters
    assert stale.tolist() == [0] * 4


def test_fp8_reader_initializes_canonical_views_without_reconverting(monkeypatch):
    from awex.reader.nccl_reader import NCCLWorkerWeightsReader

    from areal.engine.awex.adapters.sglang_adapter import _DeviceBoundWeightsReader

    original_model, original_converter = object(), object()
    weight = torch.arange(4, dtype=torch.uint8)
    reader = _DeviceBoundWeightsReader.__new__(_DeviceBoundWeightsReader)
    reader.model = original_model
    reader.weight_converter = original_converter
    reader.wire_parameter_provider = lambda: {"expert.weight": weight}

    def initialize(self):
        parameters = dict(self.model.named_parameters())
        assert parameters["expert.weight"] is weight
        assert self.weight_converter.convert_param("expert.weight", weight) == [
            ("expert.weight", weight)
        ]
        self.parameters = parameters

    monkeypatch.setattr(NCCLWorkerWeightsReader, "initialize", initialize)
    reader.initialize()
    assert reader.model is original_model
    assert reader.weight_converter is original_converter
    assert reader.parameters["expert.weight"] is weight


@pytest.mark.parametrize("colocated", [False, True])
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("fp8", ["0", "1"])
def test_v2_weftmoe_is_rejected_before_transport_setup(
    monkeypatch, colocated, training, fp8
):
    from areal.engine.awex.adapters.megatron_adapter import AwexMegatronAdapter
    from areal.engine.awex.adapters.sglang_adapter import AwexSGLangAdapter

    monkeypatch.setenv("AREAL_USE_WEFTMOE", "1")
    monkeypatch.setenv("WEFTMOE_FP8", fp8)
    adapter_type = AwexMegatronAdapter if training else AwexSGLangAdapter
    adapter = adapter_type.__new__(adapter_type)
    kwargs = dict(
        pair_name="test",
        kv_store_url="unused",
        transfer_rank=0,
        infer_world_size=8,
        train_world_size=8,
        num_engines=1,
        master_port=1234,
    )
    with pytest.raises(NotImplementedError, match="v1 PPOTrainer colocated"):
        if colocated:
            adapter.init_colocate_weight_update(**kwargs)
        else:
            adapter.init_weight_update_group(
                **kwargs, master_addr="unused", world_size=16
            )


@pytest.mark.parametrize("shape", [(128,), (129, 128), (128, 255)])
@pytest.mark.parametrize("metadata", [False, True])
def test_fp8_expert_rejects_invalid_block_shape(shape, metadata):
    from areal.engine.awex.adapters.weftmoe_fp8 import train_parameter

    param = torch.empty(shape, device="meta")
    primary = SimpleNamespace(bindings={id(param): object()})
    with pytest.raises(ValueError, match="divisible by 128"):
        train_parameter(primary, param, metadata=metadata)


@pytest.mark.parametrize("block", [32, 128])
def test_fp8_metadata_uses_resident_scale_grid_without_gathering_bytes(block):
    from areal.engine.awex.adapters.weftmoe_fp8 import train_parameter

    param = torch.empty((512, 256), device="meta")
    scales = torch.empty((2, 512 // block, 256 // block))
    primary = SimpleNamespace(
        bindings={id(param): ("layer", 1, 0, param)},
        weights={"layer": (None, SimpleNamespace(scales=scales))},
    )
    data, grid = train_parameter(primary, param, metadata=True)
    assert data.is_meta and data.dtype == torch.uint8 and data.shape == param.shape
    assert (
        grid.is_meta and grid.shape == scales.shape[-2:] and grid.dtype == scales.dtype
    )


def test_fp8_ipc_preserves_resident_shards_and_legacy_weights():
    from areal.engine.awex.adapters.weftmoe_fp8 import resident_tensors

    buffers = [torch.empty(1) for _ in range(5)]
    legacy = SimpleNamespace(data=buffers[0], scales=buffers[1])
    split = SimpleNamespace(tensors=lambda: tuple(buffers[2:]))
    primary = SimpleNamespace(weights={"layer": (legacy, split)})
    assert [id(t) for t in resident_tensors(primary)] == [id(t) for t in buffers]


@pytest.mark.parametrize("capability,block", [((9, 0), 128), ((10, 3), 32)])
def test_sglang_fp8_metadata_does_not_touch_live_weights(
    monkeypatch, capability, block
):
    import sys

    from areal.engine.awex.adapters.sglang_adapter import AwexSGLangAdapter
    from areal.engine.awex.adapters.weftmoe_fp8 import WireConverter

    class FusedMoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w13_weight = torch.nn.Parameter(torch.empty(2, 512, 128))
            self.w2_weight = torch.nn.Parameter(torch.empty(2, 128, 256))

    model = FusedMoE()
    model.config = SimpleNamespace()
    monkeypatch.setenv("AREAL_USE_WEFTMOE", "1")
    monkeypatch.setenv("WEFTMOE_FP8", "1")
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.moe.fused_moe_triton.layer",
        SimpleNamespace(FusedMoE=FusedMoE),
    )
    monkeypatch.setitem(sys.modules, "weftmoe.sglang", SimpleNamespace())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    adapter = AwexSGLangAdapter(SimpleNamespace())
    adapter._get_model = lambda: model
    adapter._get_model_context = lambda: {}
    adapter._get_weight_converter = lambda rank: WireConverter()
    adapter.prepare_weftmoe_fp8_metadata()
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda: pytest.fail("unexpected capability query"),
    )
    meta = dict(adapter._iter_hf_params(None, metadata_only=True))
    assert all(t.is_meta for t in meta.values())
    for name, parameter in model.named_parameters():
        assert meta[name].dtype == torch.uint8
        assert meta[name].shape == parameter.shape
        scales = meta[name + "_scale_inv"]
        assert scales.dtype == torch.float32
        assert scales.shape == (
            2,
            parameter.shape[1] // block,
            parameter.shape[2] // block,
        )
