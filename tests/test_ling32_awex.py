from types import SimpleNamespace

import pytest
import torch

from areal.engine.awex.ling32 import ActorConverter, RolloutConverter, _tensor_axis


def test_vision_qkv_and_kda_receiver_views():
    reader = RolloutConverter(
        SimpleNamespace(text_config=None), None, SimpleNamespace(tp_size=8, ep_size=1)
    )
    for weight, parts in [
        ("visual.blocks.1.attn.qkv_proj.bias", ["q_vision", "k_vision", "v_vision"]),
        (
            "model.model.layers.0.attention.fused_qkvbfg_proj.weight_scale_inv",
            ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"],
        ),
    ]:
        buf = torch.zeros(len(parts) * 4)
        for i, (key, view) in enumerate(reader.convert_param(weight, buf)):
            assert key.split(".")[-2] == parts[i]
            assert _tensor_axis(key) == 0
            view.fill_(i + 1)
        assert buf.tolist() == [i + 1 for i in range(len(parts)) for _ in range(4)]


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Ling FP8 quantization uses Triton on CUDA"
)
@pytest.mark.parametrize("gate_up", [False, True])
def test_tp8_expert_fp8_local_scales(gate_up):
    # 1280 / 8 = 160, so global block scales cannot be sliced at TP boundaries.
    converter = ActorConverter()
    converter.tp = 8
    labels = ["gate_proj", "up_proj"] if gate_up else ["down_proj"]
    names = [f"model.layers.4.mlp.experts.17.{name}.weight" for name in labels]
    shape = (1280, 256) if gate_up else (256, 1280)
    source = [torch.randn(shape, dtype=torch.bfloat16, device="cuda") for _ in labels]
    (name, w), (s_name, s) = converter._pack_expert(names, source)
    axis = _tensor_axis(name)
    assert s_name == name + "_scale_inv" and _tensor_axis(s_name) == axis
    for rank in range(8):
        target = torch.cat([p.chunk(8, dim=axis)[rank] for p in source], dim=0).float()
        q = w.chunk(8, dim=axis)[rank].float()
        scale = (
            s.chunk(8, dim=axis)[rank]
            .repeat_interleave(128, 0)
            .repeat_interleave(128, 1)
        )
        restored = q * scale[: q.shape[0], : q.shape[1]]
        assert (
            torch.linalg.vector_norm(restored - target)
            / torch.linalg.vector_norm(target)
            < 0.035
        )


def test_native_router_precision_and_mla_cache_scales():
    writer = ActorConverter()
    router = "model.layers.4.mlp.gate.weight"
    kv = "model.layers.7.attention.kv_b_proj.weight"
    writer.maps = [{router: router, kv: kv}]
    writer.bridge = SimpleNamespace(
        _weight_to_hf_format=lambda name, value: ([name], [value]),
        quantize_hf_weights=lambda names, values: (names, values),
    )
    value = torch.randn(8, 8, dtype=torch.bfloat16)
    pub = dict(writer.convert_param(router, value))
    torch.testing.assert_close(pub[router], value.float())
    mla = dict(writer.convert_param(kv, value))
    assert mla.pop(kv) is value
    assert set(mla) == {
        f"model.layers.7.attention.{attention}.{scale}"
        for attention in ["attn_mha", "attn_mqa"]
        for scale in ["k_scale", "v_scale"]
    }
    reader = RolloutConverter(
        SimpleNamespace(text_config=None), None, SimpleNamespace(tp_size=8, ep_size=1)
    )
    for name, tensor in mla.items():
        scalar = torch.tensor(0.0)
        [(dst_name, view)] = reader.convert_param("model." + name, scalar)
        assert dst_name == name and tensor.shape == view.shape == (1,)
        view.copy_(tensor)
        assert scalar.item() == 1.0


def test_shared_bf16_gate_up_writer_matches_native_reader():
    reader = RolloutConverter(
        SimpleNamespace(text_config=None), None, SimpleNamespace(tp_size=8, ep_size=1)
    )
    writer = ActorConverter()
    prefix = "model.layers.4.mlp.shared_experts."
    key = prefix + "gate_up_proj.weight"
    buf = torch.randn(32, 8, dtype=torch.bfloat16)
    names = [prefix + p + ".weight" for p in ("gate_proj", "up_proj")]
    writer.maps = [{key: key}]
    writer.bridge = SimpleNamespace(
        _fp8_weight_names=set(),
        _weight_to_hf_format=lambda name, value: (names, value.chunk(2)),
        quantize_hf_weights=lambda names, values: (names, values),
    )
    sent = dict(writer.convert_param(key, buf))
    received = dict(reader.convert_param("model." + key, buf))
    assert sent.keys() == received.keys() == set(names)
    for name in names:
        assert sent[name].dtype == received[name].dtype == torch.bfloat16
        torch.testing.assert_close(sent[name], received[name])


def test_routed_only_checkpoint_requires_matching_live_storage(tmp_path):
    import json

    from areal.engine.awex.ling32 import validate_rollout_precision

    routed = "model.layers.4.mlp.experts.0.down_proj.weight"
    shared = "model.layers.4.mlp.shared_experts.down_proj.weight"
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {routed + "_scale_inv": "model.safetensors"}})
    )
    items = [
        {"name": routed, "dtype": "float8_e4m3fn"},
        {"name": shared, "dtype": "bfloat16"},
    ]
    validate_rollout_precision(items, tmp_path)
    for dtype in ["float8_e4m3fn", "float8_e5m2"]:
        items[1]["dtype"] = dtype
        with pytest.raises(ValueError, match="shared_experts.down_proj"):
            validate_rollout_precision(items, tmp_path)
    items[1]["dtype"] = "bfloat16"
    items[0]["dtype"] = "bfloat16"
    with pytest.raises(ValueError, match="experts.0.down_proj"):
        validate_rollout_precision(items, tmp_path)
