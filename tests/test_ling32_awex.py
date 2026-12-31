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


@pytest.mark.parametrize(
    ("tp", "etp", "infer_tp"),
    [(1, 1, 8), (2, 1, 8), (4, 2, 8), (2, 2, 8), (2, 4, 8), (8, 8, 4)],
)
def test_ling_awex_train_sharding(monkeypatch, tp, etp, infer_tp):
    pytest.importorskip("awex")
    from awex.models.registry import ModelRegistry
    from awex.sharding.param_sharding import ShardingType

    from areal.engine.awex import ling32

    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    bridge = SimpleNamespace(
        vocab_size=1024,
        padded_vocab_size=1024,
        _weight_name_mapping_mcore_local_to_global=lambda model: {},
    )
    ling32.register(engine=SimpleNamespace(bridge=bridge, model=[]), infer_tp=infer_tp)
    strategy = ModelRegistry.models[ling32.ARCH]["sharding_strategy"](
        engine_name="mcore",
        enable_dp_attention=False,
        enable_dp_lm_head=False,
        moe_dense_tp_size=tp,
        tp_size=tp,
        ep_size=8,
        ep_tp_size=etp,
        rank_info=None,
    )
    layout = strategy.get_sharding_strategy
    replica = (ShardingType.NO_SHARDING, 0, 1)

    def shard(axis, size):
        return (ShardingType.TP_SHARDING, axis, size) if size > 1 else replica

    for name in [
        "model.visual.blocks.0.attn.q_vision.weight",
        "linear_proj.0.weight",
        "model.layers.7.attention.q_a_proj.weight",
        "model.layers.7.attention.kv_a_proj_with_mqa.weight_scale_inv",
        "model.layers.0.mlp.gate.weight",
    ]:
        assert layout(name) == replica
    assert layout("model.word_embeddings.weight") == shard(0, tp)
    assert layout("model.layers.7.attention.kv_b_proj.weight_scale_inv") == shard(0, tp)
    assert layout("model.layers.7.attention.dense.weight") == shard(1, tp)
    assert layout("model.layers.0.attention.q_conv1d.weight") == shard(0, tp)
    assert layout("model.layers.0.attention.A_log") == shard(0, tp)
    assert layout("model.layers.4.mlp.shared_experts.down_proj.weight") == shard(
        1, tp if infer_tp % tp == 0 else 1
    )
    for suffix in ("weight", "weight_scale_inv"):
        actual = layout(f"model.layers.4.mlp.experts.15.down_proj.{suffix}")
        if etp == tp and etp > 1 and infer_tp % etp == 0:
            assert actual == (ShardingType.EP_TP_SHARDING, 1, etp)
        else:
            assert actual == replica


@pytest.mark.parametrize("train_tp", [2, 4, 8])
@pytest.mark.parametrize("gate_up", [True, False])
def test_local_expert_packing_matches_full_tp8(monkeypatch, train_tp, gate_up):
    pytest.importorskip("megatron.core")
    from areal.engine.megatron_utils.fp8 import kernels

    # Keep a distinct marker for each destination block. In particular,
    # 160 is not divisible by 128 so global scale slicing cannot pass.
    def cast(t):
        rows, cols = t.shape
        scale = torch.nn.functional.pad(t, (0, -cols % 128, 0, -rows % 128))
        return t, scale.reshape(
            (rows + 127) // 128, 128, (cols + 127) // 128, 128
        ).amax((1, 3))

    monkeypatch.setattr(kernels, "blockwise_cast_to_fp8_triton", cast)
    writer = ActorConverter()
    writer.tp = 8
    axis = 0 if gate_up else 1
    labels = ["gate_proj", "up_proj"] if gate_up else ["down_proj"]
    names = [f"model.layers.4.mlp.experts.13.{label}.weight" for label in labels]
    shape = (1280, 16) if gate_up else (16, 1280)
    tensors = [
        torch.arange(1280 * 16).reshape(shape) + i * 100000 for i in range(len(names))
    ]
    ref = writer._pack_expert(names, tensors)
    writer.train_tp = writer.expert_tp = train_tp
    writer.maps = [{"fc": "fc"}]
    writer.bridge = SimpleNamespace(
        _fp8_weight_names=set(names),
        _weight_to_hf_format=lambda name, value: (names, value.chunk(len(names))),
    )
    parts = []
    for rank in range(train_tp):
        local = torch.cat([t.chunk(train_tp, dim=axis)[rank] for t in tensors])
        parts.append(dict(writer.convert_param("fc", local)))
    for name, expected in ref:
        torch.testing.assert_close(
            torch.cat([p[name] for p in parts], dim=axis), expected
        )


def test_gather_split_expert_and_padded_vocab(monkeypatch):
    pytest.importorskip("megatron.core")
    from megatron.core import parallel_state as mpu

    writer = ActorConverter()
    writer.train_tp = 4
    writer.expert_tp = 2
    writer.tp = 1
    vocab = "embedding.word_embeddings.weight"
    writer.maps = [{"fc": "fc", vocab: vocab}]
    names = [
        "model.layers.4.mlp.experts.7." + k + ".weight"
        for k in ("gate_proj", "up_proj")
    ]

    def convert(name, tensor):
        if name == vocab:
            return ["model.word_embeddings.weight"], [tensor[:7]]
        return names, tensor.chunk(2)

    writer.bridge = SimpleNamespace(
        vocab_size=7,
        padded_vocab_size=8,
        _fp8_weight_names=set(),
        _weight_to_hf_format=convert,
        quantize_hf_weights=lambda k, v: (k, v),
    )
    monkeypatch.setattr(mpu, "get_expert_tensor_parallel_group", lambda: "etp")
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: "tp")
    monkeypatch.setattr(
        torch.distributed, "get_world_size", lambda group: 2 if group == "etp" else 4
    )

    def gather(parts, local, group):
        for rank, part in enumerate(parts):
            part.copy_(local + rank * 10)

    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    fc = torch.arange(4).reshape(4, 1)
    gate, up = writer.convert_param("fc", fc)
    assert gate[1].flatten().tolist() == [0, 1, 10, 11]
    assert up[1].flatten().tolist() == [2, 3, 12, 13]
    [(name, value)] = writer.convert_param(vocab, fc[:2])
    assert name == "model.word_embeddings.weight"
    assert value.flatten().tolist() == [0, 1, 10, 11, 20, 21, 30]


@pytest.mark.parametrize(("train_tp", "infer_tp"), [(2, 8), (4, 8), (8, 2)])
def test_ling_awex_transfer_plan_round_trip(monkeypatch, train_tp, infer_tp):
    """Replay AWEX's actual slice plan, including rank-local FP8 scales."""
    pytest.importorskip("awex")
    from awex.meta.train_meta_resolver import McoreParamMetaResolver
    from awex.models.registry import ModelRegistry
    from awex.sharding.rank_info import RankInfo
    from awex.transfer.transfer_plan import TransferPlanBuilder

    from areal.engine.awex import ling32

    monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
    bridge = SimpleNamespace(vocab_size=128, padded_vocab_size=128)
    ling32.register(engine=SimpleNamespace(model=[], bridge=bridge), infer_tp=infer_tp)
    strategy = ModelRegistry.models[ling32.ARCH]["sharding_strategy"]
    # Logical tensors in AWEX transport order, including destination-local blocks.
    shapes = {
        "model.layers.0.attention.q_proj.weight": (128, 16),
        "model.layers.1.attention.dense.weight": (16, 128),
        "model.layers.1.attention.kv_a_proj_with_mqa.weight": (32, 16),
        "model.visual.blocks.0.attn.q_vision.weight": (128, 16),
        "model.layers.4.mlp.experts.0.down_proj.weight": (16, 1280),
        "model.layers.4.mlp.experts.0.down_proj.weight_scale_inv": (
            1,
            infer_tp * ((1280 // infer_tp + 127) // 128),
        ),
    }
    full = {
        k: torch.arange(r * c, dtype=torch.float32).reshape(r, c)
        for k, (r, c) in shapes.items()
    }

    def resolve(tp, infer):
        resolver = McoreParamMetaResolver.__new__(McoreParamMetaResolver)
        resolver._params_raw_meta = []
        resolver._sharding_strategy = strategy(
            engine_name="sglang" if infer else "mcore",
            enable_dp_attention=False,
            enable_dp_lm_head=False,
            moe_dense_tp_size=tp,
            tp_size=tp,
            ep_size=1,
            ep_tp_size=tp,
            rank_info=None,
        )
        buffers = {}
        for rank in range(tp):
            info = RankInfo(
                tp_rank=rank,
                tp_size=tp,
                pp_rank=0,
                pp_size=1,
                dp_size=1,
                dp_rank=0,
                ep_rank=0,
                ep_size=1,
                ep_tp_rank=rank,
                ep_tp_size=tp,
                attn_tp_rank=rank,
                attn_tp_size=tp,
                attn_dp_rank=0,
                world_size=tp,
                global_rank=rank,
                local_rank=rank,
                engine_rank=0,
                is_infer=infer,
            )
            params = []
            for name, tensor in full.items():
                axis = _tensor_axis(name)
                replicated = axis is None or (
                    not infer
                    and (
                        name.startswith("model.visual.")
                        or (".experts." in name and train_tp > infer_tp)
                    )
                )
                part = tensor if replicated else tensor.chunk(tp, dim=axis)[rank]
                buffers[rank, name] = torch.full_like(part, -1) if infer else part
                params.append(
                    dict(
                        name=name,
                        shape=tuple(part.shape),
                        numel=part.numel(),
                        dtype=part.dtype,
                    )
                )
            resolver._params_raw_meta.append(dict(rank_info=info, params_meta=params))
        return resolver._build_params_meta(), buffers

    src, source = resolve(train_tp, False)
    dst, targets = resolve(infer_tp, True)
    ling32.validate_metadata(src, dst)
    plan = TransferPlanBuilder(infer_tp, train_tp).build_weights_mapping_operations(
        dst, src
    )
    for op in plan:
        sender, receiver = op.send_shard_meta, op.recv_shard_meta
        view = targets[receiver.global_rank, receiver.name][op.inf_slices]
        assert (view == -1).all()
        view.copy_(source[sender.global_rank, sender.name][op.train_slices])
    for (rank, name), actual in targets.items():
        axis = _tensor_axis(name)
        expected = (
            full[name] if axis is None else full[name].chunk(infer_tp, dim=axis)[rank]
        )
        torch.testing.assert_close(actual, expected)
    sharded = next(p for p in src if p.name.endswith("q_proj.weight"))
    sharded.replicas[0].shards[1].global_offset = (0, 0)
    with pytest.raises(ValueError, match="Non-contiguous"):
        ling32.validate_metadata(src, dst)


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("kind", ["in_proj", "conv1d"])
def test_kda_local_shards_round_trip(monkeypatch, tp, kind):
    """Write TP-local mbridge output into the SGLang fused AWEX views."""
    pytest.importorskip("megatron.core")
    pytest.importorskip("mbridge")
    from megatron.core import parallel_state as mpu

    from areal.models.mcore.bailing_v3_bridge import BailingV3Bridge
    from areal.models.mcore.hf_load import _merge_kda_fused_weight

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: tp)
    bridge = BailingV3Bridge.__new__(BailingV3Bridge)
    bridge.hf_config = SimpleNamespace(
        num_attention_heads=8, head_dim=16, layer_group_size=2, num_hidden_layers=2
    )
    reader = RolloutConverter(
        SimpleNamespace(text_config=bridge.hf_config),
        None,
        SimpleNamespace(tp_size=tp, ep_size=1),
    )
    projection = "fused_qkvbfg_proj" if kind == "in_proj" else "qkv_conv1d"
    parts = "qkvfg" if kind == "in_proj" else "qkv"
    shape = (128, 16) if kind == "in_proj" else (128, 1, 4)
    source = [torch.randn(shape) for _ in parts]
    for rank in range(tp):
        fused = _merge_kda_fused_weight(source, rank, tp)
        names, views = bridge._weight_to_hf_format(
            f"decoder.layers.0.self_attention.{kind}.weight", fused
        )
        expected = torch.cat([part.chunk(tp)[rank] for part in source])
        target = torch.empty_like(expected)
        received = dict(
            reader.convert_param(
                f"model.model.layers.0.attention.{projection}.weight", target
            )
        )
        assert set(names) == received.keys()
        for name, view in zip(names, views, strict=True):
            received[name].copy_(view)
        assert torch.equal(target, expected)


def test_ling_packed_mla_partial_block_wire_views():
    from areal.engine.awex.ling32 import packed_fp8_receiver

    model = torch.nn.Module()
    model.register_parameter(
        "weight",
        torch.nn.Parameter(
            torch.empty(2112, 4096, dtype=torch.float8_e4m3fn), requires_grad=False
        ),
    )
    model.register_parameter(
        "weight_scale_inv",
        torch.nn.Parameter(
            torch.empty(2112, 8, dtype=torch.int32), requires_grad=False
        ),
    )
    receiver = packed_fp8_receiver(model)
    for metadata_only in (True, False):
        scale = dict(receiver.named_parameters(metadata_only=metadata_only))[
            "weight_scale_inv"
        ]
        assert scale.shape == (17, 32)
        assert scale.dtype == torch.float32
        assert scale.is_meta == metadata_only
        converter = RolloutConverter(
            SimpleNamespace(
                text_config=SimpleNamespace(
                    q_lora_rank=1536, kv_lora_rank=512, qk_rope_head_dim=64
                )
            ),
            None,
            SimpleNamespace(tp_size=8, ep_size=1),
        )
        views = converter.convert_param(
            "model.model.layers.1.attention.fused_qkv_a_proj_with_mqa.weight_scale_inv",
            scale,
        )
        assert [v.shape[0] for _, v in views] == [12, 5]
    model.weight_scale_inv = torch.nn.Parameter(torch.ones(17, 32), requires_grad=False)
    assert packed_fp8_receiver(model) is None


@pytest.mark.parametrize("fail", [True, False])
def test_mla_rebuild_restores_packed_scales(monkeypatch, fail):
    import sys

    from areal.engine.awex.ling32 import packed_fp8_receiver, rebuild_mla_weights

    model = torch.nn.Module()
    model.quant_config = SimpleNamespace(weight_block_size=[128, 128])
    model.kv_b_proj = torch.nn.Module()
    model.kv_b_proj.weight = torch.nn.Parameter(
        torch.empty((2048, 512), dtype=torch.float8_e4m3fn), False
    )
    packed = torch.nn.Parameter(torch.ones(1, 2048, dtype=torch.int32).T, False)
    model.kv_b_proj.weight_scale_inv = packed
    model.q_proj = torch.nn.Module()
    model.q_proj.weight_scale_inv = packed
    model.other = torch.nn.Module()
    model.other.kv_b_proj = torch.nn.Module()
    plain = torch.nn.Parameter(torch.ones(16, 4), False)
    model.other.kv_b_proj.weight_scale_inv = plain

    def unpack(scale, shape, block):
        assert scale.contiguous().view(torch.uint8).shape == (2048, 4)
        assert torch.equal(scale, packed)
        assert shape == (2048, 512) and block == [128, 128]
        return torch.full((16, 4), 2.0)

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.quantization.fp8_utils",
        SimpleNamespace(_unpack_ue8m0_scale_for_triton=unpack),
    )

    def post_load():
        assert model.q_proj.weight_scale_inv is packed
        assert model.other.kv_b_proj.weight_scale_inv is plain
        torch.testing.assert_close(model.kv_b_proj.weight_scale_inv, plain * 2)
        if fail:
            raise RuntimeError("post-load failed")

    model.post_load_weights = post_load
    if fail:
        with pytest.raises(RuntimeError, match="post-load failed"):
            rebuild_mla_weights(model)
    else:
        rebuild_mla_weights(model)
    assert model.kv_b_proj.weight_scale_inv is packed
    exported = dict(packed_fp8_receiver(model).export_parameters())
    torch.testing.assert_close(exported["kv_b_proj.weight_scale_inv"], plain * 2)
    assert model.kv_b_proj.weight_scale_inv is packed
