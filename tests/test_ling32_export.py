# SPDX-License-Identifier: Apache-2.0
"""Exercise the Ling HF export boundary on small CPU tensors."""

import json
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file


def test_mbridge_direct_fp8_parameter_conversion_requires_blockwise():
    from areal.api.cli_args import FP8EngineConfig
    from areal.engine.megatron_engine import MegatronEngine

    engine = SimpleNamespace(
        bridge_cls="mbridge",
        enable_fp8=True,
        quantization_config={"quant_method": "fp8"},
        fp8_config=FP8EngineConfig(param=True),
    )
    with pytest.raises(ValueError, match="blockwise.*direct_convert=false"):
        MegatronEngine._validate_fp8_consistency(engine)

    for config in (
        FP8EngineConfig(param=True, recipe="blockwise"),
        FP8EngineConfig(param=True, direct_convert=False),
        FP8EngineConfig(param=False),
    ):
        engine.fp8_config = config
        MegatronEngine._validate_fp8_consistency(engine)


def test_mixed_storage_preserves_fp8_scale_keys(tmp_path, monkeypatch):
    from areal.engine.megatron_utils.fp8 import FP8BlockwiseTensorHelper, kernels
    from areal.models.mcore.hf_load import hf_weight_map
    from areal.models.mcore.hf_save import _maybe_convert_to_torch_fp8_params
    from areal.models.mcore.ling_vl_bridge import LingVLBridge

    source = tmp_path / "model.safetensors"
    save_file(
        {"a.weight_scale_inv": torch.ones(1), "b.weight_scale_inv": torch.ones(1)},
        source,
    )
    bridge = LingVLBridge.__new__(LingVLBridge)
    config = {"weight_block_size": [128, 128]}
    bridge.vl_config = SimpleNamespace(
        name_or_path="org/model", quantization_config=config
    )
    bridge._get_actual_hf_path = Mock(return_value=str(tmp_path))
    assert bridge._fp8_weight_names == {"a.weight", "b.weight"}
    bridge.bind_hf_source(str(tmp_path), hf_weight_map(str(tmp_path)))
    assert bridge.hf_source_path == str(tmp_path)
    weight = torch.ones(128, 128, dtype=torch.bfloat16)
    fp8 = weight.to(torch.float8_e4m3fn)
    scale = torch.tensor([[0.123456]])
    cast = Mock(return_value=(fp8, torch.ones(1, 1)))
    monkeypatch.setattr(kernels, "blockwise_cast_to_fp8_triton", cast)
    names, values = _maybe_convert_to_torch_fp8_params(
        "projection",
        ["a.weight", "b.weight", "c.weight"],
        [weight, FP8BlockwiseTensorHelper(fp8.clone(), scale), weight.clone()],
        config,
        fp8_direct_convert=True,
        bridge=bridge,
    )
    cast.assert_called_once()
    # AWEX can explicitly keep the rollout tail in BF16 even for FP8 sources.
    keys, tail = bridge.quantize_hf_weights(["a.weight"], [weight], fp8_names=set())
    assert keys == ["a.weight"] and tail[0] is weight
    cast.assert_called_once()

    def dequantize(data, scales, block_size):
        assert block_size == 128
        return (data.float() * scales).bfloat16()

    monkeypatch.setattr("areal.engine.megatron_utils.fp8.weight_dequant", dequantize)
    keys, tail = bridge.quantize_hf_weights(
        ["b.weight"], [FP8BlockwiseTensorHelper(fp8, scale)], fp8_names=set()
    )
    assert keys == ["b.weight"]
    torch.testing.assert_close(tail[0], (weight.float() * scale).bfloat16())
    target = tmp_path / "export.safetensors"
    save_file(dict(zip(names, values, strict=True)), target)
    saved = load_file(target)
    for key in ("a.weight", "b.weight"):
        assert saved[key].dtype == torch.float8_e4m3fn
        assert saved[key + "_scale_inv"].dtype == torch.float32
    torch.testing.assert_close(saved["b.weight_scale_inv"], scale, atol=0, rtol=0)
    assert saved["c.weight"].dtype == torch.bfloat16
    assert "c.weight_scale_inv" not in saved


def test_gate_disables_fp8_during_construction(monkeypatch):
    from contextlib import nullcontext

    te = pytest.importorskip("transformer_engine.pytorch")
    from areal.models.mcore import ling_vl_bridge as ling

    init = Mock(return_value=nullcontext())
    monkeypatch.setattr(te, "fp8_model_init", init)
    monkeypatch.setattr(ling.TEColumnParallelLinear, "__init__", lambda self: None)
    ling.LingGateLinear()
    init.assert_called_once_with(enabled=False)


@pytest.mark.parametrize(
    "option", ["use_mbridge_save", "overlap_grad_reduce", "overlap_param_gather"]
)
def test_unsupported_vision_modes_fail_at_setup(tmp_path, option):
    from areal.engine.megatron_engine import MegatronEngine
    from areal.models import ling32

    (tmp_path / "config.json").write_text(json.dumps({"architectures": [ling32.ARCH]}))
    engine = MegatronEngine.__new__(MegatronEngine)
    engine.bridge_cls = "mbridge"
    engine.config = SimpleNamespace(path=str(tmp_path))
    engine.mcore_config = SimpleNamespace(
        use_mbridge_save=option == "use_mbridge_save",
        enable_mtp=False,
        enable_mtp_training=False,
        ddp=SimpleNamespace(
            overlap_grad_reduce=option == "overlap_grad_reduce",
            overlap_param_gather=option == "overlap_param_gather",
        ),
        freeze_vision_model=True,
        freeze_vision_projection=False,
    )
    with pytest.raises(ValueError, match=option):
        engine._build_hf_mcore_bridge()


def test_multiple_draft_layers_are_rejected():
    from areal.models.mcore.ling_vl_bridge import LingVLBridge

    with pytest.raises(ValueError, match="one NEXTN"):
        LingVLBridge(
            SimpleNamespace(text_config=SimpleNamespace(num_nextn_predict_layers=2))
        )


def _ling_engine(source, text_config, group):
    from areal.engine import megatron_engine as module
    from areal.models.mcore.ling_vl_bridge import LingVLBridge

    engine = module.MegatronEngine.__new__(module.MegatronEngine)
    engine.bridge_cls = "mbridge"
    engine.bridge = LingVLBridge.__new__(LingVLBridge)
    engine.bridge.bind_hf_source(str(source), {})
    engine.hf_config = SimpleNamespace(text_config=SimpleNamespace(**text_config))
    engine.bridge.vl_config = engine.hf_config
    engine.config = SimpleNamespace(is_critic=False, use_lora=False)
    engine.mcore_config = SimpleNamespace(use_mbridge_save=False)
    engine.fp8_direct_convert = True
    engine.model = [object()]
    engine.process_group_initialized = True
    engine._cpu_group = group
    return engine


@pytest.mark.parametrize("count", [1, 0, None])
def test_ling_fast_export_waits_for_shards_and_preserves_draft(
    tmp_path, monkeypatch, count
):
    from areal.engine import megatron_engine as module
    from areal.models import ling32

    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    config = dict(
        model_type=ling32.MODEL_TYPE,
        architectures=[ling32.ARCH],
        text_config=dict(num_hidden_layers=2),
        vision_config={"hidden_size": 4},
    )
    if count is not None:
        config["text_config"]["num_nextn_predict_layers"] = count
    (source / "config.json").write_text(json.dumps(config))
    draft = "model.layers.2.mlp.weight"
    tensors = {
        draft: torch.ones(4).to(torch.float8_e4m3fn),
        draft + "_scale_inv": torch.tensor([[0.125]]),
    }
    save_file(tensors, source / "model.safetensors")
    engine = _ling_engine(source, config["text_config"], object())

    def writer(**kwargs):
        assert kwargs["base_model_path"] == str(source)
        save_file({"lm_head.weight": torch.ones(4)}, output / "head.safetensors")

        def finalize():
            assert (output / "late.safetensors").exists()
            (output / "config.json").write_text(json.dumps(config))

        return finalize

    def rendezvous(group):
        # Model a peer whose last shard is only visible after synchronizing.
        assert group is engine.cpu_group
        if not (output / "late.safetensors").exists():
            save_file({"expert.weight": torch.ones(4)}, output / "late.safetensors")

    monkeypatch.setattr(module, "save_weights_to_hf_with_mbridge_fast", writer)
    monkeypatch.setattr(module, "current_platform", Mock())
    monkeypatch.setattr(
        module,
        "dist",
        SimpleNamespace(
            get_rank=lambda: 0, barrier=rendezvous, broadcast_object_list=Mock()
        ),
    )
    engine._save_model_to_hf(str(output))
    index = json.loads((output / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    assert set(index) == {"expert.weight", "lm_head.weight", *tensors}
    for name, original in tensors.items():
        saved = load_file(output / index[name])[name]
        assert saved.dtype == original.dtype
        assert torch.equal(saved.view(torch.uint8), original.view(torch.uint8))
    assert json.loads((output / "config.json").read_text()) == config
    with pytest.raises(RuntimeError, match="overwrite"):
        engine._save_model_to_hf(str(source))


def test_ling_critic_export_omits_draft(tmp_path, monkeypatch):
    from areal.engine import megatron_engine as module

    engine = _ling_engine(
        tmp_path, {"num_hidden_layers": 2, "num_nextn_predict_layers": 1}, object()
    )
    engine.config.is_critic = True
    engine.logger = Mock()
    engine.bridge.restore_draft = Mock()
    output = tmp_path / "critic"
    output.mkdir()
    config = output / "config.json"
    config.write_text('{"num_nextn_predict_layers": 1}')
    monkeypatch.setattr(module, "dist", Mock(get_rank=Mock(return_value=0)))
    monkeypatch.setattr(module, "current_platform", Mock())
    monkeypatch.setattr(
        module, "save_weights_to_hf_with_mbridge_fast", Mock(return_value=None)
    )
    monkeypatch.setattr(module, "save_critic_value_head", Mock())
    engine._save_model_to_hf(str(output))
    engine.bridge.restore_draft.assert_not_called()
    assert json.loads(config.read_text())["num_nextn_predict_layers"] == 0


def _export_failures(rank, root):
    from areal.engine import megatron_engine as module

    dist.init_process_group(
        "gloo",
        init_method=(root / "init").as_uri(),
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=30),
    )
    try:
        source = root / "source"
        config = json.loads((source / "config.json").read_text())
        engine = _ling_engine(source, config["text_config"], dist.group.WORLD)
        prepare = Mock(wraps=engine.bridge.prepare_hf_export)
        engine.bridge.prepare_hf_export = prepare
        if rank:
            del engine.bridge.hf_source_path
        with pytest.raises(RuntimeError, match="overwrite"):
            engine._save_model_to_hf(str(source))
        for failure in ("metadata", "draft"):

            def finalize():
                assert rank == 0
                if failure == "metadata":
                    raise PermissionError("cannot write HF metadata")

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(
                    module,
                    "save_weights_to_hf_with_mbridge_fast",
                    Mock(return_value=finalize),
                )
                message = (
                    "PermissionError: cannot write HF metadata"
                    if failure == "metadata"
                    else "Missing or misplaced frozen MTP tensor"
                )
                with pytest.raises(RuntimeError, match=message) as exc:
                    engine._save_model_to_hf(str(root / "out"))
            errors = [None, None]
            dist.all_gather_object(errors, str(exc.value))
            assert errors[0] == errors[1]
            assert engine.bridge.hf_source_path == str(source)
        assert prepare.call_count == (3 if rank == 0 else 0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_ling_export_failures_reach_both_ranks(tmp_path):
    from areal.models import ling32

    source = tmp_path / "source"
    source.mkdir()
    config = dict(
        model_type=ling32.MODEL_TYPE,
        text_config=dict(num_hidden_layers=2, num_nextn_predict_layers=1),
    )
    (source / "config.json").write_text(json.dumps(config))
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.layers.2.mlp.weight": "missing.safetensors"}})
    )
    torch.multiprocessing.spawn(_export_failures, args=(tmp_path,), nprocs=2)


@pytest.mark.parametrize("training", [False, True])
def test_ling_rejects_training_side_mtp_before_loading(training):
    from areal.models.mcore.ling_vl_bridge import LingVLBridge

    with pytest.raises(ValueError, match="enable_mtp=False"):
        LingVLBridge.from_config(
            "unused", SimpleNamespace(enable_mtp=True, enable_mtp_training=training)
        )


@pytest.mark.parametrize("tp", [1, 2])
def test_kda_fused_fp8_export_keeps_each_projection_scale(monkeypatch, tp):
    from megatron.core import parallel_state as mpu

    from areal.engine.megatron_utils.fp8 import tensor_helper
    from areal.models.mcore import hf_save
    from areal.models.mcore.ling_vl_bridge import LingVLBridge

    bridge = LingVLBridge.__new__(LingVLBridge)
    bridge.hf_config = SimpleNamespace(
        layer_group_size=4, num_hidden_layers=4, num_attention_heads=tp, kv_channels=128
    )
    bridge._fp8_weight_names = {
        f"model.layers.0.attention.{letter}_proj.weight" for letter in "qkvfg"
    }
    bridge.mpu = SimpleNamespace(tp_size=tp)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: tp)
    name = "decoder.layers.0.self_attention.in_proj.weight"
    shards = []
    for rank in range(tp):
        values = torch.arange(1 + rank * 5, 6 + rank * 5, dtype=torch.float32)
        shards.append(
            SimpleNamespace(
                _rowwise_data=values.repeat_interleave(128)[:, None]
                .expand(-1, 128)
                .contiguous()
                .to(torch.float8_e4m3fn),
                _rowwise_scale_inv=torch.nn.functional.pad(
                    values[:, None] / 16, (0, 1, 0, 3)
                ),
            )
        )
    for module in (hf_save, tensor_helper):
        monkeypatch.setattr(module, "is_float8tensor", lambda x: True)
    parts = hf_save._maybe_convert_from_te_fp8_params(shards, True, 128)
    # Online weight sync converts one local shard, not the merged TP tensor.
    for rank, part in enumerate(parts):
        _, local = bridge._weight_to_hf_format(name, part)
        assert len(local) == 5
        for i, projection in enumerate(local):
            weight, scale = projection.to_pytorch_fp8()
            assert weight.shape == (128, 128)
            assert scale.item() == (rank * 5 + i + 1) / 16

    merged = bridge._weight_merge_across_tp(
        name, parts, SimpleNamespace(partition_dim=0, tensor_model_parallel=True)
    )
    names, tensors = bridge._weight_to_hf_format(name, merged)
    keys, weights = hf_save._maybe_convert_to_torch_fp8_params(
        name, names, tensors, {"weight_block_size": [128, 128]}, True, bridge
    )
    result = dict(zip(keys, weights, strict=True))
    assert len(result) == 10
    for i, letter in enumerate("qkvfg"):
        key = f"model.layers.0.attention.{letter}_proj.weight"
        expected = 1 + i + 5 * torch.arange(tp, dtype=torch.float32)
        torch.testing.assert_close(
            result[key].float(),
            expected.repeat_interleave(128)[:, None].expand(-1, 128),
        )
        torch.testing.assert_close(result[key + "_scale_inv"], expected[:, None] / 16)


def test_ling_vl_dispatch_and_update_guard():
    from areal.engine.core.model import is_valid_vision_model
    from areal.engine.megatron_engine import MegatronEngine
    from areal.models import ling32
    from areal.models.mcore.ling_vl_bridge import LingVLBridge
    from areal.models.mcore.registry import make_hf_and_mcore_config

    bridge = LingVLBridge.__new__(LingVLBridge)
    bridge.hf_config = SimpleNamespace(model_type="bailing_moe_v3")
    bridge.vl_config = SimpleNamespace(model_type=ling32.MODEL_TYPE)
    bridge.config = Mock()
    config, _ = make_hf_and_mcore_config("local", torch.bfloat16, bridge)
    assert config is bridge.vl_config
    assert not is_valid_vision_model(config.model_type)
    assert is_valid_vision_model(config.model_type, bridge_type="mbridge")
    engine = MegatronEngine.__new__(MegatronEngine)
    engine.bridge_cls = "mbridge"
    engine.hf_config = config
    rollout = Mock()
    with pytest.raises(NotImplementedError, match="xccl"):
        engine.connect_engine(rollout, SimpleNamespace(type="xccl"))
    rollout.pause_generation.assert_not_called()


@pytest.mark.parametrize(
    "expert,axis", [("shared_experts", "TP"), ("experts.0", "ETP")]
)
def test_direct_fp8_expert_split_requires_complete_blocks(expert, axis):
    from areal.models.mcore.ling_vl_bridge import LingVLBridge

    bridge = LingVLBridge.__new__(LingVLBridge)
    bridge.hf_config = SimpleNamespace(
        quantization_config={"weight_block_size": [128, 128]}
    )
    cfg = bridge.config = SimpleNamespace(
        fp8_param=True,
        fp8_recipe="blockwise",
        moe_shared_expert_intermediate_size=1280,
        moe_ffn_hidden_size=1280,
        tensor_model_parallel_size=2,
        expert_tensor_parallel_size=2,
    )
    index = {f"model.layers.4.mlp.{expert}.gate_proj.weight_scale_inv": "shard"}
    bridge.bind_hf_source("model", index, direct_convert=True)
    if axis == "TP":
        cfg.tensor_model_parallel_size = 4
    else:
        cfg.expert_tensor_parallel_size = 4
    with pytest.raises(ValueError, match=f"{axis}=4.*direct_convert=false"):
        bridge.bind_hf_source("model", index, direct_convert=True)
    bridge.bind_hf_source("model", index, direct_convert=False)
    cfg.fp8_param = False
    bridge.bind_hf_source("model", index, direct_convert=True)
