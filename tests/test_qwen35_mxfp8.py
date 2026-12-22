# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5/3.8 Unified MXFP8 policy, receiver, and Megatron guard unit tests."""

import sys
from types import SimpleNamespace

import pytest
import torch

from areal.api.cli_args import FP8EngineConfig
from areal.engine.awex.qwen3_5_fp8 import Qwen35FP8Policy, Qwen35FP8Receiver


@pytest.fixture
def mxfp8_policy() -> Qwen35FP8Policy:
    return Qwen35FP8Policy(Qwen35FP8Policy.checkpoint_config(quant_method="mxfp8"))


def _mxfp8_runtime(
    *,
    rows: int = 128,
    cols: int = 256,
    derived_name: str = "weight_scale_inv_swizzled",
    format_ue8m0: bool = True,
    trtllm_resolved: bool = False,
) -> tuple[torch.nn.Module, list[tuple[torch.nn.Module, torch.Tensor]]]:
    model = torch.nn.Module()
    layer = torch.nn.Module()
    layer.register_parameter(
        "weight",
        torch.nn.Parameter(
            torch.empty((rows, cols), dtype=torch.float8_e4m3fn), requires_grad=False
        ),
    )
    scale = torch.nn.Parameter(
        torch.ones((rows, cols // 32), dtype=torch.uint8), requires_grad=False
    )
    scale.format_ue8m0 = format_ue8m0
    layer.register_parameter("weight_scale_inv", scale)
    derived = torch.nn.Parameter(
        torch.zeros((rows, cols // 32), dtype=torch.uint8), requires_grad=False
    )
    layer.register_parameter(derived_name, derived)

    calls: list[tuple[torch.nn.Module, torch.Tensor]] = []

    def _refresh(mod: torch.nn.Module, scale_u8: torch.Tensor | None = None) -> None:
        src = mod.weight_scale_inv.data if scale_u8 is None else scale_u8
        getattr(mod, derived_name).data.copy_(src)
        calls.append((mod, src.clone()))

    layer.quant_method = SimpleNamespace(
        mxfp8_dense_backend=SimpleNamespace(
            is_flashinfer_trtllm=lambda: trtllm_resolved
        ),
        _process_mxfp8_linear_weight_scale=_refresh,
    )
    model.add_module("proj", layer)

    attn = torch.nn.Module()
    attn.register_parameter(
        "k_scale", torch.nn.Parameter(torch.tensor(1.0), requires_grad=False)
    )
    model.add_module("attn", attn)
    model.config = SimpleNamespace(num_attention_heads=24, num_key_value_heads=4)
    return model, calls


@pytest.mark.parametrize(
    ("name", "quantized"),
    [
        ("model.language_model.layers.0.self_attn.q_proj.weight", True),
        ("model.layers.0.self_attn.qkv_proj.weight", True),
        ("model.layers.0.self_attn.o_proj.weight", True),
        ("model.layers.0.linear_attn.out_proj.weight", True),
        ("model.layers.0.mlp.gate_up_proj.weight", True),
        ("model.layers.0.mlp.down_proj.weight", True),
        # Symmetrically kept in BF16 to match Megatron's fused GatedDeltaNet.in_proj.
        ("model.layers.0.linear_attn.in_proj_qkv.weight", False),
        ("model.layers.0.linear_attn.in_proj_z.weight", False),
        ("model.layers.0.linear_attn.in_proj_qkvz.weight", False),
        ("model.layers.0.linear_attn.in_proj_ba.weight", False),
        ("model.layers.0.linear_attn.conv1d.weight", False),
        ("model.visual.blocks.0.attn.proj.weight", False),
        ("lm_head.weight", False),
    ],
)
def test_mxfp8_policy_keeps_gdn_in_proj_and_sensitive_layers_in_bf16(
    mxfp8_policy, name, quantized
):
    assert mxfp8_policy.is_mxfp8 is True
    assert mxfp8_policy.block_shape == (1, 32)
    assert mxfp8_policy.scale_dtype == torch.uint8
    assert mxfp8_policy.quantizes(name) is quantized


@pytest.mark.parametrize(
    "override",
    [
        {"weight_block_size": [128, 128]},
        {"scale_fmt": "float32"},
        {"scale_fmt": None},
        {"activation_scheme": "static"},
    ],
)
def test_mxfp8_policy_rejects_invalid_block_or_scale_contract(override):
    cfg = Qwen35FP8Policy.checkpoint_config(quant_method="mxfp8") | override
    with pytest.raises(ValueError, match="1x32 blocks"):
        Qwen35FP8Policy(cfg)


def test_mxfp8_validate_policy_metadata_checks_1x32_uint8_sharding(mxfp8_policy):
    def _meta(name, dtype, global_shape, shards):
        return SimpleNamespace(
            name=name, dtype=dtype, global_shape=global_shape, shards=shards
        )

    def _shard(rank, shape, offset, dim):
        return SimpleNamespace(
            engine_rank=0,
            global_rank=rank,
            shape=shape,
            global_offset=offset,
            sharding_dim=dim,
            sharding_type="tp",
        )

    valid = [
        # Row-parallel weight sharded along K (dim=1): scale cols divide by 32.
        _meta(
            "model.layers.0.mlp.down_proj.weight",
            torch.float8_e4m3fn,
            (5120, 17408),
            [
                _shard(0, (5120, 8704), (0, 0), 1),
                _shard(1, (5120, 8704), (0, 8704), 1),
            ],
        ),
        _meta(
            "model.layers.0.mlp.down_proj.weight_scale_inv",
            torch.uint8,
            (5120, 544),
            [
                _shard(0, (5120, 272), (0, 0), 1),
                _shard(1, (5120, 272), (0, 272), 1),
            ],
        ),
    ]
    mxfp8_policy.validate_policy_metadata(valid)

    bad_dtype = [
        valid[0],
        _meta(valid[1].name, torch.float32, (5120, 544), valid[1].shards),
    ]
    with pytest.raises(ValueError, match="scale metadata"):
        mxfp8_policy.validate_policy_metadata(bad_dtype)

    bad_offset = [
        valid[0],
        _meta(
            valid[1].name,
            torch.uint8,
            (5120, 544),
            [
                _shard(0, (5120, 272), (0, 0), 1),
                _shard(1, (5120, 272), (0, 128), 1),
            ],
        ),
    ]
    with pytest.raises(ValueError, match="scale sharding"):
        mxfp8_policy.validate_policy_metadata(bad_offset)


def test_mxfp8_runtime_rejects_trtllm_and_accepts_canonical_backends(mxfp8_policy):
    model, _ = _mxfp8_runtime()
    for backend in (
        None,
        "auto",
        "flashinfer_cutlass",
        "flashinfer_cutedsl",
        "deep_gemm",
        "triton",
    ):
        mxfp8_policy.validate_runtime(
            model, SimpleNamespace(fp8_gemm_runner_backend=backend)
        )

    with pytest.raises(ValueError, match="flashinfer_trtllm"):
        mxfp8_policy.validate_runtime(
            model, SimpleNamespace(fp8_gemm_runner_backend="flashinfer_trtllm")
        )

    trtllm_model, _ = _mxfp8_runtime(trtllm_resolved=True)
    with pytest.raises(ValueError, match="flashinfer_trtllm"):
        mxfp8_policy.validate_runtime(
            trtllm_model, SimpleNamespace(fp8_gemm_runner_backend="auto")
        )

    bad_flag_model, _ = _mxfp8_runtime(format_ue8m0=False)
    with pytest.raises(ValueError, match="uint8 UE8M0"):
        mxfp8_policy.validate_runtime(
            bad_flag_model,
            SimpleNamespace(fp8_gemm_runner_backend="flashinfer_cutlass"),
        )


def test_mxfp8_receiver_hides_derived_scales_and_refreshes_in_place(monkeypatch):
    model, calls = _mxfp8_runtime(derived_name="weight_scale_inv_swizzled")
    receiver = Qwen35FP8Receiver(model, {"proj.weight"})

    wire_names = [name for name, _ in receiver.named_parameters()]
    export_names = [name for name, _ in receiver.export_parameters()]
    assert wire_names == ["proj.weight", "proj.weight_scale_inv"]
    assert export_names == ["proj.weight", "proj.weight_scale_inv"]

    ptrs_before = (
        model.proj.weight.data_ptr(),
        model.proj.weight_scale_inv.data_ptr(),
        model.proj.weight_scale_inv_swizzled.data_ptr(),
    )
    synced: list[torch.device] = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: synced.append(dev))

    model.proj.weight_scale_inv.data.fill_(7)
    receiver.finish_update()

    assert len(calls) == 1
    assert len(synced) == 1
    assert (
        model.proj.weight.data_ptr(),
        model.proj.weight_scale_inv.data_ptr(),
        model.proj.weight_scale_inv_swizzled.data_ptr(),
    ) == ptrs_before
    torch.testing.assert_close(
        model.proj.weight_scale_inv_swizzled,
        torch.full((128, 8), 7, dtype=torch.uint8),
        rtol=0,
        atol=0,
    )

    # Rebinding the derived scale buffer must trip validate_storage().
    model.proj.weight_scale_inv_swizzled = torch.nn.Parameter(
        model.proj.weight_scale_inv_swizzled.clone(), requires_grad=False
    )
    with pytest.raises(RuntimeError, match="storage changed"):
        receiver.validate_storage()


def test_mxfp8_quantize_pads_rows_and_delegates_to_te_quantizer(
    monkeypatch, mxfp8_policy
):
    seen_shapes: list[tuple[int, int]] = []

    class _FakeMXFP8Quantizer:
        def __init__(self, *, fp8_dtype, rowwise, columnwise):
            assert fp8_dtype == "e4m3"
            assert rowwise is True
            assert columnwise is False

        def quantize(self, tensor: torch.Tensor):
            seen_shapes.append(tuple(tensor.shape))
            rows, cols = tensor.shape
            return SimpleNamespace(
                _rowwise_data=tensor.to(torch.float8_e4m3fn).view(torch.uint8),
                _rowwise_scale_inv=torch.full(
                    (rows, cols // 32), 127, dtype=torch.uint8
                ),
            )

    monkeypatch.setitem(
        sys.modules,
        "transformer_engine.pytorch",
        SimpleNamespace(MXFP8Quantizer=_FakeMXFP8Quantizer),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformer_engine.pytorch.constants",
        SimpleNamespace(TE_DType={torch.float8_e4m3fn: "e4m3"}),
    )

    src = torch.ones((34, 64), dtype=torch.bfloat16)
    out = dict(mxfp8_policy.quantize("model.layers.0.mlp.down_proj.weight", src))
    assert seen_shapes == [(64, 64)]
    assert out["model.layers.0.mlp.down_proj.weight"].shape == (34, 64)
    assert out["model.layers.0.mlp.down_proj.weight"].dtype == torch.float8_e4m3fn
    assert out["model.layers.0.mlp.down_proj.weight_scale_inv"].shape == (34, 2)
    assert out["model.layers.0.mlp.down_proj.weight_scale_inv"].dtype == torch.uint8


def test_megatron_mxfp8_alignment_and_consistency_guards(monkeypatch):
    module = pytest.importorskip("areal.engine.megatron_engine")
    engine = SimpleNamespace(
        enable_fp8=True,
        bridge_cls="megatron-bridge",
        hf_config=SimpleNamespace(model_type="qwen3_5"),
        dtype=torch.bfloat16,
        fp8_config=FP8EngineConfig(recipe="mxfp8", param=False),
        mcore_config=SimpleNamespace(ddp=SimpleNamespace(fp8_param_gather=False)),
        tf_config=SimpleNamespace(sequence_parallel=False),
        quantization_config=None,
    )

    # Sequence alignment: 32 without SP, 32 * tp_size with SP.
    assert (
        module.MegatronEngine._sequence_alignment_divisor(engine, tp_size=4, cp_size=1)
        == 32
    )
    engine.tf_config.sequence_parallel = True
    assert (
        module.MegatronEngine._sequence_alignment_divisor(engine, tp_size=4, cp_size=1)
        == 128
    )

    # Reject NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1 with mxfp8.
    monkeypatch.setenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", "1")
    with pytest.raises(ValueError, match="NVTE_FP8_BLOCK_SCALING_FP32_SCALES"):
        module.MegatronEngine._validate_fp8_consistency(engine)

    # Reject Hopper (SM90) and accept Blackwell (SM103).
    monkeypatch.delenv("NVTE_FP8_BLOCK_SCALING_FP32_SCALES", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    with pytest.raises(ValueError, match="Blackwell"):
        module.MegatronEngine._validate_fp8_consistency(engine)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    module.MegatronEngine._validate_fp8_consistency(engine)
