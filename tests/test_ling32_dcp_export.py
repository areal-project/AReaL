# SPDX-License-Identifier: Apache-2.0

import io
import json
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch.distributed.checkpoint import save

from examples.vlm.ling32_flash import convert_ling32_dcp_to_hf as export


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("placed", [False, True])
def test_export_dcp_with_hf_mtp(tmp_path, monkeypatch, fp8, placed):
    hf, dcp, out = (tmp_path / name for name in ("hf", "dcp", "export"))
    hf.mkdir()
    config = {
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "text_config": {
            "num_hidden_layers": 1,
            "num_nextn_predict_layers": 1,
            "num_experts": 2,
        },
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
        },
    }
    (hf / "config.json").write_text(json.dumps(config))
    for name in ("tokenizer_config", "preprocessor_config", "tokenizer"):
        (hf / f"{name}.json").write_text("{}")

    fused = torch.arange(48, dtype=torch.bfloat16).view(2, 6, 4)
    vision = torch.ones(3, 4, dtype=torch.bfloat16)
    bias = torch.zeros(4)
    down = torch.arange(24, dtype=torch.bfloat16).view(2, 4, 3)
    tensors = {
        "decoder.layers.0.mlp.experts.experts.linear_fc1.weight": fused.flip(0)
        if placed
        else fused,
        "decoder.layers.0.mlp.experts.linear_fc2.weight": down.flip(0)
        if placed
        else down,
        "visual.blocks.0.attn.qkv.weight": vision,
        "linear_proj.0.bias": bias,
    }
    if placed:
        payload = io.BytesIO()
        torch.save(
            [dict(version=1, first_moe=0, physical_to_logical=((1, 0),))], payload
        )
        tensors["ling_expert_placement/shard_0_1"] = payload
    save(tensors, checkpoint_id=dcp)
    base = {"model.visual.blocks.0.attn.qkv.weight": vision, "linear_proj.0.bias": bias}
    for i in range(2):
        base[f"model.layers.0.mlp.experts.{i}.down_proj.weight"] = down[i].clone()
        for j, proj in enumerate(("gate", "up")):
            base[f"model.layers.0.mlp.experts.{i}.{proj}_proj.weight"] = fused[
                i, j * 3 : j * 3 + 3
            ].clone()
    draft = {
        k.replace("layers.0.", "layers.1."): v.clone()
        for k, v in base.items()
        if "layers.0." in k
    }
    for name in ("enorm", "hnorm", "final_layernorm"):
        draft[f"model.layers.1.{name}.weight"] = torch.ones(4)
    key = "model.layers.1.eh_proj.weight"
    draft[key] = torch.ones(129, 130).to(torch.float8_e4m3fn)
    scale = torch.tensor([[0.25, 0.5], [1.0, 2.0]])
    draft[key + "_scale_inv"] = scale
    reference = {**base, **draft}
    save_file(reference, hf / "model.safetensors")
    (hf / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(reference, "model.safetensors")})
    )
    args = [
        "export",
        "--hf_config_path",
        str(hf),
        "--dcp_path",
        str(dcp),
        "--output_path",
        str(out),
        "--mtp_from_hf",
        "--num_workers",
        "1",
        "--torch_threads_per_worker",
        str(torch.get_num_threads()),
    ]
    if fp8:
        args.append("--fp8")
    # The CLI must work outside an AReaL installation with or without placement.
    monkeypatch.setitem(sys.modules, "areal.models.mcore.ling_placement", None)
    monkeypatch.setitem(sys.modules, "areal", None)
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(export, "_ensure_mcore_save_plan", lambda _: None)
    export.main()
    assert (
        json.loads((out / "conversion_manifest.json").read_text())["mtp_source"] == "hf"
    )
    assert (
        "quantization_config" in json.loads((out / "config.json").read_text())
    ) == fp8
    if not fp8:
        del reference[key + "_scale_inv"]
        reference[key] = (
            scale.repeat_interleave(128, 0)
            .repeat_interleave(128, 1)[:129, :130]
            .bfloat16()
        )
    index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert index.keys() == reference.keys()
    for shard in set(index.values()):
        for k, v in load_file(out / shard).items():
            assert index[k] == shard
            assert v.dtype == reference[k].dtype
            torch.testing.assert_close(v.float(), reference[k].float(), rtol=0, atol=0)


def test_quantize_partial_blocks():
    weight = torch.ones(129, 130, dtype=torch.bfloat16)
    weight[-1, -1] = 7
    quantized, scales = export.quantize(weight)
    assert quantized.dtype == torch.float8_e4m3fn
    assert quantized.shape == weight.shape
    torch.testing.assert_close(
        scales, torch.tensor([[1.0, 1.0], [1.0, 7.0]]) / 448, rtol=0, atol=0
    )
