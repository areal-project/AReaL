# SPDX-License-Identifier: Apache-2.0
import runpy
import sys
from types import SimpleNamespace

import pytest
import torch

from areal.engine.awex.ling32 import ActorConverter, RolloutConverter
from areal.engine.ling32_precision import fp8_expert, routed_weights


def test_nextn_only_overrides_vl_precision(monkeypatch):
    class NativeDraft:
        def __init__(self, config, quant_config, prefix):
            self.quant_config = quant_config

        def load_weights(self, weights):
            return dict(weights)

    models = SimpleNamespace(
        bailing_mm_v3=SimpleNamespace(BailingMoeV3VLForConditionalGeneration=object),
        bailing_moe_nextn=SimpleNamespace(BailingMoeForCausalLMNextN=NativeDraft),
        bailing_moe_v3=SimpleNamespace(),
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.models", models)
    draft = runpy.run_module("areal.engine.sglang_models.ling32.model")[
        "BailingMoeForCausalLMNextN"
    ]
    key = "model.layers.72.mlp.experts.0.down_proj.weight"
    weight = torch.ones(1, 1).to(torch.float8_e4m3fn)
    weights = [(key, weight), (key + "_scale_inv", torch.full((1, 1), 2.0))]
    quant = object()
    text = draft(SimpleNamespace(), quant_config=quant)
    assert text.quant_config is quant
    assert text.load_weights(weights)[key] is weight
    vl = draft(SimpleNamespace(is_vl_nextn=True, num_hidden_layers=72), quant)
    assert vl.quant_config is None
    assert vl.ling_fp8_end == 70
    torch.testing.assert_close(
        vl.load_weights(weights)[key], torch.full((1, 1), 2.0, dtype=torch.bfloat16)
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_online_loading(reverse):
    first = "model.layers.69.mlp.experts.0.down_proj.weight"
    tail = first.replace(".69.", ".70.")
    attn = "model.layers.15.attention.kv_b_proj.weight"
    shared = first.replace("experts.0", "shared_experts")
    q = torch.ones((129, 257)).to(torch.float8_e4m3fn)
    scale = torch.arange(6, dtype=torch.float32).view(2, 3)
    items = [(k, q) for k in [first, tail, shared, attn]]
    items += [(k + "_scale_inv", scale) for k, _ in items]
    result = dict(routed_weights(reversed(items) if reverse else items, 70))
    assert result[first] is q and result[first + "_scale_inv"] is scale
    assert len(result) == 5
    for name in (attn, shared, tail):
        assert result[name].dtype == torch.bfloat16
        assert result[name][-1, -1] == 5
    with pytest.raises(ValueError, match="Unpaired"):
        list(routed_weights([(attn, q)], 70))
    assert not fp8_expert("model.layers.72.mlp.experts.1.down_proj.weight", 70)


def test_tail_bf16_awex_views():
    config = SimpleNamespace(text_config=SimpleNamespace(num_experts=2))
    reader = RolloutConverter(config, None, SimpleNamespace(tp_size=8, ep_size=1))
    weight = torch.arange(64, dtype=torch.bfloat16).view(2, 8, 4)
    views = dict(
        reader.convert_param("model.model.layers.70.mlp.experts.w13_weight", weight)
    )
    key = "model.layers.70.mlp.experts.1.up_proj.weight"
    assert len(views) == 4
    assert views[key].data_ptr() == weight[1, 4:].data_ptr()
    writer = ActorConverter()
    writer.maps = [{"fc": "fc"}]
    writer.fp8_names = set()
    writer.bridge = SimpleNamespace(
        _fp8_weight_names={key},
        _weight_to_hf_format=lambda name, value: ([key], [value]),
        quantize_hf_weights=lambda names, values, fp8_names: (names, values)
        if key not in fp8_names
        else None,
    )
    assert dict(writer.convert_param("fc", views[key]))[key] is views[key]


def test_online_validation_uses_runtime_policy(tmp_path):
    from areal.engine.awex.ling32 import validate_rollout_precision

    attn = "model.layers.7.attention.kv_b_proj.weight"
    expert = "model.layers.69.mlp.experts.10.down_proj.weight"
    tail = expert.replace(".69.", ".70.")
    # The online policy also works when no local checkpoint index is available.
    params = [
        {"name": attn, "dtype": "bfloat16"},
        {"name": expert, "dtype": "float8_e4m3fn"},
        {"name": tail, "dtype": "bfloat16"},
    ]
    validate_rollout_precision(params, tmp_path, fp8_end=70)
    for i, dtype in enumerate(["float8_e4m3fn", "bfloat16", "float8_e4m3fn"]):
        with pytest.raises(ValueError, match="disagrees"):
            validate_rollout_precision(
                [dict(params[i], dtype=dtype)], tmp_path, fp8_end=70
            )


@pytest.mark.parametrize("routed", [False, True])
def test_routed_fp8_preserves_default_recipe(routed):
    from areal.api.cli_args import FP8EngineConfig

    if routed:
        pytest.importorskip("megatron.core.quantization.quant_config")
        from megatron.core.quantization.quant_config import MatchContext

    config = FP8EngineConfig(only_routed_experts_fp8=routed, param=False)
    target = SimpleNamespace(quant_recipe=None)
    config.apply_to(target)
    if not routed:
        assert target.quant_recipe is None
        return
    for name, expected in (
        ("mlp.experts.linear_fc1", "routed"),
        ("mlp.experts.local_experts.0.linear_fc2", "routed"),
        ("mlp.shared_experts.linear_fc1", "high_precision"),
        ("self_attention.linear_qkv", "high_precision"),
    ):
        ctx = MatchContext(f"decoder.layers.0.{name}", 1)
        assert target.quant_recipe.match_to_config_key(ctx) == expected
