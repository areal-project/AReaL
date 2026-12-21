# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from areal.engine.awex.ling32 import ActorConverter, RolloutConverter
from areal.engine.ling32_precision import fp8_expert, routed_weights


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
    import json

    from areal.engine.awex.ling32 import validate_rollout_precision

    attn = "model.layers.7.attention.kv_b_proj.weight"
    expert = "model.layers.69.mlp.experts.10.down_proj.weight"
    tail = expert.replace(".69.", ".70.")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {"weight_map": {k + "_scale_inv": "s" for k in (attn, expert, tail)}}
        )
    )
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
