# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from areal.api.cli_args import GRPOConfig, load_expr_config
from areal.engine.core.model import (
    SequencePackingMode,
    is_moe_model,
    is_qwen4_architecture,
    is_qwen4_model,
    is_valid_vision_model,
    resolve_sequence_packing_mode,
)
from areal.engine.megatron_utils.qwen4_exp_mrope import (
    require_qwen4_exp_vision_runtime,
)
from areal.models.mcore.qwen4_exp_awex_binding import register_qwen4_awex
from areal.models.mcore.qwen4_exp_awex_contract import (
    FrozenCheckpoint,
    visual_segments,
)


def test_qwen4_moe_registered_as_vision_moe_with_wrapper_thd():
    assert is_valid_vision_model("qwen4_moe")
    assert is_moe_model("qwen4_moe")
    assert is_qwen4_model("qwen4_moe")
    assert is_qwen4_model("qwen4_exp")
    assert not is_qwen4_model("qwen3_5_moe")

    assert is_qwen4_architecture(["Qwen4MoeForConditionalGeneration"])
    assert is_qwen4_architecture(["Qwen4ExpForConditionalGeneration"])
    assert not is_qwen4_architecture(["Qwen3_5MoeForConditionalGeneration"])

    assert (
        resolve_sequence_packing_mode("qwen4_moe", "mcore-bridge")
        == SequencePackingMode.WRAPPER_THD
    )


def test_register_qwen4_awex_dispatches_moe_and_exp_independently(monkeypatch):
    calls: list[tuple[str, object, object]] = []

    fake_exp_mod = ModuleType("awex.models.qwen4_exp")
    fake_exp_mod.register_qwen4_exp_awex = (
        lambda *, mcore_binder=None, sglang_binder=None: calls.append(
            ("exp", mcore_binder, sglang_binder)
        )
    )
    fake_moe_mod = ModuleType("awex.models.qwen4_moe")
    fake_moe_mod.register_qwen4_moe_awex = (
        lambda *, mcore_binder=None, sglang_binder=None: calls.append(
            ("moe", mcore_binder, sglang_binder)
        )
    )

    monkeypatch.setitem(sys.modules, "awex.models.qwen4_exp", fake_exp_mod)
    monkeypatch.setitem(sys.modules, "awex.models.qwen4_moe", fake_moe_mod)

    mcore_binder = object()
    sglang_binder = object()
    register_qwen4_awex(
        "Qwen4MoeForConditionalGeneration",
        mcore_binder=mcore_binder,
        sglang_binder=sglang_binder,
    )
    register_qwen4_awex(
        "Qwen4ExpForConditionalGeneration",
        mcore_binder=mcore_binder,
    )

    assert calls == [
        ("moe", mcore_binder, sglang_binder),
        ("exp", mcore_binder, None),
    ]

    with pytest.raises(ValueError, match="Unsupported Qwen4 AWEX architecture"):
        register_qwen4_awex("Qwen3MoeForCausalLM")


def test_frozen_checkpoint_accepts_qwen4_moe_architecture(tmp_path: Path):
    config = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {"split_ngram_parts": 2},
    }
    index = {
        "weight_map": {
            "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight": "model-00001.safetensors",
            "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_1.weight": "model-00002.safetensors",
            "model.visual.patch_embed.proj.weight": "model-00001.safetensors",
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))

    checkpoint = FrozenCheckpoint(tmp_path, language_model_only=False)

    assert checkpoint.architecture == "Qwen4MoeForConditionalGeneration"
    assert checkpoint.contract.ple_table_names == frozenset(
        {"model.layers.2.ple.ple_embedding.ngram_embedding.weight"}
    )
    assert checkpoint.contract.visual_parameter_names == frozenset(
        {"model.visual.patch_embed.proj.weight"}
    )


def test_qwen4_mrope_runtime_prefers_qwen4_moe_and_falls_back_to_qwen4_exp(monkeypatch):
    class FakeMoeModel:
        @staticmethod
        def get_rope_index(*args, **kwargs):
            return None

        @staticmethod
        def get_vision_position_ids(*args, **kwargs):
            return None

    class FakeExpModel:
        @staticmethod
        def get_rope_index(*args, **kwargs):
            return None

        @staticmethod
        def get_vision_position_ids(*args, **kwargs):
            return None

    moe_mod = ModuleType("transformers.models.qwen4_moe.modeling_qwen4_moe")
    moe_mod.Qwen4MoeModel = FakeMoeModel
    exp_mod = ModuleType("transformers.models.qwen4_exp.modeling_qwen4_exp")
    exp_mod.Qwen4ExpModel = FakeExpModel

    monkeypatch.setitem(
        sys.modules, "transformers.models.qwen4_moe.modeling_qwen4_moe", moe_mod
    )
    monkeypatch.setitem(
        sys.modules, "transformers.models.qwen4_exp.modeling_qwen4_exp", exp_mod
    )
    assert require_qwen4_exp_vision_runtime("qwen4_moe") is FakeMoeModel
    assert require_qwen4_exp_vision_runtime("qwen4_exp") is FakeExpModel

    monkeypatch.setitem(
        sys.modules, "transformers.models.qwen4_moe.modeling_qwen4_moe", None
    )
    assert require_qwen4_exp_vision_runtime("qwen4_moe") is FakeExpModel


@pytest.mark.parametrize(
    ("recipe_path", "expected_version"),
    [
        ("examples/vlm/qwen4_35b_a3b_megatron_geometry3k_grpo.yaml", "v1"),
        ("examples/vlm/qwen4_35b_a3b_megatron_geometry3k_grpo_v2.yaml", "v2"),
    ],
)
def test_qwen4_vlm_recipes_parse_as_valid_grpo_configs(
    recipe_path: str, expected_version: str
):
    cfg, _ = load_expr_config(["--config", recipe_path], GRPOConfig)
    assert cfg.actor.path == "Qwen/Qwen4-35B-A3B"
    assert cfg.actor.weight_update_mode == "awex"
    assert cfg.actor.megatron.bridge_type == "mcore-bridge"
    assert cfg.actor.megatron.freeze_ple_table is True
    assert cfg.rollout._version == expected_version
    assert cfg.actor._version == expected_version
    assert cfg.rollout.agent.tool_call_parser == "qwen4"
    assert cfg.rollout.agent.reasoning_parser == "qwen4"
    assert cfg.rollout.agent.chat_template_kwargs == {"reasoning_effort": "high"}


def test_visual_segments_supports_sglang_v1_tp_group_layout():
    class FakeGroup:
        def __init__(self, rank_in_group: int, world_size: int):
            self.rank_in_group = rank_in_group
            self.world_size = world_size

    class QKVParallelLinear:
        def __init__(self):
            self.tp_group = FakeGroup(rank_in_group=1, world_size=2)
            self.kv_tp_group = FakeGroup(rank_in_group=1, world_size=2)
            self.total_num_heads = 16
            self.total_num_kv_heads = 16
            self.head_size = 72
            self.v_head_size = 72

    segments, local_shape = visual_segments(
        QKVParallelLinear(),
        "model.visual.blocks.0.attn.qkv_proj.weight",
        (3 * 16 * 72, 1152),
    )
    assert local_shape == (3 * 8 * 72, 1152)
    assert segments == [
        (0, 576, 1152, 0),
        (0, 1728, 2304, 576),
        (0, 2880, 3456, 1152),
    ]

    class ColumnParallelLinear:
        def __init__(self):
            self.tp_group = None
            self.output_partition_sizes = [4304]

    col_segments, col_shape = visual_segments(
        ColumnParallelLinear(),
        "model.visual.blocks.0.mlp.linear_fc1.weight",
        (4304, 1152),
    )
    assert col_shape == (4304, 1152)
    assert col_segments == [(0, 0, 4304, 0)]


def test_sglang_adapter_model_context_includes_attn_cp_axes():
    from types import SimpleNamespace

    from areal.engine.awex.adapters.sglang_adapter import AwexSGLangAdapter

    scheduler = SimpleNamespace(
        server_args=SimpleNamespace(tp_size=2, pp_size=1, dp_size=1),
        tp_rank=1,
        pp_rank=0,
        attn_tp_rank=1,
        attn_tp_size=2,
        attn_dp_rank=0,
        local_rank=1,
    )
    adapter = AwexSGLangAdapter(scheduler)
    ctx = adapter._get_model_context()
    assert ctx["attn_cp_rank"] == 0
    assert ctx["attn_cp_size"] == 1

    scheduler.ps = SimpleNamespace(attn_cp_rank=1, attn_cp_size=2)
    ctx_cp = adapter._get_model_context()
    assert ctx_cp["attn_cp_rank"] == 1
    assert ctx_cp["attn_cp_size"] == 2
