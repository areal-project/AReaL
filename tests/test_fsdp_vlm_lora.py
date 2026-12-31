# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import AutoConfig, AutoModelForImageTextToText

from areal.api.cli_args import TrainEngineConfig
from areal.engine.fsdp_engine import FSDPEngine


def _tiny_qwen_vl(model_type: str) -> nn.Module:
    text = dict(
        vocab_size=256,
        bos_token_id=1,
        eos_token_id=2,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        rope_parameters=dict(
            rope_type="default", rope_theta=10000.0, mrope_section=[2, 3, 3]
        ),
    )
    vision = dict(
        depth=1,
        hidden_size=64,
        num_heads=4,
        patch_size=2,
        spatial_merge_size=2,
        temporal_patch_size=2,
    )
    if model_type == "qwen2_vl":
        vision.update(embed_dim=32)
    elif model_type == "qwen2_5_vl":
        vision.update(
            out_hidden_size=64,
            intermediate_size=128,
            window_size=8,
            fullatt_block_indexes=[0],
        )
    else:
        text.update(head_dim=16)
        if model_type == "qwen3_vl_moe":
            text.update(num_experts=2, num_experts_per_tok=1, moe_intermediate_size=32)
        vision.update(
            out_hidden_size=64,
            intermediate_size=128,
            deepstack_visual_indexes=[0],
            num_position_embeddings=16,
        )
    config = AutoConfig.for_model(
        model_type,
        text_config=text,
        vision_config=vision,
        image_token_id=250,
        video_token_id=251,
        vision_start_token_id=248,
        vision_end_token_id=249,
    )
    return AutoModelForImageTextToText.from_config(config, attn_implementation="sdpa")


@pytest.mark.parametrize(
    "model_type", ["qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe"]
)
def test_qwen_vl_lora_preserves_mrope_and_vision_inputs(
    model_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(7)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    engine = FSDPEngine.__new__(FSDPEngine)
    engine.model = _tiny_qwen_vl(model_type).train()
    engine.model_config = engine.model.config
    engine.config = TrainEngineConfig(attn_impl="sdpa", use_lora=True, lora_rank=4)
    engine.logger = Mock()
    engine.rank = 0
    engine.enable_tree_training = False
    engine._use_packed_attn_mask = True
    engine.parallel_helper = SimpleNamespace(sp_size=1)
    ids = torch.tensor([[1, 248, 250, 250, 250, 250, 249, 3, 4]], dtype=torch.int32)
    batch = dict(
        input_ids=ids,
        attention_mask=torch.ones_like(ids, dtype=torch.bool),
        mm_token_type_ids=(ids == 250).long(),
        multi_modal_input=[
            dict(
                image_grid_thw=torch.tensor([[1, 4, 4]]),
                pixel_values=torch.randn(16, 24),
            )
        ],
    )
    reference = engine._prepare_mb_list(batch).padded_mbs[0]
    expected = torch.tensor([[2, 2, 2, 2], [2, 2, 3, 3], [2, 3, 2, 3]])
    assert torch.equal(reference["position_ids"][:, 0, 2:6], expected)

    visual = engine.model.model.visual
    engine.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    engine._apply_peft_wrapper()
    engine._isolate_vision_tower_from_text_packing_kwargs(engine.model)
    packed = engine._prepare_mb_list(batch).padded_mbs[0]
    assert torch.equal(packed["position_ids"], reference["position_ids"])
    seen = []
    visual.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append(set(kwargs)), with_kwargs=True
    )
    logits = engine.model(**packed).logits
    assert seen and seen[0].isdisjoint(engine._TEXT_PACKING_KWARGS)
    (-logits[0, 7].log_softmax(-1)[4]).backward()
    assert any(
        p.grad is not None and p.grad.count_nonzero()
        for name, p in engine.model.named_parameters()
        if "language_model" in name and "lora_B" in name
    )


@pytest.mark.parametrize("use_lora", [False, True])
@pytest.mark.parametrize(
    "model_type,backend,text,vision,head",
    [
        ("qwen3_vl", "sglang", "model", "visual", "lm_head"),
        (
            "qwen2_5_vl",
            "vllm",
            "language_model.model",
            "visual",
            "language_model.lm_head",
        ),
        (
            "gemma3",
            "vllm",
            "language_model.model",
            "vision_tower",
            "language_model.lm_head",
        ),
        (
            "gemma3",
            "sglang",
            "language_model.model",
            "vision_tower",
            "language_model.lm_head",
        ),
    ],
)
def test_vlm_weight_names_preserve_peft_prefix(
    use_lora: bool, model_type: str, backend: str, text: str, vision: str, head: str
) -> None:
    # Reproduce the HF module tree, including the top-level output head.
    model = nn.Module()
    model.model = nn.Module()
    model.model.language_model = nn.Module()
    model.model.language_model.q_proj = nn.Linear(2, 2, bias=False)
    setattr(model.model, vision, nn.Linear(2, 2, bias=False))
    model.lm_head = nn.Linear(2, 2, bias=False)
    if use_lora:
        model = get_peft_model(
            model, LoraConfig(r=1, target_modules=["q_proj", vision, "lm_head"])
        )
    engine = FSDPEngine.__new__(FSDPEngine)
    engine.model = model
    engine.is_vision_model = True
    engine.model_config = SimpleNamespace(model_type=model_type)
    meta = SimpleNamespace(gen_allocation=SimpleNamespace(backend=backend))
    prefix = "base_model.model." if use_lora else ""
    suffixes = (
        ["base_layer.weight", "lora_A.default.weight", "lora_B.default.weight"]
        if use_lora
        else ["weight"]
    )
    expected = [
        f"{prefix}{path}.{suffix}"
        for path in [f"{text}.q_proj", vision, head]
        for suffix in suffixes
    ]
    assert list(engine._get_model_name_parameters(meta)) == list(
        zip(expected, model.parameters(), strict=True)
    )
