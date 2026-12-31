# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 VLMs get the same FSDP packing treatment as Qwen2.5-VL/Qwen3-VL.

The vision tower must not see the text packing kwargs, image samples need
mRoPE positions, and packed samples must not attend to each other under sdpa.
"""

import logging
from types import SimpleNamespace

import pytest
import torch
from torch.testing import assert_close
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

import areal.engine.fsdp_engine as fsdp_engine_module
from areal.api.cli_args import MicroBatchSpec
from areal.engine.core.model import uses_qwen_vl_mrope
from areal.engine.fsdp_engine import FSDPEngine

IMAGE_TOKEN, VIDEO_TOKEN, VISION_START, VISION_END = 250, 251, 248, 249
PATCH, MERGE, TEMPORAL = 2, 2, 2
GRID = (1, 8, 8)  # t, h, w in patches -> 64 patches, 16 merged image tokens


@pytest.mark.parametrize(
    "model_type, expected",
    [
        ("qwen2_5_vl", True),
        ("qwen3_vl", True),
        ("qwen3_5", True),
        ("qwen3_5_moe", True),
        ("qwen3_5_text", False),
        ("qwen3_5_moe_text", False),
        ("qwen3", False),
    ],
)
def test_uses_qwen_vl_mrope(model_type, expected):
    assert uses_qwen_vl_mrope(model_type) is expected


def _tiny_qwen3_5_vl():
    torch.manual_seed(0)
    config = Qwen3_5Config(
        text_config=dict(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            # Full attention only: the GatedDeltaNet packing leak is tracked
            # separately and would hide what this test checks.
            layer_types=["full_attention", "full_attention"],
            rope_parameters=dict(
                rope_type="default",
                rope_theta=10000.0,
                mrope_section=[2, 3, 3],
                mrope_interleaved=True,
                partial_rotary_factor=1.0,
            ),
        ),
        vision_config=dict(
            depth=2,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            out_hidden_size=64,
            patch_size=PATCH,
            spatial_merge_size=MERGE,
            temporal_patch_size=TEMPORAL,
            num_position_embeddings=64,
            in_channels=3,
        ),
        image_token_id=IMAGE_TOKEN,
        video_token_id=VIDEO_TOKEN,
        vision_start_token_id=VISION_START,
        vision_end_token_id=VISION_END,
    )
    model = Qwen3_5ForConditionalGeneration._from_config(
        config, attn_implementation="sdpa"
    )
    return model.eval()


def _samples():
    """Sample 0: text + one image + text. Sample 1: text only."""
    g = torch.Generator().manual_seed(1)
    n_image_tokens = GRID[0] * GRID[1] * GRID[2] // (MERGE * MERGE)
    sample0 = torch.cat(
        [
            torch.randint(1, 240, (5,), generator=g),
            torch.tensor([VISION_START]),
            torch.full((n_image_tokens,), IMAGE_TOKEN),
            torch.tensor([VISION_END]),
            torch.randint(1, 240, (6,), generator=g),
        ]
    )
    sample1 = torch.randint(1, 240, (9,), generator=g)
    n_patches = GRID[0] * GRID[1] * GRID[2]
    pixel_values = torch.randn(n_patches, 3 * TEMPORAL * PATCH * PATCH, generator=g)
    image_grid_thw = torch.tensor([GRID])
    return [sample0, sample1], pixel_values, image_grid_thw


def _engine(model, model_type="qwen3_5"):
    engine = FSDPEngine.__new__(FSDPEngine)
    engine.model = model
    engine.model_config = SimpleNamespace(model_type=model_type)
    engine.config = SimpleNamespace(
        mb_spec=MicroBatchSpec(), pad_to_maximum=False, attn_impl="sdpa"
    )
    engine.enable_tree_training = False
    engine.parallel_helper = SimpleNamespace(sp_size=1)
    engine.logger = logging.getLogger("test_qwen3_5_vl_fsdp_packing")
    return engine


def _batch(samples, pixel_values, image_grid_thw):
    max_len = max(s.numel() for s in samples)
    input_ids = torch.zeros(len(samples), max_len, dtype=torch.long)
    attention_mask = torch.zeros(len(samples), max_len, dtype=torch.bool)
    for i, s in enumerate(samples):
        input_ids[i, : s.numel()] = s
        attention_mask[i, : s.numel()] = True
    mm_token_type_ids = (input_ids == IMAGE_TOKEN).long()
    return dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        mm_token_type_ids=mm_token_type_ids,
        multi_modal_input=[
            dict(pixel_values=pixel_values, image_grid_thw=image_grid_thw),
            {},
        ],
    )


@pytest.fixture
def single_rank(monkeypatch):
    monkeypatch.setattr(fsdp_engine_module.dist, "get_rank", lambda *a, **k: 0)


def test_qwen3_5_vl_packed_forward_matches_per_sample_forward(single_rank):
    model = _tiny_qwen3_5_vl()
    engine = _engine(model)
    if uses_qwen_vl_mrope(engine.model_config.model_type):
        FSDPEngine._isolate_vision_tower_from_text_packing_kwargs(model)
    samples, pixel_values, image_grid_thw = _samples()

    mb_list = engine._prepare_mb_list(_batch(samples, pixel_values, image_grid_thw))
    assert len(mb_list.padded_mbs) == 1
    inputs, _ = engine._prepare_mb_inputs(next(iter(mb_list)))

    with torch.no_grad():
        packed_logits = model(**inputs).logits[0]

        offset = 0
        for i, sample in enumerate(samples):
            kwargs = {}
            if i == 0:
                kwargs = dict(
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    mm_token_type_ids=(sample == IMAGE_TOKEN).long()[None],
                )
            # position_ids=None: HF builds the mRoPE index itself, as the
            # inference engine does at rollout time.
            reference = model(input_ids=sample[None], use_cache=False, **kwargs).logits[
                0
            ]
            assert_close(
                packed_logits[offset : offset + sample.numel()],
                reference,
                rtol=1e-4,
                atol=1e-4,
            )
            offset += sample.numel()
