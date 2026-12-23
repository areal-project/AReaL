# SPDX-License-Identifier: Apache-2.0
"""Run against the patched SGLang checkout, without loading model weights."""

import re
from types import SimpleNamespace

import pytest
from sglang.srt.multimodal.processors.base_processor import MultimodalSpecialTokens
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor


@pytest.fixture
def processor():
    native = "<|vision_start|><|image_pad|><|vision_end|>"
    tokens = MultimodalSpecialTokens(
        image_token=native,
        image_token_regex=re.compile(re.escape(native) + "|<image>"),
    )
    return SimpleNamespace(
        mm_tokens=tokens,
        _hf_processor_takes_input_ids=True,
        IM_START_TOKEN_ID=1,
        IM_TOKEN_ID=2,
        IM_END_TOKEN_ID=3,
    )


def test_qwen4_native_triplets_disambiguate_literal_image_text(processor):
    shared = processor.mm_tokens
    original = shared.get_combined_regex()
    text = f"{shared.image_token} <image> {shared.image_token}"
    ids = [1, 2, 3, 27, 1742, 13867, 1, 2, 3]
    local = QwenVLImageProcessor._tokens_for_prompt(processor, ids, [b"a", "b"])
    assert local.get_combined_regex().findall(text) == [shared.image_token] * 2
    assert shared.get_combined_regex() is original
    assert original.findall(text) == [shared.image_token, "<image>", shared.image_token]


@pytest.mark.parametrize(
    "prompt,images,extras",
    [
        ("<image>", [b"a"], {}),
        ([1, 2, 3, 1, 2, 3], [b"a"], {}),
        ([1, 2, 3, 27, 1742, 29], [b"a", b"b"], {}),
        ([1, 2], [b"a"], {}),
        ([1, 2, 3], [{}], {}),
        ([1, 2, 3], [b"a"], {"video_data": ["v"]}),
        ([1, 2, 3], [b"a"], {"audio_data": ["a"]}),
    ],
)
def test_other_inputs_preserve_native_validation(processor, prompt, images, extras):
    result = QwenVLImageProcessor._tokens_for_prompt(
        processor, prompt, images, **extras
    )
    assert result is processor.mm_tokens


def test_other_processors_keep_legacy_sentinel(processor):
    processor._hf_processor_takes_input_ids = False
    result = QwenVLImageProcessor._tokens_for_prompt(processor, [1, 2, 3], [b"a"])
    assert result is processor.mm_tokens
