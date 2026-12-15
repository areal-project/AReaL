# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import pytest
import torch
import transformers
from PIL import Image

from areal.infra.processor_cache import ProcessorCallCache
from areal.utils.qwen_vl_image import with_qwen_image_feature_cache


@pytest.fixture
def processor():
    image_processor = transformers.Qwen2VLImageProcessor()
    if getattr(image_processor, "backend", None) != "torchvision":
        image_processor = transformers.Qwen2VLImageProcessorFast()
    # No tokenizer or checkpoint is needed for image-only calls.
    processor = object.__new__(transformers.Qwen3VLProcessor)
    processor.image_processor = image_processor
    return processor


def test_cache_requires_group(processor):
    assert with_qwen_image_feature_cache(processor, ["a"], None) is processor


def test_mixed_history_matches_native_and_preserves_order(processor):
    group = ProcessorCallCache()
    native = processor.image_processor
    a = Image.new("RGB", (145, 259), "blue")
    b = Image.new("RGB", (320, 179), "green")
    c = Image.new("RGB", (240, 170), "red")
    options = {"device": "cpu", "return_tensors": "pt"}
    expected = native([b, c, a, b], **options)

    with patch.object(native, "preprocess", wraps=native.preprocess) as run:
        first = with_qwen_image_feature_cache(processor, ["a", "b"], group)
        first.image_processor([a, b], **options)["pixel_values"].zero_()
        second = with_qwen_image_feature_cache(processor, ["b", "c", "a", "b"], group)
        actual = second.image_processor([b, c, a, b], **options)
        assert run.call_count == 2
        assert run.call_args.args[0] == [c]

    torch.testing.assert_close(actual, dict(expected), rtol=0, atol=0)


def test_cache_respects_resize_policy_options_and_group_lifetime(
    monkeypatch, processor
):
    monkeypatch.setenv("SGLANG_VLM_QWEN_LIMIT_PIXEL", "false")
    group = ProcessorCallCache()
    native = processor.image_processor
    image = Image.new("RGB", (64, 64))

    def process(**kwargs):
        wrapped = with_qwen_image_feature_cache(processor, ["a"], group)
        wrapped.image_processor([image], return_tensors="pt", **kwargs)

    with patch.object(native, "preprocess", wraps=native.preprocess) as run:
        process()
        process()
        assert run.call_count == 1
        monkeypatch.setenv("SGLANG_VLM_QWEN_LIMIT_PIXEL", "true")
        process()
        process(do_normalize=False)
        group.close()
        process()
        assert run.call_count == 4


def test_cache_evicts_old_images_at_byte_limit(monkeypatch, processor):
    group = ProcessorCallCache()
    native = processor.image_processor
    image = Image.new("RGB", (64, 64))
    batch = native([image], return_tensors="pt")
    size = sum(t.numel() * t.element_size() for t in batch.values())
    monkeypatch.setattr("areal.utils.qwen_vl_image._CACHE_BYTES", size)
    with patch.object(native, "preprocess", wraps=native.preprocess) as run:
        for key in ("a", "a", "b", "a"):
            wrapped = with_qwen_image_feature_cache(processor, [key], group)
            wrapped.image_processor([image], return_tensors="pt")
        assert run.call_count == 3


def test_processor_default_change_with_mixed_history(processor):
    group = ProcessorCallCache()
    a = Image.new("RGB", (64, 64), "red")
    b = Image.new("RGB", (64, 64), "blue")
    first = with_qwen_image_feature_cache(processor, ["a"], group)
    first.image_processor([a], return_tensors="pt")
    processor.image_processor.do_normalize = False
    next_turn = with_qwen_image_feature_cache(processor, ["a", "b"], group)
    actual = next_turn.image_processor([a, b], return_tensors="pt")
    expected = processor.image_processor([a, b], return_tensors="pt")
    torch.testing.assert_close(dict(actual), dict(expected), rtol=0, atol=0)


def test_native_and_pre_resized_inputs_do_not_share_features(processor):
    group = ProcessorCallCache()
    native = Image.new("RGB", (120, 170), "red")
    resized = native.resize((256, 256))
    wrapped = with_qwen_image_feature_cache(processor, ["same-wire-image"], group)
    wrapped.image_processor([resized], return_tensors="pt")
    actual = wrapped.image_processor([native], return_tensors="pt")
    expected = processor.image_processor([native], return_tensors="pt")
    torch.testing.assert_close(dict(actual), dict(expected), rtol=0, atol=0)
