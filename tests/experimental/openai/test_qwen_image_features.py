# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from io import BytesIO
from threading import current_thread
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import transformers
from PIL import Image

from areal.experimental.openai.client import _process_multimodal_prompt
from areal.infra.processor_cache import ProcessorCallCache
from areal.utils.qwen_image_features import (
    _CachedImageProcessor,
    _ImageFeatureCache,
    with_qwen_cpu_token_validation,
    with_qwen_image_feature_cache,
)


class _TestImageProcessor:
    def __init__(self):
        self.calls: list[list[int]] = []

    def __call__(self, images: list[int], offset: int = 0) -> dict[str, torch.Tensor]:
        self.calls.append(images)
        return {
            "pixel_values": torch.cat(
                [torch.full((value, 2), float(value + offset)) for value in images]
            ),
            "image_grid_thw": torch.tensor([[1, 1, value] for value in images]),
        }


def test_reuse_history_and_preserve_order_across_turns():
    processor = _TestImageProcessor()
    cache = _ImageFeatureCache()
    first = _CachedImageProcessor(processor, ["a", "b"], cache)([2, 3])
    first["pixel_values"].zero_()

    features = _CachedImageProcessor(processor, ["c", "a", "a"], cache)([4, 2, 2])
    expected = _TestImageProcessor()([4, 2, 2])

    assert processor.calls == [[2, 3], [4]]
    torch.testing.assert_close(features, expected, rtol=0, atol=0)


def test_cache_key_includes_image_processing_kwargs():
    processor = _TestImageProcessor()
    call = _CachedImageProcessor(processor, ["a"], _ImageFeatureCache())

    original = call([2])
    changed = call([2], offset=3)
    again = call([2], offset=3)

    assert processor.calls == [[2], [2]]
    assert not torch.equal(original["pixel_values"], changed["pixel_values"])
    torch.testing.assert_close(changed, again, rtol=0, atol=0)


def test_eviction_recomputes_missing_images():
    processor = _TestImageProcessor()
    cache = _ImageFeatureCache(max_bytes=47)

    _CachedImageProcessor(processor, ["a", "b"], cache)([1, 2])
    features = _CachedImageProcessor(processor, ["a", "b"], cache)([1, 2])

    assert processor.calls == [[1, 2], [1]]
    torch.testing.assert_close(features, _TestImageProcessor()([1, 2]), rtol=0, atol=0)


def test_unsupported_output_keeps_full_batch_processing():
    class ExtraOutputProcessor(_TestImageProcessor):
        def __call__(self, images):
            return {**super().__call__(images), "extra": torch.tensor(images)}

    processor = ExtraOutputProcessor()
    call = _CachedImageProcessor(processor, ["a", "a"], _ImageFeatureCache())

    features = call([2, 2])

    assert torch.equal(features["extra"], torch.tensor([2, 2]))
    assert processor.calls == [[2], [2, 2]]


@pytest.fixture
def qwen_image_processor_class():
    processor_class = getattr(transformers, "Qwen2VLImageProcessorFast", None)
    if processor_class is not None:
        return processor_class
    processor_class = getattr(transformers, "Qwen2VLImageProcessor", None)
    if getattr(processor_class, "backend", None) == "torchvision":
        return processor_class
    pytest.skip("Qwen torchvision image processor is unavailable")


def test_enablement_and_group_lifetime(monkeypatch, qwen_image_processor_class):
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

    native = _TestImageProcessor()
    processor = object.__new__(Qwen3VLProcessor)
    processor.image_processor = qwen_image_processor_class()
    monkeypatch.setattr(
        qwen_image_processor_class, "__call__", lambda self, images: native(images)
    )
    group = ProcessorCallCache()

    monkeypatch.delenv("AREAL_VLM_CACHE_IMAGE_FEATURES", raising=False)
    assert with_qwen_image_feature_cache(processor, ["a"], group) is processor

    monkeypatch.setenv("AREAL_VLM_CACHE_IMAGE_FEATURES", "true")
    with_qwen_image_feature_cache(processor, ["a"], group).image_processor([2])
    with_qwen_image_feature_cache(processor, ["a"], group).image_processor([2])
    group.close()
    with_qwen_image_feature_cache(processor, ["a"], group).image_processor([2])

    assert type(processor.image_processor) is qwen_image_processor_class
    assert native.calls == [[2], [2]]


def test_processor_cache_uses_configured_executor_and_preserves_context():
    cache = ProcessorCallCache()
    request_id = ContextVar("request_id")
    token = request_id.set("vision-test")
    try:
        with ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="vision-unit"
        ) as pool:
            thread, value = asyncio.run(
                cache.aget_or_compute(
                    "prompt",
                    lambda: (current_thread().name, request_id.get()),
                    executor=pool,
                )
            )
    finally:
        request_id.reset(token)
    assert thread.startswith("vision-unit")
    assert value == "vision-test"


@pytest.mark.parametrize("max_pixels", [1_048_576, 16_777_216])
def test_qwen_fast_processor_features_match_native_mixed_sizes(
    max_pixels, qwen_image_processor_class
):
    processor = qwen_image_processor_class(
        patch_size=16, temporal_patch_size=2, merge_size=2
    )
    cache = _ImageFeatureCache()
    a = Image.new("RGB", (145, 259), "blue")
    b = Image.new("RGB", (320, 179), "green")
    c = Image.new("RGB", (240, 170), "red")
    options = {
        "size": {"shortest_edge": 65536, "longest_edge": max_pixels},
        "device": "cpu",
        "return_tensors": "pt",
    }
    _CachedImageProcessor(processor, ["a", "b"], cache)([a, b], **options)

    actual = _CachedImageProcessor(processor, ["b", "c", "a"], cache)(
        [b, c, a], **options
    )
    expected = processor([b, c, a], **options)

    torch.testing.assert_close(actual, dict(expected), rtol=0, atol=0)


def test_proxy_image_features_are_scoped_to_pil_resize_policy(
    monkeypatch, tmp_path, qwen_image_processor_class
):
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

    (tmp_path / "config.json").write_text('{"model_type": "qwen3_5"}')
    processor = object.__new__(Qwen3VLProcessor)
    processor.tokenizer = SimpleNamespace(name_or_path=str(tmp_path))
    processor.image_processor = qwen_image_processor_class(
        patch_size=16,
        merge_size=2,
        size={"shortest_edge": 1024, "longest_edge": 65536},
    )
    monkeypatch.setattr(
        "areal.experimental.openai.client.apply_chat_template",
        lambda *a, **kw: "prompt",
    )
    monkeypatch.setattr(
        "areal.experimental.openai.vision_tokens.protect_vision_tokens",
        lambda p, *a: (p, a[-1], {}),
    )

    def process(self, *, images, images_kwargs, **kwargs):
        return {
            **self.image_processor(images, **images_kwargs),
            "input_ids": torch.tensor([[1]]),
        }

    calls = []

    def image_features(self, images, **kwargs):
        calls.append(kwargs)
        pixels = torch.from_numpy(np.array(images[0])).flatten(0, 1)
        return {
            "pixel_values": pixels,
            "image_grid_thw": torch.tensor([[1, images[0].width, images[0].height]]),
        }

    monkeypatch.setattr(Qwen3VLProcessor, "__call__", process)
    monkeypatch.setattr(qwen_image_processor_class, "__call__", image_features)
    monkeypatch.setenv("AREAL_VLM_CACHE_IMAGE_FEATURES", "true")

    image = Image.fromarray(
        np.random.default_rng(0).integers(0, 256, (145, 147, 3), dtype=np.uint8)
    )
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    source = base64.b64encode(buffer.getvalue()).decode()
    group = ProcessorCallCache()

    def features(compression, resample):
        monkeypatch.setenv("SGLANG_VLM_QWEN_LIMIT_PIXEL", compression)
        monkeypatch.setenv("SGLANG_RESIZE_RESAMPLE", resample)
        return _process_multimodal_prompt(
            processor,
            processor.tokenizer,
            [],
            [source],
            None,
            {},
            align_sglang_images=True,
            processor_cache=group,
        ).multi_modal_input["pixel_values"]

    original = features("false", "NEAREST")
    nearest = features("true", "NEAREST")
    lanczos = features("true", "LANCZOS")
    torch.testing.assert_close(lanczos, features("true", "LANCZOS"), rtol=0, atol=0)

    assert len(calls) == 3
    assert calls[0] == calls[1] == calls[2]
    assert original.shape != nearest.shape
    assert not torch.equal(nearest, lanczos)


def test_qwen_token_check_keeps_validation_without_retaining_request_processor():
    class Processor:
        def _check_special_mm_tokens(self, text, text_inputs, modalities):
            ids = text_inputs["input_ids"]
            assert isinstance(ids, list)
            if ids != [[1, 2]]:
                raise ValueError("mismatched image tokens")

    native = Processor()
    wrapped = with_qwen_cpu_token_validation(native)
    ids = torch.tensor([[1, 2]])
    inputs = {"input_ids": ids}
    wrapped._check_special_mm_tokens(["prompt"], inputs, ["image"])
    assert inputs["input_ids"] is ids
    with pytest.raises(ValueError, match="mismatched image tokens"):
        wrapped._check_special_mm_tokens(["prompt"], {"input_ids": ids + 1}, ["image"])

    request = weakref.ref(wrapped)
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        del wrapped
        assert request() is None
    finally:
        if gc_enabled:
            gc.enable()
