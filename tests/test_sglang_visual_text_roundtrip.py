# SPDX-License-Identifier: Apache-2.0
"""Real local Qwen/HF/SGLang preprocessing; no weights or server required."""

import asyncio
import base64
import contextlib
import os
import pickle
import re
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

from areal.api import ModelRequest, ModelResponse
from areal.experimental.openai.client import ArealOpenAI, _process_multimodal_prompt
from areal.utils.sglang_image import (
    IMAGE_SPANS_KEY,
    MM_PLACEHOLDER_MISMATCH,
    image_prompt_metadata,
    image_request_kwargs,
)


@pytest.mark.asyncio
async def test_tokenized_qwen_prompt_preserves_literal_image_text():
    """Only a real Qwen marker consumes an image in a tokenized prompt."""
    base = pytest.importorskip("sglang.srt.multimodal.processors.base_processor")
    from areal.engine.sglang_processors.qwen_vl import AReaLQwenImageProcessor

    marker = "<|vision_start|><|image_pad|><|vision_end|>"
    tokens = base.MultimodalSpecialTokens(
        image_token=marker,
        image_token_id=42,
        image_token_regex=re.compile(re.escape(marker) + r"|<image>"),
    ).build(None)
    processor = object.__new__(AReaLQwenImageProcessor)
    processor.skip_tokenizer_init = True
    prompt = f"<image>{marker}# hp <image> <y>"
    processor._tokenizer = Mock()
    processor._tokenizer.decode.return_value = prompt
    ids = [1, 2, 3, 41, 42, 43, 4, 5, 6]
    image = Image.new("RGB", (8, 8))
    with ThreadPoolExecutor(max_workers=1) as executor:
        processor.io_executor = executor
        result = await processor.load_mm_data(ids, tokens, image_data=[image])
        assert result.input_ids == ids
        assert result.input_text == prompt
        assert len(result.images) == 1

        # A subsequent string request still uses the shared /generate sentinel.
        legacy = await processor.load_mm_data("<image>", tokens, image_data=[image])
        assert legacy.input_text == marker
        assert len(legacy.images) == 1
        processor._tokenizer.decode.return_value = marker * 2 + "<image>"
        with pytest.raises(ValueError, match="placeholders do not match"):
            await processor.load_mm_data([41, 42, 43] * 2, tokens, image_data=[image])


@pytest.mark.asyncio
async def test_legacy_media_loader_rejects_unmatched_placeholders():
    processor_module = pytest.importorskip(
        "sglang.srt.multimodal.processors.base_processor"
    )
    from areal.engine.sglang_processors.qwen_vl import AReaLQwenImageProcessor

    processor = object.__new__(AReaLQwenImageProcessor)
    tokens = processor_module.MultimodalSpecialTokens(image_token="<image>").build(None)
    image = Image.new("RGB", (8, 8))
    with ThreadPoolExecutor(max_workers=1) as executor:
        processor.io_executor = executor
        with pytest.raises(ValueError, match="placeholders do not match"):
            await processor.legacy_load_mm_data(
                "<image><image>", tokens, image_data=[image]
            )
        valid = await processor.legacy_load_mm_data(
            "<image>", tokens, image_data=[image]
        )
    assert len(valid.images) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("origin", "expected"),
    [(StopIteration, ValueError), (RuntimeError, RuntimeError)],
)
async def test_legacy_media_loader_classifies_only_exhausted_input(
    monkeypatch, origin, expected
):
    qwen = pytest.importorskip("sglang.srt.multimodal.processors.qwen_vl")
    from areal.engine.sglang_processors.qwen_vl import AReaLQwenImageProcessor

    async def native_loader(self):
        try:
            raise origin("synthetic media input")
        except origin as exc:
            raise RuntimeError(
                f"An exception occurred while loading multimodal data: {exc}"
            )

    monkeypatch.setattr(qwen.QwenVLImageProcessor, "legacy_load_mm_data", native_loader)
    processor = object.__new__(AReaLQwenImageProcessor)
    with pytest.raises(expected) as error:
        await processor.legacy_load_mm_data()
    if expected is ValueError:
        assert str(error.value) == MM_PLACEHOLDER_MISMATCH
    else:
        assert type(error.value.__context__) is origin


@pytest.mark.parametrize(
    ("bounds", "expected"),
    [
        ({"min_pixels": 4096}, [4, 1024]),
        ({"max_pixels": 524288}, [64, 484]),
        ({"min_pixels": None, "max_pixels": 524288}, [64, 484]),
        ({"min_pixels": 4096, "max_pixels": None}, [4, 1024]),
        ({"min_pixels": 4096, "max_pixels": 524288}, [4, 484]),
    ],
)
def test_qwen_image_token_counts_match_hf_grid(bounds, expected):
    pytest.importorskip("sglang.srt.multimodal.processors.qwen_vl")
    from transformers import Qwen2VLImageProcessor

    from areal.engine.sglang_processors.qwen_vl import AReaLQwenImageProcessor

    size = {"shortest_edge": 65536, "longest_edge": 16777216}
    hf = Qwen2VLImageProcessor(size=size.copy(), patch_size=16, merge_size=2)
    sg = object.__new__(AReaLQwenImageProcessor)
    sg._processor = SimpleNamespace(image_processor=hf)
    config = {**bounds, "do_normalize": False}
    sg.image_config = config
    images = [
        Image.new("RGB", (64, 64)),
        torch.zeros((3, 1024, 1024), dtype=torch.uint8),
    ]
    assert sg.resolve_image_token_counts(images) == expected
    for image, count in zip(images, expected, strict=True):
        grid = hf(images=[image], return_tensors="pt", **sg.image_config).image_grid_thw
        assert grid.prod().item() // hf.merge_size**2 == count
    assert sg.image_config["do_normalize"] is False
    assert config == {**bounds, "do_normalize": False}
    assert hf.size == size


@pytest.mark.parametrize("bounds", [{}, {"min_pixels": None, "max_pixels": None}])
def test_qwen_image_token_counts_without_bounds_use_native_counter(bounds, monkeypatch):
    qwen = pytest.importorskip("sglang.srt.multimodal.processors.qwen_vl")
    from areal.engine.sglang_processors.qwen_vl import AReaLQwenImageProcessor

    native = Mock(return_value=[11])
    monkeypatch.setattr(qwen.QwenVLImageProcessor, "resolve_image_token_counts", native)
    sg = object.__new__(AReaLQwenImageProcessor)
    sg._processor = SimpleNamespace(image_processor=SimpleNamespace())
    sg.image_config = bounds
    images = [Image.new("RGB", (64, 64))]
    assert sg.image_config == {}
    assert sg.resolve_image_token_counts(images) == [11]
    native.assert_called_once_with(images)


@contextlib.contextmanager
def _qwen_runtime(*, bounds=None, cache_mb=100):
    path = os.environ.get("AREAL_TEST_QWEN_MODEL_PATH")
    if not path:
        pytest.skip("Set AREAL_TEST_QWEN_MODEL_PATH to the local native Qwen model")
    pytest.importorskip("sglang.srt.multimodal.processors.qwen_vl")
    from sglang.srt.multimodal.processors import base_processor
    from transformers import AutoConfig, AutoProcessor

    from areal.engine.sglang_processors.qwen_vl import AReaLQwenImageProcessor

    hf = AutoProcessor.from_pretrained(path, local_files_only=True, use_fast=True)
    sg_hf = AutoProcessor.from_pretrained(path, local_files_only=True, use_fast=True)
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    args_kwargs = dict(
        model_path=path,
        device="cpu",
        mm_feature_transport="cpu",
        mm_process_config={"image": bounds} if bounds else {},
        mm_processor_worker_num=1,
        mm_io_worker_num=1,
        mm_preprocess_cache_size_mb=cache_mb,
        tokenizer_worker_num=1,
        base_gpu_id=0,
        disable_fast_image_processor=False,
        keep_mm_feature_on_device=False,
        skip_tokenizer_init=bounds is not None,
        rl_on_policy_target=None,
    )
    with contextlib.ExitStack() as stack:
        patch = stack.enter_context(pytest.MonkeyPatch.context())
        patch.setattr(base_processor, "_is_cpu", True)
        try:
            from sglang.srt.runtime_context import get_context
        except ImportError:
            from sglang.srt import server_args

            args = SimpleNamespace(**args_kwargs)
            patch.setattr(server_args, "_global_server_args", args)
        else:
            args = stack.enter_context(
                get_context().override_server_args(**args_kwargs)
            )
        processor = AReaLQwenImageProcessor(
            config, args, sg_hf, transport_mode="default", skip_mm_pool=True
        )
        try:
            yield hf, processor
        finally:
            for executor in (
                processor.io_executor,
                processor.cpu_executor,
                getattr(processor, "load_mm_data_executor", None),
            ):
                if executor is not None:
                    executor.shutdown(wait=True, cancel_futures=True)


@pytest.fixture(scope="module")
def qwen_runtime():
    with _qwen_runtime() as runtime:
        yield runtime


@pytest.fixture
def pixel_runtime(bounds, cache_mb):
    with _qwen_runtime(bounds=bounds, cache_mb=cache_mb) as runtime:
        yield runtime


@pytest.mark.slow
@pytest.mark.parametrize(
    "literal",
    ["<|image_pad|>", "<|video_pad|>", "<|vision_start|><|image_pad|><|vision_end|>"],
)
@pytest.mark.parametrize("image_count", [1, 2])
def test_real_generated_visual_tokens_keep_full_ids_features_and_offsets(
    qwen_runtime, literal, image_count, caplog
):
    hf, sg = qwen_runtime
    images = []
    for index in range(image_count):
        buffer = BytesIO()
        Image.new("RGB", (511 + index * 2, 257), (20, 90, 150)).save(
            buffer, format="JPEG"
        )
        images.append(
            "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
        )
    messages = [
        {"role": "assistant", "content": f"left{literal}right"},
        {
            "role": "user",
            "content": [{"type": "image"} for _ in images]
            + [{"type": "text", "text": f"again{literal}end"}],
        },
    ]
    vocab = hf.tokenizer.get_vocab()
    prepared = _process_multimodal_prompt(
        hf, hf.tokenizer, messages, images, None, {}, align_sglang_images=True
    )
    metadata = image_prompt_metadata(
        {}, prepared.input_ids, prepared.mm_token_type_ids, images, hf
    )
    req = ModelRequest(
        input_ids=prepared.input_ids, image_data=images, processor=hf, metadata=metadata
    )
    wire = image_request_kwargs(req)
    assert wire["input_ids"] == prepared.input_ids
    result = asyncio.run(
        sg.process_mm_data_async(
            images,
            wire["input_ids"],
            SimpleNamespace(
                video_data=None,
                audio_data=None,
                rid="visual-text-regression",
                mm_sampling_kwargs=wire["mm_sampling_kwargs"],
            ),
        )
    )
    assert result.input_ids == prepared.input_ids
    assert len(result.mm_items) == image_count
    logical_bytes = sum(
        item.feature.numel() * item.feature.element_size() for item in result.mm_items
    )
    assert len(pickle.dumps(result)) < logical_bytes + 64 * 1024
    for item in result.mm_items:
        assert item.feature.untyped_storage().nbytes() == (
            item.feature.numel() * item.feature.element_size()
        )
    assert [item.offsets[0] for item in result.mm_items] == [
        tuple(span) for span in metadata[IMAGE_SPANS_KEY]
    ]
    assert result.mrope_positions.shape == (3, len(prepared.input_ids))
    torch.testing.assert_close(
        torch.cat([item.feature for item in result.mm_items]),
        prepared.multi_modal_input["pixel_values"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        torch.cat(
            [item.model_specific_data["image_grid_thw"] for item in result.mm_items]
        ),
        prepared.multi_modal_input["image_grid_thw"],
        rtol=0,
        atol=0,
    )
    real_positions = {
        i for start, end in metadata[IMAGE_SPANS_KEY] for i in range(start, end + 1)
    }
    for i, token in enumerate(prepared.input_ids):
        if token == hf.image_token_id:
            assert prepared.mm_token_type_ids[i] == int(i in real_positions)
    assert hf.tokenizer.get_vocab() == vocab
    assert not any(
        "falling back to decode+retokenize" in r.message for r in caplog.records
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("bounds", "sizes", "cache_mb"),
    [
        ({"min_pixels": 65536, "max_pixels": 1048576}, [(1280, 900)], 0),
        ({"max_pixels": 524288}, [(512, 512), (1920, 1080)], 0),
        ({"min_pixels": 4096}, [(64, 64)], 0),
        ({"min_pixels": 65536, "max_pixels": 1048576}, [(2048, 16)] * 2, 0),
        ({"min_pixels": None, "max_pixels": 524288}, [(1024, 1024)], 100),
    ],
)
def test_pixel_limits_preserve_sampled_token_boundaries(
    pixel_runtime, bounds, sizes, cache_mb, monkeypatch, caplog
):
    hf, sg = pixel_runtime
    monkeypatch.setenv("SGLANG_VLM_QWEN_LIMIT_PIXEL", "true")
    # Qwen3-VL can use media artifacts even when retention is disabled.
    if not cache_mb:
        monkeypatch.setattr(
            sg, "uses_media_artifacts_without_cache", False, raising=False
        )
    counter = Mock(wraps=sg.resolve_image_token_counts)
    monkeypatch.setattr(sg, "resolve_image_token_counts", counter)
    images = []
    rng = np.random.default_rng(2026)
    for width, height in sizes:
        buffer = BytesIO()
        image = Image.fromarray(
            rng.integers(256, size=(height, width, 3), dtype=np.uint8)
        )
        image.save(buffer, format="JPEG")
        images.append(
            "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
        )
    prepared = _process_multimodal_prompt(
        hf,
        hf.tokenizer,
        [{"role": "user", "content": [{"type": "image"}] * len(images)}],
        images,
        None,
        {},
        align_sglang_images=True,
        image_pixel_bounds=bounds,
    )
    # Sampling may emit two pieces even when the tokenizer prefers one.
    suffix = [hf.tokenizer.convert_tokens_to_ids(piece) for piece in ("x", "yz")]
    assert hf.tokenizer.encode("xyz", add_special_tokens=False) != suffix
    # The legacy /generate sentinel is plain text in sampled tool code.
    suffix += hf.tokenizer.encode("# hp <image> <y>", add_special_tokens=False)
    expected = prepared.input_ids + suffix
    wire = image_request_kwargs(
        ModelRequest(input_ids=expected, image_data=images, processor=hf)
    )
    assert "mm_sampling_kwargs" not in wire

    def process():
        return asyncio.run(
            sg.process_mm_data_async(
                images,
                wire["input_ids"],
                SimpleNamespace(video_data=None, audio_data=None, rid="pixel-bounds"),
            )
        )

    result = process()
    if cache_mb:
        from sglang.srt.multimodal.cache.identity import build_processor_fingerprint

        assert sg.processor_fingerprint == build_processor_fingerprint(sg, sg.hf_config)
        assert result.input_ids == expected
        result = process()
        assert sg.mm_preprocess_cache.stats()["hits"] == len(images)
        counter.assert_not_called()
    else:
        counter.assert_called_once()
    assert result.input_ids == expected
    assert len(result.mm_items) == len(images)
    assert not any(
        "falling back to decode+retokenize" in r.message for r in caplog.records
    )
    torch.testing.assert_close(
        torch.cat([item.feature for item in result.mm_items]),
        prepared.multi_modal_input["pixel_values"],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        torch.cat(
            [item.model_specific_data["image_grid_thw"] for item in result.mm_items]
        ),
        prepared.multi_modal_input["image_grid_thw"],
    )


@pytest.mark.slow
def test_native_image_transport_without_explicit_spans_compacts_cpu_views(qwen_runtime):
    hf, sg = qwen_runtime
    buffer = BytesIO()
    Image.new("RGB", (511, 257), (20, 90, 150)).save(buffer, format="JPEG")
    images = [
        "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
    ] * 2
    messages = [{"role": "user", "content": [{"type": "image"}] * 2}]
    prepared = _process_multimodal_prompt(
        hf, hf.tokenizer, messages, images, None, {}, align_sglang_images=True
    )
    wire = image_request_kwargs(
        ModelRequest(input_ids=prepared.input_ids, image_data=images, processor=hf)
    )
    assert "mm_sampling_kwargs" not in wire

    result = asyncio.run(
        sg.process_mm_data_async(
            images,
            wire["input_ids"],
            SimpleNamespace(video_data=None, audio_data=None, rid="native-storage"),
        )
    )

    assert result.input_ids == prepared.input_ids
    pixels = torch.cat([item.feature for item in result.mm_items])
    torch.testing.assert_close(
        pixels, prepared.multi_modal_input["pixel_values"], rtol=0, atol=0
    )
    logical_bytes = pixels.numel() * pixels.element_size()
    assert len(pickle.dumps(result)) < logical_bytes + 64 * 1024


@pytest.mark.slow
def test_external_processor_registration_uses_native_plugin_interface(qwen_runtime):
    from sglang.srt.managers.multimodal_processor import (
        PROCESSOR_MAPPING,
        import_processors,
    )

    from areal.engine.sglang_processors.qwen_vl import AReaLQwenImageProcessor

    import_processors("areal.engine.sglang_processors", overwrite=True)
    assert AReaLQwenImageProcessor.models
    assert all(
        PROCESSOR_MAPPING[model] is AReaLQwenImageProcessor
        for model in AReaLQwenImageProcessor.models
    )


@pytest.mark.slow
@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("template", ["hf", "concat"])
def test_real_proxy_continues_after_sampling_image_pad(qwen_runtime, api, template):
    asyncio.run(_continue_after_sampling_image_pad(qwen_runtime, api, template))


async def _continue_after_sampling_image_pad(qwen_runtime, api, template):
    hf, _ = qwen_runtime
    requests = []
    sampled = (
        hf.tokenizer.encode("left", add_special_tokens=False)
        + [hf.image_token_id]
        + hf.tokenizer.encode("right", add_special_tokens=False)
        + [hf.tokenizer.eos_token_id]
    )

    class Engine:
        config = SimpleNamespace(backend="sglang")

        async def agenerate(self, request):
            requests.append(request)
            return ModelResponse(
                input_tokens=list(request.input_ids),
                output_tokens=sampled.copy(),
                output_logprobs=[-0.25] * len(sampled),
                output_versions=[7] * len(sampled),
                stop_reason="stop",
                tokenizer=hf.tokenizer,
                processor=hf,
            )

    buffer = BytesIO()
    Image.new("RGB", (320, 256), "red").save(buffer, format="JPEG")
    image = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
    client = ArealOpenAI(
        engine=Engine(),
        tokenizer=hf.tokenizer,
        processor=hf,
        chat_template_type=template,
        reasoning_parser="",
        api_key="test",
        base_url="http://test.invalid/v1",
    )
    try:
        if api == "chat":
            messages = [
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": image}}],
                }
            ]
            first = await client.chat.completions.create(
                messages=messages, max_completion_tokens=32
            )
            first_id = first.id
            messages += [
                {"role": "assistant", "content": first.choices[0].message.content},
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": image}}],
                },
            ]
            second = await client.chat.completions.create(
                messages=messages, max_completion_tokens=32
            )
        else:
            message = {
                "role": "user",
                "content": [{"type": "input_image", "image_url": image}],
            }
            first = await client.responses.create(input=[message], max_output_tokens=32)
            first_id = first.id
            second = await client.responses.create(
                input=[
                    message,
                    *[item.model_dump(exclude_none=True) for item in first.output],
                    message,
                ],
                max_output_tokens=32,
            )
        spans = requests[1].metadata[IMAGE_SPANS_KEY]
        assert len(spans) == 2
        assert "mm_sampling_kwargs" in image_request_kwargs(requests[1])
        first_interaction = client.get_interaction(first_id)
        second_interaction = client.get_interaction(second.id)
        assert first_interaction.model_response.output_tokens == sampled
        assert first_interaction.model_response.output_logprobs == [-0.25] * len(
            sampled
        )
        if template == "concat":
            prefix = requests[0].input_ids + sampled
            assert requests[1].input_ids[: len(prefix)] == prefix
            start = len(requests[0].input_ids)
            assert second_interaction.mm_token_type_ids[
                start : start + len(sampled)
            ] == [0] * len(sampled)
        tensors = second_interaction.to_tensor_dict()
        assert tensors["mm_token_type_ids"].shape[1] == len(
            requests[1].input_ids
        ) + len(sampled)
    finally:
        await client.close()
