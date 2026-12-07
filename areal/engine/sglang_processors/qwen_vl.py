# SPDX-License-Identifier: Apache-2.0
"""Preserve text-domain visual IDs using explicit real-image offsets."""

import re
from copy import copy
from dataclasses import replace
from typing import Any

import torch
from sglang.srt.managers.schedule_batch import MultimodalProcessorOutput
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor

from areal.engine.sglang_processors._tensor_storage import compact_mm_item_storage
from areal.engine.sglang_processors._token_counts import (
    resolve_qwen_vl_image_token_counts,
)
from areal.utils.qwen_vl_image import normalize_qwen_image_config
from areal.utils.sglang_image import (
    IMAGE_SPANS_KEY,
    MM_PLACEHOLDER_MISMATCH,
    validate_image_spans,
)


class AReaLQwenImageProcessor(QwenVLImageProcessor):
    models = [
        model
        for model in QwenVLImageProcessor.models
        if model.__name__
        in (
            "Qwen3VLForConditionalGeneration",
            "Qwen3VLMoeForConditionalGeneration",
            "Qwen3_5ForConditionalGeneration",
            "Qwen3_5MoeForConditionalGeneration",
            "Qwen4ExpForConditionalGeneration",
            "Qwen4MoeForConditionalGeneration",
        )
    ]
    gpu_image_decode = False

    @property
    def image_config(self) -> dict[str, Any]:
        return self._image_config

    @image_config.setter
    def image_config(self, config: dict[str, Any] | None) -> None:
        # SGLang assigns this after _processor and before computing the cache
        # fingerprint. Both preprocessing paths must see the same bounds.
        self._image_config = normalize_qwen_image_config(
            self._processor.image_processor, config
        )

    def resolve_image_token_counts(self, images: list) -> list[int]:
        """Use the same pixel bounds for token expansion and image processing."""
        config = getattr(self, "_image_config", None) or {}
        if "min_pixels" not in config:
            return resolve_qwen_vl_image_token_counts(self._processor, images)

        # SGLang 0.5.20 passes image_config to the HF processor, but omits
        # it when counting placeholders. A mismatch retokenizes sampled text.
        # Call the patch counter directly because some HF processors update
        # shared class defaults when passed keyword overrides.
        processor = self._processor.image_processor
        merge_size = config.get("merge_size") or processor.merge_size
        counts = []
        for image in images:
            height, width = (
                image.shape[-2:]
                if isinstance(image, torch.Tensor)
                else (image.height, image.width)
            )
            patches = processor.get_number_of_image_patches(height, width, config)
            counts.append(int(patches // (merge_size**2)))
        return counts

    async def legacy_load_mm_data(self, *args, **kwargs):
        # SGLang decodes compact IDs before splitting on both Qwen markers
        # and the legacy /generate sentinel. Once the real markers account
        # for every image, any extra "<image>" is ordinary sampled text.
        prompt = kwargs.get("prompt")
        ids = kwargs.get("input_ids")
        images = kwargs.get("image_data")
        tokens = kwargs.get("multimodal_tokens")
        if (
            isinstance(ids, list)
            and images
            and "<image>" in prompt
            and prompt.count(tokens.image_token) == len(images)
            and ids.count(tokens.image_token_id) == len(images)
        ):
            # The processor and its compiled patterns are shared across requests.
            kwargs["multimodal_tokens"] = replace(
                tokens,
                image_token_regex=re.compile(re.escape(tokens.image_token)),
                combined_regex=None,
            )
        try:
            return await super().legacy_load_mm_data(*args, **kwargs)
        except RuntimeError as exc:
            # SGLang 0.5.20 wraps exhausted media iterators in RuntimeError.
            # Its HTTP handler returns a request-scoped 400 for ValueError.
            if isinstance(exc.__context__, StopIteration) and str(exc).startswith(
                "An exception occurred while loading multimodal data:"
            ):
                raise ValueError(MM_PLACEHOLDER_MISMATCH) from None
            raise

    async def process_mm_data_async(
        self, image_data, input_text, request_obj, *args, **kwargs
    ):
        spans = (getattr(request_obj, "mm_sampling_kwargs", None) or {}).get(
            IMAGE_SPANS_KEY
        )
        if spans is None:
            native = await super().process_mm_data_async(
                image_data, input_text, request_obj, *args, **kwargs
            )
            result = copy(native)
            result.mm_items = compact_mm_item_storage(native.mm_items)
            return result
        if (
            not isinstance(input_text, list)
            or request_obj.video_data
            or request_obj.audio_data
        ):
            raise ValueError("Explicit real-image spans require image-only input_ids")
        validate_image_spans(
            input_text, spans, self.mm_tokens.image_token_id, len(image_data)
        )

        # This prompt is used only for decoding/resize/HF preprocessing. The
        # language model receives the full original IDs below, without escaping.
        safe_ids = [
            token
            for _ in spans
            for token in (
                self.vision_start_token_id,
                self.mm_tokens.image_token_id,
                self.vision_end_token_id,
            )
        ]
        native = await super().process_mm_data_async(
            image_data, safe_ids, request_obj, *args, **kwargs
        )
        if len(native.mm_items) != len(spans) or any(
            not item.is_image() for item in native.mm_items
        ):
            raise ValueError("Processed image count does not match real-image spans")
        # Keep offsets request-local: native features/grid may be cached.
        # Compact CPU views below while preserving native hashes and CUDA IPC.
        items = []
        for item, span in zip(native.mm_items, spans, strict=True):
            request_item = copy(item)
            request_item.offsets = [tuple(span)]
            request_item.model_specific_data = dict(item.model_specific_data)
            items.append(request_item)
        items = compact_mm_item_storage(items)
        rope = self._compute_image_only_mrope_positions_from_offsets(
            input_len=len(input_text),
            mm_items=items,
            dtype=torch.long,
            device=torch.device("cpu"),
        )
        if rope is None:
            raise ValueError("Real-image spans do not match processed image grids")
        positions, delta = rope
        result = copy(native)
        result.input_ids = list(input_text)
        result.mm_items = items
        result.padded_input_ids = MultimodalProcessorOutput.build_padded_input_ids(
            input_text, items
        )
        result.mrope_positions = positions.squeeze(1)
        result.mrope_position_delta = delta
        return result
