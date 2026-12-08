# SPDX-License-Identifier: Apache-2.0
"""Preserve text-domain visual IDs using explicit real-image offsets."""

from dataclasses import is_dataclass, replace
from typing import Any

import torch
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor

try:
    from sglang.srt.managers.schedule_batch import MultimodalProcessorOutput
except ImportError:
    MultimodalProcessorOutput = None

from areal.engine.sglang_processors._tensor_storage import compact_mm_item_storage
from areal.engine.sglang_processors._token_counts import (
    resolve_qwen_vl_image_token_counts,
)
from areal.utils.sglang_image import IMAGE_SPANS_KEY, validate_image_spans


def _get_mm_field(output: Any, key: str) -> Any:
    if isinstance(output, dict):
        return output.get(key)
    return getattr(output, key)


def _has_mm_field(output: Any, key: str) -> bool:
    if isinstance(output, dict):
        return key in output
    return hasattr(output, key)


def _replace_mm_output(output: Any, **updates: Any) -> Any:
    if isinstance(output, dict):
        return {**output, **updates}
    if is_dataclass(output) and not isinstance(output, type):
        return replace(output, **updates)
    raise TypeError(
        f"Unsupported multimodal processor output type: {type(output).__name__}"
    )


def _build_padded_input_ids(
    output: Any, input_ids: list[int], items: list[Any]
) -> list[int]:
    if MultimodalProcessorOutput is not None and hasattr(
        MultimodalProcessorOutput, "build_padded_input_ids"
    ):
        return MultimodalProcessorOutput.build_padded_input_ids(input_ids, items)
    builder = getattr(type(output), "build_padded_input_ids", None)
    if callable(builder):
        return builder(input_ids, items)
    padded = list(input_ids)
    for item in items:
        pad_value = getattr(item, "pad_value", None)
        if pad_value is None:
            continue
        for start, end in getattr(item, "offsets", None) or ():
            padded[start : end + 1] = [pad_value] * (end - start + 1)
    return padded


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

    def resolve_image_token_counts(self, images):
        return resolve_qwen_vl_image_token_counts(self._processor, images)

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
            if native is None:
                return None
            native_items = _get_mm_field(native, "mm_items")
            if native_items is None:
                return native
            return _replace_mm_output(
                native, mm_items=compact_mm_item_storage(native_items)
            )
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
        native_items = _get_mm_field(native, "mm_items") or []
        if len(native_items) != len(spans) or any(
            not item.is_image() for item in native_items
        ):
            raise ValueError("Processed image count does not match real-image spans")
        # Keep offsets request-local: native features/grid may be cached.
        # Compact CPU views below while preserving native hashes and CUDA IPC.
        items = [
            replace(
                item,
                offsets=[tuple(span)],
                model_specific_data=dict(item.model_specific_data),
            )
            for item, span in zip(native_items, spans, strict=True)
        ]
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
        updates: dict[str, Any] = {
            "input_ids": list(input_text),
            "mm_items": items,
            "mrope_positions": positions.squeeze(1),
            "mrope_position_delta": delta,
        }
        if MultimodalProcessorOutput is not None or _has_mm_field(
            native, "padded_input_ids"
        ):
            updates["padded_input_ids"] = _build_padded_input_ids(
                native, input_text, items
            )
        return _replace_mm_output(native, **updates)
