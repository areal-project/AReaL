# SPDX-License-Identifier: Apache-2.0
"""Image visual-token count compatibility for remote-code Qwen-VL processors."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch


def resolve_qwen_vl_image_token_counts(
    processor: Any, images: Sequence[Any]
) -> list[int]:
    """Compute per-image visual token counts without re-tokenizing text.

    Prefers the transformers in-tree ``_get_num_multimodal_tokens(image_sizes=...)``
    hook when available. For remote-code processors that omit it (such as
    ``Qwen4VLProcessor``), falls back to
    ``image_processor.get_number_of_image_patches(h, w, {}) // merge_size**2``,
    matching ``Qwen4VLProcessor.replace_image_token`` so SGLang's
    ``SGLANG_MM_AVOID_RETOKENIZE`` path preserves caller ``input_ids`` verbatim.
    """
    image_sizes = [
        (
            tuple(int(dim) for dim in image.shape[-2:])
            if isinstance(image, torch.Tensor)
            else (int(image.height), int(image.width))
        )
        for image in images
    ]

    get_num_mm_tokens = getattr(processor, "_get_num_multimodal_tokens", None)
    if callable(get_num_mm_tokens):
        num_image_tokens = get_num_mm_tokens(image_sizes=image_sizes).num_image_tokens
        return [int(count) for count in num_image_tokens]

    image_processor = getattr(processor, "image_processor", None)
    get_num_patches = getattr(image_processor, "get_number_of_image_patches", None)
    if callable(get_num_patches):
        merge_size = int(getattr(image_processor, "merge_size", 1))
        merge_area = merge_size**2
        return [
            int(get_num_patches(height, width, {}) // merge_area)
            for height, width in image_sizes
        ]

    raise AttributeError(
        f"{type(processor).__name__!r} object has no attribute "
        "'_get_num_multimodal_tokens' and its image_processor does not expose "
        "'get_number_of_image_patches'"
    )


def install_qwen_vl_image_token_count_compat() -> bool:
    """Install Qwen4 image token count fallback on SGLang's QwenVLImageProcessor."""
    try:
        from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor
    except ImportError:
        return False

    original = getattr(QwenVLImageProcessor, "resolve_image_token_counts", None)
    if not callable(original):
        return False
    if getattr(original, "_areal_qwen4_token_count_compat", False):
        return True

    def _resolve_image_token_counts(self: Any, images: Sequence[Any]) -> list[int]:
        if callable(getattr(self._processor, "_get_num_multimodal_tokens", None)):
            return original(self, images)
        return resolve_qwen_vl_image_token_counts(self._processor, images)

    _resolve_image_token_counts._areal_qwen4_token_count_compat = True  # type: ignore[attr-defined]
    QwenVLImageProcessor.resolve_image_token_counts = _resolve_image_token_counts
    return True
