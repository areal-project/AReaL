# SPDX-License-Identifier: Apache-2.0

"""CPU preprocessing helpers for Qwen images."""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Hashable, Mapping, Sequence
from copy import copy
from threading import Lock
from typing import TYPE_CHECKING, Any, Generic, TypeVar

import torch

from areal.infra.processor_cache import ProcessorCallCache

if TYPE_CHECKING:
    from transformers.processing_utils import ProcessorMixin


_CACHE_BYTES = 128 * 1024 * 1024
_FEATURE_KEYS = ("pixel_values", "image_grid_thw")
ImageFeatures = tuple[torch.Tensor, torch.Tensor]
T = TypeVar("T")


def with_qwen_cpu_token_validation(processor: ProcessorMixin) -> ProcessorMixin:
    """Keep HF's token count check without iterating over scalar tensors."""
    if not callable(getattr(processor, "_check_special_mm_tokens", None)):
        return processor

    processor = copy(processor)
    check = processor._check_special_mm_tokens

    def check_token_counts(text, text_inputs, modalities):
        ids = text_inputs.get("input_ids")
        if (
            isinstance(ids, torch.Tensor)
            and ids.device.type == "cpu"
            and ids.dtype == torch.long
            and ids.ndim == 2
        ):
            # HF uses list(row).count(...). Convert once and keep its original
            # validation and error for missing or truncated media tokens.
            text_inputs = {**text_inputs, "input_ids": ids.tolist()}
        return check(text, text_inputs, modalities)

    processor._check_special_mm_tokens = check_token_counts
    return processor


class ImageCache(Generic[T]):
    """Thread-safe, byte-bounded cache for CPU images or image features."""

    def __init__(self, max_bytes: int = _CACHE_BYTES) -> None:
        self._max_bytes = max_bytes
        self._bytes = 0
        self._entries: OrderedDict[Hashable, tuple[T, int]] = OrderedDict()
        self._lock = Lock()

    def lookup(self, keys: list[Hashable]) -> dict[Hashable, T]:
        with self._lock:
            found = {}
            for key in keys:
                if key in self._entries:
                    found[key] = self._entries[key][0]
                    self._entries.move_to_end(key)
            return found

    def store(self, key: Hashable, value: T, size: int) -> None:
        if size > self._max_bytes:
            return

        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return
            while self._bytes + size > self._max_bytes:
                _, (_, evicted_bytes) = self._entries.popitem(last=False)
                self._bytes -= evicted_bytes
            self._entries[key] = (value, size)
            self._bytes += size


class _ImageFeatureCache(ImageCache[ImageFeatures]):
    def store_features(self, key: Hashable, features: ImageFeatures) -> None:
        # Split rows may retain a much larger backing batch. Own the stored
        # bytes and keep caller mutation away from future cache hits.
        size = sum(tensor.numel() * tensor.element_size() for tensor in features)
        self.store(key, (features[0].clone(), features[1].clone()), size)


def _split_image_features(
    batch: Mapping[str, Any], image_count: int
) -> list[ImageFeatures] | None:
    if batch.keys() != set(_FEATURE_KEYS):
        return None
    pixels, grid = (batch[key] for key in _FEATURE_KEYS)
    if (
        not torch.is_tensor(pixels)
        or not torch.is_tensor(grid)
        or pixels.device.type != "cpu"
        or grid.device.type != "cpu"
        or pixels.ndim != 2
        or grid.shape != (image_count, 3)
    ):
        return None
    patch_counts = grid.prod(dim=1).tolist()
    if any(count <= 0 for count in patch_counts) or sum(patch_counts) != len(pixels):
        return None
    return list(zip(pixels.split(patch_counts), grid.split(1), strict=True))


class _CachedImageProcessor:
    def __init__(
        self,
        processor: Any,
        keys: Sequence[Hashable],
        cache: _ImageFeatureCache,
        *,
        return_cpu_features: bool = False,
    ):
        self._processor = processor
        self._keys = keys
        self._cache = cache
        self._return_cpu_features = return_cpu_features

    def __getattr__(self, name: str) -> Any:
        return getattr(self._processor, name)

    @property
    def __class__(self) -> type:
        # Keep the device policy of the underlying image processor.
        return type(self._processor)

    def __call__(self, images: list[Any], **kwargs: Any) -> Mapping[str, Any]:
        if len(images) != len(self._keys):
            return self._processor(images, **kwargs)
        params = ProcessorCallCache.make_key(id(self._processor), kwargs)
        keys: list[Hashable] = [(params, key) for key in self._keys]
        features = self._cache.lookup(keys)
        missing = {
            key: image
            for key, image in zip(keys, images, strict=True)
            if key not in features
        }
        if missing:
            batch = self._processor(list(missing.values()), **kwargs)
            if (
                self._return_cpu_features
                and batch.keys() == set(_FEATURE_KEYS)
                and all(torch.is_tensor(tensor) for tensor in batch.values())
            ):
                batch = {name: tensor.cpu() for name, tensor in batch.items()}
            split = _split_image_features(batch, len(missing))
            if split is None:
                if len(missing) == len(images):
                    return batch
                return self._processor(images, **kwargs)
            for key, item in zip(missing, split, strict=True):
                features[key] = item
                self._cache.store_features(key, item)
            if len(missing) == len(images):
                return batch
        return {
            name: torch.cat([features[key][index] for key in keys])
            for index, name in enumerate(_FEATURE_KEYS)
        }


def with_cached_qwen_image_processor(
    processor: ProcessorMixin,
    image_keys: Sequence[Hashable],
    cache: _ImageFeatureCache,
    *,
    return_cpu_features: bool = False,
) -> ProcessorMixin:
    """Use a request-local processor carrying the ordered image cache keys."""
    import transformers

    if type(processor) is not getattr(transformers, "Qwen3VLProcessor", None):
        return processor
    image_processor = processor.image_processor
    if not (
        type(image_processor)
        is getattr(transformers, "Qwen2VLImageProcessorFast", None)
        or (
            type(image_processor)
            is getattr(transformers, "Qwen2VLImageProcessor", None)
            and getattr(image_processor, "backend", None) == "torchvision"
        )
    ):
        return processor

    processor = copy(processor)
    processor.image_processor = _CachedImageProcessor(
        image_processor, image_keys, cache, return_cpu_features=return_cpu_features
    )
    return processor


def with_qwen_image_feature_cache(
    processor: ProcessorMixin,
    image_keys: list[str] | None,
    group_cache: ProcessorCallCache | None,
) -> ProcessorMixin:
    """Wrap the verified Qwen fast image path for an explicitly enabled group."""
    if (
        not image_keys
        or group_cache is None
        or os.getenv("AREAL_VLM_CACHE_IMAGE_FEATURES", "false").strip().lower()
        not in ("true", "1", "yes", "on")
    ):
        return processor
    cache = group_cache.get_or_compute(
        "openai_qwen_image_feature_cache", _ImageFeatureCache
    )
    return with_cached_qwen_image_processor(processor, image_keys, cache)
