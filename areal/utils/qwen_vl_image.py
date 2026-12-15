# SPDX-License-Identifier: Apache-2.0

"""Select native or legacy Qwen image preprocessing without changing wire images.

``AREAL_VLM_ALIGN_SGLANG`` defaults to true. Set it to false to use the
original HF image preprocessing in the OpenAI proxy. With alignment enabled,
``SGLANG_VLM_QWEN_LIMIT_PIXEL`` defaults to false, preserving native image bounds.
Set it to true to restore the legacy preliminary PIL resize and 16-fold
pixel-budget reduction. The HF processor still handles model sizing, and
original wire bytes are retained in both modes. Explicit SGLang pixel bounds
take precedence and use the server's single HF resize.
"""

from __future__ import annotations

import collections
import math
import os
from collections.abc import Callable, Mapping
from functools import lru_cache
from threading import Lock
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

from areal.infra.processor_cache import ProcessorCallCache

if TYPE_CHECKING:
    from collections.abc import Hashable, Sequence

    from PIL.Image import Image
    from transformers.processing_utils import ProcessorMixin


def sglang_image_alignment_enabled() -> bool:
    """Read the AReaL image-alignment switch without changing server settings."""
    value = os.environ.get("AREAL_VLM_ALIGN_SGLANG", "true").strip().lower()
    if value not in ("true", "false", "1", "0", "yes", "no", "y", "n"):
        raise ValueError(
            "Invalid AREAL_VLM_ALIGN_SGLANG boolean value; use true or false"
        )
    return value in ("true", "1", "yes", "y")


def qwen_image_processor_defaults(image_processor: Any) -> tuple[int, dict[str, Any]]:
    """Read the defaults HF fills in for omitted preprocessing arguments."""
    fields = getattr(
        getattr(image_processor, "valid_kwargs", None), "__annotations__", {}
    )
    return id(image_processor), {
        name: getattr(image_processor, name, None) for name in fields
    }


@lru_cache(maxsize=8)
def _processor_model_type(model_name_or_path: str) -> str | None:
    # Read raw config: Qwen4-Exp need not be registered with AutoConfig here.
    from transformers import PretrainedConfig

    config, _ = PretrainedConfig.get_config_dict(model_name_or_path)
    return config.get("model_type")


def _sglang_image_size(
    height: int, width: int, factor: int, min_pixels: int, max_pixels: int
) -> tuple[int, int]:
    """Match QwenVLImageProcessor.smart_resize_for_image in SGLang 0.5.18."""
    if min(height, width) <= 0 or max(height, width) / min(height, width) > 200:
        raise ValueError(
            "Qwen-VL images must have positive dimensions and aspect ratio <= 200"
        )
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        scale = math.sqrt(height * width / max_pixels)
        h = math.floor(height / scale / factor) * factor
        w = math.floor(width / scale / factor) * factor
    elif h * w < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * scale / factor) * factor
        w = math.ceil(width * scale / factor) * factor
    if min(h, w) <= 0:
        raise ValueError(
            "Qwen-VL pixel budget is too small for this image's aspect ratio"
        )
    return h, w


class _ImagePolicy(NamedTuple):
    factor: int
    min_pixels: int
    max_pixels: int
    compress_images: bool
    resample: Any


def normalize_qwen_image_config(
    image_processor: Any, image_config: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Resolve explicit pixel bounds without changing shared processor defaults."""
    config = dict(image_config or {})
    minimum = config.pop("min_pixels", None)
    maximum = config.pop("max_pixels", None)
    # Transformers 5.12 applies a resize override only when both bounds are
    # present, but its patch counter accepts them independently.
    if minimum is not None or maximum is not None:
        size = image_processor.size
        config["min_pixels"] = int(
            size["shortest_edge"] if minimum is None else minimum
        )
        config["max_pixels"] = int(size["longest_edge"] if maximum is None else maximum)
    return config


def _image_policy(
    processor: Any, pixel_bounds: Mapping[str, int | None] | None = None
) -> _ImagePolicy | None:
    if not any(cls.__name__ == "Qwen3VLProcessor" for cls in type(processor).__mro__):
        return None
    model_path = getattr(getattr(processor, "tokenizer", None), "name_or_path", None)
    if not isinstance(model_path, (str, os.PathLike)) or not model_path:
        return None
    if _processor_model_type(os.fspath(model_path)) not in (
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen3_5",
        "qwen3_5_moe",
    ):
        return None

    image_processor = processor.image_processor
    factor = int(image_processor.patch_size) * int(image_processor.merge_size)
    bounds = normalize_qwen_image_config(image_processor, pixel_bounds)
    min_pixels = int(bounds.get("min_pixels", image_processor.size["shortest_edge"]))
    max_pixels = int(bounds.get("max_pixels", image_processor.size["longest_edge"]))
    limit_pixels = (
        os.environ.get("SGLANG_VLM_QWEN_LIMIT_PIXEL", "false").strip().lower()
    )
    if limit_pixels not in ("true", "false", "1", "0", "yes", "no", "y", "n"):
        raise ValueError("Invalid SGLANG_VLM_QWEN_LIMIT_PIXEL boolean value")
    compress_images = limit_pixels in ("true", "1", "yes", "y")
    resample = None
    if "min_pixels" in bounds:
        # SGLang 0.5.20 applies image_config directly to the HF processor.
        # A preliminary PIL pass changes interpolated pixels and can even
        # round very narrow images to a different patch grid.
        compress_images = False
    elif compress_images:
        from PIL import Image as PILImage

        if max_pixels >= (32 * factor) ** 2:
            max_pixels //= 16
        resample = getattr(PILImage, os.environ.get("SGLANG_RESIZE_RESAMPLE", ""), None)
    if factor <= 0 or not 0 < min_pixels <= max_pixels:
        raise ValueError("Invalid Qwen-VL image factor or pixel bounds")

    return _ImagePolicy(factor, min_pixels, max_pixels, compress_images, resample)


def sglang_qwen_image_kwargs(
    processor: Any, *, pixel_bounds: Mapping[str, int | None] | None = None
) -> dict[str, Any] | None:
    """Use proxy CPU HF processing with the selected image pixel bounds.

    Enabling the legacy switch restores the training-side reduction without
    mutating the shared processor or changing the inference server. Select
    the policy to match the server. Callers also use this independently of
    AREAL_VLM_ALIGN_SGLANG to recognize models requiring real-image metadata.
    """
    policy = _image_policy(processor, pixel_bounds)
    if policy is None:
        return None
    return {
        "device": "cpu",
        "size": {
            "shortest_edge": policy.min_pixels,
            "longest_edge": policy.max_pixels,
        },
    }


def prepare_sglang_qwen_images(
    processor: Any,
    images: list[Image | Callable[[], Image]],
    *,
    cache: ProcessorCallCache | None = None,
    image_keys: list[str] | None = None,
    pixel_bounds: Mapping[str, int | None] | None = None,
) -> tuple[list[Image], list[str]] | None:
    """Prepare native or legacy-resized images while retaining wire bytes.

    Explicit pixel_bounds leave all resizing to HF. Without them, the
    default also retains image dimensions until HF preprocessing.
    SGLANG_VLM_QWEN_LIMIT_PIXEL=true restores the old training-side PIL resize
    and pixel-budget reduction; SGLANG_RESIZE_RESAMPLE selects its PIL filter.

    Return RGB training images and an unchanged copy of image_keys for
    inference transport. No image is encoded again. With no image_keys the
    second return value is empty, since the original wire bytes are unavailable.
    Callable inputs are decoded only on cache misses and closed after preprocessing.
    Qwen4-Exp and unknown processor/model families keep their own policy.
    """
    policy = _image_policy(processor, pixel_bounds)
    if policy is None:
        return None
    factor, min_pixels, max_pixels, compress_images, resample = policy
    if image_keys is not None and len(image_keys) != len(images):
        raise ValueError("Image cache keys must match the input images")
    prepared = []
    for index, image in enumerate(images):

        def prepare(image=image):
            owned = callable(image)
            decoded = image() if owned else image
            try:
                prepared_image = decoded.convert("RGB")
                if compress_images:
                    height, width = _sglang_image_size(
                        decoded.height, decoded.width, factor, min_pixels, max_pixels
                    )
                    prepared_image = prepared_image.resize(
                        (width, height), resample=resample
                    )
                return prepared_image
            finally:
                if owned:
                    decoded.close()

        if cache is not None and image_keys is not None:
            # Reuse decoded historical images when text or appended images
            # change. The original JPEG/PNG transport remains unchanged.
            key = cache.make_key(
                "sglang_qwen_image_compression",
                id(processor),
                factor,
                min_pixels,
                max_pixels,
                compress_images,
                resample,
                image_keys[index],
            )
            prepared_image = cache.get_or_compute(key, prepare)
            # Processors may mutate PIL inputs. Never expose the cached image.
            prepared_image = prepared_image.copy()
        else:
            prepared_image = prepare()
        prepared.append(prepared_image)
    return prepared, list(image_keys) if image_keys is not None else []


_CACHE_BYTES = 128 * 1024 * 1024
_FEATURE_KEYS = ("pixel_values", "image_grid_thw")
ImageFeatures = tuple[torch.Tensor, torch.Tensor]


class _ImageFeatureCache:
    """One byte-bounded LRU per rollout group, shared by proxy threads."""

    def __init__(self) -> None:
        self._bytes = 0
        self._entries: collections.OrderedDict[Hashable, tuple[ImageFeatures, int]] = (
            collections.OrderedDict()
        )
        self._lock = Lock()

    def lookup(self, keys: list[Hashable]) -> dict[Hashable, ImageFeatures]:
        with self._lock:
            found = {}
            for key in keys:
                if key in self._entries:
                    found[key] = self._entries[key][0]
                    self._entries.move_to_end(key)
            return found

    def store(self, key: Hashable, features: ImageFeatures) -> None:
        size = sum(t.numel() * t.element_size() for t in features)
        if size > _CACHE_BYTES:
            return

        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return
            while self._bytes + size > _CACHE_BYTES:
                _, (_, evicted_bytes) = self._entries.popitem(last=False)
                self._bytes -= evicted_bytes
            # Own the slices so they cannot retain the batch or alias caller data.
            self._entries[key] = ((features[0].clone(), features[1].clone()), size)
            self._bytes += size


class _CachedImageProcessor:
    def __init__(
        self,
        processor: Any,
        keys: Sequence[Hashable],
        cache: _ImageFeatureCache,
    ):
        self._processor = processor
        self._keys = keys
        self._cache = cache

    def __getattr__(self, name: str) -> Any:
        return getattr(self._processor, name)

    @staticmethod
    def _split_image_features(
        batch: collections.abc.Mapping[str, Any], image_count: int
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
        if any(count <= 0 for count in patch_counts) or sum(patch_counts) != len(
            pixels
        ):
            return None
        return list(zip(pixels.split(patch_counts), grid.split(1), strict=True))

    def __call__(
        self, images: list[Any], **kwargs: Any
    ) -> collections.abc.Mapping[str, Any]:
        if len(images) != len(self._keys):
            return self._processor(images, **kwargs)
        params = ProcessorCallCache.make_key(
            qwen_image_processor_defaults(self._processor),
            os.environ.get("SGLANG_VLM_QWEN_LIMIT_PIXEL", "false"),
            os.environ.get("SGLANG_RESIZE_RESAMPLE", ""),
            kwargs,
        )
        # The same wire image and HF pixel bounds can arrive either at native
        # size or already resized by the legacy PIL pass.
        keys: list[Hashable] = [
            (params, key, image.size)
            for key, image in zip(self._keys, images, strict=True)
        ]
        features = self._cache.lookup(keys)
        missing = {
            key: image
            for key, image in zip(keys, images, strict=True)
            if key not in features
        }
        if missing:
            batch = self._processor(list(missing.values()), **kwargs)
            split = self._split_image_features(batch, len(missing))
            if split is None:
                if len(missing) == len(images):
                    return batch
                return self._processor(images, **kwargs)
            for key, item in zip(missing, split, strict=True):
                features[key] = item
                self._cache.store(key, item)
            if len(missing) == len(images):
                return batch
        return {
            name: torch.cat([features[key][index] for key in keys])
            for index, name in enumerate(_FEATURE_KEYS)
        }


def with_qwen_image_feature_cache(
    processor: ProcessorMixin,
    image_keys: Sequence[str],
    group_cache: ProcessorCallCache | None,
) -> ProcessorMixin:
    """Cache aligned Qwen image features on a request-local processor copy."""
    if not image_keys or group_cache is None:
        return processor

    from copy import copy

    import transformers

    if type(processor) is not getattr(transformers, "Qwen3VLProcessor", None):
        return processor
    image_processor = processor.image_processor
    if type(image_processor) is getattr(transformers, "Qwen2VLImageProcessor", None):
        if getattr(image_processor, "backend", None) != "torchvision":
            return processor
    elif type(image_processor) is not getattr(
        transformers, "Qwen2VLImageProcessorFast", None
    ):
        return processor

    cache = group_cache.get_or_compute(
        "openai_qwen_image_feature_cache", _ImageFeatureCache
    )
    processor = copy(processor)
    processor.image_processor = _CachedImageProcessor(
        image_processor, image_keys, cache
    )
    return processor
