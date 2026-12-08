# SPDX-License-Identifier: Apache-2.0
"""Avoid serializing a whole image batch for each split CPU tensor view."""

import copy
from dataclasses import is_dataclass, replace
from typing import Any

import torch


def clone_with_updates(obj: Any, **updates: Any) -> Any:
    """Return a shallow copy of ``obj`` with updated fields.

    Supports dicts, dataclasses, NamedTuples, Pydantic models, plain/slotted
    classes, and frozen msgspec/attrs structs across SGLang versions.
    """
    if isinstance(obj, dict):
        return {**obj, **updates}
    if is_dataclass(obj) and not isinstance(obj, type):
        return replace(obj, **updates)
    replace_method = getattr(obj, "_replace", None)
    if callable(replace_method):
        return replace_method(**updates)
    model_copy = getattr(obj, "model_copy", None)
    if callable(model_copy):
        return model_copy(update=updates)
    try:
        copied = copy.copy(obj)
        for key, value in updates.items():
            setattr(copied, key, value)
        return copied
    except (AttributeError, TypeError):
        pass
    try:
        import msgspec

        if isinstance(obj, msgspec.Struct):
            return msgspec.structs.replace(obj, **updates)
    except ImportError:
        pass
    try:
        import attr

        if attr.has(type(obj)):
            return attr.evolve(obj, **updates)
    except ImportError:
        pass
    raise TypeError(
        f"Unsupported multimodal processor object type: {type(obj).__name__}"
    )


def _compact_cpu_storage(value: Any, memo: dict[int, Any]) -> Any:
    identity = id(value)
    if identity in memo:
        return memo[identity]
    if isinstance(value, torch.Tensor):
        result = value
        if (
            value.device.type == "cpu"
            and value.layout == torch.strided
            and value.untyped_storage().nbytes() > value.numel() * value.element_size()
        ):
            result = value.clone()
    elif isinstance(value, dict):
        result = {key: _compact_cpu_storage(item, memo) for key, item in value.items()}
    elif isinstance(value, list):
        result = [_compact_cpu_storage(item, memo) for item in value]
    elif isinstance(value, tuple):
        result = tuple(_compact_cpu_storage(item, memo) for item in value)
    else:
        result = value
    memo[identity] = result
    return result


def _compact_mm_item(item: Any, memo: dict[int, Any]) -> Any:
    updates = {
        field: _compact_cpu_storage(getattr(item, field), memo)
        for field in ("feature", "precomputed_embeddings", "model_specific_data")
        if hasattr(item, field)
    }
    if not updates:
        return item
    return clone_with_updates(item, **updates)


def compact_mm_item_storage(items: list[Any]) -> list[Any]:
    """Copy per-request metadata and compact CPU views without mutating cached items.

    Native preprocessing splits a batch into per-image views. Pickle serializes
    each view's entire backing storage, so N images can transmit N copies of the
    batch. Compact only those CPU views; retain tensor values, hashes, pad IDs,
    already compact tensors, and native CUDA/IPC objects.
    """
    memo: dict[int, Any] = {}
    return [_compact_mm_item(item, memo) for item in items]
