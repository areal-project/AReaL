# SPDX-License-Identifier: Apache-2.0
"""Shared batching and auditable plugin resolution for recipes and operators."""

import importlib
import inspect
from collections.abc import Callable, Iterable, Iterator
from itertools import islice
from pathlib import Path
from typing import Any, TypeVar

from .snapshot import file_digest

T = TypeVar("T")


def resolve_function(spec: str) -> tuple[Callable[..., Any], str]:
    module_name, separator, name = spec.partition(":")
    if not separator or not module_name or not name or ":" in name:
        raise ValueError(f"Expected module:callable, got {spec!r}")
    factory = getattr(importlib.import_module(module_name), name)
    source = inspect.getsourcefile(factory)
    if source is None:
        raise ValueError(f"Factory needs an auditable Python source file: {spec}")
    if not callable(factory):
        raise ValueError(f"Expected module:callable, got {spec!r}")
    return factory, file_digest(Path(source))


def batches(values: Iterable[T], size: int) -> Iterator[list[T]]:
    iterator = iter(values)
    while chunk := list(islice(iterator, size)):
        yield chunk
