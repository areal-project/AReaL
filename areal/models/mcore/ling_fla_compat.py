# SPDX-License-Identifier: Apache-2.0
"""Scoped compatibility with FLA 0.4.2 and its Triton autotuners."""

import ast
import copy
import inspect
import textwrap
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import import_module
from threading import Lock
from typing import Any

import torch

KernelUpdate = tuple[Any, str, Any]


# FLA resolves kernels by module globals, including on autograd threads.
# Never wait across a distributed schedule: ranks could acquire locks in
# different orders. Unpatched workers can still run concurrently.
_kernel_lock = Lock()
_readers = 0
_patched = False


@contextmanager
def _kernel_scope(*, patch: bool) -> Iterator[None]:
    global _readers, _patched
    with _kernel_lock:
        if _patched or (patch and _readers):
            raise RuntimeError(
                "Concurrent Ling schedules cannot share patched FLA kernels"
            )
        if patch:
            _patched = True
        else:
            _readers += 1
    try:
        yield
    finally:
        with _kernel_lock:
            if patch:
                _patched = False
            else:
                _readers -= 1


def _unused_nb(kernel: Any) -> bool:
    """Only canonicalize the unused constexpr in the old FLA tiled kernels."""
    if getattr(kernel, "keys", None) != ["D", "NB"]:
        return False
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(kernel.base_fn)))
    except (OSError, TypeError, SyntaxError, AttributeError):
        return False
    fn = tree.body[0]
    if not isinstance(fn, ast.FunctionDef):
        return False
    return any(
        arg.arg == "NB"
        and arg.annotation
        and ast.unparse(arg.annotation) == "tl.constexpr"
        for arg in fn.args.args
    ) and not any(
        isinstance(node, ast.Name) and node.id == "NB"
        for stmt in fn.body
        for node in ast.walk(stmt)
    )


class _SingleBucket:
    """FLA #1795 for 0.4.2. Preserve T, grid, masks and the full candidate set."""

    def __init__(self, kernel: Any):
        self.kernel = kernel

    def __getitem__(self, grid: Any) -> Any:
        launch = self.kernel[grid]

        def run(*args: Any, **kwargs: Any) -> Any:
            if "NB" in kwargs:
                kwargs["NB"] = 1
            return launch(*args, **kwargs)

        return run


def _l2norm_updates(module: Any) -> list[KernelUpdate]:
    names = ("l2norm_fwd_kernel", "l2norm_bwd_kernel")
    kernels = [getattr(module, n) for n in names]
    if all(
        isinstance(k, _SingleBucket) or getattr(k, "keys", None) == ["D"]
        for k in kernels
    ):
        return []
    if not all(_unused_nb(k) for k in kernels):
        raise RuntimeError(
            "Unrecognized FLA L2Norm kernels. Disable AREAL_LING_L2NORM_REUSE"
        )
    return [
        (module, name, _SingleBucket(kernel))
        for name, kernel in zip(names, kernels, strict=True)
    ]


class _PackedSearch:
    """Keep separate tuners so FLA's short tuning key cannot leak to other shapes."""

    def __init__(self, kernel: Any, tiles: set[tuple[int, int, int]]):
        self.original = kernel
        self.packed = copy.copy(kernel)
        tuner = copy.copy(kernel.fn)
        if tuner.keys != ["BT", "TRANSPOSE_STATE"]:
            raise RuntimeError("Unsupported FLA tuning key")
        # Local head count changes the launch grid. Keep tuning decisions
        # separate for TP4 and TP8 without changing FLA's original tuner.
        tuner.keys = [*tuner.keys, "H"]
        tuner.configs = [
            c
            for c in tuner.configs
            if (c.kwargs["BK"], c.kwargs["BV"], c.num_warps) in tiles
        ]
        if len(tuner.configs) != len(tiles) * 3:
            raise RuntimeError("Unexpected FLA search space for packed Ling")
        tuner.cache = {}
        self.packed.fn = tuner

    def __getitem__(self, grid: Any) -> Any:
        def run(*args: Any, **kw: Any) -> Any:
            if (
                kw.get("H") in (8, 16)
                and kw.get("K") == kw.get("V") == 128
                and kw.get("BT") == 64
                and kw.get("TRANSPOSE_STATE") is False
                and kw.get("cu_seqlens") is not None
                and kw["q"].dtype == kw["v"].dtype == torch.bfloat16
            ):
                return self.packed[grid](*args, **kw)
            return self.original[grid](*args, **kw)

        return run


def _kda_updates() -> list[KernelUpdate]:
    # FLA #1109 excludes BK=32 with four or more warps on SM10x.
    # Retain two tiles per direction and let Triton choose the stage count.
    targets = (
        ("fla.ops.gla.chunk", "chunk_gla_fwd_kernel_o", {(32, 128, 2), (64, 128, 2)}),
        (
            "fla.ops.kda.chunk_bwd",
            "chunk_kda_bwd_kernel_wy_dqkg_fused",
            {(32, 64, 2), (64, 64, 4)},
        ),
    )
    updates = []
    for path, name, tiles in targets:
        module = import_module(path)
        kernel = getattr(module, name)
        if not isinstance(kernel, _PackedSearch):
            updates.append((module, name, _PackedSearch(kernel, tiles)))
    return updates


@_kernel_scope(patch=False)
def kernel_updates(
    *, reuse: bool, prune: bool, device: torch.device
) -> list[KernelUpdate]:
    """Build once per worker so the restricted tuners retain their caches."""
    if not (reuse or prune):
        return []
    import fla

    updates = []
    if reuse:
        from areal.models.mcore.kda_attention import fla_l2norm_module

        updates.extend(_l2norm_updates(fla_l2norm_module()))
    if prune:
        if fla.__version__ != "0.4.2" or torch.cuda.get_device_capability(device) != (
            10,
            3,
        ):
            raise ValueError("AREAL_LING_KDA_PRUNE needs FLA 0.4.2 and a supported GPU")
        updates.extend(_kda_updates())
    return updates


@contextmanager
def use_kernels(updates: list[KernelUpdate]) -> Iterator[None]:
    """Install only for the worker's synchronous forward/backward schedule."""
    with _kernel_scope(patch=bool(updates)):
        saved = []
        try:
            for module, name, kernel in updates:
                saved.append((module, name, getattr(module, name)))
                setattr(module, name, kernel)
            yield
        finally:
            for module, name, kernel in reversed(saved):
                setattr(module, name, kernel)
