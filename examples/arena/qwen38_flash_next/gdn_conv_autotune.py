# SPDX-License-Identifier: Apache-2.0
"""Reuse FLA causal-convolution tuning results across nearby long batches.

Some FLA releases specialize both GDN convolutions on ceil(B*T / 1024).
Packed RL batches routinely miss this cache despite very similar lengths.
Keep the short buckets and use 8192-token buckets above 32768 tokens.
Only the actor's two launch sites change. Sequence lengths, grids, chunk
indices and the kernel implementation stay intact.
"""

from __future__ import annotations

import ast
import inspect
from types import ModuleType
from typing import Any

_NAMES = ("causal_conv1d_fwd_kernel", "causal_conv1d_bwd_kernel")


def _tuning_only(source: str) -> bool:
    """Require both kernels to declare NB but never read it in computation."""
    functions = {
        node.name: node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
    }
    for name in _NAMES:
        fn = functions.get(name)
        if fn is None or not any(
            arg.arg == "NB"
            and arg.annotation
            and ast.unparse(arg.annotation) == "tl.constexpr"
            for arg in fn.args.args
        ):
            return False
        if any(isinstance(node, ast.Name) and node.id == "NB" for node in ast.walk(fn)):
            return False
        # Also reject references via metadata (e.g. a heuristic reading
        # args["NB"]). The only allowed string occurrence is the tuning key.
        keys = [
            kw.value
            for dec in fn.decorator_list
            if isinstance(dec, ast.Call)
            for kw in dec.keywords
            if kw.arg == "key"
        ]
        if len(keys) != 1 or ast.unparse(keys[0]) != "['D', 'W', 'NB']":
            return False
        if (
            sum(isinstance(n, ast.Constant) and n.value == "NB" for n in ast.walk(fn))
            != 1
        ):
            return False
    return True


class _BucketedKernel:
    def __init__(self, kernel: Any) -> None:
        self.kernel = kernel

    def __getitem__(self, grid: Any) -> Any:
        launch = self.kernel[grid]

        def run(*args: Any, **kwargs: Any) -> Any:
            b, t, nb = kwargs.get("B"), kwargs.get("T"), kwargs.get("NB")
            if (
                type(nb) is int
                and nb > 32
                and type(b) is int
                and type(t) is int
                and nb == (b * t + 1023) // 1024
            ):
                kwargs["NB"] = 32 + (nb - 32 + 7) // 8
            return launch(*args, **kwargs)

        return run


def _install(ops: ModuleType, kernels: ModuleType) -> bool:
    # Do not replace a third-party wrapper or patch just one direction.
    if any(
        not hasattr(kernels, name)
        or getattr(ops, name, None) is not getattr(kernels, name)
        for name in _NAMES
    ):
        return False
    try:
        if not _tuning_only(inspect.getsource(kernels)):
            return False
    except (OSError, TypeError, SyntaxError):
        return False
    for name in _NAMES:
        setattr(ops, name, _BucketedKernel(getattr(kernels, name)))
    return True


def install() -> None:
    """Leave newer FLA implementations without a length tuning key alone."""
    try:
        from fla.modules.conv.triton import kernels, ops
    except ImportError:
        return

    if _install(ops, kernels):
        from areal.utils import logging

        logging.getLogger("GDNConv").info(
            "Enabled long-sequence convolution tuning buckets"
        )
