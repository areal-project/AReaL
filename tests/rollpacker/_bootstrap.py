# SPDX-License-Identifier: Apache-2.0
"""Offline import bootstrap for RollPacker unit tests.

The RollPacker scheduling core is pure Python (stdlib + torch for the workflow
tensor combination), so these tests must run without GPU, Ray, NPU, uvloop,
omegaconf, hydra or numba installed.  When the real AReaL package imports
cleanly (normal CI / training environment) we use it untouched.  Otherwise we
install lightweight stub modules only for the missing optional dependencies so
``areal.rollpacker`` and ``areal.api.cli_args`` can be imported.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

_BOOTSTRAPPED = False


def _have(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def _module(name: str, **attrs) -> types.ModuleType:
    mod = sys.modules.get(name)
    if mod is None:
        mod = types.ModuleType(name)
        sys.modules[name] = mod
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


def _stub_areal_tree() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    areal_dir = repo_root / "areal"

    pkg = _module("areal")
    pkg.__path__ = [str(areal_dir)]
    pkg.__package__ = "areal"

    if not _have("uvloop"):
        import asyncio as _asyncio

        _module(
            "uvloop",
            install=lambda: None,
            new_event_loop=_asyncio.new_event_loop,
        )

    if not _have("omegaconf"):

        class _OmegaConf:
            @staticmethod
            def structured(value):
                return value

            @staticmethod
            def to_object(value):
                return value

            @staticmethod
            def to_container(value, **_kwargs):
                return value

            @staticmethod
            def merge(*values, **_kwargs):
                return values[-1] if values else None

            @staticmethod
            def create(value=None):
                return value if value is not None else {}

            @staticmethod
            def load(_value):
                return {}

        _module(
            "omegaconf",
            MISSING="???",
            DictConfig=dict,
            ListConfig=list,
            OmegaConf=_OmegaConf,
        )

    if not _have("hydra"):
        _module("hydra", compose=lambda **_k: None, initialize=lambda **_k: None)
        _module("hydra.core")
        _module("hydra.core.global_hydra", GlobalHydra=object)

    if not _have("ray"):
        ray = _module(
            "ray",
            init=lambda *_a, **_k: None,
            remote=lambda *_a, **_k: lambda fn: fn,
            put=lambda value: value,
            get=lambda value: value,
            is_initialized=lambda: False,
        )
        ray.util = _module("ray.util", placement_group=lambda *_a, **_k: None)
        _module(
            "ray.util.scheduling_strategies",
            NodeAffinitySchedulingStrategy=type(
                "NodeAffinitySchedulingStrategy", (), {}
            ),
            PlacementGroupSchedulingStrategy=type(
                "PlacementGroupSchedulingStrategy", (), {}
            ),
            NodeLabelSchedulingStrategy=type("NodeLabelSchedulingStrategy", (), {}),
            JSONMode=type("JSONMode", (), {}),
        )

    if not _have("aiofiles"):
        _module("aiofiles", __path__=[])
        _module("aiofiles.os")

    if not _have("torchdata"):
        _module("torchdata")
        _module(
            "torchdata.stateful_dataloader",
            StatefulDataLoader=type("StatefulDataLoader", (), {}),
        )

    if not _have("colorlog"):
        import logging as _logging

        class _ColoredRecord:
            def __init__(self, record, escapes):
                self._record = record
                self._escapes = escapes

            def __getattr__(self, name):
                if name in self._escapes:
                    return self._escapes[name]
                return getattr(self._record, name)

        class _ColoredFormatter(_logging.Formatter):
            def __init__(self, *args, log_colors=None, **kwargs):
                self.log_colors = log_colors or {}
                super().__init__(*args, **kwargs)

            def _escape_code_map(self, levelname):
                return {
                    "log_color": "",
                    "reset": "",
                    "bold_red": "",
                    "red": "",
                    "green": "",
                    "yellow": "",
                    "blue": "",
                    "purple": "",
                    "cyan": "",
                    "white": "",
                }

            def _append_reset(self, message, escapes):
                return message

        _module("colorlog", ColoredFormatter=_ColoredFormatter)
        _module("colorlog.escape_codes", parse_colors=lambda _color: "")
        _module("colorlog.formatter", ColoredRecord=_ColoredRecord)

    if not _have("tenacity"):

        def _retry(*args, **kwargs):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]

            def decorator(fn):
                return fn

            return decorator

        _module(
            "tenacity",
            retry=_retry,
            retry_if_exception_type=lambda *_a, **_k: None,
            retry_if_exception=lambda *_a, **_k: None,
            stop_after_attempt=lambda *_a, **_k: None,
            stop_never=lambda *_a, **_k: None,
            wait_exponential=lambda *_a, **_k: None,
            RetryCallState=object,
        )

    if not _have("numba"):

        def _njit(*args, **kwargs):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]
            return lambda fn: fn

        _module("numba", njit=_njit, prange=range)

    # Stub the heavy areal.engine.fsdp_utils package so cli_args can import
    # attn_impl names without pulling areal.infra.controller (circular import
    # when areal/__init__.py is bypassed).
    eng = _module("areal.engine")
    eng.__path__ = [str(areal_dir / "engine")]
    fsdp_utils = _module("areal.engine.fsdp_utils")
    fsdp_utils.__path__ = [str(areal_dir / "engine" / "fsdp_utils")]
    _module(
        "areal.engine.fsdp_utils.attn_impl",
        BUILTIN_ATTN_IMPLS=(),
        get_attn_impl_validation_error=lambda *_a, **_k: None,
        is_valid_attn_impl=lambda *_a, **_k: True,
    )

    infra = _module("areal.infra")
    infra.__path__ = [str(areal_dir / "infra")]
    _module(
        "areal.infra.platforms",
        current_platform=types.SimpleNamespace(
            is_available=lambda: False, device_name="cpu"
        ),
    )


def bootstrap() -> None:
    """Make ``areal.rollpacker`` importable in this Python process."""

    global _BOOTSTRAPPED
    if _BOOTSTRAPPED:
        return
    try:
        import areal  # noqa: F401

        _BOOTSTRAPPED = True
        return
    except Exception:
        # Remove any partially initialized areal modules and retry with stubs.
        for name in list(sys.modules):
            if name == "areal" or name.startswith("areal."):
                del sys.modules[name]
        _stub_areal_tree()
        import areal  # noqa: F401

        _BOOTSTRAPPED = True
