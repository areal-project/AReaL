# SPDX-License-Identifier: Apache-2.0

"""Core components for AREAL."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from . import workflow_context
    from .controller import RolloutController, TrainController
    from .launcher import (
        LocalLauncher,
        RayLauncher,
        SGLangServerWrapper,
        SlurmLauncher,
        vLLMServerWrapper,
    )
    from .platforms import Platform, current_platform, is_npu_available
    from .remote_inf_engine import RemoteInfBackendProtocol, RemoteInfEngine
    from .scheduler import LocalScheduler, RayScheduler, SlurmScheduler
    from .staleness_manager import StalenessManager
    from .workflow_executor import WorkflowExecutor, check_trajectory_format

_LAZY_SUBMODULES = frozenset({"workflow_context"})

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "RolloutController": (".controller", "RolloutController"),
    "TrainController": (".controller", "TrainController"),
    "LocalLauncher": (".launcher", "LocalLauncher"),
    "RayLauncher": (".launcher", "RayLauncher"),
    "SGLangServerWrapper": (".launcher", "SGLangServerWrapper"),
    "SlurmLauncher": (".launcher", "SlurmLauncher"),
    "vLLMServerWrapper": (".launcher", "vLLMServerWrapper"),
    "Platform": (".platforms", "Platform"),
    "current_platform": (".platforms", "current_platform"),
    "is_npu_available": (".platforms", "is_npu_available"),
    "RemoteInfBackendProtocol": (".remote_inf_engine", "RemoteInfBackendProtocol"),
    "RemoteInfEngine": (".remote_inf_engine", "RemoteInfEngine"),
    "LocalScheduler": (".scheduler", "LocalScheduler"),
    "RayScheduler": (".scheduler", "RayScheduler"),
    "SlurmScheduler": (".scheduler", "SlurmScheduler"),
    "StalenessManager": (".staleness_manager", "StalenessManager"),
    "WorkflowExecutor": (".workflow_executor", "WorkflowExecutor"),
    "check_trajectory_format": (".workflow_executor", "check_trajectory_format"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    target = _LAZY_ATTRS.get(name)
    if target is not None:
        mod_name, attr_name = target
        module = importlib.import_module(mod_name, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return list(__all__)


__all__ = [
    "RemoteInfBackendProtocol",
    "RemoteInfEngine",
    "StalenessManager",
    "WorkflowExecutor",
    "check_trajectory_format",
    "RolloutController",
    "TrainController",
    "workflow_context",
    "Platform",
    "current_platform",
    "is_npu_available",
    "LocalScheduler",
    "RayScheduler",
    "SlurmScheduler",
    "LocalLauncher",
    "RayLauncher",
    "SGLangServerWrapper",
    "SlurmLauncher",
    "vLLMServerWrapper",
]
