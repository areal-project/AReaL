# SPDX-License-Identifier: Apache-2.0

"""Core components for AREAL."""

from importlib import import_module

# Keep inference workers independent of the training and launcher import trees.
_MODULES = {
    "workflow_context": "workflow_context",
    "RolloutController": "controller",
    "TrainController": "controller",
    "LocalLauncher": "launcher",
    "RayLauncher": "launcher",
    "SGLangServerWrapper": "launcher",
    "SlurmLauncher": "launcher",
    "vLLMServerWrapper": "launcher",
    "Platform": "platforms",
    "current_platform": "platforms",
    "is_npu_available": "platforms",
    "RemoteInfBackendProtocol": "remote_inf_engine",
    "RemoteInfEngine": "remote_inf_engine",
    "LocalScheduler": "scheduler",
    "RayScheduler": "scheduler",
    "SlurmScheduler": "scheduler",
    "StalenessManager": "staleness_manager",
    "WorkflowExecutor": "workflow_executor",
    "check_trajectory_format": "workflow_executor",
}


def __getattr__(name: str):
    if name not in _MODULES:
        raise AttributeError(name)
    module = import_module(f"{__name__}.{_MODULES[name]}")
    value = module if name == "workflow_context" else getattr(module, name)
    globals()[name] = value
    return value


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
    "SlurmLauncher",
    "SGLangServerWrapper",
    "vLLMServerWrapper",
]
