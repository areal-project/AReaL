# SPDX-License-Identifier: Apache-2.0

"""AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning"""

from .version import __version__  # noqa

_INFRA_EXPORTS = (
    "RolloutController",
    "StalenessManager",
    "TrainController",
    "WorkflowExecutor",
    "current_platform",
    "workflow_context",
)
_TRAINER_EXPORTS = ("DPOTrainer", "PPOTrainer", "RWTrainer", "SFTTrainer")


def __getattr__(name: str):
    if name in _INFRA_EXPORTS:
        from .infra import (
            RolloutController,
            StalenessManager,
            TrainController,
            WorkflowExecutor,
            current_platform,
            workflow_context,
        )

        _map = {
            "RolloutController": RolloutController,
            "StalenessManager": StalenessManager,
            "TrainController": TrainController,
            "WorkflowExecutor": WorkflowExecutor,
            "current_platform": current_platform,
            "workflow_context": workflow_context,
        }
        globals().update(_map)
        return _map[name]
    if name in _TRAINER_EXPORTS:
        from .trainer import DPOTrainer, PPOTrainer, RWTrainer, SFTTrainer

        _map = {
            "DPOTrainer": DPOTrainer,
            "PPOTrainer": PPOTrainer,
            "RWTrainer": RWTrainer,
            "SFTTrainer": SFTTrainer,
        }
        globals().update(_map)
        return _map[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(__all__)


__all__ = [
    "DPOTrainer",
    "PPOTrainer",
    "RolloutController",
    "RWTrainer",
    "SFTTrainer",
    "StalenessManager",
    "TrainController",
    "WorkflowExecutor",
    "current_platform",
    "workflow_context",
]
