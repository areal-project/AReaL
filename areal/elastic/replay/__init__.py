# SPDX-License-Identifier: Apache-2.0

"""Isomorphic CPU replay engine and objective J accounting."""

from areal.elastic.modeling.profiles import (
    actor_config_and_gpus,
    build_loaded_profiles,
    single_replica_rollout_config,
)

from .objective import EpisodeRecord, TraceLedger

__all__ = [
    "EpisodeRecord",
    "ReplaySimulator",
    "TraceLedger",
    "actor_config_and_gpus",
    "build_loaded_profiles",
    "single_replica_rollout_config",
]


def __getattr__(name: str):
    # Policy modules also consume replay inputs without running an event loop.
    if name == "ReplaySimulator":
        from .simulator import ReplaySimulator

        return ReplaySimulator
    raise AttributeError(name)
