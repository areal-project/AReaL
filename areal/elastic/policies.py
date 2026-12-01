# SPDX-License-Identifier: Apache-2.0

"""Resolve the selected elastic policy when an elastic job starts."""

from importlib import import_module

PACKAGES = {
    "v0": "reconfigurator_autopilot",
    "hexgen3": "reconfigurator_hexgen3",
    "heteroscale": "reconfigurator_heteroscale",
}


def load_policy(name):
    if name not in PACKAGES:
        raise ValueError(f"Unknown reconfigurator {name!r}")
    path = f"{__package__}.{PACKAGES[name]}"
    try:
        return import_module(path)
    except ModuleNotFoundError as error:
        if error.name != path:
            raise
        raise ModuleNotFoundError(
            f"Selected reconfigurator {name!r} requires {path}"
        ) from error


def startup_scaling(name, settings, batch_size):
    """Optional fixed-instance startup used by the local baselines."""
    if name == "heteroscale" or (
        name == "hexgen3"
        and str(batch_size)
        in settings.get("autoscaling", {}).get("instances_by_batch", {})
    ):
        return load_policy("heteroscale").ScalingPolicy.from_settings(
            settings, batch_size
        )
    return None
