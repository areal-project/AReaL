# SPDX-License-Identifier: Apache-2.0

"""Numeric validation shared by layout, replay and cost inputs."""

from __future__ import annotations

import math


def nonnegative(name: str, value: float, *, positive: bool = False) -> None:
    if (
        isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        raise ValueError(
            f"{name} must be finite and {'positive' if positive else 'nonnegative'}"
        )


def positive(name: str, value: float) -> None:
    nonnegative(name, value, positive=True)


def integer(name: str, value: int, *, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
