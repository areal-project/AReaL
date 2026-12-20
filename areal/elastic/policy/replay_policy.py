# SPDX-License-Identifier: Apache-2.0
"""Orthogonal routing, serving and training axes for Legato elastic replay."""

from __future__ import annotations

from dataclasses import dataclass

ROUTING = ("balanced", "concentrated")
SERVING = ("S2", "S3")
TRAINING = ("T2", "T3", "slo-driven")


@dataclass(frozen=True)
class ReplayPolicy:
    routing: str
    serving: str
    training: str

    def __post_init__(self) -> None:
        for name, choices in (
            ("routing", ROUTING),
            ("serving", SERVING),
            ("training", TRAINING),
        ):
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of {', '.join(choices)}")
        if self.routing == "concentrated" and self.serving != "S3":
            raise ValueError(
                "Concentrated routing requires S3 request RPS capacity. S2 measures output TPS."
            )

    @property
    def key(self) -> str:
        return f"{self.routing}_{self.serving}_{self.training}"

    def cli(self) -> list[str]:
        return [
            "--routing",
            self.routing,
            "--serving",
            self.serving,
            "--training",
            self.training,
        ]
