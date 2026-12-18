# SPDX-License-Identifier: Apache-2.0

"""Request arrivals, episode shapes and service thresholds for replay."""

from __future__ import annotations

from dataclasses import dataclass

from areal.elastic._validation import integer, nonnegative


@dataclass(frozen=True)
class Turn:
    input_tokens: int
    output_tokens: int
    tool_seconds: float | None = None
    prefix_compatible: bool | None = None
    shared_prefix_tokens: int | None = None

    def prefix_from(self, previous: Turn) -> int:
        if self.shared_prefix_tokens is not None:
            return self.shared_prefix_tokens
        length = previous.input_tokens + previous.output_tokens
        if self.prefix_compatible is False or self.input_tokens < length:
            return 0
        return length

    def __post_init__(self) -> None:
        integer("input_tokens", self.input_tokens, minimum=1)
        integer("output_tokens", self.output_tokens, minimum=1)
        if (
            self.prefix_compatible is not None
            and type(self.prefix_compatible) is not bool
        ):
            raise ValueError("prefix_compatible must be a boolean or null")
        if self.shared_prefix_tokens is not None:
            integer("shared_prefix_tokens", self.shared_prefix_tokens)
            if self.shared_prefix_tokens > self.input_tokens:
                raise ValueError("Shared prefix exceeds the prompt length")
        if self.tool_seconds is not None:
            nonnegative("tool_seconds", self.tool_seconds)


@dataclass(frozen=True)
class EpisodeSample:
    episode_id: str
    family: str
    available_at: float
    turns: tuple[Turn, ...]

    def __post_init__(self) -> None:
        if (
            not self.episode_id
            or not self.turns
            or self.turns[-1].tool_seconds is not None
        ):
            raise ValueError("An episode needs an identity and a terminal response")
        nonnegative("available_at", self.available_at)


@dataclass(frozen=True)
class Forecast:
    episodes: tuple[EpisodeSample, ...]
    input_closes_at: float


@dataclass(frozen=True)
class ServingSLO:
    ttft_seconds: float
    tpot_seconds: float
    minimum_request_fraction: float

    def __post_init__(self) -> None:
        nonnegative("ttft_seconds", self.ttft_seconds, positive=True)
        nonnegative("tpot_seconds", self.tpot_seconds, positive=True)
        nonnegative(
            "minimum_request_fraction", self.minimum_request_fraction, positive=True
        )
        if self.minimum_request_fraction > 1:
            raise ValueError("minimum_request_fraction must be at most one")


@dataclass(frozen=True)
class Request:
    name: str
    input_tokens: int
    output_tokens: int
