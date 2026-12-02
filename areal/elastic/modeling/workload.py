# SPDX-License-Identifier: Apache-2.0

"""Workload batch statistics, layout string parsing, and serving SLO contracts."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import cached_property

from .contracts import integer, nonnegative


@dataclass(frozen=True)
class WorkloadStats:
    """One accepted Actor batch before PPO microbatch splitting."""

    n_seqs: int
    sequence_tokens: float
    loss_tokens: float | None = None
    sequence_lengths: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.sequence_lengths is not None:
            object.__setattr__(self, "sequence_lengths", tuple(self.sequence_lengths))
        integer("n_seqs", self.n_seqs, minimum=1)
        nonnegative("sequence_tokens", self.sequence_tokens, positive=True)
        if (
            self.sequence_lengths is not None
            and len(self.sequence_lengths) != self.n_seqs
        ):
            raise ValueError("sequence_lengths must have n_seqs entries")

    @classmethod
    def from_batch(cls, batch: tuple[tuple[Turn, ...], ...]) -> WorkloadStats:
        lengths = tuple(
            turn.input_tokens + turn.output_tokens
            for episode in batch
            for turn in episode
        )
        return cls(
            len(lengths),
            sum(lengths),
            loss_tokens=sum(turn.output_tokens for ep in batch for turn in ep),
            sequence_lengths=lengths,
        )

    def lengths(self) -> list[int]:
        if self.sequence_lengths is None:
            raise ValueError("Actor packing requires per-sequence lengths")
        return list(self.sequence_lengths)


def _dimensions(text: str, allowed: str) -> dict[str, int]:
    pairs = re.findall(r"([a-z])(\d+)", text)
    if not pairs or "".join(k + v for k, v in pairs) != text:
        raise ValueError("Use native backend:parallelism notation")
    if len(dict(pairs)) != len(pairs) or set(dict(pairs)) - set(allowed):
        raise ValueError("Repeated or unsupported parallel dimension")
    result = {k: int(v) for k, v in pairs}
    for name, value in result.items():
        integer(name, value, minimum=1)
    return result


def parse_actor_parallel(backend: str) -> tuple[int, int, int, int]:
    """Return Megatron (DP, TP, PP, CP) for dense Transformer layouts."""
    text = backend.lower().replace(" ", "")
    if not text.startswith("megatron:"):
        raise ValueError("Elastic evaluation supports Megatron Actors")
    dims = _dimensions(text.split(":", 1)[1], "dtpc")
    return tuple(dims.get(k, 1) for k in "dtpc")  # type: ignore[return-value]


@dataclass(frozen=True)
class ExecutionConfig:
    """Candidate layout pair using AReaL's native backend:parallelism syntax."""

    actor_backend: str
    rollout_backend: str
    actor_n_mbs: int | None = None
    actor_max_tokens_per_mb: int | None = None
    actor_pad_to_maximum: bool = False
    sglang_max_running_requests: int | None = None
    sglang_mem_fraction_static: float | None = None
    sglang_max_prefill_tokens: int = 16384

    @cached_property
    def actor_parallel(self) -> tuple[int, int, int, int]:
        return parse_actor_parallel(self.actor_backend)

    @cached_property
    def rollout_parallel(self) -> tuple[int, int, int]:
        text = self.rollout_backend.lower().replace(" ", "")
        if not text.startswith("sglang:"):
            raise ValueError("Elastic evaluation supports SGLang rollouts")
        dims = _dimensions(text.split(":", 1)[1], "dtp")
        return dims.get("d", 1), dims.get("t", 1), dims.get("p", 1)

    def __post_init__(self) -> None:
        _ = self.actor_parallel, self.rollout_parallel
        for name in (
            "actor_n_mbs",
            "actor_max_tokens_per_mb",
            "sglang_max_running_requests",
        ):
            val = getattr(self, name)
            if val is not None:
                integer(name, val, minimum=1)
        integer("sglang_max_prefill_tokens", self.sglang_max_prefill_tokens, minimum=1)
        if self.sglang_mem_fraction_static is not None and (
            not math.isfinite(self.sglang_mem_fraction_static)
            or not 0 < self.sglang_mem_fraction_static <= 1
        ):
            raise ValueError("sglang_mem_fraction_static must be in (0, 1]")

    @property
    def rollout_replicas(self) -> int:
        return self.rollout_parallel[0]

    @property
    def rollout_tp(self) -> int:
        return self.rollout_parallel[1]

    @property
    def rollout_pp(self) -> int:
        return self.rollout_parallel[2]

    @property
    def actor_gpus(self) -> int:
        return math.prod(self.actor_parallel)

    @property
    def rollout_gpus(self) -> int:
        return math.prod(self.rollout_parallel)


@dataclass(frozen=True)
class Turn:
    input_tokens: int
    output_tokens: int
    tool_seconds: float | None = None

    def __post_init__(self) -> None:
        integer("input_tokens", self.input_tokens, minimum=1)
        integer("output_tokens", self.output_tokens, minimum=1)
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


class ActorMemoryRejected(ValueError):
    """The declared Actor recipe cannot safely train this completed batch."""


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
