# SPDX-License-Identifier: Apache-2.0

"""Unified Episode-level Environment API for Agentic RL backends.

This module defines a pure, zero-inheritance Episode contract shared across
black-box agent harnesses (e.g. Harbor, coding/terminal agents) and
wrapped white-box step environments (e.g. OpenEnv, Gymnasium).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from areal.utils.dynamic_import import import_from_string

EpisodeStatus = Literal["ok", "model_error", "env_error"]
ProxyProtocol = Literal["openai", "anthropic"]

_VALID_EPISODE_STATUSES = frozenset({"ok", "model_error", "env_error"})
_VALID_PROXY_PROTOCOLS = frozenset({"openai", "anthropic"})


@dataclass(frozen=True, slots=True)
class ProxyEndpoint:
    """Per-episode inference endpoint credentials injected by AReaL's proxy."""

    base_url: str
    api_key: str = field(repr=False)
    session_id: str
    protocol: ProxyProtocol = "openai"
    http_client: Any = None
    export_style: str | None = None
    # Inline-only capabilities. The gateway credentials are derived from the
    # admin secret and never grant access to proxy administration.
    gateway_api_key: str | None = field(default=None, repr=False)
    session_token: str | None = field(default=None, repr=False)
    worker_runtime: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.base_url:
            raise ValueError("ProxyEndpoint.base_url must be non-empty")
        if not self.api_key:
            raise ValueError("ProxyEndpoint.api_key must be non-empty")
        if not self.session_id:
            raise ValueError("ProxyEndpoint.session_id must be non-empty")
        if self.protocol not in _VALID_PROXY_PROTOCOLS:
            raise ValueError(
                f"ProxyEndpoint.protocol must be one of "
                f"{sorted(_VALID_PROXY_PROTOCOLS)}, got {self.protocol!r}"
            )


@dataclass(slots=True)
class EpisodeOutcome:
    """Normalized Episode outcome returned by an EnvBackend.

    Attributes
    ----------
    status:
        ``"ok"`` for normal scored completion, ``"model_error"`` for
        model-attributed failure (recoverable as zero reward unless vetoed by
        a proxy system error), or ``"env_error"`` for environment/sandbox
        infrastructure failure (rejected from training).
    reward:
        Scalar terminal reward or per-completion ``{completion_id: reward}``
        mapping. Required when ``status == "ok"``.
    reason:
        Optional short machine-readable reason (e.g. ``"max_turns"``,
        ``"sandbox_timeout"``).
    metrics:
        Optional backend-defined scalar metrics reported to stats tracking.
    metadata:
        Optional JSON-serializable metadata attached to exported interactions.
        When providing ``harness_outcome_code``, use a small, fixed vocabulary
        because the proxy also reports turn counts per code.
    """

    status: EpisodeStatus = "ok"
    reward: float | dict[str, float] | None = None
    reason: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in _VALID_EPISODE_STATUSES:
            raise ValueError(
                f"EpisodeOutcome.status must be one of "
                f"{sorted(_VALID_EPISODE_STATUSES)}, got {self.status!r}"
            )
        if self.status == "ok" and self.reward is None:
            raise ValueError("EpisodeOutcome.reward is required when status == 'ok'")
        if isinstance(self.reward, bool):
            raise ValueError("EpisodeOutcome.reward must be float or dict, not bool")
        if isinstance(self.reward, (int, float)):
            reward_val = float(self.reward)
            if not math.isfinite(reward_val):
                raise ValueError(
                    f"EpisodeOutcome.reward must be finite, got {self.reward!r}"
                )
            self.reward = reward_val
        elif isinstance(self.reward, dict):
            validated: dict[str, float] = {}
            for key, value in self.reward.items():
                if not isinstance(key, str) or not key:
                    raise ValueError(
                        "EpisodeOutcome.reward dict keys must be non-empty strings"
                    )
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(
                        f"EpisodeOutcome.reward[{key!r}] must be numeric, "
                        f"got {type(value).__name__}"
                    )
                float_val = float(value)
                if not math.isfinite(float_val):
                    raise ValueError(
                        f"EpisodeOutcome.reward[{key!r}] must be finite, got {value!r}"
                    )
                validated[key] = float_val
            self.reward = validated
        elif self.reward is not None:
            raise ValueError(
                "EpisodeOutcome.reward must be float, dict[str, float], or None, "
                f"got {type(self.reward).__name__}"
            )


@runtime_checkable
class EnvBackend(Protocol):
    """Minimal Episode-level protocol for Agentic RL environment backends."""

    name: str

    async def run_episode(
        self,
        task: dict[str, Any],
        proxy: ProxyEndpoint,
    ) -> EpisodeOutcome:
        """Execute one episode against ``proxy`` and return a normalized outcome."""
        ...

    async def aclose(self) -> None:
        """Release backend-scoped resources (pools, gateways, sandboxes)."""
        ...


class EnvRegistry:
    """Lazy-import registry for named EnvBackend implementations."""

    def __init__(self) -> None:
        self._entries: dict[str, str | type[EnvBackend]] = {}

    def register(
        self,
        name: str,
        target: str | type[EnvBackend],
        *,
        overwrite: bool = False,
    ) -> None:
        if not name or not isinstance(name, str):
            raise ValueError("Backend name must be a non-empty string")
        if name in self._entries and not overwrite:
            raise ValueError(f"EnvBackend {name!r} is already registered")
        self._entries[name] = target

    def get(self, name: str) -> type[EnvBackend]:
        if name not in self._entries:
            raise KeyError(
                f"Unknown env backend {name!r}. "
                f"Registered backends: {sorted(self._entries)}"
            )
        target = self._entries[name]
        if isinstance(target, str):
            normalized = target.replace(":", ".", 1)
            return import_from_string(normalized)
        return target

    def create(self, name: str, **kwargs: Any) -> EnvBackend:
        cls = self.get(name)
        return cls(**kwargs)

    def list_backends(self) -> list[str]:
        return sorted(self._entries)

    def clear(self) -> None:
        self._entries.clear()


ENV_REGISTRY = EnvRegistry()
