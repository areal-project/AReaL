# SPDX-License-Identifier: Apache-2.0

"""Delegating proxy for overriding methods on SGLang's frozen WeightUpdater."""

from __future__ import annotations

from typing import Any


class WeightUpdaterProxy:
    """Delegate attribute access to a frozen WeightUpdater with method overrides.

    SGLang 0.5.20 defines ``WeightUpdater`` as ``@dataclass(frozen=True, slots=True)``,
    so scheduler bridges cannot assign overridden methods onto the instance
    directly. Replacing ``model_runner.weight_updater`` with this proxy lets
    ``TpModelWorker`` and ``ModelRunner`` dynamically resolve overridden methods
    while all other attributes (including ``_model_update_group``) delegate to
    the underlying updater.
    """

    def __init__(self, wrapped: Any, /, **overrides: Any) -> None:
        self._wrapped = wrapped
        self._overrides = overrides

    def __getattr__(self, name: str) -> Any:
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._wrapped, name)

    def __repr__(self) -> str:
        override_names = ", ".join(sorted(self._overrides))
        return f"WeightUpdaterProxy({self._wrapped!r}, overrides=[{override_names}])"
