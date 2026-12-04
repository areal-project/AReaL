# SPDX-License-Identifier: Apache-2.0

"""Bidirectional Experience Pool and Anchor Regression Window Store for AutoPilot.

Stores:
  1. ``PolicyBundle``: paired source code of ``router_policy.py`` and ``elastic_policy.py``
  2. Accepted Experience Records (for Tier-1 ``<1s`` direct retrieval & replay)
  3. Rejected Anti-Pattern Records (negative priors conditioned into Tier-2 LLM synthesis)
  4. Historical Anchor Regression Windows (preventing single-window threshold overfitting)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .trigger import ReplayWindow, WorkloadSignature


@dataclass(frozen=True)
class PolicyBundle:
    """Editable online policy code bundle pi_theta = (router_policy.py, elastic_policy.py)."""

    bundle_id: str
    router_source: str
    elastic_source: str
    description: str = ""

    @classmethod
    def from_sources(
        cls, router_source: str, elastic_source: str, *, description: str = ""
    ) -> PolicyBundle:
        digest = hashlib.sha256(
            (router_source + "\n===SPLIT===\n" + elastic_source).encode("utf-8")
        ).hexdigest()[:10]
        return cls(
            bundle_id=f"pol-{digest}",
            router_source=router_source,
            elastic_source=elastic_source,
            description=description,
        )

    @classmethod
    def from_repo_defaults(cls) -> PolicyBundle:
        pkg_dir = Path(__file__).resolve().parents[1] / "policy"
        return cls.from_sources(
            router_source=(pkg_dir / "router_policy.py").read_text(encoding="utf-8"),
            elastic_source=(pkg_dir / "elastic_policy.py").read_text(encoding="utf-8"),
            description="default_repo_policy",
        )


@dataclass(frozen=True)
class ExperienceEntry:
    """Structured bidirectional write-back entry (accepted policy or rejected anti-pattern)."""

    entry_id: str
    accepted: bool
    signature: WorkloadSignature
    bundle: PolicyBundle
    delta_goodput: float
    reason: str
    rejection_diagnostics: str = ""


class ExperiencePool:
    """Persistent store of specialized policies, negative priors, and anchor windows."""

    def __init__(
        self, storage_dir: Path | None = None, *, max_anchors: int = 4
    ) -> None:
        self.storage_dir = Path(storage_dir).resolve() if storage_dir else None
        self.max_anchors = max_anchors
        self._entries: list[ExperienceEntry] = []
        self._anchors: list[ReplayWindow] = []
        if self.storage_dir is not None:
            self.storage_dir.mkdir(parents=True, exist_ok=True)
            self._load()

    def _entries_file(self) -> Path | None:
        return self.storage_dir / "experiences.jsonl" if self.storage_dir else None

    def _anchors_file(self) -> Path | None:
        return self.storage_dir / "anchor_windows.jsonl" if self.storage_dir else None

    def _load(self) -> None:
        ef = self._entries_file()
        if ef is not None and ef.is_file():
            for line in ef.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                sig = row["signature"]
                b = row["bundle"]
                self._entries.append(
                    ExperienceEntry(
                        entry_id=str(row["entry_id"]),
                        accepted=bool(row["accepted"]),
                        signature=WorkloadSignature(
                            arrival_rate=float(sig["arrival_rate"]),
                            p80_input_tokens=int(sig["p80_input_tokens"]),
                            p75_output_tokens=int(sig["p75_output_tokens"]),
                            bottleneck_tags=tuple(sig["bottleneck_tags"]),
                            initial_actor=str(sig["initial_actor"]),
                            initial_rollout=str(sig["initial_rollout"]),
                        ),
                        bundle=PolicyBundle(
                            bundle_id=str(b["bundle_id"]),
                            router_source=str(b["router_source"]),
                            elastic_source=str(b["elastic_source"]),
                            description=str(b.get("description", "")),
                        ),
                        delta_goodput=float(
                            row.get("delta_goodput", row.get("delta_j", 0.0))
                        ),
                        reason=str(row.get("reason", "")),
                        rejection_diagnostics=str(row.get("rejection_diagnostics", "")),
                    )
                )
        af = self._anchors_file()
        if af is not None and af.is_file():
            for line in af.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self._anchors.append(ReplayWindow.from_dict(json.loads(line)))
            self._anchors = self._anchors[-self.max_anchors :]

    @property
    def entries(self) -> tuple[ExperienceEntry, ...]:
        return tuple(self._entries)

    @property
    def anchors(self) -> tuple[ReplayWindow, ...]:
        return tuple(self._anchors)

    def record_outcome(
        self,
        *,
        accepted: bool,
        signature: WorkloadSignature,
        bundle: PolicyBundle,
        delta_goodput: float,
        reason: str,
        rejection_diagnostics: str = "",
    ) -> ExperienceEntry:
        entry = ExperienceEntry(
            entry_id=f"exp-{len(self._entries):04d}-{bundle.bundle_id}",
            accepted=accepted,
            signature=signature,
            bundle=bundle,
            delta_goodput=round(float(delta_goodput), 2),
            reason=reason,
            rejection_diagnostics=rejection_diagnostics,
        )
        self._entries.append(entry)
        ef = self._entries_file()
        if ef is not None:
            payload: dict[str, Any] = {
                "entry_id": entry.entry_id,
                "accepted": entry.accepted,
                "signature": asdict(entry.signature),
                "bundle": asdict(entry.bundle),
                "delta_goodput": entry.delta_goodput,
                "reason": entry.reason,
                "rejection_diagnostics": entry.rejection_diagnostics,
            }
            with ef.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(payload, allow_nan=False) + "\n")
        return entry

    def register_anchor_window(self, window: ReplayWindow) -> None:
        if any(w.window_id == window.window_id for w in self._anchors):
            return
        self._anchors.append(window)
        if len(self._anchors) > self.max_anchors:
            self._anchors = self._anchors[-self.max_anchors :]
        af = self._anchors_file()
        if af is not None:
            with af.open("w", encoding="utf-8") as stream:
                for w in self._anchors:
                    stream.write(json.dumps(w.to_dict(), allow_nan=False) + "\n")

    def retrieve_accepted(
        self,
        signature: WorkloadSignature,
        *,
        exclude_bundle_id: str | None = None,
        top_k: int = 4,
    ) -> list[ExperienceEntry]:
        """Rank distinct accepted policy bundles by signature proximity and realized delta_j."""
        scored: list[tuple[float, float, ExperienceEntry]] = []
        seen_bundles: set[str] = set()
        if exclude_bundle_id:
            seen_bundles.add(exclude_bundle_id)
        # Iterate newest-first per bundle, keeping best score
        best_by_bundle: dict[str, tuple[float, float, ExperienceEntry]] = {}
        for entry in self._entries:
            if not entry.accepted or entry.bundle.bundle_id in seen_bundles:
                continue
            dist = signature.distance(entry.signature)
            # delta_goodput is Goodput(candidate) - Goodput(baseline), so larger is better
            cand = (dist, -entry.delta_goodput, entry)
            prev = best_by_bundle.get(entry.bundle.bundle_id)
            if prev is None or cand[:2] < prev[:2]:
                best_by_bundle[entry.bundle.bundle_id] = cand
        scored = sorted(best_by_bundle.values(), key=lambda x: (x[0], x[1]))
        return [item[2] for item in scored[:top_k]]

    def retrieve_anti_patterns(
        self, signature: WorkloadSignature, *, top_k: int = 4
    ) -> list[ExperienceEntry]:
        """Retrieve relevant historical rejected trials as negative priors for Tier-2."""
        rejected = [
            (signature.distance(e.signature), -idx, e)
            for idx, e in enumerate(self._entries)
            if not e.accepted and e.rejection_diagnostics
        ]
        rejected.sort(key=lambda x: (x[0], x[1]))
        return [item[2] for item in rejected[:top_k]]
