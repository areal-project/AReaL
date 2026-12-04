# SPDX-License-Identifier: Apache-2.0

"""Experience-Guided Best-of-N LLM Synthesizer for AutoPilot Tier-2.

Uses a generic OpenAI-compatible Chat Completions endpoint (company internal API
gateway or standard OpenAI-compatible server via ``base_url``, ``api_key``, ``model``)
or any callable ``LLMClient`` protocol implementation.
"""

from __future__ import annotations

import http.client
import inspect
import json
import os
import re
import ssl
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlsplit

from areal.elastic import primitives

from .experience_pool import ExperienceEntry, PolicyBundle
from .trigger import BottleneckReport

SYSTEM_PROMPT = """You are AutoPilot, an expert systems policy synthesizer for Online Serving RL.
Maximize completed episodes meeting both serving SLOs and retained by training per GPU-hour,
while strictly avoiding service blackouts, Serving SLO drops, and TrajectoryRingBuffer evictions.

ARCHITECTURE & EDITING RULES:
1. You may ONLY edit the two online policy modules:
   - "router_policy.py": must keep `def route(query: RequestRoutingQuery, s_inf: InferenceState) -> int | None` (<1 ms O(|instances|) local logic, NO RPCs or blocking calls).
   - "elastic_policy.py": must keep `class ElasticPolicy` with `trigger(self, s_t: ClusterState) -> TriggerSignal | None` and `plan(self, s_t: ClusterState, profiles: LoadedProfiles, signal: TriggerSignal) -> TransitionPlan | None`.
2. Treat the cost models in `areal.elastic.modeling` as strictly READ-ONLY. Never monkey-patch or replace cost/memory models.
3. Use the fields and call signatures in policy_api when editing online policies. window_metrics are observations for this review.
   For example, trigger() can compare ev.ttft_seconds with s_t.ttft_slo for ev in s_t.recent_completions.
   Build transitions from the six ElasticPrimitives methods. Detach before releasing old workers. For launch-only changes,
   wait for the new replicas to become healthy before detaching. Use detach_awex_step() and attach_awex_step() as separate stages.
   attach_awex_step() already sets waits_attach=True. A rollout launch returns one instance ID; StageStep.run returns a tuple of IDs or None.
4. Respond ONLY with a valid JSON object matching:
   {
     "reason": "<concise root-cause hypothesis and edit rationale>",
     "edits": [
       {"file": "router_policy.py" | "elastic_policy.py", "old": "<exact substring to replace>", "new": "<replacement string>"}
     ]
   }
   Every `old` string must appear uniquely in the target file.
"""


@runtime_checkable
class LLMClient(Protocol):
    """Generic LLM completion protocol (plugs into internal company API or mock)."""

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.7,
        candidate_index: int = 0,
    ) -> str: ...


class OpenAICompatibleClient:
    """Zero-dependency HTTP client for any OpenAI-compatible ``/chat/completions`` API.

    Reads defaults from environment variables if not explicitly supplied:
      - ``AUTOPILOT_API_BASE`` or ``OPENAI_BASE_URL``
      - ``AUTOPILOT_API_KEY`` or ``OPENAI_API_KEY``
      - ``AUTOPILOT_MODEL`` or ``OPENAI_MODEL``
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 90.0,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        raw_base = (
            base_url
            or os.environ.get("AUTOPILOT_API_BASE")
            or os.environ.get("OPENAI_BASE_URL")
            or "http://127.0.0.1:8000/v1"
        )
        self.base_url = raw_base.rstrip("/")
        self.api_key = (
            api_key
            or os.environ.get("AUTOPILOT_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        )
        self.model = (
            model
            or os.environ.get("AUTOPILOT_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or "default"
        )
        self.timeout_s = timeout_s
        self.extra_headers = dict(extra_headers or {})
        self.extra_body = dict(extra_body or {})

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.7,
        candidate_index: int = 0,
    ) -> str:
        url = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            **self.extra_body,
        }
        data_bytes = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Content-Length": str(len(data_bytes)),
            **self.extra_headers,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        parts = urlsplit(url)
        path = parts.path or "/"
        if parts.query:
            path = f"{path}?{parts.query}"

        if parts.scheme == "https":
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ctx.load_default_certs()
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                parts.hostname or "127.0.0.1",
                parts.port or 443,
                timeout=self.timeout_s,
                context=ctx,
            )
        else:
            conn = http.client.HTTPConnection(
                parts.hostname or "127.0.0.1",
                parts.port or 80,
                timeout=self.timeout_s,
            )
        try:
            conn.request("POST", path, body=data_bytes, headers=headers)
            resp = conn.getresponse()
            raw_body = resp.read().decode("utf-8", errors="replace")
            if resp.status >= 400:
                raise RuntimeError(
                    f"LLM API {url} returned HTTP {resp.status}: {raw_body[:500]}"
                )
            body = json.loads(raw_body)
        finally:
            conn.close()
        return str(body["choices"][0]["message"]["content"])


@dataclass(frozen=True)
class CandidateProposal:
    bundle: PolicyBundle
    reason: str


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("LLM response must decode to a JSON object")
    return data


def apply_policy_edits(
    base: PolicyBundle, payload: dict[str, Any]
) -> CandidateProposal:
    """Apply structured search/replace edits (or full-file replacements) onto ``base``."""
    reason = str(payload.get("reason") or "llm_synthesized_edit").strip()
    router_src = base.router_source
    elastic_src = base.elastic_source

    if "router_source" in payload or "elastic_source" in payload:
        router_src = str(payload.get("router_source", router_src))
        elastic_src = str(payload.get("elastic_source", elastic_src))
    else:
        edits = payload.get("edits")
        if not isinstance(edits, list) or not edits:
            raise ValueError("Proposal must provide a non-empty 'edits' list")
        for edit in edits:
            fname = str(edit.get("file") or edit.get("path") or "")
            old = str(edit.get("old", ""))
            new = str(edit.get("new", ""))
            if fname == "router_policy.py":
                if not old:
                    router_src = new
                else:
                    cnt = router_src.count(old)
                    if cnt != 1:
                        raise ValueError(
                            f"Edit target in router_policy.py matched {cnt} times (must be unique)"
                        )
                    router_src = router_src.replace(old, new, 1)
            elif fname == "elastic_policy.py":
                if not old:
                    elastic_src = new
                else:
                    cnt = elastic_src.count(old)
                    if cnt != 1:
                        raise ValueError(
                            f"Edit target in elastic_policy.py matched {cnt} times (must be unique)"
                        )
                    elastic_src = elastic_src.replace(old, new, 1)
            else:
                raise ValueError(
                    f"Unsupported target file {fname!r}; only router_policy.py and elastic_policy.py are editable"
                )

    new_bundle = PolicyBundle.from_sources(
        router_source=router_src,
        elastic_source=elastic_src,
        description=reason[:120],
    )
    if new_bundle.bundle_id == base.bundle_id:
        raise ValueError("Applied edits produced no change relative to base bundle")
    return CandidateProposal(bundle=new_bundle, reason=reason)


def build_synthesis_messages(
    *,
    current_bundle: PolicyBundle,
    report: BottleneckReport,
    positive_priors: list[ExperienceEntry],
    anti_patterns: list[ExperienceEntry],
    round_feedback: list[str] | None = None,
) -> list[dict[str, str]]:
    context: dict[str, Any] = {
        "policy_api": {
            "fields": {
                cls.__name__: {f.name: str(f.type) for f in fields(cls)}
                for cls in (
                    primitives.RequestRoutingQuery,
                    primitives.InferenceState,
                    primitives.InstanceRoutingView,
                    primitives.ClusterState,
                    primitives.ArrivalEvent,
                    primitives.CompletionEvent,
                    primitives.InflightRequestSummary,
                    primitives.BufferedTrajectorySummary,
                    primitives.TriggerSignal,
                    primitives.StageStep,
                    primitives.TransitionPlan,
                )
            },
            "signatures": {
                fn.__qualname__: str(inspect.signature(fn))
                for fn in (
                    primitives.ElasticPrimitives.launch_rollout,
                    primitives.ElasticPrimitives.release_rollout,
                    primitives.ElasticPrimitives.launch_actor,
                    primitives.ElasticPrimitives.release_actor,
                    primitives.ElasticPrimitives.detach_awex,
                    primitives.ElasticPrimitives.attach_awex,
                    primitives.partition_rollout_delta,
                    primitives.detach_awex_step,
                    primitives.attach_awex_step,
                    primitives.StageStep,
                    primitives.TransitionPlan,
                )
            },
        },
        "trigger_kind": report.trigger_kind,
        "workload_signature": asdict(report.signature),
        "window_metrics": report.summary,
        "white_box_root_causes": list(report.root_causes),
        "retrieved_positive_experiences": [
            {
                "entry_id": e.entry_id,
                "signature": asdict(e.signature),
                "delta_goodput": e.delta_goodput,
                "reason": e.reason,
            }
            for e in positive_priors
        ],
        "historical_anti_patterns_to_avoid": [
            {
                "entry_id": e.entry_id,
                "reason": e.reason,
                "rejection_diagnostics": e.rejection_diagnostics,
            }
            for e in anti_patterns
        ],
        "active_policy_sources": {
            "router_policy.py": current_bundle.router_source,
            "elastic_policy.py": current_bundle.elastic_source,
        },
    }
    if round_feedback:
        context["previous_round_sandbox_failures"] = list(round_feedback)

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(context, indent=2, allow_nan=False)},
    ]


class BestOfNSynthesizer:
    """Generates up to ``n_candidates`` parallel LLM proposals per synthesis round."""

    def __init__(
        self,
        llm_client: LLMClient,
        *,
        n_candidates: int = 4,
        temperatures: tuple[float, ...] = (0.2, 0.5, 0.7, 0.9),
    ) -> None:
        self.llm_client = llm_client
        self.n_candidates = max(1, n_candidates)
        self.temperatures = temperatures

    def propose_candidates(
        self,
        *,
        current_bundle: PolicyBundle,
        report: BottleneckReport,
        positive_priors: list[ExperienceEntry],
        anti_patterns: list[ExperienceEntry],
        round_feedback: list[str] | None = None,
    ) -> tuple[list[CandidateProposal], list[str]]:
        """Return ``(valid_proposals, parse_or_patch_errors)``."""
        messages = build_synthesis_messages(
            current_bundle=current_bundle,
            report=report,
            positive_priors=positive_priors,
            anti_patterns=anti_patterns,
            round_feedback=round_feedback,
        )

        def _one(idx: int) -> tuple[CandidateProposal | None, str | None]:
            temp = self.temperatures[idx % len(self.temperatures)]
            try:
                raw = self.llm_client.complete(
                    messages, temperature=temp, candidate_index=idx
                )
                payload = _extract_json_object(raw)
                return apply_policy_edits(current_bundle, payload), None
            except Exception as exc:
                return (
                    None,
                    f"candidate[{idx}] patch_error: {type(exc).__name__}: {exc}",
                )

        proposals: list[CandidateProposal] = []
        errors: list[str] = []
        seen_ids: set[str] = set()

        with ThreadPoolExecutor(max_workers=self.n_candidates) as pool:
            results = list(pool.map(_one, range(self.n_candidates)))

        for prop, err in results:
            if prop is not None:
                if prop.bundle.bundle_id not in seen_ids:
                    seen_ids.add(prop.bundle.bundle_id)
                    proposals.append(prop)
            elif err is not None:
                errors.append(err)
        return proposals, errors
