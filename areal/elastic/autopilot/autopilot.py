# SPDX-License-Identifier: Apache-2.0

"""AutoPilot workload-change decisions and historical reconfigurator revisions."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from bisect import bisect_right
from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from . import observation as _observations

# Public accessors used by archived replay policies.
job_constraints = _observations.job_constraints
observation = _observations.observation

DEFAULT_MAX_ROUNDS = 9

PROMPT = """Improve offered first-call SLO (goal 80%, TTFT {ttft:g}s, TPOT {tpot_ms:g}ms), completions, then GPU-seconds.
The reconfigurator runs on its own schedule during and after model calls.
Reply with JSON: action ("noop" or "modify") and reason. Each reconfigurator signal has one review opportunity. Each review allows up to nine model responses.
Read the review reason in the observation. early_catch_up means the selected layout clears the overdue first-token queue within 70% of its deadline and keeps it clear through the deadline; missed_deadline means overdue tasks remain at the deadline.
noop makes no change. modify edits the current Python package, including its trigger,
optimizer and evaluator. Provide base_version and edits: a list of objects with
path, old, new. Paths are package-relative .py files. Replace a unique exact old
string with new; empty old creates a new file. Use relative imports within the package.
A proposed edit is loaded and run through a trial poll and search on the supplied
snapshot from immediately before the original reconfigurator signal (signal_at).
The review observation describes the proposal and its workload. The trial restores the
saved policy state and uses the same observations, layout, batch and timing. Each trigger
estimates its own workload for its search.
observation.candidates and each trial's candidates list the layouts in search order.
Use each search's own measurements to decide whether to keep the original or confirm a trial. measured=false means no recovery measurement is available.
caught_up_seconds includes cutover and marks the start of the final continuously clear interval.
A measured result with null caught_up_seconds has overdue tasks at the deadline.
final_waiting counts tasks still missing their first token strictly past their TTFT limit at the deadline.
Preserve ordered candidate measurements on the decision.
Preserve snapshot_state/restore_state for stateful policies. Read the trial result in rounds. To accept the tested candidate,
reply with action "modify", reason, and confirm set to its candidate_round, with
no edits. To revise, send a complete new edit list against base_version. To
keep the original version and its proposal, reply with action "noop". Confirmation pairs
the tested version with the exact layout it selected.
Use areal.elastic.modeling as the read-only source of costs, calibration and rollout SLO.
Choose layouts and probe rates in the policy. Do not replace, patch or reimplement those models.
The complete active package is in source. Keep the package's Reconfigurator constructor and runtime inputs (including requires_workload when present), and its
regular interface: Reconfigurator(...).poll(layout,now,arrivals,since_cutover,observation=None), returning None or
(diagnostics dict, zero-argument function returning a decision with source,target,reason).
observation contains the latest causal SLO, backlog, arrival and job metrics.
A confirmed update takes effect at a safe application boundary.
slo_count=0 means unknown. A layout becomes current only after cutover completion."""


def elastic_prompt(*, ttft_seconds=5.0, tpot_seconds=0.05):
    return PROMPT.format(ttft=ttft_seconds, tpot_ms=1000 * tpot_seconds)


def proposal_review_reason(proposal: Mapping, deadline: float) -> str | None:
    """Classify the selected layout by its predicted time to clear the overdue first-token queue."""
    if proposal.get("error") or "caught_up_seconds" not in proposal:
        return None
    elapsed = proposal["caught_up_seconds"]
    if proposal.get("final_waiting") or elapsed is None or elapsed > deadline:
        return "missed_deadline"
    if elapsed <= 7 * deadline / 10:
        return "early_catch_up"
    return None


class TrialFeedbackError(ValueError):
    """A rejected trial can still report the search it completed."""

    def __init__(self, message, trial):
        super().__init__(message)
        self.trial = trial


def trial_search(proposal, current, place, on_selected=None):
    if proposal is None:
        return dict(status="no_proposal")
    diagnostics, decide = proposal
    decision = decide()
    target = decision.target

    def layout_summary(layout):
        return dict(
            actor=layout.actor.backend,
            actor_gpus=layout.actor.gpus,
            rollout=layout.rollout.backend,
            rollout_gpus=layout.rollout.gpus,
        )

    result = dict(
        status="no_target"
        if target is None
        else "hold"
        if target == current
        else "switch",
        source=layout_summary(current),
        target=layout_summary(target) if target is not None else None,
        reason=decision.reason,
        diagnostics=diagnostics,
    )
    for field in ("split", "actor_evaluations", "rollout_evaluations"):
        if hasattr(decision, field):
            result[field] = getattr(decision, field)
    if on_selected is not None:
        from areal.elastic.reconfigurator_autopilot.evaluator import decision_candidates

        result["candidates"] = decision_candidates(decision)
    if target is not None:
        try:
            place(target)
            if on_selected is not None:
                on_selected(decision)
        except ValueError as exc:
            raise TrialFeedbackError(
                str(exc), json.loads(json.dumps(result), parse_constant=str)
            ) from exc
    # An unbounded pressure can be reported when capacity could not be estimated.
    return json.loads(json.dumps(result), parse_constant=str)


def trial_decision(validate, factory, source):
    """Collect a trial's native search and retain the exact decision for confirmation."""
    decision = None

    def capture(selected):
        nonlocal decision
        if selected.source != source:
            raise ValueError("Trial decision belongs to another source layout")
        decision = selected

    result = validate(factory, on_selected=capture)
    if decision is None:
        raise TrialFeedbackError(
            "Trial returned no selected layout", {"candidates": [], **result}
        )
    return result, decision


@dataclass(frozen=True)
class PollSnapshot:
    """Inputs and policy memory immediately before the poll that requested a search."""

    layout: object
    now: float
    arrivals: tuple
    since_cutover: float
    observation: dict
    state: object

    @classmethod
    def capture(cls, policy, layout, now, arrivals, since_cutover, obs):
        view = obs["workload"]
        return cls(
            layout,
            now,
            arrivals,
            since_cutover,
            deepcopy(obs, {id(view): view}),
            policy.snapshot_state(),
        )

    def trial(self, bind, place, factory, on_selected=None):
        candidate = bind(factory)
        candidate.restore_state(deepcopy(self.state))
        # Workload views are frozen dataclasses. Other inputs belong to this round.
        view = self.observation["workload"]
        obs = deepcopy(self.observation, {id(view): view})
        proposal = candidate.poll(
            self.layout, self.now, self.arrivals, self.since_cutover, obs
        )
        return trial_search(proposal, self.layout, place, on_selected)


@dataclass(frozen=True)
class ReviewRequest:
    observation: dict
    recent: tuple
    events: tuple
    validate: Callable


class AutoPilot:
    def __init__(
        self,
        request_model,
        instructions=None,
        *,
        max_rounds=DEFAULT_MAX_ROUNDS,
        ttft_seconds=5.0,
        tpot_seconds=0.05,
    ):
        if not isinstance(max_rounds, int) or not 1 <= max_rounds <= DEFAULT_MAX_ROUNDS:
            raise ValueError(f"max_rounds must be between 1 and {DEFAULT_MAX_ROUNDS}")
        self.request_model = request_model
        self.ttft_seconds, self.tpot_seconds = ttft_seconds, tpot_seconds
        self.instructions = instructions or elastic_prompt(
            ttft_seconds=ttft_seconds, tpot_seconds=tpot_seconds
        )
        self.last_reviewed_signal = None
        self.reviews_waiting = deque()
        self.max_rounds = max_rounds
        self.record = dict(
            status="running",
            max_rounds=max_rounds,
            trigger="once_per_reconfig_signal",
            calls=[],
            activations=[],
        )
        self.version = 0
        self.factory = self.pending = None
        self.ready_at = 0.0
        self.start_trace()

    def start_trace(self):
        self.confirmed = None
        self.holds = []

    def workload_history(self, view, batches, *, origin=0.0):
        """Window all offers and summarize each actual Actor take since confirmation.

        View and batch times share a clock. Output times use the first offer as zero.
        """
        if self.confirmed is None:
            return {}
        start = self.confirmed["at"]
        now = view.now - origin
        arrivals = sorted(ep.available_at - origin for ep in view.episodes)
        windows = []
        left = start
        index = bisect_right(arrivals, left)
        while left < now:
            right = now if now - left <= 20 + 1e-9 else left + 20
            end = bisect_right(arrivals, right)
            count = end - index
            windows.append(
                dict(
                    start=left,
                    end=right,
                    count=count,
                    tasks_per_s=count / (right - left),
                )
            )
            left, index = right, end

        episodes = {ep.episode_id: ep for ep in view.episodes}
        shapes = []
        for taken, keys in batches:
            if not start < taken - origin <= now:
                continue
            complete = [
                ep
                for key in keys
                if (ep := episodes.get(key)) is not None
                and ep.completed_at is not None
                and ep.completed_at <= view.now
                and ep.completed_turns
            ]
            turns = [turn for ep in complete for turn in ep.completed_turns]
            row = dict(
                at=taken - origin, batch_size=len(keys), observed_tasks=len(complete)
            )
            if turns:
                row.update(
                    avg_rounds=len(turns) / len(complete),
                    avg_input=sum(t.input_tokens for t in turns) / len(turns),
                    avg_output=sum(t.output_tokens for t in turns) / len(turns),
                    avg_tool_s=sum(t.tool_seconds or 0 for t in turns) / len(turns),
                )
            shapes.append(row)
        return dict(
            last_apply=self.confirmed,
            arrival_windows=windows,
            actor_batches=shapes,
            holds=list(self.holds),
        )

    @staticmethod
    def _workload_evidence(snapshot):
        workload = {
            key: snapshot[key]
            for key in (
                "signal_at",
                "rate_10",
                "rate",
                "rate_120",
                "avg_rounds",
                "avg_input",
                "avg_output",
                "avg_tool_s",
                "workload_history",
            )
            if key in snapshot
        }
        signal = snapshot.get("trigger") or {}
        workload["trigger"] = {
            key: signal[key]
            for key in ("rate", "shapes", "rate_delta", "shape_delta")
            if key in signal
        }
        return workload

    def decide_apply(self, snapshot, *, archived_snapshot=False):
        """Decide whether this trigger warrants reconfiguration from the frozen observations."""
        row = dict(signal_at=snapshot["signal_at"])
        if self.confirmed is None and not archived_snapshot:
            return dict(
                row,
                action="apply",
                observation=snapshot,
                model_called=False,
                reason="First trigger: authorize reconfiguration automatically",
            )
        prompt = (
            "You manage autoscaling for a training service. The goal is to meet the service "
            "objectives with fewer GPUs. Each task has two SLO thresholds: "
            f"TTFT of {self.ttft_seconds:g} seconds and TPOT of {1000 * self.tpot_seconds:g} ms/token.\n"
            "For each phase, exclude tasks issued during the first 180 seconds after its "
            "first actual layout switch begins. End the exemption early if another switch "
            "begins; otherwise it continues across phase boundaries. Holding the layout "
            "does not use the exemption. Prefer the higher SLO attainment rate after these "
            "exclusions. Break ties by preferring fewer GPU-hours over the full run.\n"
            "Do these observations show a workload change that warrants a new layout search? "
            "Your only decision is whether the workload has genuinely changed enough to "
            "justify searching for a layout and applying the result. Inspect the sequence of "
            "arrival_windows (task counts and rates) and actor_batches (observed task shapes). "
            "A sustained shift in either rate or shape can justify apply on its own. "
            "Choose hold for transient fluctuations or insufficient workload evidence.\n"
            "The reconfigurator searches in parallel and is responsible for selecting the "
            "config. Apply authorizes it to act on its result. Decide from the workload "
            "observations alone, without requesting, waiting for, or judging a config. "
            "Return only a JSON object with action and a brief reason in English citing "
            "the workload observations."
        )
        try:
            workload = self._workload_evidence(snapshot)
            evidence = json.dumps(workload, allow_nan=False)
            row["observation"] = snapshot
            raw = self.request_model(
                [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": evidence},
                ]
            )
            if not isinstance(raw, str):
                raise ValueError("Expected a JSON text response")
            row["raw"] = raw
            response = json.loads(raw)
            if (
                not isinstance(response, dict)
                or response.get("action") not in ("apply", "hold")
                or not isinstance(response.get("reason"), str)
                or not response["reason"].strip()
            ):
                raise ValueError("Expected apply or hold with a reason")
            row.update(action=response["action"], reason=response["reason"].strip())
        except Exception as exc:
            row.update(
                action="hold", reason="No valid approval received", error=str(exc)
            )
        return row

    def select_layout(self, approval, proposed, evaluations):
        """Resolve a released search to one of its original evaluated layout objects."""
        if approval["action"] != "apply" or proposed is None:
            return proposed
        from areal.elastic.reconfigurator_autopilot.evaluator import (
            CATCH_UP_SECONDS,
            search_feedback,
        )

        rows = search_feedback(evaluations)
        eligible = {i: row for i, row in enumerate(rows, 1) if row["feasible"] is True}
        default = next(
            (i for i, ev in enumerate(evaluations, 1) if ev.layout.key == proposed.key),
            None,
        )
        selection = dict(
            proposed_id=default,
            selected_id=default,
            eligible_ids=list(eligible),
            model_called=False,
            seconds=0.0,
        )
        approval["layout_selection"] = selection
        if not eligible:
            selection["reason"] = (
                "No feasible candidate; retain the optimizer fallback."
            )
            return proposed
        if len(eligible) == 1:
            chosen = next(iter(eligible))
            selection.update(selected_id=chosen, reason="Only feasible candidate.")
            return evaluations[chosen - 1].layout

        prompt = (
            "Choose a layout for this approved autoscaling decision. Aim to sustain "
            "task SLO after recovery using as few GPUs as possible. The first actual "
            "switch in a phase has one recovery exemption, ending at the deadline "
            "or at the next switch, whichever comes first. Each candidate passed the "
            "sampled recovery test and the separate ten-batch SLO test starting empty. "
            "total_recovery_seconds is the entire time including the switch. "
            "deadline_margin_seconds is the time remaining at recovery. Use these "
            "values directly. Future arrivals, phase duration and realized SLO are unknown. "
            "Start with the lowest-GPU feasible option. For a more expensive choice, "
            "including keeping the current layout, identify the specific service risk "
            "that the additional GPUs address. Support it with the measured margin "
            "or ten-batch SLO and the observed workload. Consider intermediate GPU "
            "counts when they address the same risk. Zero switch cost alone does "
            "not justify extra GPUs for the rest of the phase. Return only JSON with "
            "integer candidate_id and a short English reason comparing the alternatives."
        )
        evidence = dict(
            workload=dict(
                self._workload_evidence(approval["observation"]),
                current_layout=approval["observation"].get("current"),
            ),
            recovery_deadline_seconds=CATCH_UP_SECONDS,
            proposed_id=default,
            candidates=[
                dict(
                    candidate_id=i,
                    layout=row["layout"],
                    actor_options=row["actor_options"],
                    rollout_options=row["rollout_options"],
                    gpus=row["actor_gpus"] + row["rollout_gpus"],
                    total_recovery_seconds=row["caught_up_seconds"],
                    deadline_margin_seconds=(
                        CATCH_UP_SECONDS - row["caught_up_seconds"]
                        if row["caught_up_seconds"] is not None
                        else None
                    ),
                    capacity_slo=row["capacity_slo"],
                    capacity_offered=row["capacity_offered"],
                )
                for i, row in eligible.items()
            ],
        )
        start = perf_counter()
        selection["model_called"] = True
        try:
            raw = self.request_model(
                [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": json.dumps(evidence, allow_nan=False)},
                ]
            )
            selection["raw"] = raw
            response = json.loads(raw)
            chosen = response["candidate_id"]
            reason = response["reason"]
            if type(chosen) is not int or chosen not in eligible:
                raise ValueError("Expected an eligible candidate ID")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("Expected a reason for the layout choice")
            selection.update(selected_id=chosen, reason=reason.strip())
            return evaluations[chosen - 1].layout
        except Exception as exc:
            selection.update(
                error=str(exc), reason="Invalid selection; retain optimizer proposal."
            )
            return proposed
        finally:
            selection["seconds"] = perf_counter() - start
            approval["elapsed_seconds"] += selection["seconds"]

    def search(self, decide, observation, signal, *, archived_snapshot=False):
        """Run the search and its AutoPilot decision concurrently."""
        at = observation["now"]
        snapshot = deepcopy(dict(observation, signal_at=at, trigger=signal))
        start = perf_counter()

        def review():
            approval = self.decide_apply(snapshot, archived_snapshot=archived_snapshot)
            approval["review_seconds"] = (
                perf_counter() - start if approval.get("model_called", True) else 0.0
            )
            return approval

        with ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="elastic-approval"
        ) as worker:
            future = worker.submit(review)
            decision = decide()
            elapsed = perf_counter() - start
            approval = future.result()
        approval.update(
            search_seconds=elapsed,
            elapsed_seconds=max(elapsed, approval["review_seconds"]),
        )
        if not archived_snapshot and getattr(decision, "evaluations", None) is not None:
            selected = self.select_layout(
                approval, decision.target, decision.evaluations
            )
            if selected is not None and selected != decision.target:
                changes = {"target": selected}
                if hasattr(decision, "split"):
                    changes["split"] = (selected.actor.gpus, selected.rollout.gpus)
                decision = replace(decision, **changes)
        if not archived_snapshot:
            approval.setdefault("model_called", True)
            if approval["action"] == "apply":
                self.confirmed = dict(
                    at=at,
                    rate=signal.get("rate", observation.get("rate")),
                    shape=signal.get("shapes")
                    or {
                        k: observation[k]
                        for k in ("avg_rounds", "avg_input", "avg_output", "avg_tool_s")
                        if k in observation
                    },
                )
                self.holds.clear()
            else:
                self.holds.append(dict(at=at, reason=approval["reason"]))
        return decision, approval

    def start(self, directory, package, *, base_source=None):
        self.directory = Path(directory) / "reconfigurator-versions"
        self.source = self.directory / "v0"
        self._snapshot(base_source or Path(package.__file__).parent, self.source)
        self.factory = (
            self._load(self.source, lambda factory: None)
            if base_source
            else package.Reconfigurator
        )

    @staticmethod
    def _snapshot(source, dest):
        dest.mkdir(parents=True, exist_ok=False)
        for path in sorted(source.rglob("*.py")):
            target = dest / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)

    def due(self, at, obs):
        if self.record["status"] != "running":
            return False
        signal = obs.get("signal_at")
        if signal is None or signal == self.last_reviewed_signal:
            return False
        start = obs.get("slo_observe_from")
        if obs.get("switching") or start is None or at - start < 30 + self.ttft_seconds:
            return False
        windows = obs.get("slo_windows", ())
        if len(windows) != 3 or any(w["count"] == 0 for w in windows):
            return False
        return all(10 * w["passed"] > 9 * w["count"] for w in windows) or all(
            10 * w["passed"] < 7 * w["count"] for w in windows
        )

    def prepare(self, data, version, validate, *, round_number=1):
        if data["base_version"] != self.version:
            raise ValueError("stale base version")
        edits = data["edits"]
        if not isinstance(edits, list) or not edits:
            raise ValueError("modify needs at least one edit")
        dest = self.directory / f"v{version}-round{round_number}"
        self._snapshot(self.source, dest)
        for edit in edits:
            path = Path(edit["path"])
            if path.is_absolute() or ".." in path.parts or path.suffix != ".py":
                raise ValueError(f"invalid package path: {path}")
            target = dest / path
            old, new = edit["old"], edit["new"]
            if old:
                source = target.read_text()
                if source.count(old) != 1:
                    raise ValueError(f"expected one match in {path}")
                target.write_text(source.replace(old, new, 1))
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("x") as stream:
                    stream.write(new)
        trial = None

        def capture(factory):
            nonlocal trial
            trial = validate(factory)

        factory = self._load(dest, capture)
        return (version, dest, factory), trial

    @staticmethod
    def _load(dest, validate):
        for path in dest.rglob("*.py"):
            compile(path.read_bytes(), str(path), "exec")
        name = f"_areal_reconfigurator_{uuid4().hex}"
        spec = importlib.util.spec_from_file_location(name, dest / "__init__.py")
        package = importlib.util.module_from_spec(spec)
        sys.modules[name] = package
        try:
            spec.loader.exec_module(package)
            validate(package.Reconfigurator)
        except Exception:
            for key in tuple(sys.modules):
                if key == name or key.startswith(name + "."):
                    sys.modules.pop(key)
            raise
        return package.Reconfigurator

    def next_review(self, at, obs, history, events, validate, *, busy=False):
        # Claim the first qualifying windows even while the previous model call runs.
        if self.due(at, obs):
            self.last_reviewed_signal = obs["signal_at"]
            # Include the original signal and its outcome even if a review waited.
            recent_events = tuple(
                e
                for i, e in enumerate(events)
                if e["at"] >= obs["signal_at"] or i >= len(events) - 6
            )
            self.reviews_waiting.append(
                ReviewRequest(obs, tuple(history[-13:]), recent_events, validate)
            )
        if (
            self.reviews_waiting
            and not busy
            and not self.pending
            and at >= self.ready_at
            and self.record["status"] == "running"
        ):
            return self.reviews_waiting.popleft()
        return None

    def review(self, at, request):
        obs = request.observation
        began = perf_counter()
        calls = self.record["calls"]
        evidence = dict(
            at=at,
            signal_at=obs["signal_at"],
            observation=obs,
            recent=request.recent,
            searches=request.events,
            base_version=self.version,
            source={
                str(p.relative_to(self.source)): p.read_text()
                for p in sorted(self.source.rglob("*.py"))
            },
            previous=[
                {
                    k: v
                    for k, v in r.items()
                    if k in ("call", "action", "reason", "error", "result")
                }
                for r in calls
            ],
        )
        rounds = []
        row = dict(
            call=len(calls) + 1,
            at=at,
            signal_at=obs["signal_at"],
            qualified_at=obs.get("now", at),
            base_version=self.version,
            rounds=rounds,
        )
        calls.append(row)
        candidates = {}
        for number in range(1, self.max_rounds + 1):
            evidence.update(
                rounds=[
                    {k: v for k, v in turn.items() if k != "receipt"} for turn in rounds
                ],
                rounds_remaining=self.max_rounds - number + 1,
            )
            turn = dict(round=number)
            try:
                raw = self.request_model(
                    [
                        dict(
                            role="user",
                            content=self.instructions
                            + "\n"
                            + json.dumps(evidence, allow_nan=False),
                        )
                    ]
                )
            except Exception as exc:
                self.record.update(status="error", error=str(exc))
                row["error"] = turn["error"] = str(exc)
                rounds.append(turn)
                break

            rounds.append(turn)
            turn["raw"] = raw
            row["raw"] = raw
            receipt = getattr(self.request_model, "receipt", None)
            if receipt is not None:
                turn["receipt"] = receipt
            try:
                data = json.loads(
                    raw.strip().removeprefix("```json").removesuffix("```")
                )
                action, reason = data["action"], data["reason"]
                turn.update(action=action, reason=reason)
                if action == "noop":
                    row.update(action=action, reason=reason)
                    break
                if action != "modify":
                    raise ValueError("expected noop or modify")
                if "confirm" in data:
                    if (
                        type(data["confirm"]) is not int
                        or data["confirm"] not in candidates
                        or "edits" in data
                    ):
                        raise ValueError(
                            "confirm must name a successful candidate round in this review and omit edits"
                        )
                    self.pending = candidates[data["confirm"]]
                    row.update(
                        action=action,
                        reason=reason,
                        result=dict(
                            prepared_version=row["call"],
                            confirmed_round=data["confirm"],
                        ),
                    )
                    break

                if number == self.max_rounds:
                    raise ValueError("no round remains to confirm a new candidate")
                candidate, trial = self.prepare(
                    data, row["call"], request.validate, round_number=number
                )
                candidates[number] = candidate
                turn.update(candidate_round=number, trial=trial)
            except Exception as exc:
                turn["error"] = str(exc)
                if isinstance(exc, TrialFeedbackError):
                    turn["trial"] = exc.trial
        else:
            row.update(
                action="noop",
                error=rounds[-1].get("error", "candidate was not confirmed"),
            )
        self.ready_at = at + (perf_counter() - began)
        row["ready_at"] = self.ready_at
        return row

    def activate(self, at, bind):
        if self.pending is None or at < self.ready_at:
            return None
        version, source, factory = self.pending
        self.pending = None
        try:
            bound = bind(factory)
        except Exception as exc:
            self.record["calls"][version - 1]["error"] = str(exc)
            return None
        self.version, self.source, self.factory = version, source, factory
        self.record["activations"].append(dict(at=at, version=version))
        return bound
