#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit AReaL + Harbor rollout JSONL dumps and generate alignment reports/plots.

Reads AReaL's ``rollout.dump_to_file=true`` JSONL files under
``<experiment_root>/rollout/<version>/<task_id>.jsonl`` (and optional Harbor
trial directories under ``harbor_trials/``), verifies rollout integrity
(non-empty assistant completions, finite rewards, advancing policy versions),
and exports ``rollout_audit_summary.json``, ``per_step_metrics.csv``, and an
optional PNG reward curve.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_XML_FUNCTION_BLOCK_RE = re.compile(
    r"\A<function=([^>\s]+)>\s*(.*?)\s*</function>\Z",
    re.DOTALL,
)
_SESSION_SLOT_RE = re.compile(
    r"(?P<owner>[^:\s]+):(?P<slot>[0-9]+)(?::[^:\s]+)?-[^:\s]+"
)
_CONTEXT_OVERFLOW_SESSION_RE = re.compile(
    r"Session\s+([^\s]+)\s+exceeded its context window"
)


def parse_session_repeat_slot(session_id: str | None) -> int | None:
    """Extract the original repeat slot index from an AReaL proxy ``session_id``.

    Supports both initial attempts (``<task_id>:<slot>-<nonce>``) and retries
    (``<task_id>:<slot>:<attempt_id>-<nonce>``).
    """
    if not session_id:
        return None
    m = _SESSION_SLOT_RE.fullmatch(session_id)
    return int(m["slot"]) if m else None


def parse_main_log_context_overflow_sessions(
    main_log_path: str | Path,
) -> set[str]:
    """Extract proxy ``session_id`` values that hit context-window overflow warnings."""
    path = Path(main_log_path).expanduser().resolve()
    if not path.is_file():
        return set()
    text = path.read_text(encoding="utf-8", errors="replace")
    return set(_CONTEXT_OVERFLOW_SESSION_RE.findall(text))


def load_session_tracer_groups(
    session_tracer_path: str | Path,
    *,
    role: str | None = "rollout",
) -> dict[int, dict[str, Any]]:
    """Load submission groups from AReaL's ``session_tracer/.../sessions-*.jsonl``."""
    path = Path(session_tracer_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Session tracer file does not exist: {path}")

    groups: dict[int, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if not text:
                continue
            row = json.loads(text)
            if role is not None and row.get("role") not in (None, role):
                continue
            tid_raw = row.get("task_id")
            if tid_raw is None:
                continue
            tid = int(tid_raw)
            grp = groups.setdefault(
                tid,
                {
                    "task_id": tid,
                    "requested_slots": 0,
                    "statuses": set(),
                    "session_ids": [],
                },
            )
            grp["requested_slots"] += 1
            grp["statuses"].add(str(row.get("status") or "unknown"))
            if row.get("session_id") is not None:
                grp["session_ids"].append(row["session_id"])

    for grp in groups.values():
        statuses = grp.pop("statuses")
        grp["statuses"] = sorted(statuses)
        if "accepted" in statuses:
            grp["status"] = "accepted"
        elif statuses:
            grp["status"] = sorted(statuses)[0]
        else:
            grp["status"] = "unknown"
    return groups


def _load_expected_task_ids_file(path: str | Path) -> list[str]:
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Expected eval tasks file does not exist: {p}")
    tasks = [
        line.strip()
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError(f"Expected a nonempty list of unique task IDs in {p}")
    return tasks


def _extract_gen_texts(rec: dict[str, Any]) -> list[str]:
    """Extract assistant generation turn strings from a rollout JSONL record."""
    segs = rec.get("segments")
    if isinstance(segs, list):
        texts = [
            str(s.get("text") or "")
            for s in segs
            if isinstance(s, dict) and s.get("role") == "gen"
        ]
        if texts:
            return texts
    comp = str(rec.get("completion") or "")
    return [comp] if comp else []


def _is_repetitive_generation(text: str, *, min_tokens: int = 40) -> bool:
    """Return True if generated text exhibits degenerate n-gram repetition loops."""
    tokens = text.split()
    if len(tokens) < min_tokens:
        return False
    ngrams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
    if not ngrams:
        return False
    unique_ratio = len(set(ngrams)) / len(ngrams)
    return unique_ratio < 0.50


def _has_malformed_tool_call(gen_texts: list[str]) -> bool:
    """Return True if any generated turn contains an unclosed or unparseable <tool_call>."""
    for text in gen_texts:
        if "<tool_call>" not in text:
            continue
        if text.count("<tool_call>") != text.count("</tool_call>"):
            return True
        for raw in _TOOL_CALL_BLOCK_RE.findall(text):
            stripped = raw.strip()
            if (
                stripped.startswith("<function")
                or "<function=" in stripped
                or "<parameter=" in stripped
            ):
                if _XML_FUNCTION_BLOCK_RE.match(stripped) is None:
                    return True
                continue
            try:
                parsed = json.loads(stripped)
                if not isinstance(parsed, dict):
                    return True
            except Exception:
                return True
    return False


def parse_main_log_step_metrics(main_log_path: str | Path) -> list[dict[str, float]]:
    """Extract per-step PPO stability metrics from AReaL's ``main.log``."""
    path = Path(main_log_path).expanduser().resolve()
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    # Ignore Train step 0/N blocks emitted by eval_before_train (no PPO update).
    blocks = re.split(r"Train step [1-9]\d*/\d+ done\.", text)
    step_metrics: list[dict[str, float]] = []
    patterns = {
        "kl_div_dual_avg": r"kl_div_dual/avg\s*│\s*([0-9.eE+-]+)",
        "behave_imp_weight_avg": r"behave_imp_weight/avg\s*│\s*([0-9.eE+-]+)",
        "entropy_avg": r"ppo_actor/update/entropy/avg\s*│\s*([0-9.eE+-]+)",
        "grad_norm": r"ppo_actor/update/grad_norm\s*│\s*([0-9.eE+-]+)",
        "clip_ratio_avg": r"ppo_actor/update/clip_ratio/avg\s*│\s*([0-9.eE+-]+)",
        "rs_filtered_fraction": r"ppo_actor/update/rs_filtered_fraction\s*│\s*([0-9.eE+-]+)",
        "harbor_pass_ratio": r"rollout/harbor/reward/pass_ratio\s*│\s*([0-9.eE+-]+)",
        "harbor_all_passed": r"rollout/harbor/reward/all_passed\s*│\s*([0-9.eE+-]+)",
    }
    # The stats table is printed right AFTER each "Train step X/Y done." line.
    for block in blocks[1:]:
        entry: dict[str, float] = {}
        for key, pat in patterns.items():
            m = re.search(pat, block)
            if m:
                try:
                    entry[key] = float(m.group(1))
                except ValueError:
                    pass
        if entry:
            step_metrics.append(entry)
    return step_metrics


def detect_collapse_warnings(
    per_version: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Inspect per-version rollout & PPO stats and emit structured RL collapse warnings."""
    warnings: list[dict[str, Any]] = []
    if not per_version:
        return warnings

    init_turns = float(per_version[0].get("mean_turns") or 1.0)
    peak_full_pass = 0.0
    zero_full_pass_streak = 0

    for row in per_version:
        v = int(row["version"])
        rep_rate = float(row.get("repetition_rate") or 0.0)
        mal_rate = float(row.get("malformed_tool_call_rate") or 0.0)
        turns = float(row.get("mean_turns") or 1.0)
        full_pass = row.get("full_pass_rate")
        if full_pass is not None:
            peak_full_pass = max(peak_full_pass, full_pass)

        if rep_rate >= 0.25:
            warnings.append(
                {
                    "version": v,
                    "code": "REPETITION_COLLAPSE",
                    "message": (
                        f"v{v}: degenerate repetition loop detected in "
                        f"{rep_rate * 100:.1f}% of rollouts."
                    ),
                }
            )
        if mal_rate >= 0.30:
            warnings.append(
                {
                    "version": v,
                    "code": "TOOL_CALL_SYNTAX_COLLAPSE",
                    "message": (
                        f"v{v}: malformed/unclosed <tool_call> syntax in "
                        f"{mal_rate * 100:.1f}% of rollouts."
                    ),
                }
            )
        if (
            v > 0
            and init_turns >= 8.0
            and turns <= 4.5
            and (mal_rate >= 0.20 or rep_rate >= 0.15)
        ):
            warnings.append(
                {
                    "version": v,
                    "code": "TURN_FLOOR_COLLAPSE",
                    "message": (
                        f"v{v}: mean_turns collapsed from {init_turns:.2f} to "
                        f"{turns:.2f} alongside syntax/repetition degradation."
                    ),
                }
            )

        if full_pass == 0.0:
            zero_full_pass_streak += 1
        else:
            zero_full_pass_streak = 0
        if peak_full_pass >= 0.20 and zero_full_pass_streak >= 3:
            warnings.append(
                {
                    "version": v,
                    "code": "ZERO_FULL_PASS_STREAK",
                    "message": (
                        f"v{v}: {zero_full_pass_streak} consecutive steps with "
                        f"0% full-pass solve rate (peak was {peak_full_pass * 100:.1f}%)."
                    ),
                }
            )

        entropy = row.get("entropy_avg")
        if entropy is not None and (float(entropy) < 0.05 or float(entropy) > 1.5):
            warnings.append(
                {
                    "version": v,
                    "code": "ENTROPY_ANOMALY",
                    "message": (
                        f"v{v}: policy entropy_avg={float(entropy):.4f} outside "
                        "healthy range [0.05, 1.50]."
                    ),
                }
            )
        kl_dual = row.get("kl_div_dual_avg")
        if kl_dual is not None and float(kl_dual) > 0.05:
            warnings.append(
                {
                    "version": v,
                    "code": "KL_SPIKE",
                    "message": (
                        f"v{v}: kl_div_dual/avg={float(kl_dual):.4f} exceeded 0.05."
                    ),
                }
            )
        grad_norm = row.get("grad_norm")
        if grad_norm is not None and float(grad_norm) > 5.0:
            warnings.append(
                {
                    "version": v,
                    "code": "GRAD_NORM_SPIKE",
                    "message": (
                        f"v{v}: grad_norm={float(grad_norm):.4f} exceeded 5.0."
                    ),
                }
            )

    return warnings


def load_rollout_records(rollout_dir: str | Path) -> list[dict[str, Any]]:
    """Load all dumped AReaL rollout JSONL records grouped by version directory."""
    root = Path(rollout_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Rollout directory does not exist: {root}")

    records: list[dict[str, Any]] = []
    version_dirs = sorted(
        (d for d in root.iterdir() if d.is_dir()),
        key=lambda d: (int(d.name) if d.name.isdigit() else -1, d.name),
    )
    for vdir in version_dirs:
        version_num = int(vdir.name) if vdir.name.isdigit() else -1
        for jsonl_path in sorted(vdir.glob("*.jsonl")):
            with jsonl_path.open(encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    text = line.strip()
                    if not text:
                        continue
                    rec = json.loads(text)
                    rec["_version_dir"] = version_num
                    rec["_source_file"] = str(jsonl_path)
                    rec["_line_no"] = line_no
                    records.append(rec)
    return records


def load_harbor_trial_rewards(trials_dir: str | Path) -> list[dict[str, Any]]:
    """Scan retained Harbor trial directories for verifier ``reward.json``/``reward.txt``."""
    root = Path(trials_dir).expanduser().resolve()
    if not root.is_dir():
        return []

    found: list[dict[str, Any]] = []
    for reward_json in sorted(root.rglob("verifier/reward.json")):
        try:
            payload = json.loads(reward_json.read_text(encoding="utf-8"))
        except Exception:
            continue
        found.append(
            {
                "trial_dir": str(reward_json.parents[1]),
                "rewards": payload,
            }
        )
    if not found:
        for reward_txt in sorted(root.rglob("verifier/reward.txt")):
            try:
                val = float(reward_txt.read_text(encoding="utf-8").strip())
            except Exception:
                continue
            found.append(
                {
                    "trial_dir": str(reward_txt.parents[1]),
                    "rewards": {"reward": val},
                }
            )
    return found


def _finite_grade(value: Any) -> bool:
    return type(value) in (int, float) and abs(value) <= sys.float_info.max


def _grade_error(row: dict[str, Any]) -> str | None:
    """Check all grade inputs before scoring or reconstructing admission."""
    if not _finite_grade(row.get("reward")):
        return "reward must be a finite number"
    if row.get("original_reward") is not None and not _finite_grade(
        row["original_reward"]
    ):
        return "original_reward must be a finite number or null"
    metadata = row.get("metadata")
    if metadata is None:
        return None
    if not isinstance(metadata, dict):
        return "metadata must be an object or null"
    grades = metadata.get("harbor_rewards")
    if grades is None:
        return None
    if not isinstance(grades, dict):
        return "metadata.harbor_rewards must be an object or null"
    for key in ("all_passed", "pass_ratio"):
        if key in grades and not _finite_grade(grades[key]):
            return f"metadata.harbor_rewards.{key} must be a finite number"
    return None


def _session_id(row: dict[str, Any]) -> str:
    metadata = row.get("metadata")
    sid = row.get("session_id")
    if not sid and isinstance(metadata, dict):
        sid = metadata.get("session_id")
    return sid.strip() if isinstance(sid, str) else ""


def _tb1_error(row: dict[str, Any], version: int) -> str | None:
    """Verify the synchronous TB1 recipe's episode and policy join after grade checks."""
    metadata = row.get("metadata") or {}
    task = metadata.get("harbor_task_id")
    if not isinstance(task, str) or not task.strip():
        return "missing harbor_task_id"
    sid = _session_id(row)
    match = _SESSION_SLOT_RE.fullmatch(sid)
    if not match or match["owner"] != str(row.get("task_id")):
        return "missing or unowned proxy session_id"
    if metadata.get("session_id", sid) != sid:
        return "conflicting proxy session_id values"
    # The synchronous recipe has max_head_offpolicyness=0. Directory names alone
    # are insufficient because the dumper groups by the maximum batch version.
    if version < 0 or any(
        type(row.get(key)) is not int or row[key] != version
        for key in ("head_version", "tail_version")
    ):
        return f"generated token versions do not match policy version {version}"
    grades = metadata.get("harbor_rewards") or {}
    verdict = grades.get("all_passed")
    if verdict not in (0, 1):
        return "all_passed must be an explicit binary verdict"
    if "pass_ratio" in grades and not 0 <= grades["pass_ratio"] <= 1:
        return "pass_ratio must lie in [0, 1]"
    if row["reward"] != verdict or row.get("original_reward") not in (None, verdict):
        return "exported reward disagrees with the binary all_passed verdict"
    return None


def summarize_eval_rollouts(
    eval_rollout_dir: str | Path,
    *,
    expected_tasks: set[str] | list[str] | None = None,
    expected_task_count: int | None = None,
    expected_repeats: int | None = None,
    overflow_session_ids: set[str] | None = None,
    strict_tb1: bool = False,
) -> list[dict[str, Any]]:
    """Aggregate held-out ``eval-rollout/<version>/*.jsonl`` with strict completeness checks."""
    root = Path(eval_rollout_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Eval rollout directory does not exist: {root}")

    expected_task_set = set(expected_tasks) if expected_tasks is not None else None
    overflow_ids = overflow_session_ids or set()

    checkpoints: list[dict[str, Any]] = []
    version_dirs = sorted(
        (d for d in root.iterdir() if d.is_dir() and d.name.isdigit()),
        key=lambda d: int(d.name),
    )
    all_sessions: set[str] = set()
    for vdir in version_dirs:
        v = int(vdir.name)
        ckpt_errors: list[str] = []
        seen_sids: set[str] = set()
        duplicate_sessions: list[str] = []
        invalid_grades = 0
        raw_count = 0
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        task_groups: dict[str, int] = {}
        all_rows: list[dict[str, Any]] = []
        for jf in sorted(vdir.glob("*.jsonl")):
            with jf.open(encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    raw_count += 1
                    error = _grade_error(rec)
                    if strict_tb1 and not error:
                        error = _tb1_error(rec, v)
                    if error:
                        invalid_grades += 1
                        ckpt_errors.append(
                            f"eval v{v} group {rec.get('task_id', jf.stem)} at {jf}:{line_no}: {error}."
                        )
                    sid = _session_id(rec)
                    if sid:
                        if sid in seen_sids or (strict_tb1 and sid in all_sessions):
                            duplicate_sessions.append(sid)
                            continue
                        seen_sids.add(sid)
                        all_sessions.add(sid)
                    if error:
                        continue
                    meta = rec.get("metadata") or {}
                    tname = str(
                        meta.get("harbor_task_id") or rec.get("task_id") or jf.stem
                    )
                    if (
                        strict_tb1
                        and task_groups.setdefault(tname, rec["task_id"])
                        != rec["task_id"]
                    ):
                        ckpt_errors.append(
                            f"eval v{v}: {tname!r} spans multiple task groups."
                        )
                    by_task[tname].append(rec)
                    all_rows.append(rec)
        if not raw_count and not strict_tb1:
            continue
        if strict_tb1 and len(task_groups) != len(set(task_groups.values())):
            ckpt_errors.append(
                f"eval v{v}: multiple Harbor tasks share a submission ID."
            )

        if duplicate_sessions:
            ckpt_errors.append(
                f"eval v{v}: found {len(duplicate_sessions)} duplicate session_id(s): "
                f"{duplicate_sessions[:5]}."
            )

        observed_tasks = set(by_task.keys())
        missing_expected_tasks: list[str] = []
        unexpected_tasks: list[str] = []
        if expected_task_set is not None:
            missing_expected_tasks = sorted(expected_task_set - observed_tasks)
            unexpected_tasks = sorted(observed_tasks - expected_task_set)
            if missing_expected_tasks:
                ckpt_errors.append(
                    f"eval v{v}: missing expected task(s): {missing_expected_tasks}."
                )
            if unexpected_tasks:
                ckpt_errors.append(
                    f"eval v{v}: unexpected task(s): {unexpected_tasks}."
                )
        if (
            expected_task_count is not None
            and len(observed_tasks) != expected_task_count
        ):
            ckpt_errors.append(
                f"eval v{v}: expected {expected_task_count} tasks, observed "
                f"{len(observed_tasks)}."
            )

        def _row_effective_pass(r: dict[str, Any]) -> float:
            return 1.0 if float(r["reward"]) >= 1.0 - 1e-6 else 0.0

        def _row_verifier_pass(r: dict[str, Any]) -> float:
            hrew = (r.get("metadata") or {}).get("harbor_rewards") or {}
            ap = float(hrew.get("all_passed", r["reward"]))
            return 1.0 if ap >= 1.0 - 1e-6 else 0.0

        # Validate per-task repeat counts and original repeat slots.
        target_repeats = expected_repeats or max(
            (len(rs) for rs in by_task.values()), default=0
        )
        incomplete_tasks: dict[str, int] = {}
        extra_attempt_tasks: dict[str, int] = {}
        slot_mismatches: list[str] = []
        per_task_slots: dict[str, dict[int, float]] = {}

        for tname, rs in sorted(by_task.items()):
            if len(rs) < target_repeats:
                incomplete_tasks[tname] = len(rs)
            elif expected_repeats is not None and len(rs) > expected_repeats:
                extra_attempt_tasks[tname] = len(rs)

            slots_map: dict[int, float] = {}
            duplicate_slots: list[int] = []
            for r in rs:
                parsed_slot = parse_session_repeat_slot(_session_id(r))
                sample_idx = r.get("sample_idx")
                if sample_idx is not None and (
                    type(sample_idx) is not int or sample_idx < 0
                ):
                    ckpt_errors.append(
                        f"eval v{v}: task {tname!r} has invalid sample_idx."
                    )
                    continue
                if (
                    parsed_slot is not None
                    and sample_idx is not None
                    and parsed_slot != sample_idx
                ):
                    slot_mismatches.append(
                        f"{tname}(sid_slot={parsed_slot},sample_idx={sample_idx})"
                    )
                slot = parsed_slot if parsed_slot is not None else sample_idx
                if slot is None:
                    ckpt_errors.append(
                        f"eval v{v}: task {tname!r} lacks a session repeat slot and sample_idx."
                    )
                    continue
                if slot in slots_map:
                    duplicate_slots.append(slot)
                else:
                    slots_map[slot] = _row_effective_pass(r)
            if duplicate_slots:
                ckpt_errors.append(
                    f"eval v{v}: task {tname!r} has duplicate repeat slot(s) "
                    f"{sorted(set(duplicate_slots))}."
                )
            expected_slot_set = set(range(target_repeats))
            if set(slots_map) != expected_slot_set:
                ckpt_errors.append(
                    f"eval v{v}: task {tname!r} has repeat slots "
                    f"{sorted(slots_map)}, expected {sorted(expected_slot_set)}."
                )
            per_task_slots[tname] = slots_map

        if incomplete_tasks:
            ckpt_errors.append(
                f"eval v{v}: incomplete task attempt counts (expected {target_repeats}): "
                f"{incomplete_tasks}."
            )
        if extra_attempt_tasks:
            ckpt_errors.append(
                f"eval v{v}: extra task attempt counts (expected {expected_repeats}): "
                f"{extra_attempt_tasks}."
            )
        if slot_mismatches:
            ckpt_errors.append(
                f"eval v{v}: sample_idx differs from session_id repeat slot on "
                f"{len(slot_mismatches)} row(s): {slot_mismatches[:5]}."
            )

        # Compute both equal-task pass@1 and pooled pass@1 explicitly.
        task_means = [
            sum(_row_effective_pass(r) for r in rs) / len(rs)
            for _, rs in sorted(by_task.items())
            if rs
        ]
        equal_task_pass1 = sum(task_means) / len(task_means) if task_means else 0.0
        pooled_pass1 = (
            sum(_row_effective_pass(r) for r in all_rows) / len(all_rows)
            if all_rows
            else 0.0
        )
        verifier_pass1 = (
            sum(_row_verifier_pass(r) for r in all_rows) / len(all_rows)
            if all_rows
            else 0.0
        )

        # Compute repeat-wise means and SE strictly across complete original slots.
        expected_slot_indices = list(range(target_repeats))
        repeat_means: list[float] = []
        complete_slots = not ckpt_errors
        if complete_slots:
            for slot in expected_slot_indices:
                vals = [per_task_slots[t][slot] for t in sorted(by_task)]
                repeat_means.append(sum(vals) / len(vals))

        if len(repeat_means) > 1:
            rep_mean = sum(repeat_means) / len(repeat_means)
            var = sum((x - rep_mean) ** 2 for x in repeat_means) / (
                len(repeat_means) - 1
            )
            se_pass1 = math.sqrt(var / len(repeat_means))
        else:
            se_pass1 = 0.0

        eval_overrides = [
            {
                "task_id": str(
                    (r.get("metadata") or {}).get("harbor_task_id")
                    or r.get("task_id")
                    or ""
                ),
                "session_id": r.get("session_id"),
                "effective_reward": float(r["reward"]),
                "verifier_all_passed": _row_verifier_pass(r),
            }
            for r in all_rows
            if abs(_row_effective_pass(r) - _row_verifier_pass(r)) > 1e-6
        ]
        eval_overflow_events = len(seen_sids & overflow_ids)

        pass_ratios = [
            float(
                ((r.get("metadata") or {}).get("harbor_rewards") or {}).get(
                    "pass_ratio", r["reward"]
                )
            )
            for r in all_rows
        ]
        turns = [len(_extract_gen_texts(r)) for r in all_rows]
        per_task = {
            tname: (
                f"{sum(1 for r in rs if _row_effective_pass(r) >= 1.0 - 1e-6)}/{len(rs)}"
            )
            for tname, rs in sorted(by_task.items())
        }

        # Never publish a score computed by dropping ungraded or missing attempts.
        def _score(value: float) -> float | None:
            return round(value, 6) if complete_slots else None

        checkpoints.append(
            {
                "update": v,
                "n_tasks": len(by_task),
                "n_rollouts": len(all_rows),
                "n_raw_rollouts": raw_count,
                "duplicate_session_count": len(duplicate_sessions),
                "invalid_grade_count": invalid_grades,
                "incomplete_tasks": incomplete_tasks,
                "extra_attempt_tasks": extra_attempt_tasks,
                "missing_expected_tasks": missing_expected_tasks,
                "unexpected_tasks": unexpected_tasks,
                "complete_repeats": complete_slots,
                "repeat_pass1": [round(x, 6) for x in repeat_means],
                "mean_pass1": _score(equal_task_pass1),
                "equal_task_pass1": _score(equal_task_pass1),
                "pooled_pass1": _score(pooled_pass1),
                "verifier_pass1": _score(verifier_pass1),
                "se_pass1": round(se_pass1, 6) if complete_slots else None,
                "mean_pass_ratio": _score(sum(pass_ratios) / len(pass_ratios))
                if pass_ratios
                else None,
                "mean_turns": round(sum(turns) / len(turns), 2) if turns else 1.0,
                "reward_override_count": None
                if invalid_grades
                else len(eval_overrides),
                "context_overflow_event_count": eval_overflow_events,
                "per_task": per_task if complete_slots else {},
                "audit_errors": ckpt_errors,
            }
        )
    return checkpoints


def _check_concat_exports(
    groups: dict[int | str, list[dict[str, Any]]],
    tracer: dict[int, dict[str, Any]] | None,
) -> list[str]:
    """Validate one export per proxy session and original submission slot.

    The tracer uses its own integer session IDs. Join by submission task_id
    and use proxy IDs for slot checks. Training sample_idx is re-numbered
    when rejected members disappear from the exported batch.
    """
    errors: list[str] = []
    sessions: set[str] = set()
    for tid, rows in groups.items():
        trace = tracer.get(tid) if tracer is not None and isinstance(tid, int) else None
        requested = int(trace["requested_slots"]) if trace is not None else None
        if requested is not None and len(rows) > requested:
            errors.append(
                f"Train group {tid} exported {len(rows)} rows for {requested} requested slots."
            )
        slots: set[int] = set()
        for row in rows:
            sid = _session_id(row)
            if not sid:
                if tracer is not None:
                    errors.append(f"Train group {tid} has a missing session_id.")
                continue
            if sid in sessions:
                errors.append(f"Train group {tid} has duplicate session_id {sid!r}.")
            sessions.add(sid)
            match = _SESSION_SLOT_RE.fullmatch(sid)
            if match:
                slot = int(match["slot"])
                if match["owner"] != str(tid):
                    errors.append(
                        f"Train session {sid!r} does not belong to group {tid}."
                    )
            elif requested == 1 and re.fullmatch(rf"{tid}(?::[^:\s-]+)?-[^:\s]+", sid):
                # Without a sample index, the proxy appends only the optional
                # retry ID. Numeric slots are always handled above.
                slot = 0
            else:
                if tracer is not None:
                    errors.append(
                        f"Train group {tid} has malformed session_id {sid!r}."
                    )
                continue
            if slot in slots:
                errors.append(f"Train group {tid} exported duplicate slot {slot}.")
            if requested is not None and slot >= requested:
                errors.append(f"Train group {tid} exported out-of-range slot {slot}.")
            slots.add(slot)
    return errors


def audit_rollouts(
    records: list[dict[str, Any]],
    *,
    expected_min_versions: int = 1,
    expected_accepted_groups: int | None = None,
    expected_group_size: int | None = None,
    held_out_tasks: set[str] | None = None,
    main_log_metrics: list[dict[str, float]] | None = None,
    eval_checkpoints: list[dict[str, Any]] | None = None,
    expected_eval_checkpoints: list[int] | set[int] | None = None,
    session_tracer_groups: dict[int, dict[str, Any]] | None = None,
    overflow_session_ids: set[str] | None = None,
    min_reward_spread: float = 1e-6,
    export_style: Literal["concat", "individual"] = "concat",
) -> dict[str, Any]:
    """Validate rollout integrity, reconcile populations, and detect RL collapse."""
    if export_style not in ("concat", "individual"):
        raise ValueError(f"Unknown export style: {export_style!r}")
    if not records:
        return {
            "passed": False,
            "errors": ["No rollout records found."],
            "collapse_warnings": [],
            "total_records": 0,
            "versions": [],
            "per_version": [],
        }

    errors: list[str] = []
    strict_tb1 = expected_accepted_groups is not None
    if strict_tb1 and export_style != "concat":
        errors.append("TB1 admission requires concat exports.")
    if (strict_tb1 or expected_group_size is not None) and not session_tracer_groups:
        errors.append("Expected a nonempty session tracer for group checks.")
    by_version: dict[int, list[dict[str, Any]]] = defaultdict(list)
    overflow_ids = overflow_session_ids or set()

    def _group_key(row: dict[str, Any]) -> int | str:
        tid = row.get("task_id")
        if isinstance(tid, int) or (isinstance(tid, str) and tid.isdigit()):
            return int(tid)
        return f"file:{row.get('_source_file', '')}"

    invalid_versions: set[int] = set()
    invalid_groups: set[int | str] = set()
    group_versions: dict[int, set[int]] = defaultdict(set)
    group_tasks: dict[int, str] = {}
    non_finite_rewards = 0
    zero_completion_rows = 0
    invalid_seqlen_rows = 0

    for index, rec in enumerate(records, 1):
        v = int(rec.get("_version_dir", rec.get("tail_version", -1)))
        group = _group_key(rec)
        if isinstance(group, int):
            group_versions[group].add(v)
        error = _grade_error(rec)
        if strict_tb1 and not error:
            error = _tb1_error(rec, v)
            if not error and isinstance(group, int):
                task_name = rec["metadata"]["harbor_task_id"]
                if group_tasks.setdefault(group, task_name) != task_name:
                    error = "multiple Harbor tasks share a submission ID"
                if held_out_tasks and task_name in held_out_tasks:
                    error = f"held-out task {task_name!r} found in training exports"
        if error:
            invalid_versions.add(v)
            invalid_groups.add(group)
            if not _finite_grade(rec.get("reward")):
                non_finite_rewards += 1
            errors.append(
                f"Train v{v} group {group} at {rec.get('_source_file', '<input>')}:"
                f"{rec.get('_line_no', index)}: {error}."
            )
        # Keep every export for raw counts and slot reconciliation.
        by_version[v].append(rec)

        seqlen = int(rec.get("seqlen") or 0)
        prompt_len = int(rec.get("prompt_len") or 0)
        completion = rec.get("completion")
        if seqlen <= prompt_len:
            invalid_seqlen_rows += 1
        if not completion:
            zero_completion_rows += 1

    if invalid_seqlen_rows > 0:
        errors.append(
            f"Found {invalid_seqlen_rows} rollout rows with seqlen <= prompt_len (no trainable tokens)."
        )
    if zero_completion_rows > 0:
        errors.append(
            f"Found {zero_completion_rows} rollout rows with empty completion text."
        )

    sorted_versions = sorted(by_version.keys())
    if len(sorted_versions) < expected_min_versions:
        errors.append(
            f"Expected at least {expected_min_versions} policy versions, observed "
            f"{len(sorted_versions)} ({sorted_versions})."
        )

    # Global submission-group reconstruction (grouped by submission task_id within run).
    split_groups = {tid for tid, vs in group_versions.items() if len(vs) > 1}
    exported_groups: dict[int | str, list[dict[str, Any]]] = defaultdict(list)
    all_reward_overrides: list[dict[str, Any]] = []
    total_context_overflow_events = 0
    total_verifier_passes = 0
    total_effective_passes = 0
    accepted_verifier_passes = 0
    accepted_effective_passes = 0
    total_accepted_groups = 0
    total_rejected_all0_groups = 0
    total_rejected_all1_groups = 0
    total_rejected_other_groups = 0
    total_accepted_exported_rows = 0

    def _admission_reward(r: dict[str, Any]) -> float:
        orig = r.get("original_reward")
        return float(r["reward"] if orig is None else orig)

    def _verifier_all_passed(r: dict[str, Any]) -> float:
        hrew = (r.get("metadata") or {}).get("harbor_rewards") or {}
        return 1.0 if hrew.get("all_passed", r["reward"]) >= 1.0 - 1e-6 else 0.0

    def _effective_all_passed(r: dict[str, Any]) -> float:
        return 1.0 if r["reward"] >= 1.0 - 1e-6 else 0.0

    def _classify_group(grp_rows: list[dict[str, Any]]) -> str | None:
        tid = _group_key(grp_rows[0])
        if tid in split_groups:
            return None
        if export_style == "individual":
            # Individual turns are not independent attempts. Use the recorded
            # decision, since the TB1 mixed-group rule does not apply here.
            if not isinstance(tid, int) or not session_tracer_groups:
                return None
            status = session_tracer_groups.get(tid, {}).get("status")
            if status not in ("accepted", "rejected"):
                return None
            return "accepted" if status == "accepted" else "rejected_other"
        vals = [_admission_reward(r) for r in grp_rows]
        if (max(vals) - min(vals)) > float(min_reward_spread):
            return "accepted"
        if all(x <= 1e-6 for x in vals):
            return "rejected_all0"
        if all(x >= 1.0 - 1e-3 for x in vals):
            return "rejected_all1"
        return "rejected_other"

    per_version: list[dict[str, Any]] = []
    for idx, v in enumerate(sorted_versions):
        rows = by_version[v]
        # Never report a score or group decision from a partial population.
        complete = v not in invalid_versions
        prompt_lens = [int(r.get("prompt_len") or 0) for r in rows]
        comp_lens = [
            max(0, int(r.get("seqlen") or 0) - int(r.get("prompt_len") or 0))
            for r in rows
        ]
        turns: list[int] = []
        repetitive_rows = 0
        malformed_tool_rows = 0
        v_overrides = 0
        v_overflow_events = 0
        v_groups: dict[int | str, list[dict[str, Any]]] = defaultdict(list)

        for r in rows:
            tid_key = _group_key(r)
            v_groups[tid_key].append(r)
            exported_groups[tid_key].append(r)

            gen_texts = _extract_gen_texts(r)
            turns.append(len(gen_texts))
            if any(_is_repetitive_generation(t) for t in gen_texts):
                repetitive_rows += 1
            if _has_malformed_tool_call(gen_texts):
                malformed_tool_rows += 1

            sid = _session_id(r)
            if sid and sid in overflow_ids:
                v_overflow_events += 1
                total_context_overflow_events += 1

            if complete:
                vp = _verifier_all_passed(r)
                ep = _effective_all_passed(r)
                if vp >= 1.0 - 1e-6:
                    total_verifier_passes += 1
                if ep >= 1.0 - 1e-6:
                    total_effective_passes += 1
                if abs(vp - ep) > 1e-6:
                    v_overrides += 1
                    all_reward_overrides.append(
                        {
                            "version": v,
                            "task_id": r.get("task_id"),
                            "harbor_task_id": (r.get("metadata") or {}).get(
                                "harbor_task_id"
                            ),
                            "session_id": sid or None,
                            "verifier_all_passed": vp,
                            "effective_reward": float(r["reward"]),
                        }
                    )

        v_acc_groups = 0
        v_rej_all0 = 0
        v_rej_all1 = 0
        v_rej_other = 0
        v_acc_rows = 0
        admission_known = complete
        for grp_rows in v_groups.values() if complete else ():
            status = _classify_group(grp_rows)
            if status is None:
                admission_known = False
                break
            if status == "accepted":
                v_acc_groups += 1
                v_acc_rows += len(grp_rows)
                for r in grp_rows:
                    if _verifier_all_passed(r) >= 1.0 - 1e-6:
                        accepted_verifier_passes += 1
                    if _effective_all_passed(r) >= 1.0 - 1e-6:
                        accepted_effective_passes += 1
            elif status == "rejected_all0":
                v_rej_all0 += 1
            elif status == "rejected_all1":
                v_rej_all1 += 1
            else:
                v_rej_other += 1
        total_accepted_groups += v_acc_groups
        total_rejected_all0_groups += v_rej_all0
        total_rejected_all1_groups += v_rej_all1
        total_rejected_other_groups += v_rej_other
        total_accepted_exported_rows += v_acc_rows

        mean_reward = mean_pass_ratio = verifier_full_pass_rate = (
            effective_full_pass_rate
        ) = None
        if complete:
            mean_reward = round(sum(r["reward"] for r in rows) / len(rows), 6)
            pass_ratio_vals = [
                hrew["pass_ratio"]
                for r in rows
                for hrew in [(r.get("metadata") or {}).get("harbor_rewards") or {}]
                if "pass_ratio" in hrew
            ]
            mean_pass_ratio = (
                round(sum(pass_ratio_vals) / len(pass_ratio_vals), 6)
                if pass_ratio_vals
                else mean_reward
            )
            verifier_full_pass_rate = round(
                sum(map(_verifier_all_passed, rows)) / len(rows), 6
            )
            effective_full_pass_rate = round(
                sum(map(_effective_all_passed, rows)) / len(rows), 6
            )
        row_entry: dict[str, Any] = {
            "version": v,
            "num_records": len(rows),
            "unique_task_ids": len(v_groups),
            "accepted_groups": v_acc_groups if admission_known else None,
            "accepted_group_exported_rows": v_acc_rows if admission_known else None,
            "rejected_all0_groups": v_rej_all0 if admission_known else None,
            "rejected_all1_groups": v_rej_all1 if admission_known else None,
            "rejected_other_groups": v_rej_other if admission_known else None,
            "mean_reward": mean_reward,
            "effective_reward_mean": mean_reward,
            "mean_pass_ratio": mean_pass_ratio,
            "full_pass_rate": effective_full_pass_rate,
            "effective_full_pass_rate": effective_full_pass_rate,
            "verifier_full_pass_rate": verifier_full_pass_rate,
            "reward_override_count": v_overrides if complete else None,
            "context_overflow_event_count": v_overflow_events,
            "mean_prompt_len": round(sum(prompt_lens) / len(prompt_lens), 2),
            "mean_completion_len": round(sum(comp_lens) / len(comp_lens), 2),
            "mean_turns": round(sum(turns) / len(turns), 2) if turns else 1.0,
            "repetition_rate": round(repetitive_rows / len(rows), 4),
            "malformed_tool_call_rate": round(malformed_tool_rows / len(rows), 4),
        }
        if main_log_metrics and idx < len(main_log_metrics):
            step_m = main_log_metrics[idx]
            for key in (
                "entropy_avg",
                "kl_div_dual_avg",
                "behave_imp_weight_avg",
                "grad_norm",
                "clip_ratio_avg",
                "rs_filtered_fraction",
            ):
                if key in step_m:
                    row_entry[key] = round(step_m[key], 6)
        per_version.append(row_entry)

    # Reconcile against session_tracer when provided (captures zero-row groups too).
    admission_known = all(r["accepted_groups"] is not None for r in per_version)
    requested_slots: int | None = None
    zero_row_submitted_groups: list[int] = []
    tracer_reconciliation: dict[str, Any] | None = None
    export_errors = (
        _check_concat_exports(exported_groups, session_tracer_groups)
        if export_style == "concat"
        else []
    )
    for tid in sorted(split_groups.intersection(session_tracer_groups or {})):
        export_errors.append(
            f"Train group {tid} spans multiple policy versions: "
            f"{sorted(group_versions[tid])}."
        )
    if session_tracer_groups is not None:
        requested_slots = sum(
            int(g["requested_slots"]) for g in session_tracer_groups.values()
        )
        exported_int_tids = {k for k in exported_groups if isinstance(k, int)}
        tracer_tids = set(session_tracer_groups.keys())
        untraced = sorted(str(t) for t in exported_groups if t not in tracer_tids)
        if untraced:
            export_errors.append(
                f"Exported {len(untraced)} group(s) missing from session tracer: {untraced[:5]}."
            )
        zero_row_submitted_groups = sorted(tracer_tids - exported_int_tids)
        mismatches: list[dict[str, Any]] = []
        traced_sessions: set[str] = set()
        for tid, tgrp in sorted(session_tracer_groups.items()):
            if (
                expected_group_size is not None
                and tgrp["requested_slots"] != expected_group_size
            ):
                export_errors.append(
                    f"Train group {tid} has {tgrp['requested_slots']} traced slots, expected {expected_group_size}."
                )
            if strict_tb1:
                if tgrp.get("statuses") not in (["accepted"], ["rejected"]):
                    export_errors.append(
                        f"Train group {tid} lacks a consistent final tracer status."
                    )
                if len(tgrp.get("session_ids", [])) != tgrp["requested_slots"]:
                    export_errors.append(
                        f"Train group {tid} has missing tracer session IDs."
                    )
            for session_id in tgrp.get("session_ids", []):
                if str(session_id) in traced_sessions:
                    export_errors.append(
                        f"Duplicate session tracer ID {session_id} in group {tid}."
                    )
                traced_sessions.add(str(session_id))
            if tid in invalid_groups or tid in split_groups:
                continue
            tracer_status = tgrp.get("status")
            if tid in exported_groups:
                reconstructed = (
                    "accepted"
                    if _classify_group(exported_groups[tid]) == "accepted"
                    else "rejected"
                )
            else:
                reconstructed = "rejected"
            if tracer_status in ("accepted", "rejected") and (
                tracer_status != reconstructed
            ):
                mismatches.append(
                    {
                        "task_id": tid,
                        "tracer_status": tracer_status,
                        "reconstructed_status": reconstructed,
                    }
                )
        tracer_reconciliation = {
            "submitted_groups": len(session_tracer_groups),
            "requested_slots": requested_slots,
            "exported_rows": len(records),
            "absent_slots": requested_slots - len(records)
            if export_style == "concat" and not export_errors
            else None,
            "zero_row_submitted_groups": zero_row_submitted_groups,
            "tracer_accepted_groups": sum(
                1
                for g in session_tracer_groups.values()
                if g.get("status") == "accepted"
            ),
            "reconstructed_accepted_groups": total_accepted_groups
            if export_style == "concat" and admission_known
            else None,
            "mismatches": mismatches,
        }
        if mismatches:
            errors.append(
                f"Session tracer disagreed with reconstructed admission on "
                f"{len(mismatches)} group(s): {mismatches[:5]}."
            )
        if strict_tb1:
            for key in ("tracer_accepted_groups", "reconstructed_accepted_groups"):
                count = tracer_reconciliation[key]
                if count != expected_accepted_groups:
                    errors.append(
                        f"Expected {expected_accepted_groups} accepted groups, {key}={count}."
                    )

    errors.extend(export_errors)

    # Propagate eval checkpoint audit errors and check exact expected checkpoints.
    if eval_checkpoints:
        for ck in eval_checkpoints:
            for ck_err in ck.get("audit_errors") or []:
                errors.append(str(ck_err))
        if expected_eval_checkpoints is not None:
            expected_ckpt_set = {int(x) for x in expected_eval_checkpoints}
            observed_ckpt_set = {int(ck["update"]) for ck in eval_checkpoints}
            if len(observed_ckpt_set) != len(eval_checkpoints):
                errors.append("Duplicate evaluation checkpoint directories.")
            missing_ckpts = sorted(expected_ckpt_set - observed_ckpt_set)
            unexpected_ckpts = sorted(observed_ckpt_set - expected_ckpt_set)
            if missing_ckpts:
                errors.append(f"Missing expected eval checkpoint(s): {missing_ckpts}.")
            if unexpected_ckpts:
                errors.append(f"Unexpected eval checkpoint(s): {unexpected_ckpts}.")
            if strict_tb1:
                # A fixed batch of admitted groups precedes each policy update.
                updates = max(expected_ckpt_set)
                if updates <= 0 or sorted_versions != list(range(updates)):
                    errors.append(f"Expected train versions 0 through {updates - 1}.")
                elif any(
                    row["accepted_groups"] is None
                    or row["accepted_groups"] * updates != expected_accepted_groups
                    for row in per_version
                ):
                    errors.append("Unequal accepted groups per policy update.")
    elif eval_checkpoints is not None and not expected_eval_checkpoints:
        errors.append("No evaluation checkpoints found in the supplied directory.")
    elif expected_eval_checkpoints:
        errors.append(
            f"Missing expected eval checkpoints {sorted(expected_eval_checkpoints)}: "
            "no eval checkpoints were loaded."
        )

    collapse_warnings = detect_collapse_warnings(per_version)
    population_summary: dict[str, Any] = {
        "requested_slots": requested_slots,
        "exported_rows": len(records),
        "exported_groups": len(exported_groups),
        "accepted_groups": total_accepted_groups if admission_known else None,
        "accepted_group_exported_rows": total_accepted_exported_rows
        if admission_known
        else None,
        "rejected_all0_groups": total_rejected_all0_groups if admission_known else None,
        "rejected_all1_groups": total_rejected_all1_groups if admission_known else None,
        "rejected_other_groups": total_rejected_other_groups
        if admission_known
        else None,
        "zero_row_submitted_groups": zero_row_submitted_groups,
        "exported_verifier_passes": total_verifier_passes
        if not invalid_groups
        else None,
        "exported_effective_passes": total_effective_passes
        if not invalid_groups
        else None,
        "accepted_verifier_passes": accepted_verifier_passes
        if admission_known
        else None,
        "accepted_effective_passes": accepted_effective_passes
        if admission_known
        else None,
        "reward_override_count": len(all_reward_overrides)
        if not invalid_groups
        else None,
        "context_overflow_event_count": (
            total_context_overflow_events if overflow_session_ids is not None else None
        ),
    }
    result: dict[str, Any] = {
        "passed": len(errors) == 0,
        "export_style": export_style,
        "errors": errors,
        "collapse_warnings": collapse_warnings,
        "total_records": len(records),
        "versions": sorted_versions,
        "non_finite_rewards": non_finite_rewards,
        "invalid_seqlen_rows": invalid_seqlen_rows,
        "zero_completion_rows": zero_completion_rows,
        "population_summary": population_summary,
        "reward_override_count": population_summary["reward_override_count"],
        "reward_overrides": [] if invalid_groups else all_reward_overrides,
        "per_version": per_version,
    }
    if tracer_reconciliation is not None:
        result["tracer_reconciliation"] = tracer_reconciliation
    if eval_checkpoints:
        result["eval_checkpoints"] = eval_checkpoints
    return result


def write_audit_outputs(
    summary: dict[str, Any],
    output_dir: str | Path,
    *,
    plot_curve: bool = True,
) -> dict[str, str]:
    """Write JSON summary, per-step CSV, and optional reward curve PNG."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}

    json_path = out / "rollout_audit_summary.json"
    png_path = out / "harbor_tbench_reward.png"
    # Invalidate the previous audit's curve if a rerun fails or disables plots.
    if json_path.is_file():
        png_path.unlink(missing_ok=True)
        if not summary.get("eval_checkpoints"):
            (out / "eval_metrics.csv").unlink(missing_ok=True)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    written["summary_json"] = str(json_path)

    csv_path = out / "per_step_metrics.csv"
    rows = summary.get("per_version") or []
    fieldnames = [
        "version",
        "num_records",
        "unique_task_ids",
        "accepted_groups",
        "accepted_group_exported_rows",
        "mean_reward",
        "mean_pass_ratio",
        "full_pass_rate",
        "effective_full_pass_rate",
        "verifier_full_pass_rate",
        "reward_override_count",
        "context_overflow_event_count",
        "mean_prompt_len",
        "mean_completion_len",
        "mean_turns",
        "repetition_rate",
        "malformed_tool_call_rate",
        "entropy_avg",
        "kl_div_dual_avg",
        "behave_imp_weight_avg",
        "grad_norm",
        "clip_ratio_avg",
        "rs_filtered_fraction",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    written["metrics_csv"] = str(csv_path)

    eval_ckpts = summary.get("eval_checkpoints") or []
    if eval_ckpts:
        eval_csv = out / "eval_metrics.csv"
        eval_fields = [
            "update",
            "n_tasks",
            "n_rollouts",
            "invalid_grade_count",
            "mean_pass1",
            "equal_task_pass1",
            "pooled_pass1",
            "verifier_pass1",
            "se_pass1",
            "mean_pass_ratio",
            "mean_turns",
            "reward_override_count",
            "context_overflow_event_count",
        ]
        with eval_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=eval_fields)
            writer.writeheader()
            for ck in eval_ckpts:
                writer.writerow({k: ck.get(k, "") for k in eval_fields})
        written["eval_metrics_csv"] = str(eval_csv)

    if plot_curve and rows and summary["passed"]:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            xs = [r["version"] for r in rows]
            ys = [r.get("mean_pass_ratio", r["mean_reward"]) for r in rows]
            eff_passes = [
                r.get("effective_full_pass_rate", r["full_pass_rate"]) for r in rows
            ]
            ver_passes = [
                r.get("verifier_full_pass_rate", r["full_pass_rate"]) for r in rows
            ]
            pop = summary.get("population_summary") or {}
            total_overrides = int(summary.get("reward_override_count") or 0)
            turns = [float(r.get("mean_turns") or 1.0) for r in rows]
            degen = [
                max(
                    float(r.get("repetition_rate") or 0.0),
                    float(r.get("malformed_tool_call_rate") or 0.0),
                )
                for r in rows
            ]
            collapse_versions = {
                int(w["version"])
                for w in (summary.get("collapse_warnings") or [])
                if "version" in w
            }
            upper_y = max(
                1.08,
                max(
                    max(ys, default=0.0),
                    max(eff_passes, default=0.0),
                    max(ver_passes, default=0.0),
                )
                * 1.15,
            )

            if eval_ckpts:
                fig, (ax0, ax1, ax2) = plt.subplots(
                    3,
                    1,
                    figsize=(9.8, 9.8),
                    sharex=True,
                    gridspec_kw={"height_ratios": [1.25, 1.2, 0.95]},
                )
                ex = [c["update"] for c in eval_ckpts]
                ep1 = [c["mean_pass1"] for c in eval_ckpts]
                ese = [c["se_pass1"] for c in eval_ckpts]
                epr = [c["mean_pass_ratio"] for c in eval_ckpts]
                ax0.errorbar(
                    ex,
                    ep1,
                    yerr=ese,
                    marker="o",
                    capsize=4,
                    linewidth=2.2,
                    color="tab:blue",
                    label="Held-out pass@1 (± SE across repeats)",
                )
                ax0.plot(
                    ex,
                    epr,
                    marker="D",
                    linestyle="--",
                    linewidth=1.8,
                    color="tab:orange",
                    label="Held-out diagnostic pass_ratio",
                )
                for x_val, y_val, se_val in zip(ex, ep1, ese):
                    ax0.annotate(
                        f"{y_val * 100:.1f}%",
                        (x_val, max(0.04, y_val - se_val - 0.065)),
                        ha="center",
                        fontsize=8.5,
                        color="tab:blue",
                        fontweight="bold",
                    )
                ax0.set_ylabel("Held-Out Eval Score")
                ax0.set_ylim(0.0, 1.08)
                ax0.set_title("AReaL + Harbor · Held-out task performance")
                ax0.grid(True, alpha=0.3)
                ax0.legend(loc="upper right")
            else:
                fig, (ax1, ax2) = plt.subplots(
                    2,
                    1,
                    figsize=(8.8, 7.0),
                    sharex=True,
                    gridspec_kw={"height_ratios": [1.3, 1.0]},
                )

            ax1.plot(
                xs,
                ys,
                marker="o",
                label="Exported train mean pass_ratio (diagnostic)",
                linewidth=1.8,
            )
            ax1.plot(
                xs,
                eff_passes,
                marker="s",
                linestyle="--",
                label=(
                    f"Exported effective reward=1.0 rate "
                    f"({total_overrides} reward overrides)"
                ),
                linewidth=1.7,
            )
            if total_overrides > 0:
                ax1.plot(
                    xs,
                    ver_passes,
                    marker=".",
                    linestyle=":",
                    color="tab:purple",
                    label="Exported verifier all_passed=1.0 rate (pre-override)",
                    linewidth=1.4,
                )
            for cv in sorted(collapse_versions):
                ax1.axvspan(cv - 0.35, cv + 0.35, color="red", alpha=0.12)
                ax2.axvspan(cv - 0.35, cv + 0.35, color="red", alpha=0.12)
            pop_bits: list[str] = []
            if pop.get("requested_slots") is not None:
                pop_bits.append(f"{pop['requested_slots']:,} requested")
            pop_bits.append(f"{pop.get('exported_rows', len(rows)):,} exported")
            if pop.get("accepted_groups"):
                pop_bits.append(
                    f"{pop.get('accepted_group_exported_rows', 0):,} exported in "
                    f"{pop['accepted_groups']} accepted groups"
                )
            ax1.set_title(
                "Exported Training Rollouts (all dumped groups, incl. filter rejects)\n"
                f"({', '.join(pop_bits)})",
                fontsize=9.5,
            )
            ax1.set_ylabel("Exported Train Score")
            ax1.set_ylim(0.0, upper_y)
            ax1.grid(True, alpha=0.3)
            ax1.legend(loc="upper right", fontsize=8.5)

            l1 = ax2.plot(
                xs,
                turns,
                marker="^",
                color="tab:green",
                linewidth=1.8,
                label="Mean turns / episode",
            )
            ax2.set_xlabel("Policy Version / RL Update")
            ax2.set_ylabel("Mean Turns", color="tab:green")
            ax2.set_ylim(0.0, max(21.0, max(turns, default=1.0) * 1.45))
            ax2.grid(True, alpha=0.3)

            ax2_r = ax2.twinx()
            l2 = ax2_r.plot(
                xs,
                degen,
                marker="x",
                linestyle=":",
                color="tab:red",
                linewidth=1.8,
                label="Malformed / repetitive rollout rate",
            )
            ax2_r.set_ylabel("Degenerate Rate", color="tab:red")
            ax2_r.set_ylim(0.0, 1.15)

            lines = l1 + l2
            labels = [line.get_label() for line in lines]
            ax2.legend(lines, labels, loc="upper right")

            fig.tight_layout()

            fig.savefig(png_path, dpi=150)
            plt.close(fig)
            written["reward_png"] = str(png_path)
        except ImportError as error:
            sys.stderr.write(
                f"Cannot render reward curve: {error}. Use --no-plot for a data-only audit.\n"
            )

    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rollout-dir",
        required=True,
        help="Path to AReaL rollout dump dir (<fileroot>/<exp>/<trial>/rollout).",
    )
    parser.add_argument(
        "--trials-dir",
        default="",
        help="Optional path to retained Harbor trials directory (harbor_trials/).",
    )
    parser.add_argument(
        "--output-dir",
        default="rollout_audit_out",
        help="Directory where summary JSON, CSV, and reward PNG are written.",
    )
    parser.add_argument(
        "--expected-min-versions",
        type=int,
        default=1,
        help="Minimum number of policy versions required for pass status.",
    )
    parser.add_argument(
        "--expected-accepted-groups",
        type=int,
        help="Require this many mixed groups and verify synchronous TB1 binary grades, versions and session ownership against the trace.",
    )
    parser.add_argument(
        "--expected-group-size",
        type=int,
        help="Require this many original tracer slots per submitted training group.",
    )
    parser.add_argument(
        "--eval-rollout-dir",
        default="",
        help="Optional path to AReaL eval-rollout dump dir for held-out pass@1 +/- SE.",
    )
    parser.add_argument(
        "--expected-eval-tasks",
        type=int,
        default=None,
        help="Optional exact expected number of unique tasks per eval checkpoint.",
    )
    parser.add_argument(
        "--expected-eval-repeats",
        type=int,
        default=None,
        help="Optional exact expected repeat slots (0..k-1) per task per eval checkpoint.",
    )
    parser.add_argument(
        "--expected-eval-tasks-file",
        default="",
        help="Optional newline-separated file of exact expected eval task IDs.",
    )
    parser.add_argument(
        "--expected-eval-checkpoints",
        default="",
        help="Optional comma-separated list of exact expected eval checkpoint updates (e.g. 0,5,10,15,20,25).",
    )
    parser.add_argument(
        "--export-style",
        choices=("concat", "individual"),
        default="concat",
        help="Training export mode. Concat requires one row per surviving session.",
    )
    parser.add_argument(
        "--session-tracer-file",
        default="",
        help="Optional path to session_tracer/rollout/sessions-*.jsonl for population reconciliation.",
    )
    parser.add_argument(
        "--main-log",
        default="",
        help="Optional path to AReaL main.log for entropy/KL/grad_norm and context-overflow checks.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip matplotlib PNG generation.",
    )
    args = parser.parse_args(argv)
    for option in (
        "expected_min_versions",
        "expected_accepted_groups",
        "expected_group_size",
        "expected_eval_repeats",
        "expected_eval_tasks",
    ):
        value = getattr(args, option)
        if value is not None and value <= 0:
            parser.error(f"--{option.replace('_', '-')} must be positive.")
    if args.expected_accepted_groups is not None and args.eval_rollout_dir:
        if not (
            args.expected_eval_tasks_file
            and args.expected_eval_repeats
            and args.expected_eval_checkpoints
        ):
            parser.error(
                "A TB1 learning curve requires --expected-eval-tasks-file, --expected-eval-repeats and --expected-eval-checkpoints."
            )
    if not args.eval_rollout_dir and any(
        (
            args.expected_eval_tasks_file,
            args.expected_eval_tasks,
            args.expected_eval_repeats,
            args.expected_eval_checkpoints,
        )
    ):
        parser.error("Evaluation expectations require --eval-rollout-dir.")
    return args


def _audit_from_args(args: argparse.Namespace) -> dict[str, Any]:
    records = load_rollout_records(args.rollout_dir)
    main_log_metrics = (
        parse_main_log_step_metrics(args.main_log) if args.main_log else None
    )
    overflow_session_ids = (
        parse_main_log_context_overflow_sessions(args.main_log)
        if args.main_log
        else None
    )
    session_tracer_groups = (
        load_session_tracer_groups(args.session_tracer_file)
        if args.session_tracer_file
        else None
    )
    expected_eval_tasks = (
        _load_expected_task_ids_file(args.expected_eval_tasks_file)
        if args.expected_eval_tasks_file
        else None
    )
    expected_eval_checkpoints = (
        [int(x.strip()) for x in args.expected_eval_checkpoints.split(",")]
        if args.expected_eval_checkpoints
        else None
    )
    if expected_eval_checkpoints and (
        min(expected_eval_checkpoints) < 0
        or len(expected_eval_checkpoints) != len(set(expected_eval_checkpoints))
    ):
        raise ValueError("Expected unique nonnegative evaluation updates.")
    eval_checkpoints = (
        summarize_eval_rollouts(
            args.eval_rollout_dir,
            expected_tasks=expected_eval_tasks,
            expected_task_count=args.expected_eval_tasks,
            expected_repeats=args.expected_eval_repeats,
            overflow_session_ids=overflow_session_ids,
            strict_tb1=args.expected_accepted_groups is not None,
        )
        if args.eval_rollout_dir
        else None
    )
    summary = audit_rollouts(
        records,
        expected_min_versions=args.expected_min_versions,
        expected_accepted_groups=args.expected_accepted_groups,
        expected_group_size=args.expected_group_size,
        held_out_tasks=set(expected_eval_tasks or ()),
        main_log_metrics=main_log_metrics,
        eval_checkpoints=eval_checkpoints,
        expected_eval_checkpoints=expected_eval_checkpoints,
        session_tracer_groups=session_tracer_groups,
        export_style=args.export_style,
        overflow_session_ids=overflow_session_ids,
    )
    if args.trials_dir:
        trial_rewards = load_harbor_trial_rewards(args.trials_dir)
        summary["harbor_trial_reward_files"] = len(trial_rewards)
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = _audit_from_args(args)
    except (OSError, ValueError) as exc:
        summary = {"passed": False, "errors": [str(exc)]}
    written = write_audit_outputs(summary, args.output_dir, plot_curve=not args.no_plot)
    for warn in summary.get("collapse_warnings") or []:
        sys.stderr.write(f"[RL COLLAPSE WARNING] [{warn['code']}] {warn['message']}\n")
    sys.stdout.write(
        json.dumps({"summary": summary, "written": written}, indent=2) + "\n"
    )
    if (
        args.expected_accepted_groups
        and not args.no_plot
        and "reward_png" not in written
    ):
        return 1
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
