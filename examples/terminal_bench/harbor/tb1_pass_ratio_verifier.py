# SPDX-License-Identifier: Apache-2.0
"""Strict Terminal-Bench 1.0 Harbor Verifier with diagnostic pass-ratio telemetry.

Harbor's migrated TB 1.0 verifier scripts write binary ``0`` or ``1`` to
``/logs/verifier/reward.txt``. ``TB1PassRatioVerifier`` subclasses Harbor's
``Verifier`` to:

1. Pre-clean stale verifier output files (``reward.txt``, ``reward.json``,
   ``ctrf.json``, ``test-stdout.txt``, ``test-stderr.txt``) in the host
   verifier directory before running ``super().verify()`` (guaranteeing stale
   file removal in shared-mount Docker setups across Harbor 0.24–0.27).
2. Require an explicit, current binary verdict (numeric ``0`` or ``1``)
   validated from the raw source file before Pydantic numeric coercion (so raw
   JSON booleans, missing/empty files, missing ``reward`` keys, and non-binary
   values are rejected as verifier failures rather than turned into synthetic
   zeros).
3. Keep parsed test counts (``pass_ratio``, ``passed_tests``, ``total_tests``,
   ``verifier_disagreement``) strictly diagnostic so stdout or CTRF parsing can
   never override ``binary_reward`` or ``all_passed``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

from harbor.models.verifier.result import VerifierResult
from harbor.verifier.verifier import Verifier

logger = logging.getLogger(__name__)

_PRECLEAN_VERIFIER_FILES: tuple[str, ...] = (
    "reward.txt",
    "reward.json",
    "ctrf.json",
    "test-stdout.txt",
    "test-stderr.txt",
)

_PYTEST_SUMMARY_COUNT_RE = re.compile(
    r"(\d+)\s+(passed|failed|error|errors|xfailed|xpassed|skipped)\b"
)
_PYTEST_STATUS_LINE_RE = re.compile(
    r"^(?:PASSED|FAILED|ERROR)\s+\S+|\S+::\S+\s+(?:PASSED|FAILED|ERROR)\b",
    re.MULTILINE,
)


def parse_ctrf_pass_ratio(ctrf_path: Path) -> tuple[int, int] | None:
    """Return ``(passed, total)`` from a CTRF JSON report if present and valid."""
    if not ctrf_path.is_file():
        return None
    try:
        payload = json.loads(ctrf_path.read_text(encoding="utf-8"))
        summary = (payload.get("results") or {}).get("summary") or {}
        total = int(summary.get("tests") or 0)
        passed = int(summary.get("passed") or 0)
        if total > 0:
            return max(0, min(passed, total)), total
    except Exception:
        return None
    return None


def parse_terminal_bench_parser(
    test_output: str,
    parser_name: str,
) -> tuple[int, int] | None:
    """Try ``terminal_bench.parsers.ParserFactory`` when installed."""
    if not parser_name or not test_output:
        return None
    try:
        from terminal_bench.parsers.base_parser import UnitTestStatus
        from terminal_bench.parsers.parser_factory import ParserFactory

        parser = ParserFactory.get_parser(parser_name)
        results = parser.parse(test_output)
        if results:
            total = len(results)
            passed = sum(
                1 for status in results.values() if status == UnitTestStatus.PASSED
            )
            return passed, total
    except Exception:
        return None
    return None


def parse_pytest_stdout_pass_ratio(test_output: str) -> tuple[int, int] | None:
    """Parse ``(passed, total)`` from standard pytest stdout output."""
    if not test_output:
        return None

    # 1. Look for pytest's final summary line (prefer the last matching line).
    summary_counts: dict[str, int] | None = None
    for line in reversed(test_output.splitlines()):
        stripped = line.strip()
        if " in " not in stripped and not stripped.startswith("="):
            continue
        matches = _PYTEST_SUMMARY_COUNT_RE.findall(stripped)
        if matches:
            counts: dict[str, int] = {}
            for num_str, label in matches:
                key = "error" if label == "errors" else label
                counts[key] = counts.get(key, 0) + int(num_str)
            if any(k in counts for k in ("passed", "failed", "error")):
                summary_counts = counts
                break

    if summary_counts is not None:
        passed = summary_counts.get("passed", 0)
        failed = summary_counts.get("failed", 0)
        errors = summary_counts.get("error", 0)
        total = passed + failed + errors
        if total > 0:
            return passed, total

    # 2. Fallback: count individual pytest verbose/short-summary lines.
    status_lines = _PYTEST_STATUS_LINE_RE.findall(test_output)
    if status_lines:
        passed = sum(1 for line in status_lines if "PASSED" in line)
        total = len(status_lines)
        if total > 0:
            return passed, total

    return None


def _validate_binary_value(value: Any, *, source: str) -> float:
    """Validate that ``value`` is a non-boolean numeric binary verdict (0 or 1)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"TB1 verifier requires numeric binary reward 0 or 1 in {source}, "
            f"got {value!r} ({type(value).__name__})."
        )
    numeric = float(value)
    if not math.isfinite(numeric) or numeric not in (0.0, 1.0):
        raise ValueError(
            f"TB1 verifier requires binary reward 0 or 1 in {source}, got {value!r}."
        )
    return numeric


def preclean_verifier_dir(verifier_dir: Path) -> None:
    """Remove stale verifier output files before running ``super().verify()``.

    A stale reward in a shared Docker mount could otherwise mask a verifier
    that exited early without writing a grade.
    """
    if not verifier_dir.is_dir():
        return
    for name in _PRECLEAN_VERIFIER_FILES:
        path = verifier_dir / name
        if path.is_file() or path.is_symlink():
            path.unlink(missing_ok=True)


def compute_pass_ratio_rewards(
    *,
    test_output: str,
    ctrf_path: Path | None = None,
    parser_name: str = "pytest",
    base_binary_reward: float = 0.0,
    encourage_completion_reward: bool = False,
    use_pass_ratio_as_reward: bool = False,
) -> dict[str, float]:
    """Compute authoritative binary TB1 rewards plus diagnostic test-count telemetry.

    ``all_passed`` and ``binary_reward`` are always authoritative from
    ``base_binary_reward`` (validated strictly in ``{0.0, 1.0}``). Parsed test
    counts (``pass_ratio``, ``passed_tests``, ``total_tests``) are strictly
    diagnostic and can never flip ``binary_reward == 0.0`` into ``all_passed == 1.0``.
    By default, the generic ``reward`` key equals ``all_passed``; set
    ``use_pass_ratio_as_reward=True`` to opt into dense ``pass_ratio`` shaping.
    """
    binary_reward = _validate_binary_value(
        base_binary_reward, source="base_binary_reward"
    )
    all_passed = 1.0 if binary_reward == 1.0 else 0.0

    counts = parse_ctrf_pass_ratio(ctrf_path) if ctrf_path is not None else None
    if counts is None:
        counts = parse_terminal_bench_parser(test_output, parser_name)
    if counts is None:
        counts = parse_pytest_stdout_pass_ratio(test_output)

    if counts is not None:
        passed, total = counts
        pass_ratio = float(passed) / float(total)
        parsed_all_passed = total > 0 and passed == total
        verifier_disagreement = (
            1.0 if (parsed_all_passed != (all_passed == 1.0)) else 0.0
        )
    else:
        passed = 1 if all_passed == 1.0 else 0
        total = 1
        pass_ratio = all_passed
        verifier_disagreement = 0.0

    if use_pass_ratio_as_reward:
        reward = pass_ratio
        if encourage_completion_reward and all_passed == 1.0:
            reward += 1.0
    else:
        reward = all_passed

    if verifier_disagreement == 1.0:
        logger.warning(
            "TB1PassRatioVerifier diagnostic disagreement: authoritative "
            "binary_reward=%.1f vs parsed counts %d/%d (pass_ratio=%.4f); "
            "preserving authoritative all_passed=%.1f.",
            binary_reward,
            passed,
            total,
            pass_ratio,
            all_passed,
        )

    return {
        "reward": float(reward),
        "pass_ratio": float(pass_ratio),
        "all_passed": float(all_passed),
        "binary_reward": float(binary_reward),
        "passed_tests": float(passed),
        "total_tests": float(total),
        "verifier_disagreement": float(verifier_disagreement),
    }


class TB1PassRatioVerifier(Verifier):
    """Strict TB 1.0 Harbor Verifier with authoritative binary verdict & diagnostic counts."""

    def __init__(
        self,
        *args: Any,
        parser_name: str = "pytest",
        encourage_completion_reward: bool = False,
        use_pass_ratio_as_reward: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._parser_name = parser_name
        self._encourage_completion_reward = encourage_completion_reward
        self._use_pass_ratio_as_reward = use_pass_ratio_as_reward

    def _parse_reward_json(self) -> dict[str, float | int]:
        # Harbor 0.24–0.27 calls this hook before VerifierResult coerces
        # booleans to integers. Validate the same snapshot Harbor will use.
        rewards = super()._parse_reward_json()
        if not isinstance(rewards, dict) or "reward" not in rewards:
            raise ValueError("TB1 reward JSON requires an explicit 'reward' key.")
        _validate_binary_value(rewards["reward"], source="reward.json")
        return rewards

    async def verify(self) -> VerifierResult:
        # Clear any stale/agent-written verifier outputs in shared-mount Docker
        # setups before Harbor runs the verifier script (protects Harbor 0.24
        # where Verifier prefers stale reward.json and lacks pre-verify cleanup).
        await asyncio.to_thread(preclean_verifier_dir, self.trial_paths.verifier_dir)

        # Let RewardFileNotFoundError and RewardFileEmptyError propagate directly
        # so Harbor rejects missing or empty verifier verdicts as
        # environment errors, preserving measured zero scores.
        base_result = await super().verify()
        base_rewards = base_result.rewards
        if not isinstance(base_rewards, dict) or "reward" not in base_rewards:
            raise ValueError(
                "TB1PassRatioVerifier requires explicit 'reward' key from "
                f"Harbor Verifier, got {base_rewards!r}."
            )

        # The sandbox may keep writing to a mounted verifier directory. Use
        # Harbor's parsed grade for both formats and never reread the verdict.
        base_binary = _validate_binary_value(
            base_rewards["reward"], source="VerifierResult.rewards['reward']"
        )

        def _validate_and_compute_rewards() -> dict[str, float]:
            test_output = ""
            if self.trial_paths.test_stdout_path.is_file():
                test_output = self.trial_paths.test_stdout_path.read_text(
                    encoding="utf-8", errors="replace"
                )
            ctrf_path = self.trial_paths.verifier_dir / "ctrf.json"

            computed = compute_pass_ratio_rewards(
                test_output=test_output,
                ctrf_path=ctrf_path,
                parser_name=self._parser_name,
                base_binary_reward=base_binary,
                encourage_completion_reward=self._encourage_completion_reward,
                use_pass_ratio_as_reward=self._use_pass_ratio_as_reward,
            )
            self.trial_paths.reward_json_path.write_text(
                json.dumps(computed, indent=2), encoding="utf-8"
            )
            return computed

        rewards = await asyncio.to_thread(_validate_and_compute_rewards)
        return VerifierResult(rewards=rewards)
