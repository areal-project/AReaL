# SPDX-License-Identifier: Apache-2.0
"""Integrity checks for Harbor's one-row-per-attempt benchmark audit."""

from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from examples.harbor.scripts.compare_tbench_alignment import (
    audit_rollouts,
    main,
    summarize_eval_rollouts,
)


def _row(slot: int, reward: float) -> dict:
    return {
        "task_id": 7,
        "session_id": f"7:{slot}-example",
        "sample_idx": slot,
        "reward": reward,
        "metadata": {"harbor_task_id": "hello-world"},
        "prompt_len": 4,
        "seqlen": 12,
        "completion": "done",
    }


def _dump(folder: Path, rows: list[dict]) -> None:
    (folder / "0").mkdir(parents=True, exist_ok=True)
    (folder / "0" / "7.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


class TestHarborAudit(unittest.TestCase):
    def _check_eval(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            _dump(Path(tmp), rows)
            checkpoints = summarize_eval_rollouts(
                tmp, expected_tasks=["hello-world"], expected_repeats=len(rows)
            )
        result = audit_rollouts([_row(0, 1)], eval_checkpoints=checkpoints)
        self.assertEqual(result["passed"], checkpoints[0]["complete_repeats"])
        return result

    def test_eval_rejects_invalid_grades_and_preserves_measured_zero(self):
        for bad in [None, True, "1", float("nan"), float("inf")]:
            with self.subTest(bad=bad):
                row = _row(0, bad)
                if bad is None:
                    del row["reward"]
                result = self._check_eval([row])
                self.assertFalse(result["passed"])
                self.assertIn("reward", result["errors"][0])
                self.assertEqual(result["eval_checkpoints"][0]["n_rollouts"], 0)
                self.assertIsNone(result["eval_checkpoints"][0]["mean_pass1"])
                json.dumps(result, allow_nan=False)
        partial = self._check_eval([_row(0, 0), _row(1, float("nan"))])
        self.assertIsNone(partial["eval_checkpoints"][0]["mean_pass1"])
        self.assertTrue(self._check_eval([_row(0, 0)])["passed"])

    def test_eval_requires_an_explicit_slot(self):
        rows = [_row(0, 1), _row(1, 0)]
        del rows[0]["session_id"]
        del rows[1]["sample_idx"]
        self.assertTrue(self._check_eval(rows)["passed"])
        del rows[0]["sample_idx"]
        result = self._check_eval(rows)
        self.assertFalse(result["passed"])
        self.assertEqual(result["eval_checkpoints"][0]["repeat_pass1"], [])

    def test_cli_checks_task_set_even_when_counts_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _dump(root / "train", [_row(0, 1)])
            tasks = (
                Path(__file__).resolve().parents[1]
                / "examples/harbor/configs/eval_core10_tasks.txt"
            )
            rows = []
            for tid, name in enumerate(tasks.read_text().splitlines()):
                row = _row(0, 1)
                row["task_id"] = tid
                row["session_id"] = f"{tid}:0-test"
                row["metadata"]["harbor_task_id"] = name
                rows.append(row)
            for expected_exit in [0, 1]:
                _dump(root / "eval", rows)
                with redirect_stdout(io.StringIO()):
                    code = main(
                        [
                            "--rollout-dir",
                            str(root / "train"),
                            "--output-dir",
                            str(root / "audit"),
                            "--eval-rollout-dir",
                            str(root / "eval"),
                            "--expected-eval-tasks",
                            "10",
                            "--expected-eval-repeats",
                            "1",
                            "--expected-eval-tasks-file",
                            str(tasks),
                            "--no-plot",
                        ]
                    )
                self.assertEqual(code, expected_exit)
                rows[0]["metadata"]["harbor_task_id"] = "substituted"

    def test_concat_validates_traced_groups_sessions_and_slots(self):
        tracer = {
            7: {"requested_slots": 3, "status": "accepted"},
            8: {"requested_slots": 2, "status": "rejected"},
        }
        rows = [_row(0, 1), _row(2, 0)]
        # Rejected slot 1 causes compressed sample_idx in the rollout dump.
        rows[1]["sample_idx"] = 1
        valid = audit_rollouts(rows, session_tracer_groups=tracer)
        self.assertTrue(valid["passed"])
        self.assertEqual(valid["tracer_reconciliation"]["absent_slots"], 3)
        for extra, reason in [
            ([rows[0]], "duplicate session_id"),
            ([{**rows[0], "session_id": "7:0:retry-xyz"}], "duplicate slot"),
            ([_row(3, 1)], "out-of-range slot"),
            ([{**_row(1, 1), "session_id": None}], "missing session_id"),
            ([{**_row(1, 1), "task_id": 9}], "missing from session tracer"),
            ([_row(1, 1), _row(3, 1)], "requested slots"),
        ]:
            with self.subTest(reason=reason):
                result = audit_rollouts(rows + extra, session_tracer_groups=tracer)
                self.assertFalse(result["passed"])
                self.assertIn(reason, " ".join(result["errors"]))
                self.assertIsNone(result["tracer_reconciliation"]["absent_slots"])

    def test_split_group_cannot_be_counted_once_per_version(self):
        rows = [{**_row(i, i % 2), "_version_dir": i // 2} for i in range(4)]
        tracer = {7: {"requested_slots": 4, "status": "accepted"}}
        result = audit_rollouts(rows, session_tracer_groups=tracer)
        self.assertFalse(result["passed"])
        self.assertIn(
            "group 7 spans multiple policy versions", " ".join(result["errors"])
        )
        self.assertIsNone(result["population_summary"]["accepted_groups"])
        trace = result["tracer_reconciliation"]
        self.assertIsNone(trace["reconstructed_accepted_groups"])
        self.assertIsNone(trace["absent_slots"])
        for version in result["per_version"]:
            self.assertIsNone(version["accepted_groups"])
            self.assertEqual(version["mean_reward"], 0.5)

    def test_duplicate_trace_id_cannot_inflate_capacity(self):
        tracer = {
            7: {"requested_slots": 2, "status": "accepted", "session_ids": [0, 0]}
        }
        result = audit_rollouts([_row(0, 1), _row(1, 0)], session_tracer_groups=tracer)
        self.assertFalse(result["passed"])
        self.assertIn("Duplicate session tracer", result["errors"][0])

    def test_individual_training_allows_several_rows_per_session(self):
        rows = [_row(0, 1), _row(0, 1)]
        tracer = {7: {"requested_slots": 1, "status": "accepted"}}
        result = audit_rollouts(
            rows, session_tracer_groups=tracer, export_style="individual"
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["population_summary"]["accepted_groups"], 1)
        self.assertIsNone(result["tracer_reconciliation"]["absent_slots"])

    def test_individual_without_trace_reports_scores_but_no_admission(self):
        result = audit_rollouts([_row(0, 1), _row(0, 1)], export_style="individual")
        self.assertTrue(result["passed"])
        population = result["population_summary"]
        self.assertEqual(population["exported_effective_passes"], 2)
        self.assertIsNone(population["accepted_effective_passes"])
        self.assertEqual(result["per_version"][0]["mean_reward"], 1)
        for summary in [population, result["per_version"][0]]:
            self.assertIsNone(summary["accepted_groups"])
            self.assertIsNone(summary["accepted_group_exported_rows"])
            self.assertIsNone(summary["rejected_all1_groups"])
            self.assertIsNone(summary["rejected_other_groups"])

    def test_bad_grades_invalidate_both_train_and_eval(self):
        for field, bad in [
            ("reward", True),
            ("reward", "0"),
            ("reward", float("nan")),
            ("reward", float("inf")),
            ("original_reward", True),
            ("original_reward", "0"),
            ("original_reward", float("-inf")),
            ("all_passed", None),
            ("all_passed", False),
            ("pass_ratio", "bad"),
            ("pass_ratio", float("nan")),
            *[
                (key, v)
                for key in ("metadata", "harbor_rewards")
                for v in (False, 0, [], "", ["x"])
            ],
        ]:
            with self.subTest(field=field, bad=bad):
                row = _row(0, 0)
                if field == "harbor_rewards":
                    row["metadata"][field] = bad
                elif field in ("all_passed", "pass_ratio"):
                    row["metadata"]["harbor_rewards"] = {field: bad}
                else:
                    row[field] = bad
                train = audit_rollouts([row, _row(1, 0)])
                self.assertFalse(train["passed"])
                self.assertIn(field, train["errors"][0])
                self.assertIsNone(train["per_version"][0]["mean_reward"])
                self.assertIsNone(train["population_summary"]["accepted_groups"])
                self.assertIsNone(
                    train["population_summary"]["exported_verifier_passes"]
                )
                json.dumps(train, allow_nan=False)
                ev = self._check_eval([row, _row(1, 1)])
                self.assertFalse(ev["passed"])
                self.assertIn(field, ev["errors"][0])
                self.assertIn("7.jsonl:1", ev["errors"][0])
                ckpt = ev["eval_checkpoints"][0]
                self.assertEqual(ckpt["n_raw_rollouts"], 2)
                self.assertEqual(ckpt["invalid_grade_count"], 1)
                self.assertIsNone(ckpt["mean_pass1"])
                self.assertFalse(ckpt["per_task"])
                json.dumps(ev, allow_nan=False)

    def test_measured_zero_and_missing_optional_grades(self):
        rows = [_row(0, 0), _row(1, 0)]
        rows[0]["original_reward"] = None
        rows[0]["metadata"]["harbor_rewards"] = {"all_passed": 0, "pass_ratio": 0.25}
        rows[1]["metadata"]["harbor_rewards"] = None
        result = audit_rollouts(rows)
        self.assertTrue(result["passed"])
        self.assertEqual(result["population_summary"]["rejected_all0_groups"], 1)
        self.assertEqual(result["per_version"][0]["mean_reward"], 0)
        self.assertEqual(result["per_version"][0]["mean_pass_ratio"], 0.25)
        self.assertEqual(self._check_eval(rows)["eval_checkpoints"][0]["mean_pass1"], 0)

    def test_invalid_grade_preserves_raw_slots_without_partial_admission(self):
        tracer = {7: {"requested_slots": 4, "status": "rejected"}}
        rows = [_row(0, 1), _row(1, 0), _row(2, None)]
        result = audit_rollouts(rows, session_tracer_groups=tracer)
        self.assertFalse(result["passed"])
        trace = result["tracer_reconciliation"]
        self.assertEqual(trace["exported_rows"], 3)
        self.assertEqual(trace["absent_slots"], 1)
        self.assertEqual(trace["mismatches"], [])
        self.assertIsNone(trace["reconstructed_accepted_groups"])
        self.assertIsNone(result["population_summary"]["accepted_group_exported_rows"])

    def test_cli_reports_invalid_grades_and_leaves_csv_blank(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _dump(root / "train", [_row(0, True), _row(1, None)])
            out = root / "audit"
            with redirect_stdout(io.StringIO()) as buf:
                code = main(
                    ["--rollout-dir", str(root / "train"), "--output-dir", str(out)]
                )
            self.assertEqual(code, 1)
            summary = json.loads(buf.getvalue())["summary"]
            self.assertIn("7.jsonl:2", summary["errors"][1])
            self.assertIn("group 7", summary["errors"][1])
            self.assertIsNone(summary["per_version"][0]["full_pass_rate"])
            with (out / "per_step_metrics.csv").open() as f:
                record = next(csv.DictReader(f))
            self.assertEqual(record["mean_reward"], "")
            self.assertEqual(record["accepted_groups"], "")
            self.assertFalse(list(out.glob("*.png")))

    def test_traced_concat_requires_complete_owned_session_ids(self):
        for slots, sid, valid in [
            (2, "corrupt-id", False),
            (2, "7:0-", False),
            (2, "7:0:retry-", False),
            (2, "7:0-x junk", False),
            (2, "8:0-x", False),
            (2, "7-x", False),
            (2, "7:0:retry-x", True),
            (1, "7-xyz", True),
            (1, "7:retry-xyz", True),
            (1, "7:-1-xyz", False),
            (1, "7:1-xyz", False),
            (1, "8-xyz", False),
            (1, "7-", False),
        ]:
            with self.subTest(slots=slots, sid=sid):
                rows = [{**_row(0, 0), "session_id": sid}]
                tracer = {7: {"requested_slots": slots, "status": "rejected"}}
                result = audit_rollouts(rows, session_tracer_groups=tracer)
                self.assertEqual(result["passed"], valid)
                self.assertEqual(
                    result["tracer_reconciliation"]["absent_slots"],
                    slots - 1 if valid else None,
                )
        legacy = [{**_row(0, 1), "session_id": "legacy-id"}]
        self.assertTrue(audit_rollouts(legacy)["passed"])

    def test_invalid_version_breaks_zero_pass_streak(self):
        rows = [
            {**_row(0, grade), "_version_dir": v, "task_id": v, "session_id": f"{v}-x"}
            for v, grade in enumerate([1, 0, None, 0])
        ]
        result = audit_rollouts(rows)
        self.assertFalse(result["passed"])
        self.assertEqual(result["collapse_warnings"], [])
        self.assertEqual(
            [r["full_pass_rate"] for r in result["per_version"]], [1.0, 0.0, None, 0.0]
        )


def _graded_row(tid: int, task: str, version: int, slot: int, grade: int) -> dict:
    sid = f"{tid}:{slot}-run{version}"
    return {
        **_row(slot, grade),
        "task_id": tid,
        "head_version": version,
        "tail_version": version,
        "session_id": sid,
        "metadata": {
            "harbor_task_id": task,
            "harbor_trial_name": f"{task}-{sid}",
            "harbor_rewards": {"all_passed": grade, "pass_ratio": grade},
            "session_id": sid,
        },
    }


def _write_rows(file: Path, rows: list[dict]) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class TestTB1Curve(unittest.TestCase):
    """Exercise the CLI boundary with the actual train and holdout population sizes."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.train = self.root / "rollout"
        self.evaluation = self.root / "eval-rollout"
        self.trace = self.root / "sessions-r0.jsonl"
        self.out = self.root / "audit"
        self.tasks = (
            Path(__file__).resolve().parents[1]
            / "examples/harbor/configs/eval_core10_tasks.txt"
        )

    def _populate(self, updates=25, groups=4, size=8):
        trace = []
        for tid in range(updates * groups):
            v = tid // groups
            rows = [
                _graded_row(tid, "train", v, slot, slot % 2) for slot in range(size)
            ]
            _write_rows(self.train / str(v) / f"{tid}.jsonl", rows)
            trace.extend(
                {
                    "task_id": tid,
                    "session_id": tid * size + slot,
                    "role": "rollout",
                    "status": "accepted",
                }
                for slot in range(size)
            )
        _write_rows(self.trace, trace)
        self.args = [
            "--rollout-dir",
            str(self.train),
            "--output-dir",
            str(self.out),
            "--expected-min-versions",
            str(updates),
            "--expected-accepted-groups",
            str(updates * groups),
            "--expected-group-size",
            str(size),
            "--session-tracer-file",
            str(self.trace),
        ]
        if updates == 1:
            return
        for version in range(0, updates + 1, 5):
            for tid, name in enumerate(self.tasks.read_text().splitlines(), 100):
                rows = [
                    _graded_row(tid, name, version, slot, int(slot == 0))
                    for slot in range(3)
                ]
                _write_rows(self.evaluation / str(version) / f"{tid}.jsonl", rows)
        self.args.extend(
            [
                "--eval-rollout-dir",
                str(self.evaluation),
                "--expected-eval-tasks-file",
                str(self.tasks),
                "--expected-eval-tasks",
                "10",
                "--expected-eval-repeats",
                "3",
                "--expected-eval-checkpoints",
                "0,5,10,15,20,25",
            ]
        )

    def _run(self, *extra, expected_error=None, plot=False):
        with redirect_stdout(io.StringIO()):
            code = main([*self.args, *extra, *([] if plot else ["--no-plot"])])
        summary = json.loads((self.out / "rollout_audit_summary.json").read_text())
        self.assertEqual(code, int(expected_error is not None), summary["errors"][:3])
        self.assertEqual(summary["passed"], expected_error is None)
        if expected_error:
            self.assertIn(expected_error, " ".join(summary["errors"]))
            self.assertFalse((self.out / "harbor_tbench_reward.png").exists())
        return summary

    def test_smoke_trace_consistency(self):
        self._populate(updates=1, groups=1, size=4)
        summary = self._run()
        self.assertEqual(summary["tracer_reconciliation"]["tracer_accepted_groups"], 1)
        self._run(
            "--expected-accepted-groups", "2", expected_error="Expected 2 accepted"
        )
        self._run("--expected-group-size", "8", expected_error="4 traced slots")
        rows = [json.loads(x) for x in self.trace.read_text().splitlines()]
        rows[0]["status"] = "rejected"
        _write_rows(self.trace, rows)
        self._run(expected_error="consistent final tracer status")
        for r in rows:
            r["status"] = "rejected"
        _write_rows(self.trace, rows)
        self._run(expected_error="disagreed with reconstructed admission")
        self._run("--session-tracer-file", "", expected_error="nonempty session tracer")
        self._run(
            "--session-tracer-file",
            str(self.root / "missing"),
            expected_error="does not exist",
        )

    def test_swapped_training_grades_preserve_average_but_fail_episode_join(self):
        self._populate(updates=1, groups=1, size=4)
        dump = self.train / "0/0.jsonl"
        rows = [json.loads(x) for x in dump.read_text().splitlines()]
        rows[0]["reward"], rows[1]["reward"] = rows[1]["reward"], rows[0]["reward"]
        _write_rows(dump, rows)
        self._run(expected_error="disagrees with the binary")

    def test_complete_curve_and_invalid_attempts(self):
        self._populate()
        summary = self._run()
        self.assertEqual(summary["population_summary"]["accepted_groups"], 100)
        self.assertEqual(summary["population_summary"]["requested_slots"], 800)
        reports = summary["eval_checkpoints"]
        self.assertEqual([c["update"] for c in reports], list(range(0, 26, 5)))
        self.assertEqual(sum(c["n_rollouts"] for c in reports), 180)
        for c in reports:
            self.assertEqual(c["mean_pass1"], 0.333333)
            self.assertEqual(c["repeat_pass1"], [1, 0, 0])
        dump = self.evaluation / "5/100.jsonl"
        good = [json.loads(x) for x in dump.read_text().splitlines()]
        for reason, alter in [
            ("incomplete task attempt", lambda rs: rs.pop()),
            ("duplicate session_id", lambda rs: rs.append(rs[0])),
            (
                "duplicate repeat slot",
                lambda rs: rs[1].update(
                    session_id="100:0-other",
                    sample_idx=0,
                    metadata=rs[1]["metadata"] | {"session_id": "100:0-other"},
                ),
            ),
            (
                "unexpected task",
                lambda rs: rs[0]["metadata"].update(harbor_task_id="replacement"),
            ),
            (
                "binary verdict",
                lambda rs: rs[0]["metadata"]["harbor_rewards"].update(all_passed=0.5),
            ),
            ("binary verdict", lambda rs: rs[0]["metadata"]["harbor_rewards"].clear()),
            ("policy version", lambda rs: rs[0].update(head_version=4)),
            ("unowned", lambda rs: rs[0].update(session_id="101:0-other")),
        ]:
            with self.subTest(reason=reason):
                rows = json.loads(json.dumps(good))
                alter(rows)
                _write_rows(dump, rows)
                summary = self._run(expected_error=reason)
                self.assertIsNone(summary["eval_checkpoints"][1]["mean_pass1"])
        _write_rows(dump, good)
        self._run(
            "--expected-eval-checkpoints",
            "0,5,10,15,20",
            expected_error="Unexpected eval checkpoint",
        )
        self._run(
            "--expected-eval-checkpoints",
            "0,5,10,15,20,25,30",
            expected_error="Missing expected eval checkpoint",
        )
        train_dump = self.train / "0/0.jsonl"
        train_rows = [json.loads(x) for x in train_dump.read_text().splitlines()]
        for row in train_rows:
            row["metadata"]["harbor_task_id"] = good[0]["metadata"]["harbor_task_id"]
        _write_rows(train_dump, train_rows)
        self._run(expected_error="held-out task")

    def test_valid_curve_png_cannot_survive_failed_rerun(self):
        from importlib.util import find_spec

        if not find_spec("matplotlib"):
            self.skipTest("plotting requires matplotlib")
        self._populate()
        self._run(plot=True)
        self.assertTrue(
            (self.out / "harbor_tbench_reward.png").read_bytes().startswith(b"\x89PNG")
        )
        self._run(
            "--expected-accepted-groups",
            "99",
            expected_error="Expected 99 accepted",
            plot=True,
        )
