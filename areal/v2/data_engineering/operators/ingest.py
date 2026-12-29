# SPDX-License-Identifier: Apache-2.0
"""Ingest tabular rows, Harbor tasks, or explicitly selected task directories."""

from __future__ import annotations

import glob
import json
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import cache
from pathlib import Path
from typing import Any

from ..artifacts import store_tree, validate_rel_path
from ..contracts import DataRecord, JsonObject, identity
from ..operator import DataOperator, OperatorContext, OperatorResult
from ..snapshot import detect_dataset_format, file_digest, iter_jsonl
from ..store import BlobStore

_GLOB_CHARS = frozenset("*?[")
_ATIF_REL_CANDIDATES = (
    "agent/trajectory.json",
    "agent/trajectory.atif.jsonl",
    "trajectory.json",
    "trajectory.atif.jsonl",
)
_TRIAL_RESULT_KEYS = frozenset(
    {
        "trial_name",
        "trial_id",
        "task_name",
        "task_id",
        "verifier_result",
        "agent_info",
        "exception_info",
        "error",
    }
)
_ENCRYPTED_REASONING_MARKERS = frozenset(
    {"encrypted_content", "redacted_thinking", "encrypted_reasoning"}
)


def _validate_rel_pattern(pattern: str) -> str:
    if not isinstance(pattern, str) or not pattern or "\\" in pattern:
        raise ValueError(f"Unsafe file pattern: {pattern!r}")
    segments = pattern.split("/")
    if any(part in {"", ".", ".."} for part in segments):
        raise ValueError(f"Unsafe file pattern: {pattern!r}")
    return pattern


def _match_rel_pattern(rel: str, pattern: str) -> bool:
    rel_parts = tuple(rel.split("/"))
    pat_parts = tuple(pattern.split("/"))

    @cache
    def _match(i: int, j: int) -> bool:
        if j == len(pat_parts):
            return i == len(rel_parts)
        seg = pat_parts[j]
        if seg == "**":
            return _match(i, j + 1) or (i < len(rel_parts) and _match(i + 1, j))
        return (
            i < len(rel_parts)
            and fnmatchcase(rel_parts[i], seg)
            and _match(i + 1, j + 1)
        )

    return _match(0, 0)


def _match_patterns(patterns: Sequence[str], available: Sequence[str]) -> set[str]:
    return {
        rel
        for rel in available
        if any(_match_rel_pattern(rel, pat) for pat in patterns)
    }


def _has_glob(pattern: str) -> bool:
    return any(ch in pattern for ch in _GLOB_CHARS)


def _expand_table_glob(base_dir: Path, pattern: str) -> list[Path]:
    """Expand a tabular file glob deterministically while rejecting symlinks/escapes."""
    if "\\" in pattern:
        raise ValueError(f"Unsafe glob pattern: {pattern!r}")
    pat_path = Path(pattern)
    if pat_path.is_absolute():
        raw_matches = [Path(p) for p in glob.glob(pattern, recursive=True)]
        base_resolved: Path | None = None
    else:
        if any(part == ".." for part in pattern.split("/")):
            raise ValueError(f"Unsafe glob pattern: {pattern!r}")
        base_resolved = base_dir.resolve()
        raw_matches = list(base_resolved.glob(pattern))

    files: list[Path] = []
    for match in sorted(raw_matches, key=lambda p: p.as_posix()):
        if match.is_symlink():
            raise ValueError(f"Symlinks are not allowed in ingest glob: {match}")
        if not match.is_file():
            continue
        if base_resolved is not None and not match.resolve().is_relative_to(
            base_resolved
        ):
            raise ValueError(f"Glob match escapes base_dir: {match}")
        files.append(match)
    if not files:
        raise FileNotFoundError(f"No files matched ingest glob: {pattern!r}")
    return files


def _is_encrypted_reasoning(value: Any) -> bool:
    if isinstance(value, dict):
        return bool(
            set(value) & _ENCRYPTED_REASONING_MARKERS
            or value.get("type") in _ENCRYPTED_REASONING_MARKERS
        )
    return False


def _extract_reasoning_text(step: Mapping[str, Any]) -> str | None:
    for key in ("reasoning_content", "reasoning"):
        raw = step.get(key)
        if raw is None or _is_encrypted_reasoning(raw):
            continue
        if isinstance(raw, str) and raw.strip():
            return raw
        if isinstance(raw, list):
            parts = [
                str(item.get("text", "")).strip()
                for item in raw
                if isinstance(item, dict)
                and not _is_encrypted_reasoning(item)
                and isinstance(item.get("text"), str)
                and item.get("text", "").strip()
            ]
            if parts:
                return "\n".join(parts)
    return None


def _normalize_atif_tool_call(raw: Mapping[str, Any], idx: int) -> JsonObject:
    fn = raw.get("function")
    if isinstance(fn, dict):
        name = str(fn.get("name", ""))
        args = fn.get("arguments", "")
    else:
        name = str(raw.get("name") or raw.get("function_name") or "")
        args = raw.get("arguments", {})
    if isinstance(args, (dict, list)):
        args_str = json.dumps(args, ensure_ascii=False, sort_keys=True)
    else:
        args_str = "" if args is None else str(args)
    tc_id = str(raw.get("tool_call_id") or raw.get("id") or f"call_{idx}")
    return {
        "id": tc_id,
        "type": "function",
        "function": {"name": name, "arguments": args_str},
    }


def _step_is_compaction(step: Mapping[str, Any]) -> bool:
    if step.get("type") == "compaction" or step.get("is_compaction") is True:
        return True
    if step.get("compaction"):
        return True
    extra = step.get("extra")
    return isinstance(extra, dict) and bool(extra.get("compaction"))


def atif_steps_to_messages(
    steps: Sequence[Mapping[str, Any]],
    *,
    strip_thinking: bool = True,
    split_compaction: bool = False,
) -> list[list[JsonObject]]:
    """Project ATIF v1/v2 steps into one or more clean OpenAI/HF message lists.

    Encrypted/redacted reasoning blocks are always dropped. When
    ``split_compaction=True``, compaction markers start a fresh segment so
    truncated pre/post-compaction contexts are never stitched together.
    """
    segments: list[list[JsonObject]] = [[]]
    call_counter = 0

    for step in steps:
        if not isinstance(step, Mapping):
            continue
        if _step_is_compaction(step):
            if split_compaction and segments[-1]:
                segments.append([])
            summary = step.get("message") or step.get("content") or step.get("summary")
            if isinstance(summary, str) and summary.strip():
                segments[-1].append({"role": "user", "content": summary})
            continue

        cur = segments[-1]
        raw_role = str(step.get("source") or step.get("role") or "").lower()

        if raw_role in {"agent", "assistant"}:
            msg: JsonObject = {"role": "assistant"}
            raw_content = (
                step.get("message") if "message" in step else step.get("content")
            )
            if raw_content is None:
                msg["content"] = None if step.get("tool_calls") else ""
            elif isinstance(raw_content, str):
                msg["content"] = raw_content
            else:
                msg["content"] = json.dumps(raw_content, ensure_ascii=False)
            if not strip_thinking:
                reasoning = _extract_reasoning_text(step)
                if reasoning is not None:
                    msg["reasoning_content"] = reasoning
            raw_tcs = step.get("tool_calls")
            if isinstance(raw_tcs, list) and raw_tcs:
                normalized_tcs = []
                for tc in raw_tcs:
                    if isinstance(tc, Mapping):
                        call_counter += 1
                        normalized_tcs.append(
                            _normalize_atif_tool_call(tc, call_counter)
                        )
                if normalized_tcs:
                    msg["tool_calls"] = normalized_tcs
            cur.append(msg)
        elif raw_role in {"user", "system", "tool"}:
            raw_content = (
                step.get("message") if "message" in step else step.get("content", "")
            )
            text_str = (
                raw_content
                if isinstance(raw_content, str)
                else ""
                if raw_content is None
                else json.dumps(raw_content, ensure_ascii=False)
            )
            msg = {"role": raw_role, "content": text_str}
            if raw_role == "tool":
                tc_id = (
                    step.get("tool_call_id")
                    or step.get("source_call_id")
                    or step.get("call_id")
                )
                if isinstance(tc_id, str) and tc_id:
                    msg["tool_call_id"] = tc_id
                if step.get("is_error") is True:
                    msg["is_error"] = True
            cur.append(msg)

        obs = step.get("observation")
        if isinstance(obs, dict) and isinstance(obs.get("results"), list):
            for res in obs["results"]:
                if not isinstance(res, Mapping):
                    continue
                text = res.get("output")
                if text is None:
                    text = res.get("content", "")
                text_str = (
                    text
                    if isinstance(text, str)
                    else json.dumps(text, ensure_ascii=False)
                )
                tc_id = (
                    res.get("source_call_id")
                    or res.get("tool_call_id")
                    or res.get("call_id")
                )
                if isinstance(tc_id, str) and tc_id:
                    tool_msg: JsonObject = {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": text_str,
                    }
                    if res.get("is_error") is True:
                        tool_msg["is_error"] = True
                    cur.append(tool_msg)
                else:
                    cur.append({"role": "user", "content": text_str})

    return [seg for seg in segments if seg]


def _find_atif_file(trial_dir: Path) -> Path | None:
    for rel in _ATIF_REL_CANDIDATES:
        candidate = trial_dir / rel
        if candidate.is_symlink():
            raise ValueError(f"Symlinks are not allowed in Harbor trial: {candidate}")
        if candidate.is_file():
            return candidate
    return None


def _is_trial_result_file(path: Path) -> bool:
    if path.is_symlink():
        raise ValueError(f"Symlinks are not allowed in Harbor trial: {path}")
    if not path.is_file():
        return False
    try:
        parsed = json.loads(path.read_bytes())
    except json.JSONDecodeError:
        return True
    return isinstance(parsed, dict) and bool(set(parsed) & _TRIAL_RESULT_KEYS)


def _is_harbor_trial_dir(path: Path) -> bool:
    if not path.is_dir() or path.is_symlink():
        return False
    return _find_atif_file(path) is not None or _is_trial_result_file(
        path / "result.json"
    )


def _discover_harbor_trials(root: Path) -> list[Path]:
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected a Harbor Job or Trial directory: {root}")
    if _is_harbor_trial_dir(root):
        return [root]
    trials: list[Path] = []
    for child in sorted(root.iterdir(), key=lambda p: p.name):
        if child.is_symlink():
            raise ValueError(f"Symlinks are not allowed in Harbor trials: {child}")
        if not child.is_dir():
            continue
        if _is_harbor_trial_dir(child):
            trials.append(child)
            continue
        for grandchild in sorted(child.iterdir(), key=lambda p: p.name):
            if grandchild.is_symlink():
                raise ValueError(
                    f"Symlinks are not allowed in Harbor trials: {grandchild}"
                )
            if _is_harbor_trial_dir(grandchild):
                trials.append(grandchild)
    if not trials:
        raise ValueError(f"No Harbor Trial directories found under {root}")
    return trials


def _load_atif_document(path: Path) -> JsonObject:
    if path.suffix == ".jsonl":
        header: JsonObject = {}
        steps: list[JsonObject] = []
        final_metrics: JsonObject = {}
        for row in iter_jsonl(path):
            if "steps" in row and isinstance(row["steps"], list):
                header.update({k: v for k, v in row.items() if k != "steps"})
                steps.extend(row["steps"])
            elif row.get("type") in {"header", "session"} or "schema_version" in row:
                header.update(row)
            elif "final_metrics" in row and isinstance(row["final_metrics"], dict):
                final_metrics.update(row["final_metrics"])
            else:
                steps.append(row)
        doc = dict(header)
        doc["steps"] = steps
        if final_metrics and "final_metrics" not in doc:
            doc["final_metrics"] = final_metrics
        return doc
    parsed = json.loads(path.read_bytes())
    if not isinstance(parsed, dict):
        raise ValueError(f"ATIF trajectory must be a JSON object: {path}")
    return parsed


def _extract_trial_reward(verifier_result: Mapping[str, Any]) -> float | None:
    raw = verifier_result.get("reward")
    if (
        isinstance(raw, (int, float))
        and not isinstance(raw, bool)
        and math.isfinite(raw)
    ):
        return float(raw)
    rewards = verifier_result.get("rewards")
    if isinstance(rewards, Mapping):
        if (
            "reward" in rewards
            and isinstance(rewards["reward"], (int, float))
            and not isinstance(rewards["reward"], bool)
        ):
            val = float(rewards["reward"])
            if math.isfinite(val):
                return val
        nums = [
            float(v)
            for v in rewards.values()
            if isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
        ]
        if len(nums) == 1:
            return nums[0]
    return None


def _extract_usage_counts(atif_doc: Mapping[str, Any]) -> JsonObject:
    """Extract scalar token/cost counters (never token_ids) from ATIF metrics."""
    fm = atif_doc.get("final_metrics")
    usage: JsonObject = {}
    if isinstance(fm, Mapping):
        tokens = fm.get("total_tokens")
        if isinstance(tokens, Mapping):
            for key in ("prompt", "completion", "cached", "total"):
                val = tokens.get(key)
                if isinstance(val, int) and not isinstance(val, bool):
                    usage[f"{key}_tokens"] = val
        for src, dst in (
            ("total_prompt_tokens", "prompt_tokens"),
            ("total_completion_tokens", "completion_tokens"),
            ("total_cached_tokens", "cached_tokens"),
            ("total_cost_usd", "cost_usd"),
            ("cost_usd", "cost_usd"),
            ("total_steps", "total_steps"),
        ):
            val = fm.get(src)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                usage.setdefault(dst, val)
    return usage


def harbor_trial_rows(
    root: Path,
    *,
    base_dir: Path | None = None,
    source_path_field: str | None = None,
    fields: Sequence[str] | None = None,
) -> Iterator[DataRecord]:
    """Read Harbor Job/Trial directories (`result.json` + ATIF trajectory) into DataRecords."""
    trials = _discover_harbor_trials(root)
    base_resolved = base_dir.resolve() if base_dir is not None else None
    seen_trial_ids: set[str] = set()

    for trial_dir in trials:
        result_path = trial_dir / "result.json"
        if result_path.is_symlink():
            raise ValueError(f"Symlinks are not allowed in Harbor trial: {result_path}")
        res_doc: JsonObject = (
            json.loads(result_path.read_bytes()) if result_path.is_file() else {}
        )
        if not isinstance(res_doc, dict):
            raise ValueError(f"Harbor result.json must be a JSON object: {result_path}")

        atif_path = _find_atif_file(trial_dir)
        atif_doc: JsonObject = _load_atif_document(atif_path) if atif_path else {}

        trial_id = str(
            res_doc.get("trial_name")
            or res_doc.get("trial_id")
            or atif_doc.get("session_id")
            or trial_dir.name
        ).strip()
        source_task_id = str(
            res_doc.get("task_name")
            or res_doc.get("task_id")
            or atif_doc.get("task_id")
            or trial_dir.name
        ).strip()

        verifier_result = res_doc.get("verifier_result")
        if not isinstance(verifier_result, Mapping):
            verifier_result = atif_doc.get("verifier_result")
        if not isinstance(verifier_result, Mapping):
            verifier_result = {}

        exception_info = res_doc.get("exception_info") or res_doc.get("error")
        reward = _extract_trial_reward(verifier_result)
        if exception_info:
            exc_text = str(exception_info)
            failure_class = (
                "timeout" if "timeout" in exc_text.lower() else "execution_failure"
            )
            reward = None
            passed = False
        elif reward is None:
            failure_class = "missing_result"
            passed = False
        else:
            failure_class = "none"
            raw_passed = verifier_result.get("passed")
            passed = raw_passed if isinstance(raw_passed, bool) else bool(reward >= 1.0)

        agent_info = res_doc.get("agent_info")
        if not isinstance(agent_info, Mapping):
            agent_info = atif_doc.get("agent")
        if not isinstance(agent_info, Mapping):
            agent_info = {}
        model_info = agent_info.get("model_info")
        model_name = (
            agent_info.get("model")
            or (model_info.get("name") if isinstance(model_info, Mapping) else None)
            or atif_doc.get("model")
        )

        raw_steps = atif_doc.get("steps")
        steps = list(raw_steps) if isinstance(raw_steps, list) else []
        segments = atif_steps_to_messages(
            steps, strip_thinking=True, split_compaction=False
        )
        messages = segments[0] if segments else []
        tools = atif_doc.get("tools")

        payload: JsonObject = {
            "trial_id": trial_id,
            "source_task_id": source_task_id,
            "session_id": atif_doc.get("session_id"),
            "agent_name": agent_info.get("name"),
            "agent_version": agent_info.get("version"),
            "model": model_name,
            "reward": reward,
            "passed": passed,
            "failure_class": failure_class,
            "usage": _extract_usage_counts(atif_doc),
            "atif_version": atif_doc.get("schema_version"),
            "steps": steps,
            "messages": messages,
        }
        if isinstance(tools, list):
            payload["tools"] = tools
        if source_path_field is not None:
            rel_dir = (
                trial_dir.resolve().relative_to(base_resolved).as_posix()
                if base_resolved is not None
                and trial_dir.resolve().is_relative_to(base_resolved)
                else trial_dir.as_posix()
            )
            payload[source_path_field] = rel_dir

        if fields is not None:
            projected: JsonObject = {}
            for key in fields:
                if key not in payload:
                    raise ValueError(
                        f"Missing field {key!r} in Harbor trial {trial_dir.name!r}"
                    )
                projected[key] = payload[key]
            payload = projected

        if trial_id in seen_trial_ids:
            raise ValueError(f"Duplicate trial_id {trial_id!r} in Harbor trials")
        seen_trial_ids.add(trial_id)
        yield DataRecord(trial_id, payload)


def table_rows(path: Path) -> Iterator[JsonObject]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches():
            yield from batch.to_pylist()
    else:
        yield from iter_jsonl(path)


def validate_task(path: Path) -> None:
    from areal.dataset.harbor import HarborDatasetLoader

    if (
        not HarborDatasetLoader.is_task_dir(path)
        or not (path / "instruction.md").is_file()
        or not any(
            (path / "tests" / name).is_file() for name in ("test.sh", "test.bat")
        )
    ):
        raise ValueError(f"Invalid single-step Harbor task: {path.name}")


def harbor_rows(root: Path, *, blobs: BlobStore) -> Iterator[DataRecord]:
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("Harbor task symlinks are not supported")
    tasks = (
        [root]
        if (root / "task.toml").exists()
        else sorted(p for p in root.iterdir() if p.is_dir())
    )
    if not tasks:
        raise ValueError("No Harbor tasks found")
    for task in tasks:
        validate_task(task)
        instruction = (task / "instruction.md").read_bytes().decode()
        files = store_tree(blobs, task, exclude={"instruction.md"})
        yield DataRecord(task.name, {"instruction": instruction}, files)


def directory_rows(
    root: Path,
    *,
    blobs: BlobStore,
    include: Sequence[str],
    exclude: Sequence[str] = (),
    id_field: str = "task_id",
    fields: Sequence[str] | None = None,
    text_fields: Mapping[str, str] | None = None,
    json_file: str | None = None,
) -> Iterator[DataRecord]:
    """Ingest per-task directories via BlobStore using explicit file selection globs."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected a directory of task folders: {root}")
    inc_pats = [_validate_rel_pattern(p) for p in include]
    exc_pats = [_validate_rel_pattern(p) for p in exclude]
    json_rel = validate_rel_path(json_file).as_posix() if json_file else None
    text_map = (
        {k: validate_rel_path(v).as_posix() for k, v in text_fields.items()}
        if text_fields
        else {}
    )

    is_single_task = (json_rel is not None and (root / json_rel).is_file()) or (
        bool(text_map) and any((root / p).is_file() for p in text_map.values())
    )
    tasks = (
        [root] if is_single_task else sorted(p for p in root.iterdir() if p.is_dir())
    )
    if not tasks:
        raise ValueError("No task directories found")

    for task_dir in tasks:
        if task_dir.is_symlink():
            raise ValueError(f"Symlinks are not allowed in artifact tree: {task_dir}")
        available_files: list[str] = []
        for path in sorted(task_dir.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Symlinks are not allowed in artifact tree: {path}")
            if path.is_file():
                available_files.append(path.relative_to(task_dir).as_posix())
        available_set = set(available_files)

        task_id = task_dir.name
        data: JsonObject = {}

        if json_rel is not None:
            if json_rel not in available_set:
                raise ValueError(
                    f"Declared json_file {json_rel!r} not found in task {task_dir.name!r}"
                )
            payload = json.loads((task_dir / json_rel).read_bytes())
            if not isinstance(payload, dict):
                raise ValueError(
                    f"json_file must be a JSON object: {task_dir / json_rel}"
                )
            raw_id = payload.get(id_field)
            if isinstance(raw_id, str) and raw_id.strip():
                task_id = raw_id.strip()
            if fields is not None:
                for key in fields:
                    if key not in payload:
                        raise ValueError(
                            f"Missing field {key!r} in {task_dir / json_rel}"
                        )
                    data[key] = payload[key]
            else:
                for key, val in payload.items():
                    if key not in {id_field, "task_id"}:
                        data[key] = val

        for field_name, rel_path in text_map.items():
            if rel_path not in available_set:
                raise ValueError(
                    f"Declared text file {rel_path!r} not found in task {task_dir.name!r}"
                )
            data[field_name] = (task_dir / rel_path).read_bytes().decode()

        matched = _match_patterns(inc_pats, available_files)
        if exc_pats:
            matched -= _match_patterns(exc_pats, available_files)
        if not matched and not data:
            raise ValueError(
                f"No files matched include patterns in task {task_dir.name!r}"
            )
        files = store_tree(blobs, task_dir, include=matched) if matched else {}
        yield DataRecord(task_id, data, files)


@dataclass
class IngestOperator(DataOperator):
    is_source = True
    path: str
    format: str | None = None
    id_field: str = "task_id"
    fields: list[str] | None = None
    include: list[str] | None = None
    exclude: list[str] | None = None
    text_fields: dict[str, str] | None = None
    json_file: str | None = None
    source_path_field: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path.strip():
            raise ValueError("ingest.path must be nonempty")
        if self.format is not None and self.format not in {
            "auto",
            "table",
            "harbor",
            "harbor_trials",
            "directory",
        }:
            raise ValueError(
                "ingest.format must be auto, table, harbor, harbor_trials, or directory"
            )
        if not isinstance(self.id_field, str) or not self.id_field.strip():
            raise ValueError("ingest.id_field must be a nonempty string")
        if self.source_path_field is not None and (
            not isinstance(self.source_path_field, str)
            or not self.source_path_field.strip()
            or self.source_path_field == "task_id"
        ):
            raise ValueError(
                "ingest.source_path_field must be a nonempty non-reserved field name"
            )
        if self.fields is not None:
            if (
                not isinstance(self.fields, list)
                or not self.fields
                or any(
                    not isinstance(k, str) or not k or k == "task_id"
                    for k in self.fields
                )
                or len(self.fields) != len(set(self.fields))
            ):
                raise ValueError(
                    "ingest.fields must be a nonempty list of unique non-reserved field names"
                )
        dir_only = (
            ("include", self.include),
            ("exclude", self.exclude),
            ("text_fields", self.text_fields),
            ("json_file", self.json_file),
        )
        if self.format == "directory":
            if not isinstance(self.include, list) or not self.include:
                raise ValueError(
                    "ingest.include is required for format='directory' (use ['**'] to include all files)"
                )
            for pat in self.include:
                _validate_rel_pattern(pat)
            if self.exclude is not None:
                if not isinstance(self.exclude, list):
                    raise ValueError(
                        "ingest.exclude must be a list of relative patterns"
                    )
                for pat in self.exclude:
                    _validate_rel_pattern(pat)
            if self.text_fields is not None:
                if not isinstance(self.text_fields, dict) or any(
                    not isinstance(k, str) or not k or k == "task_id"
                    for k in self.text_fields
                ):
                    raise ValueError(
                        "ingest.text_fields must map field names to relative file paths"
                    )
                for rel in self.text_fields.values():
                    validate_rel_path(rel)
            if self.json_file is not None:
                validate_rel_path(self.json_file)
        else:
            for name, val in dir_only:
                if val is not None:
                    raise ValueError(f"ingest.{name} requires format='directory'")

    def _row_to_record(
        self, row: JsonObject, *, source_path: str | None = None
    ) -> DataRecord:
        if (
            self.fields is None
            and self.source_path_field is None
            and self.id_field == "task_id"
            and "task_id" in row
            and "data" in row
            and isinstance(row["data"], dict)
            and set(row) <= {"task_id", "data", "files"}
        ):
            return DataRecord(**row)
        if self.fields is not None:
            data: JsonObject = {}
            for key in self.fields:
                if key not in row:
                    raise ValueError(f"Missing field {key!r} in input row")
                data[key] = row[key]
        else:
            data = {k: v for k, v in row.items() if k not in {self.id_field, "task_id"}}
        if self.source_path_field is not None and source_path is not None:
            data[self.source_path_field] = source_path
        raw_id = row.get(self.id_field)
        if raw_id is not None:
            if not isinstance(raw_id, str) or not raw_id.strip():
                raise ValueError(f"Invalid {self.id_field!r} value in input row")
            task_id = raw_id
        else:
            task_id = identity(data)
        return DataRecord(task_id, data)

    def _rel_label(self, path: Path, base_dir: Path) -> str:
        resolved = path.resolve()
        base = base_dir.resolve()
        return (
            resolved.relative_to(base).as_posix()
            if resolved.is_relative_to(base)
            else resolved.as_posix()
        )

    def _read(self, path: Path, ctx: OperatorContext) -> Iterator[DataRecord]:
        if self.format == "directory":
            if ctx.blobs is None:
                raise ValueError("directory ingest requires a BlobStore")
            assert self.include is not None
            yield from directory_rows(
                path,
                blobs=ctx.blobs,
                include=self.include,
                exclude=self.exclude or (),
                id_field=self.id_field,
                fields=self.fields,
                text_fields=self.text_fields,
                json_file=self.json_file,
            )
            return
        if self.format == "harbor_trials":
            yield from harbor_trial_rows(
                path,
                base_dir=ctx.base_dir,
                source_path_field=self.source_path_field,
                fields=self.fields,
            )
            return
        if path.is_dir():
            fmt = detect_dataset_format(path)
            if fmt in ("jsonl", "parquet"):
                data_file = path / f"data.{fmt}"
                src_label = self._rel_label(data_file, ctx.base_dir)
                for row in table_rows(data_file):
                    yield self._row_to_record(row, source_path=src_label)
                return
            if fmt == "hf_arrow":
                from datasets import load_from_disk

                src_label = self._rel_label(path, ctx.base_dir)
                for row in load_from_disk(str(path)).to_list():
                    yield self._row_to_record(row, source_path=src_label)
                return
            if ctx.blobs is None:
                raise ValueError("harbor ingest requires a BlobStore")
            yield from harbor_rows(path, blobs=ctx.blobs)
            return
        src_label = self._rel_label(path, ctx.base_dir)
        for row in table_rows(path):
            yield self._row_to_record(row, source_path=src_label)

    def execute(
        self, inputs: Iterable[DataRecord], ctx: OperatorContext
    ) -> OperatorResult:
        result = OperatorResult()

        def generate() -> Iterator[DataRecord]:
            if _has_glob(self.path):
                if self.format not in {None, "auto", "table"}:
                    raise ValueError(
                        f"Glob paths are only supported for table ingest, got format={self.format!r}"
                    )
                matched = _expand_table_glob(ctx.base_dir, self.path)
                before_digest = identity(
                    [
                        [self._rel_label(p, ctx.base_dir), file_digest(p)]
                        for p in matched
                    ]
                )
                result.provenance["source_digest"] = before_digest
                for shard in matched:
                    src_label = self._rel_label(shard, ctx.base_dir)
                    for row in table_rows(shard):
                        record = self._row_to_record(row, source_path=src_label)
                        result.stats.before += 1
                        result.stats.after += 1
                        yield record
                after_digest = identity(
                    [
                        [self._rel_label(p, ctx.base_dir), file_digest(p)]
                        for p in matched
                    ]
                )
                if after_digest != before_digest:
                    raise ValueError("Input changed during ingestion")
                return

            path = ctx.base_dir / self.path
            if path.is_file():
                result.provenance["source_digest"] = file_digest(path)
            elif path.is_dir() and ctx.output.is_relative_to(path.resolve()):
                raise ValueError("Work directory must be outside the source directory")
            for record in self._read(path, ctx):
                result.stats.before += 1
                result.stats.after += 1
                yield record
            if "source_digest" in result.provenance and result.provenance[
                "source_digest"
            ] != file_digest(path):
                raise ValueError("Input changed during ingestion")

        result.records = generate()
        return result
