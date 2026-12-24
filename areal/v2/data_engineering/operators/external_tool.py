# SPDX-License-Identifier: Apache-2.0
"""Tool-agnostic isolated subprocess execution with read-only inputs and BlobStore outputs."""

from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..artifacts import materialize_tree, store_tree, validate_rel_path
from ..contracts import (
    DataRecord,
    JsonObject,
    canonical_json_bytes,
    identity,
    positive_int,
)
from ..execution_utils import batches
from ..executor import BusinessFailure, TransientInfraError
from ..join import JoinConfig, join_named_inputs
from ..operator import (
    DataOperator,
    OperatorContext,
    OperatorResult,
    _chmod_tree_writable,
)
from ..snapshot import file_digest, write_file
from ..store import BlobStore, LocalBlobStore
from .map import project_fields


def _record_payload(
    record: DataRecord, *, fields: list[str] | None, role: str
) -> JsonObject:
    return {
        "task_id": record.task_id,
        "data": project_fields(record.data, fields, label=f"input_fields[{role!r}]"),
        "files": record.files,
    }


@dataclass(frozen=True)
class OutputContract:
    """Declarative output verification contract for external tool runs."""

    result_required: bool = False
    required_files: tuple[str, ...] = ()
    schema: str | None = None
    allow_passthrough: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.result_required, bool):
            raise ValueError("outputs.result_required must be a boolean")
        if not isinstance(self.allow_passthrough, bool):
            raise ValueError("outputs.allow_passthrough must be a boolean")
        raw_files = (
            tuple(self.required_files)
            if isinstance(self.required_files, list)
            else self.required_files
        )
        if not isinstance(raw_files, tuple) or not all(
            isinstance(item, str) for item in raw_files
        ):
            raise ValueError(
                "outputs.required_files must be a sequence of relative paths"
            )
        normalized = tuple(
            dict.fromkeys(validate_rel_path(item).as_posix() for item in raw_files)
        )
        object.__setattr__(self, "required_files", normalized)
        if self.schema is not None and (
            not isinstance(self.schema, str) or not self.schema.strip()
        ):
            raise ValueError("outputs.schema must be a nonempty string")
        if self.allow_passthrough and (
            self.result_required or normalized or self.schema is not None
        ):
            raise ValueError(
                "outputs.allow_passthrough cannot be combined with result_required, "
                "required_files, or schema"
            )

    @classmethod
    def coerce(cls, value: OutputContract | JsonObject | None) -> OutputContract:
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            try:
                return cls(**value)
            except TypeError as exc:
                raise ValueError(f"Invalid outputs contract: {exc}") from exc
        raise ValueError("outputs must be an OutputContract or mapping")

    def fingerprint(self) -> str:
        return identity(asdict(self))

    def validate(
        self,
        *,
        result_exists: bool,
        payload: JsonObject,
        output_blobs: dict[str, JsonObject],
        expand: bool = False,
    ) -> None:
        if (
            self.result_required
            or self.schema is not None
            or (expand and not self.allow_passthrough)
        ) and not result_exists:
            raise RuntimeError(
                "External tool did not produce required output/result.json"
            )
        if result_exists:
            if self.schema is not None and payload.get("schema") != self.schema:
                raise RuntimeError(
                    f"External tool result schema mismatch: expected {self.schema!r}, "
                    f"got {payload.get('schema')!r}"
                )
            if expand:
                records = payload.get("records")
                if records is None and not self.allow_passthrough:
                    raise RuntimeError(
                        "output/result.json requires a 'records' list when expand=True"
                    )
                if records is not None:
                    if not isinstance(records, list):
                        raise RuntimeError(
                            "output/result.json 'records' must be a list of objects"
                        )
                    for item in records:
                        if not isinstance(item, dict):
                            raise RuntimeError(
                                "Each entry in output/result.json 'records' must be a JSON object"
                            )
                        if "task_id" in item and (
                            not isinstance(item["task_id"], str)
                            or not item["task_id"].strip()
                        ):
                            raise RuntimeError(
                                "Expanded record 'task_id' must be a nonempty string"
                            )
                        item_data = item.get("data")
                        if item_data is not None:
                            if not isinstance(item_data, dict):
                                raise RuntimeError(
                                    "Expanded record 'data' must be a JSON object"
                                )
                            if "task_id" in item_data:
                                raise RuntimeError(
                                    "Expanded record 'data' cannot contain 'task_id'"
                                )
                        item_files = item.get("files")
                        if item_files is not None:
                            if not isinstance(item_files, list) or not all(
                                isinstance(p, str) for p in item_files
                            ):
                                raise RuntimeError(
                                    "Expanded record 'files' must be a list of relative paths"
                                )
                            for raw_path in item_files:
                                rel = validate_rel_path(raw_path).as_posix()
                                if rel not in output_blobs:
                                    raise RuntimeError(
                                        f"Expanded record references missing output file {rel!r}"
                                    )
            else:
                data = payload.get("data")
                if data is not None:
                    if not isinstance(data, dict):
                        raise RuntimeError(
                            "output/result.json 'data' must be a JSON object"
                        )
                    if "task_id" in data:
                        raise RuntimeError(
                            "output/result.json 'data' cannot contain 'task_id'"
                        )
        if self.required_files:
            missing = [p for p in self.required_files if p not in output_blobs]
            if missing:
                raise RuntimeError(
                    f"External tool missing required output file(s) under output/files/: {missing}"
                )
        if not self.allow_passthrough and not expand:
            has_data = result_exists and payload.get("data") is not None
            if not has_data and not output_blobs:
                raise RuntimeError(
                    "External tool exited 0 without producing any artifacts "
                    "(set outputs.allow_passthrough=true to allow input inheritance)"
                )


@dataclass(frozen=True)
class _ToolRunner:
    """Picklable worker callable for thread or spawn process execution."""

    command: tuple[str, ...]
    blob_root: str | None
    blobs: BlobStore | None
    env: dict[str, str]
    resolved_pass_env: dict[str, str]
    secret_env: tuple[str, ...]
    outputs: OutputContract
    expand: bool
    timeout_seconds: float | None
    transient_exit_codes: tuple[int, ...]
    business_exit_codes: tuple[int, ...]
    cwd: str

    def _blob_store(self) -> BlobStore | None:
        if self.blobs is not None:
            return self.blobs
        if self.blob_root is not None:
            return LocalBlobStore(Path(self.blob_root))
        return None

    def _materialize_payload(
        self,
        payload: JsonObject,
        target_dir: Path,
        store: BlobStore | None,
    ) -> JsonObject:
        target_dir.mkdir(mode=0o700)
        rec_path = target_dir / "record.json"
        write_file(rec_path, canonical_json_bytes(payload))
        rec_path.chmod(0o400)
        files_dir = target_dir / "files"
        blob_map = (
            payload.get("files") if isinstance(payload.get("files"), dict) else {}
        )
        if blob_map:
            if store is None:
                raise ValueError("BlobStore required to materialize input files")
            materialize_tree(store, blob_map, files_dir, read_only=True)
            files_dir.chmod(0o500)
        target_dir.chmod(0o500)
        return {
            "mount_path": str(target_dir),
            "record_path": str(rec_path),
            "files_dir": str(files_dir) if blob_map else None,
        }

    def __call__(
        self,
        *,
        task_id: str,
        roles: dict[str, JsonObject | list[JsonObject] | None],
        params: JsonObject,
    ) -> JsonObject:
        store = self._blob_store()
        with tempfile.TemporaryDirectory(prefix="areal-tool-") as tmp:
            root = Path(tmp)
            inputs_dir = root / "inputs"
            contract_dir = root / "contract"
            workspace_dir = root / "workspace"
            output_dir = root / "output"
            for d in (inputs_dir, contract_dir, workspace_dir, output_dir):
                d.mkdir(mode=0o700)

            manifest_inputs: dict[str, JsonObject | list[JsonObject] | None] = {}
            for role, entry in sorted(roles.items()):
                if entry is None:
                    manifest_inputs[role] = None
                    continue
                role_dir = inputs_dir / role
                if isinstance(entry, dict):
                    manifest_inputs[role] = self._materialize_payload(
                        entry, role_dir, store
                    )
                else:
                    if not entry:
                        manifest_inputs[role] = []
                        continue
                    role_dir.mkdir(mode=0o700)
                    group_entries: list[JsonObject] = []
                    for item in entry:
                        upstream_id = item["instance_id"]
                        meta = self._materialize_payload(
                            item["payload"], role_dir / upstream_id, store
                        )
                        group_entries.append({"instance_id": upstream_id, **meta})
                    role_dir.chmod(0o500)
                    manifest_inputs[role] = group_entries

            manifest_path = contract_dir / "inputs.json"
            write_file(
                manifest_path,
                canonical_json_bytes(
                    {
                        "schema": "areal.data.tool-input/v1",
                        "task_id": task_id,
                        "inputs": manifest_inputs,
                        "params": params,
                        "workspace": str(workspace_dir),
                        "output": str(output_dir),
                    }
                ),
            )
            manifest_path.chmod(0o400)
            inputs_dir.chmod(0o500)
            contract_dir.chmod(0o500)

            child_env: dict[str, str] = {}
            if "PATH" in os.environ:
                child_env["PATH"] = os.environ["PATH"]
            for key in self.secret_env:
                if key in os.environ:
                    child_env[key] = os.environ[key]
            child_env.update(self.resolved_pass_env)
            child_env.update(self.env)
            child_env.update(
                {
                    "AREAL_DATA_INPUT_MANIFEST": str(manifest_path),
                    "ARENA_INPUT_MANIFEST": str(manifest_path),
                    "AREAL_DATA_INPUT_DIR": str(inputs_dir),
                    "ARENA_INPUT_DIR": str(inputs_dir),
                    "AREAL_DATA_WORKSPACE_DIR": str(workspace_dir),
                    "AREAL_DATA_OUTPUT_DIR": str(output_dir),
                    "ARENA_OUTPUT_DIR": str(output_dir),
                    "AREAL_DATA_TASK_ID": task_id,
                }
            )

            try:
                try:
                    proc = subprocess.run(
                        list(self.command),
                        cwd=self.cwd,
                        env=child_env,
                        capture_output=True,
                        text=True,
                        timeout=self.timeout_seconds,
                        check=False,
                    )
                except subprocess.TimeoutExpired as exc:
                    raise TransientInfraError(
                        f"External tool timed out after {self.timeout_seconds}s"
                    ) from exc

                if proc.returncode != 0:
                    detail = (proc.stderr or proc.stdout or "").strip()[:400]
                    msg = f"External tool exited with code {proc.returncode}: {detail}"
                    if proc.returncode in self.transient_exit_codes:
                        raise TransientInfraError(msg)
                    if proc.returncode in self.business_exit_codes:
                        raise BusinessFailure(msg)
                    raise RuntimeError(msg)

                result_file = output_dir / "result.json"
                if result_file.is_symlink():
                    raise RuntimeError("output/result.json must not be a symbolic link")
                result_exists = result_file.is_file()
                if result_exists:
                    try:
                        payload = json.loads(result_file.read_bytes())
                    except json.JSONDecodeError as exc:
                        raise RuntimeError(
                            f"output/result.json is not valid JSON: {exc}"
                        ) from exc
                    if not isinstance(payload, dict):
                        raise RuntimeError("output/result.json must be a JSON object")
                else:
                    payload = {}

                output_blobs: dict[str, JsonObject] = {}
                files_out = output_dir / "files"
                if files_out.is_symlink():
                    raise RuntimeError("output/files must not be a symbolic link")
                if files_out.is_dir():
                    if store is None:
                        raise ValueError(
                            "BlobStore required to store tool output files"
                        )
                    output_blobs = store_tree(store, files_out)

                self.outputs.validate(
                    result_exists=result_exists,
                    payload=payload,
                    output_blobs=output_blobs,
                    expand=self.expand,
                )

                return {
                    "data": payload.get("data"),
                    "records": payload.get("records"),
                    "output_blobs": output_blobs,
                }
            finally:
                _chmod_tree_writable(inputs_dir)
                _chmod_tree_writable(contract_dir)


@dataclass
class ExternalToolOperator(DataOperator):
    """Execute an external CLI / venv / container tool per task through Executor."""

    cmd: str | list[str]
    params: JsonObject = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    pass_env: list[str] = field(default_factory=list)
    secret_env: list[str] = field(default_factory=list)
    input_fields: list[str] | dict[str, list[str]] | None = None
    replace_data: bool = False
    expand: bool = False
    join: JoinConfig | JsonObject = field(default_factory=JoinConfig)
    outputs: OutputContract | JsonObject = field(default_factory=OutputContract)
    tool_version: str | None = None
    timeout_seconds: float | None = None
    transient_exit_codes: list[int] = field(default_factory=lambda: [75, 124, 137, 143])
    business_exit_codes: list[int] = field(default_factory=lambda: [2])
    batch_size: int = 256

    def __post_init__(self) -> None:
        if isinstance(self.cmd, str):
            parts = shlex.split(self.cmd)
        elif isinstance(self.cmd, list) and all(
            isinstance(p, str) and p for p in self.cmd
        ):
            parts = list(self.cmd)
        else:
            raise ValueError("external_tool.cmd must be a command string or argv list")
        if not parts:
            raise ValueError("external_tool.cmd must be nonempty")
        self._argv = tuple(parts)
        if not isinstance(self.params, dict):
            raise ValueError("external_tool.params must be an object")
        if not isinstance(self.env, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in self.env.items()
        ):
            raise ValueError("external_tool.env must map string names to string values")
        if not isinstance(self.pass_env, list) or not all(
            isinstance(k, str) and k for k in self.pass_env
        ):
            raise ValueError("external_tool.pass_env must be a list of env var names")
        if not isinstance(self.secret_env, list) or not all(
            isinstance(k, str) and k for k in self.secret_env
        ):
            raise ValueError("external_tool.secret_env must be a list of env var names")
        secret_overlap = set(self.secret_env) & (set(self.pass_env) | set(self.env))
        if secret_overlap:
            raise ValueError(
                f"external_tool.secret_env cannot overlap with env or pass_env: "
                f"{sorted(secret_overlap)}"
            )
        if not isinstance(self.replace_data, bool):
            raise ValueError("external_tool.replace_data must be a boolean")
        if not isinstance(self.expand, bool):
            raise ValueError("external_tool.expand must be a boolean")
        if self.input_fields is not None:
            if isinstance(self.input_fields, list):
                if not self.input_fields or not all(
                    isinstance(k, str) and k for k in self.input_fields
                ):
                    raise ValueError(
                        "external_tool.input_fields list must contain nonempty field names"
                    )
            elif isinstance(self.input_fields, dict):
                for role, cols in self.input_fields.items():
                    if (
                        not isinstance(role, str)
                        or not role
                        or not isinstance(cols, list)
                        or not cols
                        or not all(isinstance(k, str) and k for k in cols)
                    ):
                        raise ValueError(
                            "external_tool.input_fields mapping must map roles to nonempty field lists"
                        )
            else:
                raise ValueError(
                    "external_tool.input_fields must be a field list or role->fields mapping"
                )
        self._join = JoinConfig.coerce(self.join)
        self._outputs = OutputContract.coerce(self.outputs)
        if self.timeout_seconds is not None and (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be finite and positive")
        positive_int(self.batch_size, "batch_size")

    def _fields_for_role(self, role: str) -> list[str] | None:
        if isinstance(self.input_fields, list):
            return self.input_fields
        if isinstance(self.input_fields, dict):
            return self.input_fields.get(role)
        return None

    def _tool_identity(
        self,
        base_dir: Path,
        *,
        pass_env_snapshot: dict[str, str | None] | None = None,
    ) -> str:
        if self.tool_version:
            parts: list[object] = [list(self._argv), self.tool_version, self.env]
        else:
            digests: list[str] = []
            for token in self._argv:
                candidate = Path(token)
                if not candidate.is_absolute():
                    candidate = base_dir / candidate
                if candidate.is_file():
                    digests.append(file_digest(candidate))
            parts = [list(self._argv), digests, self.env]
        if pass_env_snapshot:
            # Hash resolved non-secret pass_env values without persisting plaintext.
            parts.append(identity(pass_env_snapshot))
        return identity(parts)

    def _collect_tasks(
        self, inputs: Iterable[DataRecord], ctx: OperatorContext
    ) -> list[tuple[str, DataRecord, dict[str, JsonObject | list[JsonObject] | None]]]:
        if not ctx.named_inputs:
            if self._join.anchor is not None:
                raise ValueError("join.anchor requires named DAG inputs")
            fields = self._fields_for_role("input")
            return [
                (
                    r.task_id,
                    r,
                    {"input": _record_payload(r, fields=fields, role="input")},
                )
                for r in inputs
            ]

        if isinstance(self.input_fields, dict):
            unknown = set(self.input_fields) - set(ctx.named_inputs)
            if unknown:
                raise ValueError(
                    f"external_tool.input_fields references unknown role(s): {sorted(unknown)}"
                )

        assembled: list[
            tuple[str, DataRecord, dict[str, JsonObject | list[JsonObject] | None]]
        ] = []
        for task in join_named_inputs(ctx, self._join):
            role_payloads: dict[str, JsonObject | list[JsonObject] | None] = {
                role: (
                    None
                    if rec is None
                    else _record_payload(
                        rec, fields=self._fields_for_role(role), role=role
                    )
                )
                for role, rec in task.scalars.items()
            }
            for role, members in task.groups.items():
                fields = self._fields_for_role(role)
                role_payloads[role] = [
                    {
                        "instance_id": upstream_id,
                        "payload": _record_payload(rec, fields=fields, role=role),
                    }
                    for upstream_id, rec in members
                ]
            assembled.append((task.task_id, task.base_record, role_payloads))
        return assembled

    def execute(
        self, inputs: Iterable[DataRecord], ctx: OperatorContext
    ) -> OperatorResult:
        pass_env_snapshot = {
            key: os.environ.get(key)
            for key in sorted(set(self.pass_env) - set(self.env))
        }
        resolved_pass_env = {
            key: value for key, value in pass_env_snapshot.items() if value is not None
        }
        tool_digest = self._tool_identity(
            ctx.base_dir, pass_env_snapshot=pass_env_snapshot
        )
        result = OperatorResult(provenance={"tool": tool_digest})
        blob_root = (
            str(ctx.blobs.root) if isinstance(ctx.blobs, LocalBlobStore) else None
        )
        runner = _ToolRunner(
            command=self._argv,
            blob_root=blob_root,
            blobs=None if blob_root is not None else ctx.blobs,
            env=dict(self.env),
            resolved_pass_env=resolved_pass_env,
            secret_env=tuple(dict.fromkeys(self.secret_env)),
            outputs=self._outputs,
            expand=self.expand,
            timeout_seconds=self.timeout_seconds,
            transient_exit_codes=tuple(self.transient_exit_codes),
            business_exit_codes=tuple(self.business_exit_codes),
            cwd=str(ctx.base_dir),
        )
        tasks = self._collect_tasks(inputs, ctx)
        namespace = (
            f"external_tool:{tool_digest}:{self._outputs.fingerprint()}:"
            f"{'expand' if self.expand else 'one'}"
        )

        def generate() -> Iterator[DataRecord]:
            seen_ids: set[str] = set()
            for batch in batches(tasks, self.batch_size):
                requests = (
                    {"task_id": tid, "roles": role_payloads, "params": self.params}
                    for tid, _, role_payloads in batch
                )
                outcomes = ctx.executor.execute(runner, requests, namespace=namespace)
                for (tid, base_rec, _), outcome in zip(batch, outcomes, strict=True):
                    result.stats.before += 1
                    outcome.count(result.stats)
                    if outcome.status == "infra":
                        raise TransientInfraError(outcome.error)
                    if outcome.status == "business":
                        continue
                    out = outcome.value
                    output_blobs = out.get("output_blobs") or {}
                    if self.expand:
                        records = out.get("records")
                        if records is None:
                            if tid in seen_ids:
                                raise ValueError(
                                    f"Duplicate task_id {tid!r} produced by external_tool expand"
                                )
                            seen_ids.add(tid)
                            result.stats.after += 1
                            yield DataRecord(
                                tid,
                                dict(base_rec.data),
                                dict(output_blobs)
                                if output_blobs
                                else dict(base_rec.files),
                            )
                            continue
                        for idx, item in enumerate(records):
                            child_id = item.get("task_id") or f"{tid}__{idx}"
                            if child_id in seen_ids:
                                raise ValueError(
                                    f"Duplicate task_id {child_id!r} produced by external_tool expand"
                                )
                            seen_ids.add(child_id)
                            item_data = item.get("data")
                            if isinstance(item_data, dict):
                                child_data = (
                                    dict(item_data)
                                    if self.replace_data
                                    else (base_rec.data | item_data)
                                )
                            else:
                                child_data = dict(base_rec.data)
                            item_files = item.get("files")
                            if item_files is not None:
                                child_files = {
                                    validate_rel_path(p).as_posix(): output_blobs[
                                        validate_rel_path(p).as_posix()
                                    ]
                                    for p in item_files
                                }
                            else:
                                child_files = (
                                    dict(output_blobs)
                                    if output_blobs
                                    else dict(base_rec.files)
                                )
                            result.stats.after += 1
                            yield DataRecord(child_id, child_data, child_files)
                        continue
                    out_data = out.get("data")
                    if isinstance(out_data, dict):
                        new_data = (
                            dict(out_data)
                            if self.replace_data
                            else (base_rec.data | out_data)
                        )
                    else:
                        new_data = dict(base_rec.data)
                    new_files = (
                        dict(output_blobs) if output_blobs else dict(base_rec.files)
                    )
                    result.stats.after += 1
                    yield DataRecord(tid, new_data, new_files)

        result.records = generate()
        return result
