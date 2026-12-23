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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ..artifacts import materialize_tree, store_tree
from ..contracts import (
    DataRecord,
    JsonObject,
    canonical_json_bytes,
    identity,
    positive_int,
)
from ..execution_utils import batches
from ..executor import BusinessFailure, TransientInfraError
from ..operator import (
    DataOperator,
    OperatorContext,
    OperatorResult,
    _chmod_tree_writable,
)
from ..snapshot import file_digest, write_file
from ..store import BlobStore, LocalBlobStore


def _record_payload(record: DataRecord, *, expose_reference: bool) -> JsonObject:
    payload: JsonObject = {
        "task_id": record.task_id,
        "public": record.public,
        "metadata": record.metadata,
    }
    if expose_reference:
        payload["reference"] = record.reference
    return payload


def _extract_blobs(payload: JsonObject) -> dict[str, JsonObject]:
    merged: dict[str, JsonObject] = {}
    public = payload.get("public")
    if isinstance(public, dict) and isinstance(public.get("files"), dict):
        merged.update(public["files"])
    reference = payload.get("reference")
    if isinstance(reference, dict):
        for key in ("files", "harbor_blobs"):
            if isinstance(reference.get(key), dict):
                merged.update(reference[key])
    return merged


@dataclass(frozen=True)
class _ToolRunner:
    """Picklable worker callable for thread or spawn process execution."""

    command: tuple[str, ...]
    blob_root: str | None
    blobs: BlobStore | None
    env: dict[str, str]
    pass_env: tuple[str, ...]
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

    def __call__(
        self,
        *,
        task_id: str,
        roles: dict[str, JsonObject | list[JsonObject]],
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

            manifest_inputs: dict[str, JsonObject | list[JsonObject]] = {}
            for role, entry in sorted(roles.items()):
                role_dir = inputs_dir / role
                role_dir.mkdir(mode=0o700)
                if isinstance(entry, dict):
                    rec_path = role_dir / "record.json"
                    write_file(rec_path, canonical_json_bytes(entry))
                    rec_path.chmod(0o400)
                    files_dir = role_dir / "files"
                    blob_map = _extract_blobs(entry)
                    if blob_map:
                        if store is None:
                            raise ValueError(
                                "BlobStore required to materialize input files"
                            )
                        materialize_tree(store, blob_map, files_dir, read_only=True)
                        files_dir.chmod(0o500)
                    role_dir.chmod(0o500)
                    manifest_inputs[role] = {
                        "mount_path": str(role_dir),
                        "record_path": str(rec_path),
                        "files_dir": str(files_dir) if blob_map else None,
                    }
                else:
                    group_entries: list[JsonObject] = []
                    for item in entry:
                        upstream_id = item["instance_id"]
                        payload = item["payload"]
                        item_dir = role_dir / upstream_id
                        item_dir.mkdir(mode=0o700)
                        rec_path = item_dir / "record.json"
                        write_file(rec_path, canonical_json_bytes(payload))
                        rec_path.chmod(0o400)
                        files_dir = item_dir / "files"
                        blob_map = _extract_blobs(payload)
                        if blob_map:
                            if store is None:
                                raise ValueError(
                                    "BlobStore required to materialize input files"
                                )
                            materialize_tree(store, blob_map, files_dir, read_only=True)
                            files_dir.chmod(0o500)
                        item_dir.chmod(0o500)
                        group_entries.append(
                            {
                                "instance_id": upstream_id,
                                "mount_path": str(item_dir),
                                "record_path": str(rec_path),
                                "files_dir": str(files_dir) if blob_map else None,
                            }
                        )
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
            for key in self.pass_env:
                if key in os.environ:
                    child_env[key] = os.environ[key]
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
                if result_file.is_file():
                    payload = json.loads(result_file.read_bytes())
                    if not isinstance(payload, dict):
                        raise ValueError("output/result.json must be a JSON object")
                else:
                    payload = {}

                output_blobs: dict[str, JsonObject] = {}
                files_out = output_dir / "files"
                if files_out.is_dir():
                    if store is None:
                        raise ValueError(
                            "BlobStore required to store tool output files"
                        )
                    output_blobs = store_tree(store, files_out)

                return {
                    "public": payload.get("public"),
                    "reference": payload.get("reference"),
                    "metadata": payload.get("metadata"),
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
    expose_reference_roles: list[str] = field(default_factory=list)
    output_view: Literal["public", "reference"] = "reference"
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
        if not isinstance(self.expose_reference_roles, list) or not all(
            isinstance(k, str) and k for k in self.expose_reference_roles
        ):
            raise ValueError("expose_reference_roles must be a list of role names")
        if self.output_view not in {"public", "reference"}:
            raise ValueError("output_view must be public or reference")
        if self.timeout_seconds is not None and (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be finite and positive")
        positive_int(self.batch_size, "batch_size")

    def _tool_identity(self, base_dir: Path) -> str:
        if self.tool_version:
            return identity([list(self._argv), self.tool_version, self.env])
        digests: list[str] = []
        for token in self._argv:
            candidate = Path(token)
            if not candidate.is_absolute():
                candidate = base_dir / candidate
            if candidate.is_file():
                digests.append(file_digest(candidate))
        return identity([list(self._argv), digests, self.env])

    def _collect_tasks(
        self, inputs: Iterable[DataRecord], ctx: OperatorContext
    ) -> list[tuple[str, DataRecord, dict[str, JsonObject | list[JsonObject]]]]:
        expose = set(self.expose_reference_roles)
        if not ctx.named_inputs:
            rows = list(inputs)
            return [
                (
                    r.task_id,
                    r,
                    {"input": _record_payload(r, expose_reference="input" in expose)},
                )
                for r in rows
            ]

        scalar_roles: dict[str, dict[str, DataRecord]] = {}
        group_roles: dict[str, dict[str, dict[str, DataRecord]]] = {}
        for role, entry in ctx.named_inputs.items():
            if isinstance(entry, Path):
                by_id: dict[str, DataRecord] = {}
                for rec in ctx.read_named(role):
                    if rec.task_id in by_id:
                        raise ValueError(
                            f"Duplicate task_id {rec.task_id!r} in role {role!r}"
                        )
                    by_id[rec.task_id] = rec
                scalar_roles[role] = by_id
            else:
                grouped: dict[str, dict[str, DataRecord]] = {}
                for upstream_id, recs in ctx.read_group(role).items():
                    by_id = {}
                    for rec in recs:
                        if rec.task_id in by_id:
                            raise ValueError(
                                f"Duplicate task_id {rec.task_id!r} in {role}/{upstream_id}"
                            )
                        by_id[rec.task_id] = rec
                    grouped[upstream_id] = by_id
                group_roles[role] = grouped

        # Determine canonical task_id order from the first scalar role (or first group member).
        if scalar_roles:
            anchor_map = next(iter(scalar_roles.values()))
        else:
            first_group = next(iter(group_roles.values()))
            anchor_map = next(iter(first_group.values()))

        assembled: list[
            tuple[str, DataRecord, dict[str, JsonObject | list[JsonObject]]]
        ] = []
        for task_id, base_rec in anchor_map.items():
            role_payloads: dict[str, JsonObject | list[JsonObject]] = {}
            for role, by_id in scalar_roles.items():
                if task_id not in by_id:
                    raise ValueError(
                        f"Missing task_id {task_id!r} in upstream role {role!r}"
                    )
                role_payloads[role] = _record_payload(
                    by_id[task_id], expose_reference=role in expose
                )
            for role, grouped in group_roles.items():
                items: list[JsonObject] = []
                for upstream_id, by_id in grouped.items():
                    if task_id not in by_id:
                        raise ValueError(
                            f"Missing task_id {task_id!r} in upstream {role}/{upstream_id}"
                        )
                    items.append(
                        {
                            "instance_id": upstream_id,
                            "payload": _record_payload(
                                by_id[task_id], expose_reference=role in expose
                            ),
                        }
                    )
                role_payloads[role] = items
            assembled.append((task_id, base_rec, role_payloads))
        return assembled

    def execute(
        self, inputs: Iterable[DataRecord], ctx: OperatorContext
    ) -> OperatorResult:
        tool_digest = self._tool_identity(ctx.base_dir)
        result = OperatorResult(provenance={"tool": tool_digest})
        blob_root = (
            str(ctx.blobs.root) if isinstance(ctx.blobs, LocalBlobStore) else None
        )
        runner = _ToolRunner(
            command=self._argv,
            blob_root=blob_root,
            blobs=None if blob_root is not None else ctx.blobs,
            env=dict(self.env),
            pass_env=tuple(self.pass_env),
            timeout_seconds=self.timeout_seconds,
            transient_exit_codes=tuple(self.transient_exit_codes),
            business_exit_codes=tuple(self.business_exit_codes),
            cwd=str(ctx.base_dir),
        )
        tasks = self._collect_tasks(inputs, ctx)
        namespace = f"external_tool:{tool_digest}:{self.output_view}"

        def generate() -> Iterator[DataRecord]:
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
                    new_public = (
                        dict(out["public"])
                        if isinstance(out.get("public"), dict)
                        else dict(base_rec.public)
                    )
                    new_ref = (
                        dict(out["reference"])
                        if isinstance(out.get("reference"), dict)
                        else dict(base_rec.reference)
                    )
                    new_meta = (
                        base_rec.metadata | out["metadata"]
                        if isinstance(out.get("metadata"), dict)
                        else dict(base_rec.metadata)
                    )
                    if out.get("output_blobs"):
                        if self.output_view == "public":
                            new_public["files"] = out["output_blobs"]
                        else:
                            new_ref["files"] = out["output_blobs"]
                    result.stats.after += 1
                    yield DataRecord(tid, new_public, new_ref, new_meta)

        result.records = generate()
        return result
