# SPDX-License-Identifier: Apache-2.0
"""Export JSONL, Parquet, HuggingFace Arrow (SFT), or Harbor Task directories."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

from ..artifacts import materialize_tree, validate_rel_path
from ..contracts import DataRecord, JsonObject, canonical_json_bytes
from ..join import JoinConfig, join_named_inputs
from ..operator import DataOperator, OperatorContext, OperatorResult
from ..snapshot import iter_jsonl, json_bytes, write_file
from ..store import BlobStore
from .ingest import validate_task
from .map import project_fields

_DEFAULT_TASK_TOML = 'schema_version = "1.4"\n[environment]\n'
_STANDARD_HARBOR_DIRS = frozenset({"environment", "solution", "tests"})
_RESERVED_HARBOR_METADATA = frozenset({"instruction.md", "task.toml"})
_SFT_MARKER_FILE = ".areal_swe_sft.json"
_SFT_MARKER_PAYLOAD: JsonObject = {
    "format": "areal.swe_sft.pretokenized",
    "version": 1,
}


def _check_harbor_task_id(task_id: str) -> None:
    if task_id in {".", ".."} or Path(task_id).name != task_id:
        raise ValueError("Unsafe Harbor task name")


@dataclass(frozen=True)
class HarborSlotSource:
    """One upstream DAG role contributing files to a Harbor directory slot."""

    role: str
    exclude: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.role, str) or not self.role.strip():
            raise ValueError("Harbor slot source role must be a nonempty string")
        raw = tuple(self.exclude) if isinstance(self.exclude, list) else self.exclude
        if not isinstance(raw, tuple) or not all(isinstance(p, str) for p in raw):
            raise ValueError("Harbor slot exclude must be a sequence of relative paths")
        normalized = tuple(dict.fromkeys(validate_rel_path(p).as_posix() for p in raw))
        object.__setattr__(self, "exclude", normalized)

    @classmethod
    def coerce(cls, value: HarborSlotSource | str | JsonObject) -> HarborSlotSource:
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(role=value)
        if isinstance(value, dict):
            try:
                return cls(**value)
            except TypeError as exc:
                raise ValueError(f"Invalid Harbor slot source: {exc}") from exc
        raise ValueError("Harbor slot source must be a role name or mapping")


@dataclass(frozen=True)
class HarborLayout:
    """Declarative mapping from arbitrary DAG roles to Harbor Task Spec slots."""

    instruction_role: str
    instruction_field: str = "instruction"
    environment: tuple[HarborSlotSource, ...] = ()
    solution: tuple[HarborSlotSource, ...] = ()
    tests: tuple[HarborSlotSource, ...] = ()
    task_toml_role: str | None = None
    extra_dirs: dict[str, tuple[HarborSlotSource, ...]] = field(default_factory=dict)
    metadata_files: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.instruction_role, str)
            or not self.instruction_role.strip()
        ):
            raise ValueError("harbor.instruction role must be a nonempty string")
        if (
            not isinstance(self.instruction_field, str)
            or not self.instruction_field.strip()
        ):
            raise ValueError("harbor.instruction field must be a nonempty string")
        if self.task_toml_role is not None and (
            not isinstance(self.task_toml_role, str) or not self.task_toml_role.strip()
        ):
            raise ValueError("harbor.task_toml must be a nonempty role name")
        for attr in ("environment", "solution", "tests"):
            raw = getattr(self, attr)
            if not isinstance(raw, (list, tuple)):
                raise ValueError(f"harbor.{attr} must be a list of slot sources")
            object.__setattr__(
                self, attr, tuple(HarborSlotSource.coerce(item) for item in raw)
            )
        if not isinstance(self.extra_dirs, dict):
            raise ValueError(
                "harbor.extra_dirs must map directory names to lists of slot sources"
            )
        clean_extra: dict[str, tuple[HarborSlotSource, ...]] = {}
        for dir_name, sources in self.extra_dirs.items():
            rel = validate_rel_path(dir_name).as_posix()
            top = rel.split("/", 1)[0]
            if top in _STANDARD_HARBOR_DIRS or rel in _RESERVED_HARBOR_METADATA:
                raise ValueError(
                    f"harbor.extra_dirs cannot collide with standard Harbor slot {rel!r}"
                )
            if not isinstance(sources, (list, tuple)) or not sources:
                raise ValueError(
                    f"harbor.extra_dirs[{rel!r}] must be a nonempty list of slot sources"
                )
            clean_extra[rel] = tuple(HarborSlotSource.coerce(item) for item in sources)
        object.__setattr__(self, "extra_dirs", clean_extra)
        if not isinstance(self.metadata_files, dict):
            raise ValueError("harbor.metadata_files must map filenames to role lists")
        clean_meta: dict[str, tuple[str, ...]] = {}
        for filename, roles in self.metadata_files.items():
            rel = validate_rel_path(filename).as_posix()
            if rel in _RESERVED_HARBOR_METADATA:
                raise ValueError(f"Reserved Harbor filename in metadata_files: {rel!r}")
            if (
                not isinstance(roles, (list, tuple))
                or not roles
                or not all(isinstance(r, str) and r.strip() for r in roles)
            ):
                raise ValueError(
                    f"harbor.metadata_files[{rel!r}] must be a nonempty list of role names"
                )
            clean_meta[rel] = tuple(dict.fromkeys(roles))
        object.__setattr__(self, "metadata_files", clean_meta)

    @classmethod
    def coerce(cls, value: HarborLayout | JsonObject | None) -> HarborLayout | None:
        if value is None:
            return None
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise ValueError("export.harbor must be a HarborLayout or mapping")
        allowed = {
            "instruction",
            "environment",
            "solution",
            "tests",
            "task_toml",
            "extra_dirs",
            "metadata_files",
        }
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"Unknown export.harbor keys: {sorted(unknown)}")
        instr = value.get("instruction")
        if isinstance(instr, str):
            instr_role, instr_field = instr, "instruction"
        elif isinstance(instr, dict):
            if set(instr) - {"role", "field"} or "role" not in instr:
                raise ValueError(
                    "harbor.instruction mapping must specify 'role' and optional 'field'"
                )
            instr_role = instr["role"]
            instr_field = instr.get("field", "instruction")
        else:
            raise ValueError(
                "harbor.instruction must be a role name or {role, field} mapping"
            )
        return cls(
            instruction_role=instr_role,
            instruction_field=instr_field,
            environment=value.get("environment", ()),
            solution=value.get("solution", ()),
            tests=value.get("tests", ()),
            task_toml_role=value.get("task_toml"),
            extra_dirs=value.get("extra_dirs", {}),
            metadata_files=value.get("metadata_files", {}),
        )

    def referenced_roles(self) -> set[str]:
        roles = {self.instruction_role}
        for group in (
            self.environment,
            self.solution,
            self.tests,
            *self.extra_dirs.values(),
        ):
            roles.update(src.role for src in group)
        if self.task_toml_role is not None:
            roles.add(self.task_toml_role)
        for group in self.metadata_files.values():
            roles.update(group)
        return roles


def _export_single_harbor(
    record: DataRecord, root: Path, *, blobs: BlobStore | None
) -> None:
    task_id = record.task_id
    _check_harbor_task_id(task_id)
    instruction = record.data.get("instruction")
    if not isinstance(instruction, str):
        raise ValueError(
            f"Harbor task {task_id!r} requires a string 'instruction' field"
        )
    task = root / task_id
    task.mkdir()
    write_file(task / "instruction.md", instruction.encode())
    if record.files:
        if blobs is None:
            raise ValueError("BlobStore is required to materialize Harbor task files")
        materialize_tree(blobs, record.files, task)
    if not (task / "task.toml").is_file():
        write_file(task / "task.toml", _DEFAULT_TASK_TOML.encode())
    (task / "environment").mkdir(exist_ok=True)
    validate_task(task)


def _assemble_multi_input_harbor(
    ctx: OperatorContext, join: JoinConfig, layout: HarborLayout
) -> int:
    """Assemble Harbor tasks from named DAG inputs using explicit slot mapping."""
    if ctx.blobs is None:
        raise ValueError("Multi-input Harbor export requires a BlobStore")
    unknown = layout.referenced_roles() - set(ctx.named_inputs)
    if unknown:
        raise ValueError(
            f"export.harbor references unknown upstream role(s): {sorted(unknown)}"
        )
    joined = join_named_inputs(ctx, join, allow_collections=False)
    if not joined:
        raise ValueError("Cannot export an empty Harbor dataset")

    for item in joined:
        task_id = item.task_id
        _check_harbor_task_id(task_id)
        task = ctx.output / task_id
        task.mkdir()
        written: set[str] = set()

        instr_rec = item.scalars.get(layout.instruction_role)
        if instr_rec is None:
            raise ValueError(
                f"Missing instruction role {layout.instruction_role!r} for task {task_id!r}"
            )
        instruction = instr_rec.data.get(layout.instruction_field)
        if not isinstance(instruction, str):
            raise ValueError(
                f"Missing string field {layout.instruction_field!r} in role "
                f"{layout.instruction_role!r} for task {task_id!r}"
            )
        write_file(task / "instruction.md", instruction.encode())
        written.add("instruction.md")

        def _claim(dest: str) -> None:
            if dest in written:
                raise ValueError(
                    f"Harbor slot file collision at {dest!r} for task {task_id!r}"
                )
            written.add(dest)

        if layout.task_toml_role is not None:
            toml_rec = item.scalars.get(layout.task_toml_role)
            if toml_rec is not None and "task.toml" in toml_rec.files:
                _claim("task.toml")
                materialize_tree(
                    ctx.blobs, {"task.toml": toml_rec.files["task.toml"]}, task
                )

        def _materialize_slot(
            slot_name: str,
            sources: tuple[HarborSlotSource, ...],
            *,
            allow_root_files: tuple[str, ...] = (),
        ) -> None:
            staged: dict[str, JsonObject] = {}
            for src in sources:
                rec = item.scalars.get(src.role)
                if rec is None or not rec.files:
                    continue
                excluded = set(src.exclude) | {"instruction.md"}
                if "task.toml" not in allow_root_files:
                    excluded.add("task.toml")
                for rel, desc in rec.files.items():
                    if rel in excluded:
                        continue
                    dest = (
                        rel
                        if (rel in allow_root_files or rel.startswith(f"{slot_name}/"))
                        else f"{slot_name}/{rel}"
                    )
                    _claim(dest)
                    staged[dest] = desc
            if staged:
                materialize_tree(ctx.blobs, staged, task)

        _materialize_slot("environment", layout.environment)
        _materialize_slot("solution", layout.solution)
        _materialize_slot(
            "tests",
            layout.tests,
            allow_root_files=()
            if layout.task_toml_role is not None
            else ("task.toml",),
        )
        for dir_name, sources in sorted(layout.extra_dirs.items()):
            _materialize_slot(dir_name, sources)

        for filename, roles in layout.metadata_files.items():
            payload = {
                role: item.scalars[role].data
                for role in roles
                if item.scalars.get(role) is not None
            }
            if payload:
                _claim(filename)
                target = task / filename
                target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                write_file(target, canonical_json_bytes(payload))

        if "task.toml" not in written:
            write_file(task / "task.toml", _DEFAULT_TASK_TOML.encode())
        (task / "environment").mkdir(exist_ok=True)
        validate_task(task)
    return len(joined)


def _parquet(source: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Keep a fixed schema across row groups and reject dropped/coerced fields.
    target = source.with_suffix(".parquet")
    stream = iter_jsonl(source)
    with ExitStack() as stack:
        writer = None
        while rows := list(islice(stream, 1024)):
            table = pa.Table.from_pylist(rows, schema=writer.schema if writer else None)
            if table.to_pylist() != rows:
                raise ValueError("Parquet requires a uniform, lossless row schema")
            if writer is None:
                writer = stack.enter_context(pq.ParquetWriter(target, table.schema))
            writer.write_table(table)
        if writer is None:
            pq.write_table(
                pa.table({"task_id": pa.array([], type=pa.string())}), target
            )
    target.chmod(0o600)
    source.unlink()


def _validate_pretokenized_sft_rows(rows: list[JsonObject]) -> None:
    for idx, row in enumerate(rows):
        input_ids = row.get("input_ids")
        loss_mask = row.get("loss_mask")
        if (
            not isinstance(input_ids, list)
            or not input_ids
            or not all(type(tok) is int for tok in input_ids)
        ):
            raise ValueError(
                f"hf_arrow SFT row {idx} requires a nonempty list of integer input_ids"
            )
        if (
            not isinstance(loss_mask, list)
            or len(loss_mask) != len(input_ids)
            or not all(type(m) in (int, bool) for m in loss_mask)
            or not any(loss_mask)
        ):
            raise ValueError(
                f"hf_arrow SFT row {idx} requires length-aligned loss_mask with at "
                "least one supervised token"
            )


def _export_hf_arrow(rows: list[JsonObject], output_dir: Path) -> None:
    from datasets import Dataset

    if not rows:
        raise ValueError("Cannot export an empty hf_arrow dataset")
    expected_keys = set(rows[0])
    if any(set(row) != expected_keys for row in rows[1:]):
        raise ValueError("hf_arrow requires a uniform column schema across rows")
    is_pretokenized_sft = {"input_ids", "loss_mask"} <= expected_keys
    if is_pretokenized_sft:
        _validate_pretokenized_sft_rows(rows)
    Dataset.from_list(rows).save_to_disk(str(output_dir))
    if is_pretokenized_sft:
        write_file(
            output_dir / _SFT_MARKER_FILE, canonical_json_bytes(_SFT_MARKER_PAYLOAD)
        )


@dataclass
class ExportOperator(DataOperator):
    is_sink = True
    format: str = "jsonl"
    fields: list[str] | None = None
    include_task_id: bool = True
    join: JoinConfig | JsonObject = field(default_factory=JoinConfig)
    harbor: HarborLayout | JsonObject | None = None

    def __post_init__(self) -> None:
        if self.format not in {"jsonl", "parquet", "harbor", "hf_arrow"}:
            raise ValueError("Expected jsonl, parquet, harbor or hf_arrow")
        if not isinstance(self.include_task_id, bool):
            raise ValueError("export.include_task_id must be a boolean")
        if not self.include_task_id and self.format != "hf_arrow":
            raise ValueError("export.include_task_id=False requires format='hf_arrow'")
        if self.fields is not None:
            if self.format == "harbor":
                raise ValueError("export.fields is not supported with format='harbor'")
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
                    "export.fields must be a nonempty list of unique non-reserved field names"
                )
        if not self.include_task_id and not self.fields:
            raise ValueError(
                "export.include_task_id=False requires explicit export.fields"
            )
        if self.harbor is not None and self.format != "harbor":
            raise ValueError("export.harbor requires format='harbor'")
        self._join = JoinConfig.coerce(self.join)
        self._harbor = HarborLayout.coerce(self.harbor)

    def execute(
        self, inputs: Iterable[DataRecord], ctx: OperatorContext
    ) -> OperatorResult:
        result = OperatorResult()
        if len(ctx.named_inputs) > 1:
            if self.format != "harbor":
                raise ValueError(
                    "Multi-input export is only supported for format='harbor'"
                )
            if self._harbor is None:
                raise ValueError(
                    "Multi-input Harbor export requires an explicit export.harbor layout mapping"
                )
            count = _assemble_multi_input_harbor(ctx, self._join, self._harbor)
            result.stats.before = result.stats.after = count
            return result
        if self._join.anchor is not None and self._join.anchor not in ctx.named_inputs:
            raise ValueError(
                f"Unknown join.anchor role {self._join.anchor!r}; "
                f"available roles: {sorted(ctx.named_inputs)}"
            )
        if self._harbor is not None and ctx.named_inputs:
            count = _assemble_multi_input_harbor(ctx, self._join, self._harbor)
            result.stats.before = result.stats.after = count
            return result

        seen: set[str] = set()
        arrow_rows: list[JsonObject] = []
        with ExitStack() as stack:
            out_file = None
            if self.format in {"jsonl", "parquet"}:
                path = ctx.output / "data.jsonl"
                out_file = stack.enter_context(path.open("xb"))
                path.chmod(0o600)
            for row in inputs:
                if row.task_id in seen:
                    raise ValueError("Duplicate task_id in export")
                seen.add(row.task_id)
                if self.format == "harbor":
                    _export_single_harbor(row, ctx.output, blobs=ctx.blobs)
                    continue
                projected = project_fields(row.data, self.fields, label="export.fields")
                item = (
                    {"task_id": row.task_id} | projected
                    if self.include_task_id
                    else projected
                )
                if self.format == "hf_arrow":
                    arrow_rows.append(item)
                else:
                    assert out_file is not None
                    out_file.write(json_bytes(item))
        if self.format == "parquet":
            _parquet(ctx.output / "data.jsonl")
        elif self.format == "hf_arrow":
            _export_hf_arrow(arrow_rows, ctx.output)
        elif self.format == "harbor" and not seen:
            raise ValueError("Cannot export an empty Harbor dataset")
        result.stats.before = result.stats.after = len(seen)
        return result
