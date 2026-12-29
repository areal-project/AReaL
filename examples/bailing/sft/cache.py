# SPDX-License-Identifier: Apache-2.0
"""Materialize ordered OpenAI message files as shared, memory-mapped Arrow data."""

import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pyarrow as pa
import transformers
from datasets import Dataset, concatenate_datasets
from filelock import FileLock

from areal.utils.hf_utils import load_hf_tokenizer

from .messages import normalize_messages, read_rows
from .schema import SFT_FEATURES


def _digest_file(path: Path) -> bytes:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def _source_key(path: Path, settings: bytes, path_map=()) -> str:
    digest = hashlib.sha256(settings)
    digest.update(_digest_file(path))
    image_digests = {}
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                _, images = normalize_messages(
                    json.loads(line), path.parent, False, path_map
                )
                for image in images:
                    url = image["image"]
                    if not url.startswith("data:image/"):
                        if url not in image_digests:
                            image_digests[url] = _digest_file(Path(url))
                        digest.update(image_digests[url])
            except Exception as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return digest.hexdigest()


def _list_column(values: pa.Array) -> pa.ListArray:
    return pa.ListArray.from_arrays(pa.array([0, len(values)], type=pa.int32()), values)


def _record_batch(row: dict) -> pa.RecordBatch:
    """Avoid expanding large pixel matrices into Python lists of floats."""
    schema = SFT_FEATURES.arrow_schema
    columns = [
        _list_column(pa.array(np.asarray(row[f.name]), type=f.type.value_type))
        for f in list(schema)[:3]
    ]
    media = row["multi_modal_input"]
    if media:
        matrices = {}
        for key in ("pixel_values", "image_grid_thw"):
            matrix = np.asarray(media[0][key])
            offsets = np.arange(len(matrix) + 1, dtype=np.int32) * matrix.shape[1]
            values = pa.ListArray.from_arrays(offsets, pa.array(matrix.reshape(-1)))
            matrices[key] = _list_column(values)
        columns.append(
            _list_column(
                pa.StructArray.from_arrays(
                    list(matrices.values()), names=list(matrices)
                )
            )
        )
    else:
        columns.append(pa.array([[]], type=schema.field(3).type))
    return pa.RecordBatch.from_arrays(columns, schema=schema)


def _build_file(
    task: tuple[Path, Path],
    *,
    model: str,
    cache_fingerprint: bytes,
    chat_template: str | None,
    image_size: dict | None,
    path_map: list,
    allow_remote_images: bool,
    max_length: int | None,
) -> None:
    path, dest = task
    with FileLock(str(dest) + ".lock"):
        if dest.exists():
            return
        with TemporaryDirectory(dir=dest.parent) as tmp:
            staging = Path(tmp) / dest.name
            with pa.ipc.new_stream(str(staging), SFT_FEATURES.arrow_schema) as writer:
                for row in read_rows(
                    path,
                    model,
                    max_length,
                    allow_remote_images,
                    path_map=path_map,
                    cache_fingerprint=cache_fingerprint,
                    chat_template=Path(chat_template) if chat_template else None,
                    image_size=image_size,
                ):
                    writer.write_batch(_record_batch(row))
            staging.replace(dest)


def prepare_message_files(
    paths: list[Path],
    model: str,
    cache_dir: Path,
    *,
    max_length: int | None = None,
    chat_template: str | None = None,
    image_size: dict | None = None,
    preprocessing_workers: int = 4,
    path_map=(),
    allow_remote_images: bool = False,
) -> Dataset:
    """Cache each source separately. File order and line order define row IDs."""
    if not paths or preprocessing_workers < 1:
        raise ValueError("Expected JSONL files and a positive preprocessing_workers")
    settings = hashlib.sha256(
        json.dumps(
            [5, transformers.__version__, model, image_size, max_length], sort_keys=True
        ).encode()
    )
    if chat_template:
        settings.update(_digest_file(Path(chat_template)))
    if Path(model).is_dir():
        for file in sorted(Path(model).iterdir()):
            if (
                file.is_file()
                and file.suffix
                in (".py", ".json", ".jinja", ".model", ".txt", ".tiktoken", ".vocab")
                and not file.name.endswith(".index.json")
            ):
                settings.update(_digest_file(file))
    else:
        tokenizer = load_hf_tokenizer(model)
        vocab = (
            tokenizer.backend_tokenizer.to_str()
            if tokenizer.is_fast
            else json.dumps(tokenizer.get_vocab(), sort_keys=True)
        )
        settings.update(vocab.encode())
        settings.update(str(tokenizer.chat_template).encode())
        settings.update(str(tokenizer.init_kwargs.get("_commit_hash")).encode())
    cache_dir.mkdir(parents=True, exist_ok=True)

    # URLs can change without the JSONL changing. The CLI uses a temporary
    # directory for remote images and never reuses a previously fetched URL.
    files = [
        cache_dir
        / (
            f"{uuid4().hex}.arrow"
            if allow_remote_images
            else f"{_source_key(path, settings.digest(), path_map)}.arrow"
        )
        for path in paths
    ]
    tasks = [
        (src, dst) for src, dst in zip(paths, files, strict=True) if not dst.exists()
    ]
    build = partial(
        _build_file,
        model=model,
        cache_fingerprint=settings.digest(),
        chat_template=chat_template,
        image_size=image_size,
        max_length=max_length,
        path_map=path_map,
        allow_remote_images=allow_remote_images,
    )
    # Jinja assistant span trackers are shared across threads. Use independent
    # interpreters, without forking the trainer's CUDA state.
    if len(tasks) > 1 and preprocessing_workers > 1:
        with ProcessPoolExecutor(
            max_workers=min(preprocessing_workers, len(tasks)),
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            list(pool.map(build, tasks))
    else:
        for task in tasks:
            build(task)
    datasets = [Dataset.from_file(str(f.resolve())) for f in files]
    if not any(len(d) for d in datasets):
        raise ValueError("No SFT rows after filtering")
    return concatenate_datasets(datasets)
