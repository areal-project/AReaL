# SPDX-License-Identifier: Apache-2.0

"""Complete Qwen4-Exp text-training exports with fixed HF vision assets."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import torch.distributed as dist

from areal.engine.core.model import is_qwen4_model

_HF_AUXILIARY_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "tiktoken.model",
    "encoding_qwen4.py",
    "tokenization_qwen4.py",
    "processing_qwen4.py",
    "processor_config.json",
    "configuration.json",
    "generation_config.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)


def _qwen4_weight_source(source_path: str, output_path: str) -> str:
    """Bind a processor view to an explicitly trusted, indexed weight directory."""
    override = os.environ.get("AREAL_QWEN4_HF_WEIGHTS_ROOT")
    if override is None:
        return source_path
    root = Path(override)
    if not root.is_absolute():
        raise ValueError("Qwen4 HF weights root must be an absolute path")
    root = root.resolve(strict=True)
    view = Path(source_path).resolve(strict=True)
    output = Path(output_path)
    if output.is_symlink():
        raise ValueError("Qwen4 HF output directory must not be a symlink")
    output = output.resolve()
    if output.is_relative_to(root) or output.is_relative_to(view):
        raise ValueError("Qwen4 HF export must not overwrite the source or its view")

    # Check the nearest existing ancestor before any rank creates directories.
    ancestor = output
    while not ancestor.exists():
        ancestor = ancestor.parent
    if not ancestor.is_dir():
        raise ValueError("Qwen4 HF output or parent is not a directory")

    if output.is_dir():
        for entry in output.iterdir():
            if entry.is_symlink() or (entry.is_file() and entry.stat().st_nlink > 1):
                raise ValueError(f"Linked Qwen4 HF output file: {entry.name}")

    def checked_file(name: str) -> Path:
        path = root / name
        if not path.resolve(strict=True).is_relative_to(root) or not path.is_file():
            raise ValueError(f"Invalid Qwen4 HF source file: {name}")
        if not (view / name).samefile(path):
            raise ValueError(f"Qwen4 HF view does not match its source: {name}")
        return path

    checked_file("config.json")
    index = checked_file("model.safetensors.index.json")
    weight_map = json.loads(index.read_text()).get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Invalid Qwen4 HF source weight_map")
    shards = set(weight_map.values())
    for name in shards:
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or not name.endswith(".safetensors")
        ):
            raise ValueError(f"Invalid Qwen4 HF shard name: {name!r}")
        checked_file(name)
    for directory in (root, view):
        if {p.name for p in directory.glob("*.safetensors")} != shards:
            raise ValueError("Qwen4 HF source shard set differs from the index")
    return str(root)


def preflight_qwen4_hf_export(
    source_path: str, output_path: str, cpu_group: dist.ProcessGroup
) -> None:
    """Fail all writers together before the bridge opens any destination shard."""
    # Do not branch on a rank-local environment variable before a collective.
    error = None
    override = os.environ.get("AREAL_QWEN4_HF_WEIGHTS_ROOT")
    try:
        if override is not None:
            _qwen4_weight_source(source_path, output_path)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    statuses = [None] * dist.get_world_size(group=cpu_group)
    dist.all_gather_object(statuses, (override, error), group=cpu_group)
    for rank, (root, failure) in enumerate(statuses):
        if failure:
            raise RuntimeError(
                f"Qwen4 HF export preflight failed on rank {rank}: {failure}"
            )
        if root != statuses[0][0]:
            raise RuntimeError("Qwen4 HF weights root differs across ranks")


def _preserve_hf_auxiliary_files(
    source_path: str, output_path: str
) -> dict[str, list[str]]:
    """Fill missing runtime assets after tokenizer/processor exports take priority."""
    source = Path(source_path)
    output = Path(output_path)
    copied = []
    preserved = []
    for filename in _HF_AUXILIARY_FILES:
        source_file = source / filename
        output_file = output / filename
        if output_file.is_symlink():
            raise ValueError(
                f"Exported HF auxiliary file must not be a symlink: {output_file}"
            )
        if output_file.exists() and not output_file.is_file():
            raise ValueError(
                f"Exported HF auxiliary path must be a regular file: {output_file}"
            )
        if output_file.is_file():
            preserved.append(filename)
        elif source_file.is_file():
            # The trainer may overwrite worker exports from a read-only model.
            shutil.copyfile(source_file, output_file)
            copied.append(filename)
    return {"copied": copied, "preserved_existing": preserved}


def finalize_mcore_bridge_checkpoint(
    source_path: str,
    output_path: str,
    *,
    hf_config: Any,
    language_model_only: bool,
    mtp_enabled: bool,
    cpu_group: dist.ProcessGroup,
    tokenizer: Any | None = None,
    processor: Any | None = None,
) -> dict[str, Any]:
    """Publish fixed weights and metadata on rank zero; broadcast errors to peers.

    All ranks must call after the bridge's tensor-save collectives have returned.
    This cannot recover a failed rank inside the upstream tensor-save collectives.
    """
    result: list[Any] = [None, None]
    if dist.get_rank(group=cpu_group) == 0:
        try:
            config = hf_config
            report = {}
            if is_qwen4_model(hf_config.model_type):
                from mcore_bridge.utils.qwen4_exp_checkpoint import (
                    qwen4_exp_export_config,
                    restore_qwen4_exp_fixed_assets,
                )

                report = restore_qwen4_exp_fixed_assets(
                    _qwen4_weight_source(source_path, output_path),
                    output_path,
                    language_model_only=language_model_only,
                    mtp_enabled=mtp_enabled,
                )
                config = qwen4_exp_export_config(hf_config, mtp_enabled=mtp_enabled)
            config.save_pretrained(output_path)
            if tokenizer is not None:
                tokenizer.save_pretrained(output_path)
            if processor is not None:
                processor.save_pretrained(output_path)
            report["auxiliary_files"] = _preserve_hf_auxiliary_files(
                source_path, output_path
            )
            result[0] = report
        except Exception as exc:
            result[1] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(
        result,
        src=dist.get_global_rank(cpu_group, 0),
        group=cpu_group,
    )
    if result[1] is not None:
        raise RuntimeError(f"mcore-bridge checkpoint finalization failed: {result[1]}")
    return result[0]
