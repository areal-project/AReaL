# SPDX-License-Identifier: Apache-2.0
"""Read-only evidence for a one-step Harbor update or matched zero-reward control."""

from __future__ import annotations

import json
import math
import re
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

_PROJECTION = re.compile(r"(?:^|\.)(?:gate|up|down|q|k|v|o|out)_proj\.weight$")
_SMOKE_STEP = "epoch0epochstep0globalstep0"


def _training_stats(log: Path) -> dict:
    # StatsLogger prints the metrics table *after* the step header. Step zero
    # may contain evaluation data, and the denominator can be the epoch budget.
    text = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text(errors="replace"))
    steps = list(re.finditer(r"Train step ([1-9]\d*)/\d+ done\.", text))
    if len(steps) != 1 or steps[0][1] != "1":
        raise ValueError("Expected exactly one completed training step")
    if text.count("Training completes!") != 1:
        raise ValueError("Missing or ambiguous training completion")
    complete = text.index("Training completes!")
    if "Loading weights from disk done" not in text[:complete]:
        raise ValueError("No completed rollout disk sync before training completion")
    table = text[steps[0].end() : complete]

    def metric(key: str) -> float:
        matches = re.findall(rf"(?<![\w/]){re.escape(key)}\s*[│|]\s*([^\s│|]+)", table)
        if len(matches) != 1:
            raise ValueError(f"Missing or ambiguous step-one metric {key}")
        value = float(matches[0])
        if not math.isfinite(value):
            raise ValueError(f"Non-finite {key}")
        return value

    return {
        "lr": metric("ppo_actor/update/lr"),
        "grad_norm": metric("ppo_actor/update/grad_norm"),
        "disk_sync": True,
    }


def _projections(root: Path, stack: ExitStack) -> dict:
    """Read only the safetensors headers until a projection slice is requested."""
    index = root / "model.safetensors.index.json"
    if index.is_file():
        owners = json.loads(index.read_text())["weight_map"]
        files = set(owners.values())
        if any(
            Path(name).name != name or not name.endswith(".safetensors")
            for name in files
        ):
            raise ValueError(f"Invalid shard path in {index}")
    else:
        owners = None
        files = {"model.safetensors"}
    result = {}
    for name in sorted(files):
        path = root / name
        if not path.is_file():
            raise ValueError(f"Missing weights: {path}")
        reader = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
        for key in reader.keys():
            if not _PROJECTION.search(key) or key.startswith(("model.visual.", "mtp.")):
                continue
            if key in result or (owners is not None and owners.get(key) != name):
                raise ValueError(f"Ambiguous or incorrect checkpoint shard for {key}")
            result[key] = reader.get_slice(key)
    return result


def verify_update(
    base: Path, checkpoints: Path, log: Path, *, control: bool = False
) -> dict:
    """Check optimizer evidence and bounded, name-aligned projection slices on CPU.

    The caller supplies a fresh one-step run and independently verifies the
    per-session rewards. Sample equality cannot establish whole-model equality.
    """
    stats = _training_stats(log)
    if stats["lr"] <= 0:
        raise ValueError("The smoke run requires a positive learning rate")
    grad = stats["grad_norm"]
    if (control and grad != 0) or (not control and grad <= 0):
        raise ValueError(f"Unexpected grad_norm={grad} for control={control}")
    saved = list(checkpoints.glob("*/*/*/default/epoch*globalstep*"))
    if len(saved) != 1 or saved[0].name != _SMOKE_STEP:
        raise ValueError(
            f"Expected exactly one {_SMOKE_STEP} checkpoint under {checkpoints}"
        )
    checkpoint = saved[0]
    if checkpoint.samefile(base):
        raise ValueError("Checkpoint must be distinct from the starting model")

    with ExitStack() as stack:
        original = _projections(base, stack)
        updated = _projections(checkpoint, stack)
        keys = sorted(original.keys() & updated.keys())
        # VLM exports can omit auxiliary modules. Require broad coverage of
        # the language projections instead of accepting one coincidental match.
        if not keys or len(keys) * 2 < max(len(original), len(updated)):
            raise ValueError("Insufficient shared projection weights")
        sampled = changed = 0
        for key in keys:
            before, after = original[key], updated[key]
            shape = before.get_shape()
            if len(shape) != 2 or min(shape) < 1 or shape != after.get_shape():
                raise ValueError(f"Invalid or mismatched shape for {key}")
            if before.get_dtype() != after.get_dtype():
                raise ValueError(f"Mismatched dtype for {key}")
            # Keep reads small across every shared projection, even for wide MLPs.
            rows = min(shape[0], 48, max(1, 16384 // shape[1]))
            left, right = before[:rows, :], after[:rows, :]
            if not left.is_floating_point() or not (
                torch.isfinite(left).all() and torch.isfinite(right).all()
            ):
                raise ValueError(f"Invalid projection values in {key}")
            sampled += left.numel()
            changed += int(torch.count_nonzero(left != right))

    if control and changed:
        raise ValueError("Zero-reward control changed sampled weights")
    if not control and not changed:
        raise ValueError("No sampled weights changed after the update")
    return {
        **stats,
        "control": control,
        "checkpoint": str(checkpoint.relative_to(checkpoints)),
        "sampled_tensors": len(keys),
        "sampled_elements": sampled,
        "changed_elements": changed,
    }
