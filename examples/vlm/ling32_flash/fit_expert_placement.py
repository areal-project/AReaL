# SPDX-License-Identifier: Apache-2.0
"""Fit static Ling EP slots from a single run's local W&B expert-load tables."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_loads(directory: Path, first: int, last: int) -> tuple[int, np.ndarray]:
    """Average per-layer relative loads. Training step one has W&B file index zero."""
    if first < 1 or last < first:
        raise ValueError("Expected a nonempty one-based training step interval")
    mean = None
    for step in range(first, last + 1):
        paths = list(directory.glob(f"expert_loads_{step - 1}_*.table.json"))
        if len(paths) != 1:
            raise ValueError(f"Expected exactly one expert table for step {step}")
        table = json.loads(paths[0].read_text())
        cols = [table["columns"].index(k) for k in ("layer", "expert", "tokens")]
        data = np.asarray(table["data"], dtype=np.float64)[:, cols]
        data = data[np.lexsort((data[:, 1], data[:, 0]))]
        start = int(data[0, 0])
        shape = (int(data[-1, 0]) - start + 1, int(data[:, 1].max()) + 1)
        if start < 0 or min(shape) < 1 or shape[0] * shape[1] != len(data):
            raise ValueError(f"Invalid expert table dimensions at step {step}")
        if mean is None:
            mean = np.zeros(shape)
            first_layer = start
        layer, expert = np.indices(shape)
        if (
            start != first_layer
            or shape != mean.shape
            or not np.array_equal(data[:, 0], layer.ravel() + start)
            or not np.array_equal(data[:, 1], expert.ravel())
        ):
            raise ValueError(
                f"Missing, duplicate or inconsistent experts at step {step}"
            )
        loads = data[:, 2].reshape(shape)
        if (
            not np.isfinite(loads).all()
            or (loads < 0).any()
            or (loads.sum(1) == 0).any()
        ):
            raise ValueError(f"Invalid expert loads at step {step}")
        mean += loads / loads.mean(1, keepdims=True)
    return first_layer, mean / (last - first + 1)


def fit(loads: np.ndarray, ep: int, swaps: int) -> np.ndarray:
    """Exchange two slots only when this reduces the gap between busiest and least busy ranks."""
    layers, experts = loads.shape
    if ep < 2 or experts % ep or swaps < 1:
        raise ValueError("Expected equal EP partitions and a positive swap budget")
    slots = experts // ep
    order = np.tile(np.arange(experts), (layers, 1))
    for layer, row in zip(loads, order, strict=True):
        for _ in range(swaps):
            current = layer[row]
            sums = current.reshape(ep, slots).sum(1)
            left = sums.argmax() * slots + np.arange(slots)
            right = sums.argmin() * slots + np.arange(slots)
            target = (sums.max() - sums.min()) / 2
            error = np.abs(current[left, None] - current[right] - target)
            i, j = np.unravel_index(error.argmin(), error.shape)
            if error[i, j] >= target:
                break
            a, b = left[i], right[j]
            row[a], row[b] = row[b], row[a]
    return order


def write_csv(path: Path, first_layer: int, order: np.ndarray, ep: int) -> None:
    slots = order.shape[1] // ep
    changed = np.argwhere(order != np.arange(order.shape[1]))
    if not len(changed):
        raise ValueError("No beneficial swaps found. Leave expert_placement unset")
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "layer_0_based",
                "logical_expert_id",
                "current_ep_rank",
                "current_local_slot",
                "proposed_ep_rank",
                "proposed_local_slot",
            )
        )
        for layer, physical in changed:
            logical = order[layer, physical]
            writer.writerow(
                (
                    layer + first_layer,
                    logical,
                    *divmod(logical, slots),
                    *divmod(physical, slots),
                )
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first-step", type=int, required=True)
    parser.add_argument("--last-step", type=int, required=True)
    parser.add_argument("--ep", type=int, required=True)
    parser.add_argument(
        "--swaps",
        type=int,
        default=16,
        help="Maximum pair swaps per layer (default: 16)",
    )
    args = parser.parse_args()
    start, loads = read_loads(args.tables, args.first_step, args.last_step)
    write_csv(args.output, start, fit(loads, args.ep, args.swaps), args.ep)


if __name__ == "__main__":
    main()
