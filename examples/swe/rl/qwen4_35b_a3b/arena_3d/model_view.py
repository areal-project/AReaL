# SPDX-License-Identifier: Apache-2.0
"""Prepare the 1 MP processor view without copying or writing checkpoint data."""

import argparse
import json
from pathlib import Path

PROCESSOR = "preprocessor_config.json"
INDEX = "model.safetensors.index.json"


def _checked_file(root: Path, name: str) -> Path:
    file = (root / name).resolve(strict=True)
    if not file.is_relative_to(root) or not file.is_file():
        raise ValueError(f"Expected a file inside the HF root: {name}")
    return file


def prepare_view(root: Path, view: Path, *, create: bool = False) -> None:
    """Check a linked view or create a fresh one outside the trusted HF root."""
    if not root.is_absolute() or not view.is_absolute():
        raise ValueError("HF root and view require absolute paths")
    root = root.resolve(strict=True)
    if view.resolve().is_relative_to(root) or view.is_symlink():
        raise ValueError("Use a separate directory outside the HF root")
    processor = json.loads(_checked_file(root, PROCESSOR).read_text())
    size = processor["size"]
    if size["shortest_edge"] != 65536 or size["longest_edge"] not in (
        16777216,
        1048576,
    ):
        raise ValueError("Unexpected Qwen4 image limits")
    size["longest_edge"] = 1048576
    shards = set(
        json.loads(_checked_file(root, INDEX).read_text())["weight_map"].values()
    )
    if not shards or any(
        Path(s).name != s or not s.endswith(".safetensors") for s in shards
    ):
        raise ValueError("Expected indexed HF shards in the checkpoint root")
    if {p.name for p in root.glob("*.safetensors")} != shards:
        raise ValueError("The HF shard set does not match the index")
    for name in {"config.json", *shards}:
        _checked_file(root, name)
    if create:
        view.mkdir(mode=0o700)
        for source in root.iterdir():
            if source.name != PROCESSOR:
                (view / source.name).symlink_to(source)
        with (view / PROCESSOR).open("x") as output:
            json.dump(processor, output, indent=2)
    if {p.name for p in view.iterdir()} != {p.name for p in root.iterdir()}:
        raise ValueError("The view and the HF root must contain the same entries")
    for source in root.iterdir():
        if source.name != PROCESSOR and not (view / source.name).samefile(source):
            raise ValueError(f"Unlinked HF file: {source.name}")
    if json.loads((view / PROCESSOR).read_text()) != processor:
        raise ValueError("The processor view must only change the image limit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("view", type=Path)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    prepare_view(args.root, args.view, create=args.create)
