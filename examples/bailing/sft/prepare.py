# SPDX-License-Identifier: Apache-2.0

"""Convert OpenAI Chat Completions JSONL to pretokenized multimodal SFT data."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import DatasetDict, config

from .cache import prepare_message_files


def sources(paths):
    for path in paths:
        if path.is_dir():
            yield from sorted(path.rglob("*.jsonl"))
        elif path.is_file() and path.suffix.lower() == ".jsonl":
            yield path
        else:
            raise ValueError(f"Expected JSONL file or directory: {path}")


def convert(args):
    if args.allow_remote_images and args.cache_dir:
        raise ValueError("Persistent caching requires local images")
    paths = {"train": list(sources(args.input))}
    if args.validation:
        paths["test"] = list(sources(args.validation))
        if {p.resolve() for p in paths["train"]} & {p.resolve() for p in paths["test"]}:
            raise ValueError("Training and validation sources overlap")
    if args.max_length < 1:
        raise ValueError("--max-length must be positive")
    image_size = None
    if args.pixels:
        low, high = args.pixels
        if not 0 < low <= high:
            raise ValueError("Expected 0 < min pixels <= max pixels")
        image_size = dict(shortest_edge=low, longest_edge=high)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staging = Path(tmp) / "dataset"
        splits = DatasetDict()
        for name, files in paths.items():
            splits[name] = prepare_message_files(
                files,
                args.model,
                args.cache_dir or Path(tmp) / name,
                max_length=args.max_length,
                chat_template=args.chat_template,
                image_size=image_size,
                preprocessing_workers=args.preprocessing_workers,
                path_map=args.path_map,
                allow_remote_images=args.allow_remote_images,
            )
        # save_to_disk combines rows before writing each batch. Several long
        # image trajectories can overflow Arrow's int32 list offsets together.
        previous = config.DEFAULT_MAX_BATCH_SIZE
        try:
            config.DEFAULT_MAX_BATCH_SIZE = 1
            splits.save_to_disk(str(staging))
        finally:
            config.DEFAULT_MAX_BATCH_SIZE = previous
        staging.rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        nargs="+",
        type=Path,
        help="JSONL file or directory of training conversations",
    )
    parser.add_argument(
        "--validation", nargs="+", type=Path, help="Optional held-out messages JSONL"
    )
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--preprocessing-workers", type=int, default=4)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-length", type=int, default=262144)
    parser.add_argument("--allow-remote-images", action="store_true")
    parser.add_argument(
        "--path-map",
        nargs=2,
        type=Path,
        action="append",
        default=[],
        metavar=("FROM", "TO"),
    )
    parser.add_argument(
        "--chat-template",
        type=Path,
        help="Override the tokenizer Jinja template. The assistant generation prefix "
        "must be independent of message history for fixed tools and thinking mode.",
    )
    parser.add_argument("--pixels", nargs=2, type=int, metavar=("MIN", "MAX"))
    convert(parser.parse_args())


if __name__ == "__main__":
    main()
