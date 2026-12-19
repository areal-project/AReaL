# SPDX-License-Identifier: Apache-2.0

"""Convert OpenAI Chat Completions JSONL to pretokenized Ling SFT data."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from datasets import Dataset, DatasetDict

from areal.dataset.sft_data import SFT_FEATURES, save_sft_dataset
from areal.dataset.sft_messages import read_rows
from areal.utils.hf_utils import load_hf_tokenizer


def convert(args):
    if (
        args.input.is_dir()
        and args.validation
        and args.validation.resolve().is_relative_to(args.input.resolve())
    ):
        raise ValueError("Validation data must be outside the training directory")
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
    paths = {"train": args.input}
    if args.validation:
        paths["validation"] = args.validation
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staging = Path(tmp) / "dataset"
        splits = DatasetDict()
        for name, path in paths.items():
            splits[name] = Dataset.from_generator(
                read_rows,
                gen_kwargs=dict(
                    path=path,
                    model=args.model,
                    max_length=args.max_length,
                    allow_remote_images=args.allow_remote_images,
                    path_map=args.path_map,
                    chat_template=args.chat_template,
                    image_size=image_size,
                ),
                features=SFT_FEATURES,
                cache_dir=str(Path(tmp) / name),
                writer_batch_size=1,
                # Local image contents may change without a JSONL change.
                fingerprint=uuid4().hex,
            )
        tokenizer = load_hf_tokenizer(args.model)
        save_sft_dataset(
            splits,
            staging,
            model=args.model,
            image_token_id=tokenizer.image_token_id,
            max_length=args.max_length,
            mask_policy="assistant completions except weight=0 or learnable=false, excluding generation prompt and including turn terminators",
        )
        del splits
        staging.rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="JSONL file or directory of training conversations",
    )
    parser.add_argument(
        "--validation", type=Path, help="Optional held-out messages JSONL"
    )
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
        "--chat-template", type=Path, help="Override the tokenizer Jinja template"
    )
    parser.add_argument("--pixels", nargs=2, type=int, metavar=("MIN", "MAX"))
    convert(parser.parse_args())


if __name__ == "__main__":
    main()
