# SPDX-License-Identifier: Apache-2.0

"""Join RL completions to their original diagrams and save an SFT dataset."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from datasets import Dataset, DatasetDict

from examples.vlm.ling32_flash.sft_data import normalize_image_tokens, process_prompt

from areal.dataset.geometry3k import get_geometry3k_rl_dataset
from areal.utils import logging
from areal.utils.hf_utils import load_hf_processor_and_tokenizer

logger = logging.getLogger("LingSFTData")


def split_rows(rows, seed: int, valid_fraction: float):
    source_ids = sorted({row["image_hash"] for row in rows})
    if len(source_ids) < 2:
        raise ValueError("At least two distinct source diagrams are required")
    random.Random(seed).shuffle(source_ids)
    num_valid = min(
        len(source_ids) - 1, max(1, round(len(source_ids) * valid_fraction))
    )
    valid_ids = set(source_ids[:num_valid])
    train = [row for row in rows if row["image_hash"] not in valid_ids]
    valid = [row for row in rows if row["image_hash"] in valid_ids]
    random.Random(seed).shuffle(train)
    random.Random(seed).shuffle(valid)
    return train, valid


def prepare(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if not 0 < args.valid_fraction < 1:
        raise ValueError("valid-fraction must be between zero and one")
    processor, tokenizer = load_hf_processor_and_tokenizer(args.model)
    if type(processor).__name__ != "BailingMM2Processor":
        raise ValueError("This converter expects the released Ling image processor")
    source = get_geometry3k_rl_dataset(args.source, args.source_split, processor)
    prompt_index = defaultdict(list)
    for index, sample in enumerate(source):
        # Ling's image-token expansion appends one newline after each image.
        text = sample["messages"].replace(
            processor.vision_end_token, processor.vision_end_token + "\n"
        )
        text = tokenizer.decode(tokenizer.encode(text, add_special_tokens=False))
        prompt_index[normalize_image_tokens(text, processor.image_token)].append(index)

    counts = Counter()
    prepared = []
    cached_prompts = {}
    seen = set()
    files = sorted(args.rollout.glob("*/*.jsonl"))
    if not files:
        raise ValueError(f"No rollout JSONL files found in {args.rollout}")
    for path in files:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            counts["read"] += 1
            if row["reward"] + 1e-6 < args.min_reward:
                counts["below_reward"] += 1
                continue
            key = normalize_image_tokens(row["prompt"], processor.image_token)
            candidates = prompt_index.get(key, [])
            if len(candidates) != 1:
                counts["ambiguous_source" if candidates else "missing_source"] += 1
                continue
            index = candidates[0]
            identity = (index, row["completion"])
            if identity in seen:
                counts["duplicate"] += 1
                continue
            completion_ids = tokenizer.encode(
                row["completion"], add_special_tokens=False
            )
            if (
                not completion_ids
                or row["prompt_len"] + len(completion_ids) > args.max_length
            ):
                counts["invalid_length"] += 1
                continue
            if index not in cached_prompts:
                sample = source[index]
                processed = process_prompt(
                    processor, sample["messages"], sample["images"]
                )
                cached_prompts[index] = (
                    sample,
                    processed["input_ids"].reshape(-1).tolist(),
                )
            sample, prompt_ids = cached_prompts[index]
            if (
                len(prompt_ids) != row["prompt_len"]
                or tokenizer.decode(prompt_ids) != row["prompt"]
            ):
                raise ValueError(
                    f"Original image does not reproduce trajectory prompt in {path}"
                )
            seen.add(identity)
            # A fresh RGB copy clears PIL's JPEG format metadata. Arrow then
            # stores PNG, preserving the exact pixels used by the RL processor.
            images = [image.convert("RGB") for image in sample["images"]]
            image_hash = hashlib.sha256()
            for image in images:
                image_hash.update(str(image.size).encode())
                image_hash.update(image.tobytes())
            prepared.append(
                {
                    "messages": sample["messages"],
                    "images": images,
                    "input_ids": prompt_ids + completion_ids,
                    "prompt_len": len(prompt_ids),
                    "completion": row["completion"],
                    "reward": row["reward"],
                    "source_index": index,
                    "image_hash": image_hash.hexdigest(),
                    "trajectory_file": str(path.relative_to(args.rollout)),
                    "task_id": row["task_id"],
                    "sample_idx": row["sample_idx"],
                    "head_version": row["head_version"],
                    "tail_version": row["tail_version"],
                }
            )
    train, valid = split_rows(prepared, args.seed, args.valid_fraction)
    if args.max_train_samples is not None:
        train = train[: args.max_train_samples]
    if args.max_valid_samples is not None:
        valid = valid[: args.max_valid_samples]
    if not train or not valid:
        raise ValueError("Both SFT splits must contain examples")
    dataset = DatasetDict(
        train=Dataset.from_list(train), validation=Dataset.from_list(valid)
    )
    manifest = dict(
        source=args.source,
        source_split=args.source_split,
        rollout=str(args.rollout.resolve()),
        model=args.model,
        min_reward=args.min_reward,
        max_length=args.max_length,
        seed=args.seed,
        counts=dict(counts),
        train_samples=len(train),
        validation_samples=len(valid),
        train_unique_images=len({row["image_hash"] for row in train}),
        validation_unique_images=len({row["image_hash"] for row in valid}),
        train_source_ids=sorted({row["source_index"] for row in train}),
        validation_source_ids=sorted({row["source_index"] for row in valid}),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".ling-sft-") as temporary:
        staging = Path(temporary) / "dataset"
        dataset.save_to_disk(str(staging))
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(args.output)
    logger.info("Saved %s", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--source-split", default="train")
    parser.add_argument("--rollout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-reward", type=float, default=0.9)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--valid-fraction", type=float, default=0.1)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-valid-samples", type=int)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
