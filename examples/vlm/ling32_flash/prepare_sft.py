# SPDX-License-Identifier: Apache-2.0

"""Join RL completions to their original diagrams and save an SFT dataset."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from datasets import Dataset, DatasetDict
from PIL.Image import Image

from examples.vlm.ling32_flash.sft_data import SFT_FEATURES, save_sft_dataset

from areal.dataset.geometry3k import get_geometry3k_rl_dataset
from areal.utils import logging
from areal.utils.hf_utils import load_hf_processor_and_tokenizer

logger = logging.getLogger("LingSFTData")


def normalize_image_tokens(text: str, image_token: str) -> str:
    return re.sub("(?:" + re.escape(image_token) + ")+", lambda _: image_token, text)


def process_prompt(processor, messages: str, images: list[Image | bytes]):
    content = [{"type": "image", "image": image} for image in images]
    images, _, _ = processor.process_vision_info([{"content": content}])
    return processor(images=images, text=messages, padding=False, return_tensors="pt")


def encode_sample(row, source, processor, tokenizer):
    sample = source[row["source_index"]]
    processed = process_prompt(processor, sample["messages"], sample["images"])
    prompt = processed["input_ids"].reshape(-1)
    if (
        len(prompt) != row["prompt_len"]
        or tokenizer.decode(prompt.tolist()) != row["prompt"]
    ):
        raise ValueError(
            f"Original image does not reproduce prompt in {row['trajectory_file']}"
        )
    ids = torch.cat((prompt, torch.tensor(row["completion_ids"])))
    mask = torch.arange(len(ids)) >= len(prompt)
    image = ids == processor.image_token_id
    grid = processed["image_grid_thw"]
    pixels = processed["pixel_values"]
    patches = grid.prod(dim=1).sum().item()
    if (
        patches != pixels.shape[0]
        or image.sum().item() * processor.image_processor.merge_size**2 != patches
    ):
        raise ValueError("Image tokens, pixels and grid disagree")
    if (image & mask).any():
        raise ValueError("Image tokens must not be supervised")
    return {
        "input_ids": ids,
        "loss_mask": mask,
        "mm_token_type_ids": image.to(torch.int8),
        "multi_modal_input": [{"pixel_values": pixels, "image_grid_thw": grid}],
    }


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
    image_hashes = {}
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
            seen.add(identity)
            if index not in image_hashes:
                digest = hashlib.sha256()
                for image in source[index]["images"]:
                    digest.update(str(image.size).encode())
                    digest.update(image.convert("RGB").tobytes())
                image_hashes[index] = digest.hexdigest()
            prepared.append(
                {
                    "prompt": row["prompt"],
                    "prompt_len": row["prompt_len"],
                    "completion_ids": completion_ids,
                    "source_index": index,
                    "image_hash": image_hashes[index],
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
    with (
        TemporaryDirectory() as cache,
        TemporaryDirectory(dir=args.output.parent) as temporary,
    ):
        staging = Path(temporary) / "dataset"
        dataset = DatasetDict()
        for name, rows in (("train", train), ("validation", valid)):
            samples = Dataset.from_list(rows)
            dataset[name] = samples.map(
                encode_sample,
                fn_kwargs=dict(source=source, processor=processor, tokenizer=tokenizer),
                remove_columns=samples.column_names,
                features=SFT_FEATURES,
                writer_batch_size=4,
                cache_file_name=str(Path(cache) / f"{name}.arrow"),
            )
            manifest[name + "_provenance"] = [
                {k: v for k, v in row.items() if k not in ("prompt", "completion_ids")}
                for row in rows
            ]
        save_sft_dataset(
            dataset,
            staging,
            model=args.model,
            image_token_id=processor.image_token_id,
            max_length=args.max_length,
            mask_policy="completion only; zero loss for prompt and images",
        )
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staging.rename(args.output)
    logger.info(
        "Saved %d train and %d validation samples to %s",
        len(train),
        len(valid),
        args.output,
    )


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
