# SPDX-License-Identifier: Apache-2.0

"""Convert OpenAI Chat Completions JSONL to pretokenized Ling SFT data."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
from datasets import Dataset, DatasetDict

from examples.vlm.ling32_flash.sft_data import SFT_FEATURES, save_sft_dataset

from areal.dataset.swe_sft.tokenization import (
    _parse_tool_call_arguments,
    _patch_chat_template_for_training,
    _tokenize_and_mask,
)
from areal.utils.hf_utils import load_hf_processor_and_tokenizer


def normalize_messages(record, root: Path, allow_remote_images: bool):
    if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
        raise ValueError("Expected an object with a messages array")
    messages = []
    images = []
    for message in record["messages"]:
        role = message["role"]
        if role not in {"system", "user", "assistant", "tool", "developer"}:
            raise ValueError(f"Unsupported role: {role}")
        content = message.get("content")
        if content is None and message.get("tool_calls"):
            content = ""
        if isinstance(content, list):
            parts = []
            for block in content:
                kind = block["type"]
                if kind == "text":
                    parts.append(dict(type="text", text=block["text"]))
                    continue
                if kind not in {"image_url", "image"} or role == "assistant":
                    raise ValueError(f"Unsupported {role} content type: {kind}")
                url = block[kind]
                if isinstance(url, dict):
                    url = url["url"]
                if not isinstance(url, str) or not url:
                    raise ValueError("Missing image URL")
                if url.startswith(("http://", "https://")):
                    if not allow_remote_images:
                        raise ValueError(
                            "Use --allow-remote-images for trusted HTTP(S) inputs"
                        )
                elif not url.startswith("data:image/"):
                    url = str(root / url.removeprefix("file://"))
                images.append({"type": "image", "image": url})
                parts.append({"type": "image"})
            content = parts
        elif not isinstance(content, str):
            raise ValueError("Expected text or an array of content blocks")
        messages.append(
            {
                **message,
                "role": "system" if role == "developer" else role,
                "content": content,
            }
        )
    return _parse_tool_call_arguments(messages), images


def encode_conversation(
    record, processor, tokenizer, root: Path, allow_remote_images=False
):
    messages, images = normalize_messages(record, root, allow_remote_images)
    weights = [m.get("weight", 1) for m in messages if m["role"] == "assistant"]
    if any(w not in (0, 1) for w in weights) or not any(weights):
        raise ValueError(
            "Assistant weights must be 0 or 1 with at least one supervised turn"
        )
    vision = []
    expected = 0
    if images:
        # Expand before tracking assistant spans. Ling inserts a newline after
        # each image, which can change token boundaries in the following text.
        decoded, _, _ = processor.process_vision_info([{"content": images}])
        inputs = processor.image_processor(images=decoded, return_tensors="pt")
        pixels, grid = inputs["pixel_values"], inputs["image_grid_thw"]
        if len(grid) != len(images) or grid.prod(dim=1).sum() != len(pixels):
            raise ValueError("Image count, grid and pixel rows disagree")
        expected = len(pixels) // processor.image_processor.merge_size**2
        placeholder = (
            processor.vision_start_token
            + processor.image_token
            + processor.vision_end_token
        )
        expanded = iter(
            processor._expand_image_tokens([placeholder] * len(images), grid)
        )
        for message in messages:
            if isinstance(message["content"], list):
                for part in message["content"]:
                    if part["type"] == "image":
                        part.update(type="text", text=next(expanded))
        vision.append(dict(pixel_values=pixels, image_grid_thw=grid))

    result = _tokenize_and_mask(
        messages,
        tokenizer,
        tools=record.get("tools"),
        split_mode="trajectory",
        error_indices={i for i, weight in enumerate(weights) if not weight},
    )
    if result is None:
        raise ValueError("Cannot align assistant spans with the chat template")
    ids, mask = result
    types = torch.tensor(ids) == processor.image_token_id
    if types.sum().item() != expected or (types & torch.tensor(mask).bool()).any():
        raise ValueError("Image tokens do not match the supplied context images")
    return dict(
        input_ids=ids,
        loss_mask=mask,
        mm_token_type_ids=types.to(torch.int8),
        multi_modal_input=vision,
    )


def read_rows(path, model, max_length, allow_remote_images):
    processor, tokenizer = load_hf_processor_and_tokenizer(model)
    if processor is None:
        raise ValueError("A Ling vision processor is required")
    _patch_chat_template_for_training(tokenizer)
    skipped = 0
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = encode_conversation(
                    json.loads(line),
                    processor,
                    tokenizer,
                    path.parent,
                    allow_remote_images,
                )
            except Exception as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
            if len(row["input_ids"]) > max_length:
                skipped += 1
                continue
            yield row
    print(f"{path}: excluded {skipped} overlength conversations")


def convert(args):
    if args.max_length < 1:
        raise ValueError("--max-length must be positive")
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
                ),
                features=SFT_FEATURES,
                cache_dir=str(Path(tmp) / name),
                writer_batch_size=1,
                # Local image contents may change without a JSONL change.
                fingerprint=uuid4().hex,
            )
        processor, _ = load_hf_processor_and_tokenizer(args.model)
        save_sft_dataset(
            splits,
            staging,
            model=args.model,
            image_token_id=processor.image_token_id,
            max_length=args.max_length,
            mask_policy="assistant turns except weight=0, including reasoning, calls and turn terminators",
        )
        del splits
        staging.rename(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", required=True, type=Path, help="Training messages JSONL"
    )
    parser.add_argument(
        "--validation", type=Path, help="Optional held-out messages JSONL"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-length", type=int, default=262144)
    parser.add_argument("--allow-remote-images", action="store_true")
    convert(parser.parse_args())


if __name__ == "__main__":
    main()
