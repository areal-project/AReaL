# SPDX-License-Identifier: Apache-2.0

"""Convert OpenAI Chat Completions JSONL to pretokenized SFT data."""

import json
from copy import copy
from pathlib import Path

import torch
from transformers import AutoImageProcessor
from transformers.image_utils import load_image

from areal.dataset.swe_sft.tokenization import (
    _parse_tool_call_arguments,
    _patch_chat_template_for_training,
    _tokenize_and_mask,
)
from areal.utils import logging
from areal.utils.hf_utils import hf_module_lock, load_hf_tokenizer

logger = logging.getLogger("SFTMessages")


def _local_path(url, root, path_map):
    path = Path(url.removeprefix("file://"))
    for source, target in path_map:
        if path.is_relative_to(source):
            return target / path.relative_to(source)
    return root / path


def normalize_messages(record, root: Path, allow_remote_images: bool, path_map=()):
    if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
        raise ValueError("Expected an object with a messages array")
    messages = []
    images = []
    sources = record.get("multi_modal_sources") or []
    for message in record["messages"]:
        message = dict(message)
        if message["role"] == "assistant" and "learnable" in message:
            flag = message["learnable"]
            if not isinstance(flag, bool) or message.get("weight", flag) != flag:
                raise ValueError("Invalid learnable flag or conflicting weight")
            message["weight"] = int(flag)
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
                    text = block.get("text", block.get("value"))
                    if not isinstance(text, str):
                        raise ValueError("Missing text content")
                    parts.append(dict(type="text", text=text))
                    continue
                if kind not in {"image_url", "image"} or role == "assistant":
                    raise ValueError(f"Unsupported {role} content type: {kind}")
                url = block.get(kind, block.get("value"))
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
                    path = _local_path(url, root, path_map)
                    if sources:
                        if len(images) >= len(sources):
                            raise ValueError("Too few media sources")
                        alternate = _local_path(sources[len(images)], root, path_map)
                        if alternate.name != path.name:
                            raise ValueError(
                                "Media source order does not match image names"
                            )
                        # An ordered media manifest refers to the materialized files.
                        if alternate.is_file():
                            path = alternate
                    url = str(path)
                images.append({"type": "image", "image": url})
                parts.append({"type": "image"})
            # Assistant images were rejected above. Render text blocks in the
            # same order as the template before inspecting inline reasoning.
            content = (
                "".join(p["text"] for p in parts) if role == "assistant" else parts
            )
        elif not isinstance(content, str):
            raise ValueError("Expected text or an array of content blocks")
        messages.append(
            {
                **message,
                "role": "system" if role == "developer" else role,
                "content": content,
            }
        )
    if sources and len(sources) != len(images):
        raise ValueError("Media count does not match image count")
    # The template serializes tools verbatim. Wrapping flat tool definitions
    # as nested functions would change the system prompt.
    messages = _parse_tool_call_arguments(messages)
    for message in messages:
        for call in message.get("tool_calls") or []:
            if not isinstance(call.get("function", call).get("arguments"), dict):
                raise ValueError("Tool arguments must be a JSON object")
    return messages, images


def encode_conversation(
    record,
    processor,
    tokenizer,
    root: Path,
    allow_remote_images=False,
    *,
    path_map=(),
    image_size=None,
):
    messages, images = normalize_messages(record, root, allow_remote_images, path_map)
    weights = [m.get("weight", 1) for m in messages if m["role"] == "assistant"]
    if any(w not in (0, 1) for w in weights) or not any(weights):
        raise ValueError(
            "Assistant weights must be 0 or 1 with at least one supervised turn"
        )
    vision = []
    expected = 0
    if images:
        # Resize once, using the vision encoder's own interpolation and patch layout.
        if processor is None:
            raise ValueError("Image messages require an image processor")
        # Bound decoded image memory even for long tool trajectories.
        chunks = []
        for start in range(0, len(images), 3):
            decoded = [load_image(item["image"]) for item in images[start : start + 3]]
            chunks.append(
                processor(images=decoded, size=image_size, return_tensors="pt")
            )
        pixels = torch.cat([c["pixel_values"] for c in chunks])
        grid = torch.cat([c["image_grid_thw"] for c in chunks])
        del chunks, decoded
        if len(grid) != len(images) or grid.prod(dim=1).sum() != len(pixels):
            raise ValueError("Image count, grid and pixel rows disagree")
        counts = grid.prod(dim=1) // processor.merge_size**2
        expected = int(counts.sum())
        expanded = (
            tokenizer.vision_bos_token
            + tokenizer.image_token * count
            + tokenizer.vision_eos_token
            for count in counts.tolist()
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
        mask_generation_prompt=True,
        error_indices={i for i, weight in enumerate(weights) if not weight},
    )
    if result is None:
        raise ValueError("Cannot align assistant spans with the chat template")
    ids, mask = result
    if not any(mask):
        raise ValueError("No supervised tokens")
    image_id = getattr(tokenizer, "image_token_id", None)
    if image_id is None and images:
        raise ValueError("An image token ID is required for image messages")
    types = (
        torch.tensor(ids) == image_id
        if image_id is not None
        else torch.zeros(len(ids), dtype=torch.bool)
    )
    if types.sum().item() != expected or (types & torch.tensor(mask).bool()).any():
        raise ValueError("Image tokens do not match the supplied context images")
    return dict(
        input_ids=ids,
        loss_mask=mask,
        mm_token_type_ids=types.to(torch.int8),
        multi_modal_input=vision,
    )


def read_rows(
    path,
    model,
    max_length,
    allow_remote_images,
    path_map=(),
    chat_template=None,
    image_size=None,
):
    tokenizer = copy(load_hf_tokenizer(model))
    if chat_template:
        tokenizer.chat_template = chat_template.read_text(encoding="utf-8")
    _patch_chat_template_for_training(tokenizer)
    processor = None
    if getattr(tokenizer, "image_token_id", None) is not None:
        with hf_module_lock():
            processor = AutoImageProcessor.from_pretrained(
                model, trust_remote_code=True, use_fast=False
            )
    files = sorted(path.rglob("*.jsonl")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"No JSONL files under {path}")
    for source in files:
        yield from _read_file(
            source,
            processor,
            tokenizer,
            max_length,
            allow_remote_images,
            path_map,
            image_size,
        )


def _read_file(
    path, processor, tokenizer, max_length, allow_remote_images, path_map, image_size
):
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
                    path_map=path_map,
                    image_size=image_size,
                )
            except Exception as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
            if max_length is not None and len(row["input_ids"]) > max_length:
                skipped += 1
                continue
            yield row
    if skipped:
        logger.info(f"{path}: excluded {skipped} overlength conversations")
