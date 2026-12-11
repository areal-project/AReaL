# SPDX-License-Identifier: Apache-2.0

"""Prepare and load image-grounded SFT examples from Ling RL trajectories."""

import re
from functools import partial

import torch
from datasets import load_from_disk
from PIL.Image import Image


def normalize_image_tokens(text: str, image_token: str) -> str:
    return re.sub("(?:" + re.escape(image_token) + ")+", lambda _: image_token, text)


def process_prompt(processor, messages: str, images: list[Image | bytes]):
    content = [{"type": "image", "image": image} for image in images]
    images, _, _ = processor.process_vision_info([{"content": content}])
    return processor(images=images, text=messages, padding=False, return_tensors="pt")


def transform_batch(batch, processor):
    result = {
        "input_ids": [],
        "attention_mask": [],
        "loss_mask": [],
        "multi_modal_input": [],
    }
    for messages, images, ids, prompt_len in zip(
        batch["messages"],
        batch["images"],
        batch["input_ids"],
        batch["prompt_len"],
        strict=True,
    ):
        processed = process_prompt(processor, messages, images)
        input_ids = torch.tensor(ids, dtype=torch.long)
        prompt_ids = processed["input_ids"].reshape(-1)
        if not torch.equal(prompt_ids, input_ids[:prompt_len]):
            raise ValueError("SFT image processing changed the recorded prompt tokens")
        if not 0 < prompt_len < len(ids):
            raise ValueError("SFT requires a nonempty prompt and completion")
        result["input_ids"].append(input_ids)
        result["attention_mask"].append(torch.ones_like(input_ids, dtype=torch.bool))
        result["loss_mask"].append(torch.arange(len(ids)) >= prompt_len)
        result["multi_modal_input"].append(
            [
                {
                    "pixel_values": processed["pixel_values"],
                    "image_grid_thw": processed["image_grid_thw"],
                }
            ]
        )
    return result


def load_trajectory_dataset(path: str, split: str, processor):
    dataset = load_from_disk(path)[split]
    return dataset.with_transform(partial(transform_batch, processor=processor))
