# SPDX-License-Identifier: Apache-2.0

from io import BytesIO
from typing import Any

from datasets import load_dataset
from PIL import Image
from PIL.Image import Image as ImageObject
from torchvision import transforms

from areal.dataset.tokenization import get_multimodal_sft_loss_mask


def pad_to_square(img: Image.Image, fill=(0, 0, 0)) -> Image.Image:
    w, h = img.size
    side = max(w, h)
    new_img = Image.new(img.mode, (side, side), color=fill)
    offset = ((side - w) // 2, (side - h) // 2)
    new_img.paste(img, offset)
    return new_img


def convert_image(
    image: dict[str, Any] | ImageObject | str,
    fixed_width: int | None = None,
    fixed_height: int | None = None,
) -> ImageObject:
    if (
        fixed_width is not None
        and fixed_height is not None
        and (image.width != fixed_width or image.height != fixed_height)
    ):
        if image.width > fixed_width or image.height > fixed_height:
            # Shrink oversized diagrams to fit instead of cropping away their
            # labels. convert() returns a copy (thumbnail() works in place) and
            # lets palette images be resampled smoothly.
            image = image.convert("RGB")
            image.thumbnail((fixed_width, fixed_height))
        preprocess = transforms.Compose(
            [
                transforms.CenterCrop((fixed_width, fixed_height)),  # <─ 核心操作
            ]
        )
        image = preprocess(image)
    if image.mode != "RGB":
        image = image.convert("RGB")
    with BytesIO() as output:
        image.save(output, format="JPEG")
        return output.getvalue()


def get_geometry3k_sft_dataset(
    path: str,
    split: str,
    processor,
    max_length: int | None = None,
):
    """
    "geometry3k": {
        "image_key": "images",
        "question_key": "problem",
        "answer_key": "answer"
    },
    """
    dataset = load_dataset(path=path, split=split)

    tokenizer = processor.tokenizer

    def process_example(example, idx):
        # Add query_id column
        images = example["images"]
        image_processor_type = processor.image_processor.image_processor_type.lower()
        if image_processor_type == "bailingmm2imageprocessor":
            image_token = (
                processor.vision_start_token
                + processor.image_token
                + processor.vision_end_token
            )
        elif "qwen" in image_processor_type:
            image_token = "<|vision_start|><|image_pad|><|vision_end|>"
        elif "gemma3" in image_processor_type:
            image_token = processor.boi_token
        else:
            image_token = processor.image_token if processor is not None else "<image>"
        example["problem"] = (
            example["problem"].replace("<image>", image_token).replace("different", "")
        )
        processed_images = []
        for image in images:
            processed_images.append(
                convert_image(image, fixed_width=512, fixed_height=512)
            )
        example["images"] = processed_images
        example["seq"] = example["problem"] + example["answer"] + tokenizer.eos_token

        return example

    dataset = dataset.map(
        lambda example, idx: process_example(example, idx),
        with_indices=True,
    )

    def _process(example):
        text = example["seq"]
        processed_input = processor(
            text=[text],
            images=example["images"],
            padding=False,
            return_tensors="pt",
            return_length=True,
            return_attention_mask=False,
        )

        example["input_ids"] = processed_input["input_ids"].squeeze(0)
        example["mm_token_type_ids"] = processed_input.get("token_type_ids", None)
        multi_modal_input = {}
        multi_modal_input["pixel_values"] = processed_input["pixel_values"]
        if "image_grid_thw" in processed_input:
            multi_modal_input["image_grid_thw"] = processed_input["image_grid_thw"]
        example["multi_modal_input"] = [multi_modal_input]
        example["loss_mask"] = get_multimodal_sft_loss_mask(
            input_ids=example["input_ids"],
            prompt=example["problem"],
            sequence=example["seq"],
            tokenizer=tokenizer,
        )
        return example

    dataset = dataset.map(
        lambda x: _process(x), remove_columns=["images", "seq", "problem", "answer"]
    )

    if max_length is not None:
        # Filter out sequences longer than max_length
        dataset = dataset.filter(lambda x: len(x["input_ids"]) <= max_length)

    return dataset


def get_geometry3k_rl_dataset(
    path: str,
    split: str,
    processor,
    max_length: int | None = None,
):
    dataset = load_dataset(path=path, split=split)

    def process(sample):
        processed_images = [
            convert_image(image, fixed_width=448, fixed_height=448)
            for image in sample["images"]
        ]
        image_processor_type = processor.image_processor.image_processor_type.lower()
        if image_processor_type == "bailingmm2imageprocessor":
            image_token = (
                processor.vision_start_token
                + processor.image_token
                + processor.vision_end_token
            )
        elif "qwen" in image_processor_type:
            image_token = "<|vision_start|><|image_pad|><|vision_end|>"
        elif "gemma3" in image_processor_type:
            image_token = processor.boi_token
        else:
            image_token = processor.image_token if processor is not None else "<image>"
        instruction_following = (
            r" You FIRST think about the reasoning process as an internal monologue and then provide the final answer. "
            r"The reasoning process MUST BE enclosed within <think> </think> tags. "
            r"The final answer MUST BE put in \boxed{}."
        )

        messages = [
            {
                "role": "user",
                "content": sample["problem"]
                .replace("<image>", image_token)
                .replace("different", "")
                + instruction_following,
            }
        ]
        messages_chat = [
            {
                "role": "user",
                "content": [
                    # NOTE: The prompt formatting with the image token `<image>` is not needed
                    # since the prompt will be processed automatically by the API server.
                    # Leave the "url" field empty. It will be filled in the engine.
                    {"type": "image_url", "image_url": {"url": ""}},
                    {
                        "type": "text",
                        "text": sample["problem"]
                        .replace("<image>", "")
                        .replace("different", "")
                        + instruction_following,
                    },
                ],
            }
        ]

        prompt_without_generation = processor.tokenizer.apply_chat_template(
            messages, add_generation_prompt=False, tokenize=False
        )
        messages = processor.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        # Inspect only the suffix added by the template, not user content or
        # model-specific role separators. Non-prefix templates are ambiguous;
        # do not infer a prefill from their full rendered prompt.
        generation_prompt = (
            messages[len(prompt_without_generation) :]
            if messages.startswith(prompt_without_generation)
            else ""
        )
        return {
            "messages": messages,
            "messages_chat": messages_chat,
            "images": processed_images,
            "think_prefilled": generation_prompt.rstrip().endswith("<think>"),
        }

    dataset = dataset.map(process).remove_columns(["problem"])

    # Filter out sequences longer than max_length if max_length is provided
    if max_length is not None:

        def filter_length(sample):
            # Process the sample to get the total token count including image tokens
            processed_input = processor(
                text=[sample["messages"]],
                images=sample["images"],
                padding=False,
                return_tensors="pt",
                return_length=True,
                return_attention_mask=False,
            )
            total_tokens = len(processed_input["input_ids"].squeeze(0))
            return total_tokens <= max_length

        dataset = dataset.filter(filter_length)

    return dataset
