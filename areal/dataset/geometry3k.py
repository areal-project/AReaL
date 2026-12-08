# SPDX-License-Identifier: Apache-2.0

from io import BytesIO
from typing import Any

from datasets import load_dataset
from PIL import Image
from PIL.Image import Image as ImageObject
from torchvision import transforms


def _format_sft_conversation(
    tokenizer,
    problem: str,
    answer: str,
    chat_template_kwargs: dict[str, Any] | None,
) -> tuple[str, int]:
    if chat_template_kwargs is None:
        response = answer + tokenizer.eos_token
        response_ids = tokenizer.encode(response, add_special_tokens=False)
        return problem + response, len(response_ids)

    user_messages = [{"role": "user", "content": problem}]
    full_messages = [
        *user_messages,
        {"role": "assistant", "content": answer},
    ]
    prompt = tokenizer.apply_chat_template(
        user_messages,
        add_generation_prompt=True,
        tokenize=False,
        **chat_template_kwargs,
    )
    full_text = tokenizer.apply_chat_template(
        full_messages,
        add_generation_prompt=False,
        tokenize=False,
        **chat_template_kwargs,
    )
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("SFT prompt tokens must be a prefix of the full conversation.")
    return full_text, len(full_ids) - len(prompt_ids)


def _make_sft_loss_mask(input_length: int, response_length: int) -> list[int]:
    if response_length <= 0 or response_length > input_length:
        raise ValueError(
            f"Invalid SFT response length {response_length} for input length "
            f"{input_length}."
        )
    return [0] * (input_length - response_length) + [1] * response_length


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
            # Fit the entire diagram before padding so labels near the edges survive.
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
    chat_template_kwargs: dict[str, Any] | None = None,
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
        if "qwen" in image_processor_type:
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
        example["seq"], example["response_length"] = _format_sft_conversation(
            tokenizer,
            example["problem"],
            example["answer"],
            chat_template_kwargs,
        )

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
        if "mm_token_type_ids" in processed_input:
            example["mm_token_type_ids"] = processed_input["mm_token_type_ids"].squeeze(
                0
            )
        multi_modal_input = {}
        multi_modal_input["pixel_values"] = processed_input["pixel_values"]
        if "image_grid_thw" in processed_input:
            multi_modal_input["image_grid_thw"] = processed_input["image_grid_thw"]
        example["multi_modal_input"] = [multi_modal_input]
        example["loss_mask"] = _make_sft_loss_mask(
            len(example["input_ids"]),
            example["response_length"],
        )
        return example

    dataset = dataset.map(
        lambda x: _process(x),
        remove_columns=[
            "images",
            "seq",
            "problem",
            "answer",
            "response_length",
        ],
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
        if "qwen" in image_processor_type:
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

        messages = processor.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        return {
            "messages": messages,
            "messages_chat": messages_chat,
            "images": processed_images,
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
