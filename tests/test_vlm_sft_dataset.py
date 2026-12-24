# SPDX-License-Identifier: Apache-2.0

import io
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from PIL import Image

from areal.dataset import clevr_count_70k, geometry3k


class _FakeTokenizer:
    eos_token = "<eos>"

    def __init__(self, add_bos_by_default):
        self._add_bos_by_default = add_bos_by_default

    def encode(self, text, add_special_tokens=True):
        if text == "answer":
            token_ids = [20, 21]
        elif text == "wxyz":
            token_ids = [30, 21, 22, 23]
        elif text.endswith("proo"):
            token_ids = [10, 11, 12, 13]
        elif text.endswith("proowxyz<eos>"):
            token_ids = [10, 11, 12, 50, 21, 22, 23, 99]
        elif text.endswith("question"):
            token_ids = [10, 11]
        elif text.endswith("questionanswer<eos>"):
            token_ids = [10, 11, 20, 21, 99]
        else:
            raise ValueError(f"Unexpected text: {text}")
        if add_special_tokens and self._add_bos_by_default:
            return [1, *token_ids]
        return token_ids


class _FakeProcessor:
    def __init__(self, add_bos_by_default):
        self.tokenizer = _FakeTokenizer(add_bos_by_default)
        self.image_processor = SimpleNamespace(image_processor_type="qwen")

    def __call__(self, **kwargs):
        input_ids = self.tokenizer.encode(kwargs["text"][0])
        image_offset = 2 if self.tokenizer._add_bos_by_default else 1
        input_ids[image_offset:image_offset] = [70, 71]
        return {
            "input_ids": torch.tensor([input_ids]),
            "pixel_values": torch.zeros(1),
        }


@pytest.mark.parametrize(
    ("module", "loader"),
    [
        (geometry3k, geometry3k.get_geometry3k_sft_dataset),
        (clevr_count_70k, clevr_count_70k.get_clevr_count_70k_sft_dataset),
    ],
)
@pytest.mark.parametrize("add_bos_by_default", [False, True])
@pytest.mark.parametrize(
    ("problem", "answer", "expected_token_ids"),
    [
        ("<image>question", "answer", [20, 21, 99]),
        ("<image>proo", "wxyz", [50, 21, 22, 23, 99]),
    ],
)
def test_vlm_sft_loss_mask_includes_full_answer_and_eos(
    monkeypatch,
    module,
    loader,
    add_bos_by_default,
    problem,
    answer,
    expected_token_ids,
):
    """The SFT target includes the answer, EOS, and any boundary-merged token."""
    dataset = Dataset.from_list(
        [
            {
                "images": [Image.new("RGB", (4, 4))],
                "problem": problem,
                "answer": answer,
            }
        ]
    )
    monkeypatch.setattr(module, "load_dataset", lambda **kwargs: dataset)
    monkeypatch.setattr(module, "convert_image", lambda image, *args, **kwargs: image)
    if module is clevr_count_70k:
        monkeypatch.setattr(module.os, "cpu_count", lambda: 1)

    sample = loader(
        path="unused",
        split="train",
        processor=_FakeProcessor(add_bos_by_default),
    )[0]

    input_ids = sample["input_ids"]
    trained_token_ids = [
        token_id
        for token_id, include_in_loss in zip(input_ids, sample["loss_mask"])
        if include_in_loss
    ]
    assert trained_token_ids == expected_token_ids


class _FakeQwenVLProcessor(_FakeProcessor):
    def __call__(self, **kwargs):
        return {
            **super().__call__(**kwargs),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
        }


@pytest.mark.parametrize(
    ("module", "loader"),
    [
        (geometry3k, geometry3k.get_geometry3k_sft_dataset),
        (clevr_count_70k, clevr_count_70k.get_clevr_count_70k_sft_dataset),
    ],
)
def test_vlm_sft_image_grid_thw_keeps_one_row_per_image(monkeypatch, module, loader):
    """image_grid_thw stays [num_images, 3], as Qwen-VL vision towers expect."""
    dataset = Dataset.from_list(
        [
            {
                "images": [Image.new("RGB", (4, 4))],
                "problem": "<image>question",
                "answer": "answer",
            }
        ]
    )
    monkeypatch.setattr(module, "load_dataset", lambda **kwargs: dataset)
    monkeypatch.setattr(module, "convert_image", lambda image, *args, **kwargs: image)
    if module is clevr_count_70k:
        monkeypatch.setattr(module.os, "cpu_count", lambda: 1)

    sample = loader(
        path="unused",
        split="train",
        processor=_FakeQwenVLProcessor(add_bos_by_default=False),
    )[0]

    assert sample["multi_modal_input"][0]["image_grid_thw"] == [[1, 2, 2]]


class _FakeMMTokenTypeProcessor(_FakeQwenVLProcessor):
    """Qwen-VL processors in transformers >= 5.3 return ``mm_token_type_ids``."""

    image_token_id = 70

    def __call__(self, **kwargs):
        processed = super().__call__(**kwargs)
        input_ids = processed["input_ids"]
        processed["mm_token_type_ids"] = (input_ids == self.image_token_id).long()
        return processed


@pytest.mark.parametrize(
    ("module", "loader"),
    [
        (geometry3k, geometry3k.get_geometry3k_sft_dataset),
        (clevr_count_70k, clevr_count_70k.get_clevr_count_70k_sft_dataset),
    ],
)
def test_vlm_sft_keeps_processor_mm_token_type_ids(monkeypatch, module, loader):
    """mm_token_type_ids from the processor reach the sample, aligned with input_ids."""
    dataset = Dataset.from_list(
        [
            {
                "images": [Image.new("RGB", (4, 4))],
                "problem": "<image>question",
                "answer": "answer",
            }
        ]
    )
    monkeypatch.setattr(module, "load_dataset", lambda **kwargs: dataset)
    monkeypatch.setattr(module, "convert_image", lambda image, *args, **kwargs: image)
    if module is clevr_count_70k:
        monkeypatch.setattr(module.os, "cpu_count", lambda: 1)

    sample = loader(
        path="unused",
        split="train",
        processor=_FakeMMTokenTypeProcessor(add_bos_by_default=False),
    )[0]

    assert sample["mm_token_type_ids"] is not None
    assert sample["mm_token_type_ids"] == [
        int(token_id == _FakeMMTokenTypeProcessor.image_token_id)
        for token_id in sample["input_ids"]
    ]
    assert sum(sample["mm_token_type_ids"]) == 1


def test_geometry3k_convert_image_keeps_wide_diagram_edges():
    # Wide diagrams put labels near the left and right edges.
    image = Image.new("RGB", (1080, 400), "white")
    image.paste((255, 0, 0), (0, 0, 40, 400))
    image.paste((0, 0, 255), (1040, 0, 1080, 400))

    out = Image.open(io.BytesIO(geometry3k.convert_image(image, 448, 448)))

    assert out.size == (448, 448)
    left, right = out.getpixel((4, 224)), out.getpixel((443, 224))
    assert left[0] > 200 and left[2] < 80
    assert right[2] > 200 and right[0] < 80
    assert image.size == (1080, 400)
