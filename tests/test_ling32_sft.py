# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from examples.vlm.ling32_flash.prepare_sft import split_rows
from examples.vlm.ling32_flash.sft_data import normalize_image_tokens, transform_batch


def test_image_normalization_preserves_text_and_image_boundaries():
    text = "question<image><image><end>\ntext<image><end>"
    assert (
        normalize_image_tokens(text, "<image>")
        == "question<image><end>\ntext<image><end>"
    )


def test_trajectory_splits_keep_diagrams_disjoint():
    rows = [
        {"source_index": i, "image_hash": str(i // 2), "sample": j}
        for i in range(10)
        for j in range(4)
    ]
    train, valid = split_rows(rows, seed=1, valid_fraction=0.2)
    assert len(train) == 32
    assert len(valid) == 8
    assert {row["source_index"] for row in train}.isdisjoint(
        {row["source_index"] for row in valid}
    )
    assert {row["image_hash"] for row in train}.isdisjoint(
        {row["image_hash"] for row in valid}
    )
    assert (train, valid) == split_rows(rows, seed=1, valid_fraction=0.2)


@pytest.mark.parametrize("invalid", [None, "prompt", "completion"])
def test_sft_masks_prompt_and_validates_image_token_alignment(monkeypatch, invalid):
    from examples.vlm.ling32_flash import sft_data

    pixels = torch.ones(8, 12)
    grid = torch.tensor([[1, 2, 4]])
    monkeypatch.setattr(
        sft_data,
        "process_prompt",
        lambda *args: {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "pixel_values": pixels,
            "image_grid_thw": grid,
        },
    )
    ids = [1, 2, 3, 4, 5]
    if invalid == "prompt":
        ids[1] = 9
    if invalid == "completion":
        ids = ids[:3]
    batch = {
        "messages": ["prompt"],
        "images": [[b"image"]],
        "input_ids": [ids],
        "prompt_len": [3],
    }
    if invalid is not None:
        with pytest.raises(ValueError):
            transform_batch(batch, SimpleNamespace())
        return
    result = transform_batch(batch, SimpleNamespace())
    torch.testing.assert_close(
        result["input_ids"][0], torch.tensor(ids), rtol=0, atol=0
    )
    torch.testing.assert_close(
        result["loss_mask"][0],
        torch.tensor([False, False, False, True, True]),
        rtol=0,
        atol=0,
    )
    assert result["attention_mask"][0].all()
    assert result["multi_modal_input"][0][0]["pixel_values"] is pixels
    assert result["multi_modal_input"][0][0]["image_grid_thw"] is grid


def test_sft_converter_excludes_ambiguous_images_and_keeps_provenance(
    tmp_path, monkeypatch
):
    from datasets import load_from_disk

    from examples.vlm.ling32_flash import prepare_sft

    tokenizer = SimpleNamespace(
        encode=lambda text, **kwargs: list(text.encode()),
        decode=lambda ids: bytes(ids).decode(),
    )
    processor = type(
        "BailingMM2Processor", (), {"image_token": "I", "vision_end_token": "E"}
    )()
    source = [
        {"messages": text, "images": [Image.new("RGB", (2, 2), (i, i, i))]}
        for i, text in enumerate(["IEone", "IEtwo", "IEsame", "IEsame"])
    ]
    for sample in source:
        sample["images"][0].format = "JPEG"
    monkeypatch.setattr(
        prepare_sft, "load_hf_processor_and_tokenizer", lambda _: (processor, tokenizer)
    )
    monkeypatch.setattr(prepare_sft, "get_geometry3k_rl_dataset", lambda *args: source)
    monkeypatch.setattr(
        prepare_sft,
        "process_prompt",
        lambda _, text, images: {
            "input_ids": torch.tensor([list(text.replace("E", "E\n").encode())])
        },
    )
    records = []
    for task_id, prompt, reward in [
        (0, "IE\none", 1.0),
        (1, "IE\ntwo", 0.899999976),
        (2, "IE\nsame", 1.0),
        (3, "IE\none", 0.1),
    ]:
        records.append(
            dict(
                task_id=task_id,
                sample_idx=0,
                prompt=prompt,
                prompt_len=len(prompt),
                completion="answer",
                reward=reward,
                head_version=1,
                tail_version=1,
            )
        )
    records.append(records[0])
    rollout = tmp_path / "rollout"
    (rollout / "1").mkdir(parents=True)
    (rollout / "1" / "0.jsonl").write_text("\n".join(map(json.dumps, records)))
    output = tmp_path / "dataset"
    prepare_sft.prepare(
        SimpleNamespace(
            output=output,
            model="model",
            source="geometry3k",
            source_split="train",
            rollout=rollout,
            min_reward=0.9,
            max_length=128,
            seed=1,
            valid_fraction=0.5,
            max_train_samples=None,
            max_valid_samples=None,
        )
    )
    dataset = load_from_disk(str(output))
    assert len(dataset["train"]) == len(dataset["validation"]) == 1
    assert dataset["train"][0]["images"][0].format == "PNG"
    assert {
        dataset["train"][0]["source_index"],
        dataset["validation"][0]["source_index"],
    } == {0, 1}
    assert dataset["train"][0]["trajectory_file"] == "1/0.jsonl"
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["counts"] == {
        "read": 5,
        "below_reward": 1,
        "ambiguous_source": 1,
        "duplicate": 1,
    }
