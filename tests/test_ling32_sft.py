# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from examples.vlm.ling32_flash.prepare_sft import normalize_image_tokens, split_rows
from examples.vlm.ling32_flash.sft_data import load_sft_dataset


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


def test_sft_rejects_unprocessed_trajectories(tmp_path):
    from datasets import Dataset

    Dataset.from_dict({"input_ids": [[1, 2]], "prompt_len": [1]}).save_to_disk(
        str(tmp_path)
    )
    with pytest.raises(ValueError, match="pretokenized"):
        load_sft_dataset(str(tmp_path), "train", image_token_id=2)


@pytest.mark.parametrize("invalid", ["prompt", "grid", "image_in_answer"])
def test_check_prompt_and_image_alignment(monkeypatch, invalid):
    from examples.vlm.ling32_flash import prepare_sft

    monkeypatch.setattr(
        prepare_sft,
        "process_prompt",
        lambda *_: {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "pixel_values": torch.ones(4, 12),
            "image_grid_thw": torch.tensor([[1, 2, 4 if invalid == "grid" else 2]]),
        },
    )
    row = dict(
        source_index=0,
        prompt="bad" if invalid == "prompt" else "abc",
        prompt_len=3,
        completion_ids=[2 if invalid == "image_in_answer" else 4],
        trajectory_file="test",
    )
    processor = SimpleNamespace(
        image_token_id=2, image_processor=SimpleNamespace(merge_size=2)
    )
    with pytest.raises(ValueError):
        prepare_sft.encode_sample(
            row,
            [dict(messages="abc", images=[])],
            processor,
            SimpleNamespace(decode=lambda ids: "abc"),
        )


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
        "BailingMM2Processor",
        (),
        {
            "image_token": "I",
            "vision_end_token": "E",
            "image_token_id": ord("I"),
            "image_processor": SimpleNamespace(merge_size=2),
        },
    )()
    source = [
        {"messages": text, "images": [Image.new("RGB", (2, 2), (i, i, i))]}
        for i, text in enumerate(["IEone", "IEtwo", "IEsame", "IEsame"])
    ]
    monkeypatch.setattr(
        prepare_sft, "load_hf_processor_and_tokenizer", lambda _: (processor, tokenizer)
    )
    monkeypatch.setattr(prepare_sft, "get_geometry3k_rl_dataset", lambda *args: source)
    monkeypatch.setattr(
        prepare_sft,
        "process_prompt",
        lambda _, text, images: {
            "input_ids": torch.tensor([list(text.replace("E", "E\n").encode())]),
            "pixel_values": torch.ones(4, 12),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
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
    for path in (output, output / "train"):
        sample = load_sft_dataset(str(path), "train", ord("I"))[0]
        assert sample["loss_mask"].tolist() == [0] * 6 + [1] * 6
        assert sample["mm_token_type_ids"].tolist() == [1] + [0] * 11
        assert sample["multi_modal_input"][0]["pixel_values"].shape == (4, 12)
        assert bytes(sample["input_ids"][6:].tolist()) == b"answer"
    with pytest.raises(ValueError, match="image token ID"):
        load_sft_dataset(str(output), "train", 99)
    manifest = json.loads((output / "manifest.json").read_text())
    assert {
        manifest[k + "_provenance"][0]["source_index"] for k in ("train", "validation")
    } == {0, 1}
    assert manifest["train_provenance"][0]["trajectory_file"] == "1/0.jsonl"
    assert manifest["counts"] == {
        "read": 5,
        "below_reward": 1,
        "ambiguous_source": 1,
        "duplicate": 1,
    }


def test_openai_image_order_and_tool_arguments(tmp_path):
    from examples.vlm.ling32_flash.prepare_messages_sft import normalize_messages

    record = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "inspect"},
                    {"type": "image_url", "image_url": {"url": "a.png"}},
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"function": {"name": "lookup", "arguments": '{"n":2}'}}
                ],
            },
            {
                "role": "tool",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,abc"},
                    }
                ],
            },
            {"role": "assistant", "content": "answer", "reasoning_content": "thought"},
        ]
    }
    messages, images = normalize_messages(record, tmp_path, False)
    assert [i["image"] for i in images] == [
        str(tmp_path / "a.png"),
        "data:image/png;base64,abc",
    ]
    assert messages[0]["content"][-1] == {"type": "image"}
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == {"n": 2}
    assert messages[-1]["reasoning_content"] == "thought"
    assert record["messages"][1]["content"] is None


def test_openai_rejects_remote_images_by_default(tmp_path):
    from examples.vlm.ling32_flash.prepare_messages_sft import normalize_messages

    image = {"type": "image_url", "image_url": {"url": "https://example.org/x.png"}}
    record = {
        "messages": [
            {"role": "user", "content": [image]},
            {"role": "assistant", "content": "yes"},
        ]
    }
    with pytest.raises(ValueError, match="allow-remote-images"):
        normalize_messages(record, tmp_path, False)


def test_text_only_row_preserves_mixed_batch_image_alignment():
    from areal.utils.data import collate_samples_to_list, concat_batch

    text = dict(
        input_ids=[1, 2],
        loss_mask=[0, 1],
        mm_token_type_ids=[0, 0],
        multi_modal_input=[],
    )
    image = dict(
        input_ids=[3, 4, 5],
        loss_mask=[0, 0, 1],
        mm_token_type_ids=[0, 1, 0],
        multi_modal_input=[{"pixel_values": torch.ones(4, 3)}],
    )
    batch, _ = concat_batch(collate_samples_to_list([text, image]))
    assert batch["multi_modal_input"][0] == {}
    assert batch["multi_modal_input"][1]["pixel_values"].shape == (4, 3)


def test_messages_mask_uses_assistant_indices_and_skips_whole_long_rows(
    tmp_path, monkeypatch
):
    from examples.vlm.ling32_flash import prepare_messages_sft as converter

    processor = SimpleNamespace(image_token_id=999)
    monkeypatch.setattr(
        converter, "load_hf_processor_and_tokenizer", lambda _: (processor, object())
    )
    monkeypatch.setattr(converter, "_patch_chat_template_for_training", lambda _: None)

    def tokenize(messages, tokenizer, *, tools, split_mode, error_indices):
        assert split_mode == "trajectory" and error_indices == {0}
        assert tools == []
        n = len(messages[-1]["content"])
        return [1] * n, [0] * (n - 1) + [1]

    monkeypatch.setattr(converter, "_tokenize_and_mask", tokenize)
    path = tmp_path / "messages.jsonl"
    rows = [
        dict(
            tools=[],
            messages=[
                dict(role="user", content="first"),
                dict(role="assistant", content="ignored", weight=0),
                dict(role="user", content="next"),
                dict(role="assistant", content=answer),
            ],
        )
        for answer in ("longer", "ok")
    ]
    path.write_text("\n".join(map(json.dumps, rows)))
    result = list(converter.read_rows(path, "model", 2, False))
    assert len(result) == 1
    assert result[0]["loss_mask"] == [0, 1]
    path.write_text('\n{"messages":[]}')
    with pytest.raises(ValueError, match="messages.jsonl:2"):
        list(converter.read_rows(path, "model", 2, False))
