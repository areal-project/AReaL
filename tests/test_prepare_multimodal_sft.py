# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_generation_prompt_mask_uses_conversation_tools(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from examples.bailing.sft.messages import encode_conversation

    vocab = {"U": 0, "A": 1, "P": 2, "X": 3, "END": 4, "?": 5}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="?"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="?")
    tokenizer.chat_template = (
        "{% for m in messages %}{% if m.role == 'user' %}U {% else %}A "
        "{% generation %}{% if tools %}P {% endif %}{{ m.content }} END{% endgeneration %}"
        "{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}A {% if tools %}P {% endif %}{% endif %}"
    )
    record = {
        "messages": [
            dict(role="user", content="task"),
            dict(role="assistant", content="X"),
        ]
    }
    plain = encode_conversation(record, None, tokenizer, tmp_path)
    assert plain["loss_mask"] == [0, 0, 1, 1]

    record["tools"] = [{"type": "function", "function": {"name": "lookup"}}]
    tool = encode_conversation(record, None, tokenizer, tmp_path)
    assert tokenizer.convert_ids_to_tokens(tool["input_ids"]) == [
        "U",
        "A",
        "P",
        "X",
        "END",
    ]
    assert tool["loss_mask"] == [0, 0, 0, 1, 1]


def test_openai_image_order_and_tool_arguments(tmp_path):
    from examples.bailing.sft.messages import normalize_messages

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
    from examples.bailing.sft.messages import normalize_messages

    image = {"type": "image_url", "image_url": {"url": "https://example.org/x.png"}}
    record = {
        "messages": [
            {"role": "user", "content": [image]},
            {"role": "assistant", "content": "yes"},
        ]
    }
    with pytest.raises(ValueError, match="allow-remote-images"):
        normalize_messages(record, tmp_path, False)


def test_messages_mask_uses_assistant_indices_and_skips_whole_long_rows(
    tmp_path, monkeypatch
):
    from examples.bailing.sft import messages as converter

    tokenizer = SimpleNamespace(image_token_id=999)
    monkeypatch.setattr(
        converter.AutoImageProcessor, "from_pretrained", lambda *a, **kw: object()
    )
    monkeypatch.setattr(converter, "load_hf_tokenizer", lambda _, **kw: tokenizer)
    monkeypatch.setattr(converter, "patch_chat_template_for_training", lambda _: None)

    def tokenize(
        messages, tokenizer, *, tools, split_mode, error_indices, mask_generation_prompt
    ):
        assert mask_generation_prompt
        assert split_mode == "trajectory" and error_indices == {0}
        assert tools == []
        n = len(messages[-1]["content"])
        return [1] * n, [0] * (n - 1) + [1]

    monkeypatch.setattr(converter, "tokenize_and_mask", tokenize)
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


def test_message_media_and_supervision_aliases(tmp_path):
    from examples.bailing.sft.messages import normalize_messages

    image = tmp_path / "copy.png"
    image.touch()
    record = dict(
        multi_modal_sources=["copy.png"],
        messages=[
            dict(role="assistant", content="context", learnable=False),
            dict(
                role="tool",
                content=[
                    dict(type="image", value=dict(url="original/copy.png")),
                    dict(type="text", value="tool output"),
                ],
            ),
            dict(role="assistant", content="answer", learnable=True),
        ],
    )
    messages, images = normalize_messages(record, tmp_path, False)
    assert images == [{"type": "image", "image": str(image)}]
    assert messages[1]["content"][1] == dict(type="text", text="tool output")
    assert messages[0]["weight"] == 0 and messages[-1]["weight"] == 1
    assert "weight" not in record["messages"][0]
    record["multi_modal_sources"] = ["other.png"]
    with pytest.raises(ValueError, match="order"):
        normalize_messages(record, tmp_path, False)
    record["multi_modal_sources"] = []
    _, images = normalize_messages(
        record, tmp_path, False, [(Path("original"), tmp_path)]
    )
    assert images[0]["image"] == str(image)
    record["messages"][0]["weight"] = 1
    with pytest.raises(ValueError, match="conflicting"):
        normalize_messages(record, tmp_path, False)


def test_tool_calls_and_assistant_text_blocks(tmp_path):
    from examples.bailing.sft.messages import normalize_messages

    call = dict(name="search", arguments='{"q":"test"}')
    msg = dict(
        role="assistant",
        content=[dict(type="text", value="a"), dict(type="text", text="b")],
        tool_calls=[call],
    )
    messages, _ = normalize_messages(dict(messages=[msg]), tmp_path, False)
    assert messages[0]["content"] == "ab"
    assert messages[0]["tool_calls"][0]["arguments"] == {"q": "test"}
    call["arguments"] = "bad"
    with pytest.raises(ValueError, match="Tool arguments"):
        normalize_messages(dict(messages=[msg]), tmp_path, False)


def test_ordered_jsonl_reuses_unchanged_sources(tmp_path, monkeypatch):
    from examples.bailing.sft import messages as sft_messages
    from examples.bailing.sft.cache import prepare_message_files

    model = tmp_path / "model"
    model.mkdir()
    a, b = tmp_path / "first.jsonl", tmp_path / "second.jsonl"

    def line(text):
        return json.dumps({"messages": [{"role": "assistant", "content": text}]}) + "\n"

    a.write_text(line("1") + line("2"))
    b.write_text(line("3"))
    seen = []

    def tokenize(messages, tokenizer, **kwargs):
        value = int(messages[-1]["content"])
        seen.append(value)
        return [0, value], [0, 1]

    from areal.utils import hf_utils

    loads = []

    def load_tokenizer(*args, **kwargs):
        loads.append(args[0])
        return SimpleNamespace(pad_token_id=0)

    monkeypatch.setattr(
        hf_utils.transformers.AutoTokenizer, "from_pretrained", load_tokenizer
    )
    monkeypatch.setattr(
        sft_messages, "patch_chat_template_for_training", lambda _: None
    )
    monkeypatch.setattr(sft_messages, "tokenize_and_mask", tokenize)

    def load(paths):
        sources = [paths] if isinstance(paths, str) else paths
        ds = prepare_message_files(
            [Path(p) for p in sources],
            str(model),
            tmp_path / "cache",
            preprocessing_workers=1,
        )
        return [row[1] for row in ds["input_ids"]]

    assert load([str(b), str(a)]) == [3, 1, 2]
    assert load([str(a), str(b)]) == [1, 2, 3]
    assert load(str(b)) == [3]
    assert seen == [3, 1, 2]
    a.write_text(line("4"))
    assert load([str(a), str(b)]) == [4, 3]
    assert seen == [3, 1, 2, 4]
    (model / "tokenizer.json").write_text("{}")
    assert load(str(b)) == [3]
    assert seen[-1] == 3
    assert loads == [str(model), str(model)]
    for src, expected in [(b, 3), (a, 4)]:
        rows = prepare_message_files(
            [src], str(model), tmp_path / "remote", allow_remote_images=True
        )
        assert rows[0]["input_ids"] == [0, expected]
    a.write_text(line("1") + line("bad"))
    with pytest.raises(ValueError, match="first.jsonl:2"):
        load(str(a))
    a.write_text(line("1") + line("5"))
    assert load(str(a)) == [1, 5]


def test_cache_tracks_relative_images(tmp_path):
    from examples.bailing.sft.cache import _source_key

    image = tmp_path / "test.png"
    path = tmp_path / "data.jsonl"
    part = {"type": "image_url", "image_url": {"url": image.name}}
    path.write_text(json.dumps({"messages": [{"role": "user", "content": [part]}]}))
    image.write_bytes(b"v1")
    key = _source_key(path, b"settings")
    image.write_bytes(b"v2")
    assert key != _source_key(path, b"settings")


def test_cli_preserves_mixed_image_rows(tmp_path, monkeypatch):
    import sys

    import torch
    from PIL import Image

    from examples.bailing.sft import messages
    from examples.bailing.sft.prepare import main

    from areal.api.cli_args import TrainDatasetConfig
    from areal.dataset import get_custom_dataset
    from areal.utils.data import collate_samples_to_list, concat_batch

    class Processor:
        merge_size = 1

        def __call__(self, images, **kwargs):
            return dict(
                pixel_values=torch.tensor(
                    [images[0].getpixel((0, 0))[:2]], dtype=torch.float32
                ),
                image_grid_thw=torch.tensor([[1, 1, 1]]),
            )

    tokenizer = SimpleNamespace(
        image_token_id=3, vision_bos_token="<", image_token="img", vision_eos_token=">"
    )
    monkeypatch.setattr(messages, "load_hf_tokenizer", lambda _, **kw: tokenizer)
    monkeypatch.setattr(messages, "patch_chat_template_for_training", lambda _: None)
    monkeypatch.setattr(
        messages.AutoImageProcessor, "from_pretrained", lambda *a, **kw: Processor()
    )
    monkeypatch.setattr(
        messages,
        "tokenize_and_mask",
        lambda msgs, *a, **kw: ([3 if len(msgs) > 1 else 1, 2], [0, 1]),
    )
    Image.new("RGB", (1, 1), (1, 2, 3)).save(tmp_path / "pixel.png")
    question = dict(
        role="user", content=[dict(type="image_url", image_url=dict(url="pixel.png"))]
    )
    answer = dict(role="assistant", content="ok")
    path = tmp_path / "data.jsonl"
    path.write_text(
        "".join(
            json.dumps(dict(messages=row)) + "\n"
            for row in ([answer], [question, answer])
        )
    )
    valid = tmp_path / "valid.jsonl"
    valid.write_text(json.dumps(dict(messages=[answer])))
    output = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare",
            "--input",
            str(path),
            "--validation",
            str(valid),
            "--model",
            str(tmp_path),
            "--output",
            str(output),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--preprocessing-workers",
            "1",
        ],
    )
    main()
    cfg = TrainDatasetConfig(type="sft", path=str(output), scheduling_spec=None)
    assert len(get_custom_dataset(split="test", dataset_config=cfg)) == 1
    rows = list(get_custom_dataset(split="train", dataset_config=cfg))
    assert rows[1]["mm_token_type_ids"] == [1, 0]
    batch, _ = concat_batch(collate_samples_to_list(rows))
    text, vision = batch["multi_modal_input"]
    assert text == {}
    assert vision["pixel_values"].tolist() == [[1.0, 2.0]]
    assert vision["image_grid_thw"].tolist() == [[1, 1, 1]]


def test_image_cache_tracks_every_mapped_reference(tmp_path):
    from examples.bailing.sft.cache import _source_key

    a, b = tmp_path / "a.png", tmp_path / "b.png"
    a.write_bytes(b"A")
    b.write_bytes(b"B")
    path = tmp_path / "data.jsonl"
    content = [dict(type="image", image=k) for k in ("first", "second", "third")]
    path.write_text(json.dumps({"messages": [dict(role="user", content=content)]}))

    def key(middle):
        mapping = [(Path("first"), a), (Path("second"), middle), (Path("third"), b)]
        return _source_key(path, b"settings", mapping)

    assert key(a) != key(b)


@pytest.mark.parametrize("weights", [(0, 1), (1, 0), (1, 1)])
def test_converter_and_swe_share_assistant_turn_selection(tmp_path, weights):
    from examples.bailing.sft.messages import encode_conversation

    from areal.dataset.swe_sft.tokenization import _TokenizeAndMask

    class Tokenizer:
        chat_template = "{% generation %}{% endgeneration %}"

        def encode(self, text, **kwargs):
            return list(text.encode())

        def apply_chat_template(self, messages, *, tokenize, **kwargs):
            if not tokenize:
                return "A" if kwargs["add_generation_prompt"] else ""
            return dict(input_ids=list(b"UAxUAy"), assistant_masks=[0, 0, 1, 0, 0, 1])

    messages = [
        dict(role="user", content="first"),
        dict(role="assistant", content="x", weight=weights[0]),
        dict(role="user", content="second"),
        dict(role="assistant", content="y", weight=weights[1]),
    ]
    tokenizer = Tokenizer()
    offline = encode_conversation({"messages": messages}, None, tokenizer, tmp_path)
    swe = _TokenizeAndMask(tokenizer, split_mode="trajectory")(
        {
            "messages": messages,
            "error_indices": [i for i, weight in enumerate(weights) if not weight],
        }
    )
    assert offline["input_ids"] == swe["input_ids"]
    assert (
        offline["loss_mask"] == swe["loss_mask"] == [0, 0, weights[0], 0, 0, weights[1]]
    )
