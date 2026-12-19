# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace

import pytest

from areal.api.cli_args import TrainDatasetConfig
from areal.dataset import get_custom_dataset, sft_messages
from areal.dataset.packed_sft import _open_split, shared_arrow_files
from areal.dataset.sft_cache import _source_key


def test_ordered_jsonl_reuses_unchanged_sources(tmp_path, monkeypatch):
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

    monkeypatch.setattr(sft_messages, "load_hf_tokenizer", lambda _: SimpleNamespace())
    monkeypatch.setattr(
        sft_messages, "_patch_chat_template_for_training", lambda _: None
    )
    monkeypatch.setattr(sft_messages, "_tokenize_and_mask", tokenize)

    def load(paths):
        cfg = TrainDatasetConfig(
            type="sft",
            path=paths,
            dataset_kwargs=dict(model=str(model), preprocessing_workers=1),
            max_length=10,
        )
        ds = get_custom_dataset(dataset_config=cfg)
        reopened = _open_split(shared_arrow_files(ds))
        return [row[1] for row in reopened["input_ids"]]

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
    a.write_text(line("1") + line("bad"))
    with pytest.raises(ValueError, match="first.jsonl:2"):
        load(str(a))
    a.write_text(line("1") + line("5"))
    assert load(str(a)) == [1, 5]


def test_cache_tracks_relative_images(tmp_path):
    image = tmp_path / "test.png"
    path = tmp_path / "data.jsonl"
    part = {"type": "image_url", "image_url": {"url": image.name}}
    path.write_text(json.dumps({"messages": [{"role": "user", "content": [part]}]}))
    image.write_bytes(b"v1")
    key = _source_key(path, b"settings")
    image.write_bytes(b"v2")
    assert key != _source_key(path, b"settings")


@pytest.mark.parametrize(
    "kind,paths", [("sft", []), ("sft", ["a.arrow"]), ("rl", ["a.jsonl"])]
)
def test_invalid_path_list(kind, paths):
    with pytest.raises(ValueError, match="JSONL"):
        TrainDatasetConfig(type=kind, path=paths)
