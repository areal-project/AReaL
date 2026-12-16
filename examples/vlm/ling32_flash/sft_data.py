# SPDX-License-Identifier: Apache-2.0

"""Arrow schema and loader for pretokenized Ling SFT data."""

import json
from pathlib import Path

from datasets import Dataset, DatasetDict, Features, Value, load_from_disk

SFT_FEATURES = Features(
    {
        "input_ids": [Value("int32")],
        "loss_mask": [Value("int8")],
        "mm_token_type_ids": [Value("int8")],
        "multi_modal_input": [
            {
                "pixel_values": [[Value("float32")]],
                "image_grid_thw": [[Value("int64")]],
            }
        ],
    }
)


def save_sft_dataset(
    dataset: DatasetDict,
    directory: Path,
    *,
    model: str,
    image_token_id: int,
    max_length: int,
    mask_policy: str,
):
    """Keep training columns separate from the per-split preprocessing metadata."""
    dataset.save_to_disk(str(directory))
    for name, split in dataset.items():
        metadata = dict(
            format="areal.swe_sft.pretokenized",
            version=1,
            split=name,
            records=len(split),
            model_path=model,
            max_length=max_length,
            image_token_id=image_token_id,
            mask_policy=mask_policy,
        )
        (directory / name / ".areal_swe_sft.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )


def load_sft_dataset(path: str, split: str, image_token_id: int) -> Dataset:
    dataset = load_from_disk(path)
    directory = Path(path)
    if isinstance(dataset, DatasetDict):
        dataset = dataset[split]
        directory /= split
    if dataset.features != SFT_FEATURES:
        raise ValueError(f"Expected pretokenized multimodal SFT data at {directory}")
    manifest = directory / ".areal_swe_sft.json"
    if manifest.exists():
        info = json.loads(manifest.read_text())
        if info["image_token_id"] != image_token_id:
            raise ValueError("SFT image token ID does not match the Ling model")
    return dataset.with_format("torch")
