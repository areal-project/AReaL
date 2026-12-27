# SPDX-License-Identifier: Apache-2.0

"""Arrow schema and loader for pretokenized SFT data."""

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


def load_sft_dataset(
    path: str,
    split: str,
    image_token_id: int | None,
    *,
    allow_attention_mask: bool = False,
) -> Dataset:
    dataset = load_from_disk(path)
    directory = Path(path)
    if isinstance(dataset, DatasetDict):
        dataset = dataset[split]
        directory /= split
    features = dataset.features.copy()
    if allow_attention_mask:
        # The indexed loader validates the mask and crops the corresponding rows.
        features.pop("attention_mask", None)
    if features != SFT_FEATURES:
        raise ValueError(f"Expected pretokenized multimodal SFT data at {directory}")
    manifest = directory / ".areal_swe_sft.json"
    if manifest.exists():
        info = json.loads(manifest.read_text())
        if image_token_id is not None and info["image_token_id"] != image_token_id:
            raise ValueError("SFT image token ID does not match the model")
    return dataset.with_format("torch")


def uses_indexed_sft(config) -> bool:
    """Whether both training and validation read the planned Arrow rows."""
    return (
        getattr(config, "microbatch_planner", "local") == "global"
        or (getattr(config, "dataset_kwargs", None) or {}).get("pack_tail_policy")
        is not None
    )


def load_sft_split(
    config,
    *,
    model: str,
    image_token_id: int | None = None,
    cache_dir: str | Path | None = None,
    allow_attention_mask: bool = False,
) -> Dataset:
    """Load a pretokenized Arrow split or ordered, local OpenAI conversation files."""
    path = config.path
    if not path:
        raise ValueError("SFT requires a dataset path")
    if isinstance(path, str) and not path.lower().endswith(".jsonl"):
        return load_sft_dataset(
            path,
            config.split,
            image_token_id,
            allow_attention_mask=allow_attention_mask or uses_indexed_sft(config),
        )

    return load_message_dataset(
        path,
        model=model,
        options=config.dataset_kwargs or {},
        max_length=config.max_length,
        cache_dir=cache_dir,
        image_token_id=image_token_id,
    )


def load_message_dataset(
    path: str | list[str],
    *,
    model: str,
    options: dict,
    max_length: int | None,
    cache_dir: str | Path | None = None,
    image_token_id: int | None = None,
) -> Dataset:
    from areal.dataset.sft_cache import prepare_message_files

    paths = [
        Path(f).expanduser().absolute()
        for f in ([path] if isinstance(path, str) else path)
    ]
    model = options.get("model") or model
    if not model:
        raise ValueError(
            "JSONL preprocessing requires a tokenizer model or dataset_kwargs.model"
        )
    if image_token_id is not None:
        from areal.utils.hf_utils import load_hf_tokenizer

        if getattr(load_hf_tokenizer(model), "image_token_id", None) != image_token_id:
            raise ValueError("SFT image token ID does not match the model")
    cache = (
        options.get("cache_dir") or cache_dir or paths[0].parent / ".areal_sft_cache"
    )
    dataset = prepare_message_files(
        paths,
        model,
        Path(cache).expanduser().absolute(),
        max_length=max_length,
        chat_template=options.get("chat_template"),
        image_size=options.get("image_size"),
        preprocessing_workers=options.get("preprocessing_workers", 4),
    )
    return dataset
