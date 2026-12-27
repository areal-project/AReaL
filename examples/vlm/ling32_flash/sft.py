# SPDX-License-Identifier: Apache-2.0

"""Train Ling on image-grounded completions collected by Geometry3K GRPO."""

import sys
from pathlib import Path

from transformers import PretrainedConfig

from areal import SFTTrainer
from areal.api.cli_args import SFTConfig, load_expr_config
from areal.dataset.sft_data import load_sft_split, uses_indexed_sft


def main(args):
    config, _ = load_expr_config(args, SFTConfig)
    model_config, _ = PretrainedConfig.get_config_dict(config.actor.path)
    settings = dict(
        model=config.tokenizer_path,
        image_token_id=model_config["image_token_id"],
        cache_dir=Path(config.cluster.fileroot) / "cache" / "sft",
    )
    train_dataset = load_sft_split(config.train_dataset, **settings)
    valid_dataset = None
    if config.valid_dataset is not None:
        valid_dataset = load_sft_split(
            config.valid_dataset,
            allow_attention_mask=uses_indexed_sft(config.train_dataset),
            **settings,
        )
    with SFTTrainer(config, train_dataset, valid_dataset) as trainer:
        trainer.train()


if __name__ == "__main__":
    main(sys.argv[1:])
