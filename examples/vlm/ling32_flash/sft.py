# SPDX-License-Identifier: Apache-2.0

"""Train Ling on image-grounded completions collected by Geometry3K GRPO."""

import sys

from transformers import PretrainedConfig

from examples.vlm.ling32_flash.sft_data import load_sft_dataset

from areal import SFTTrainer
from areal.api.cli_args import SFTConfig, load_expr_config


def main(args):
    config, _ = load_expr_config(args, SFTConfig)
    model_config, _ = PretrainedConfig.get_config_dict(config.actor.path)
    image_token_id = model_config["image_token_id"]
    train_dataset = load_sft_dataset(
        config.train_dataset.path, config.train_dataset.split, image_token_id
    )
    valid_dataset = None
    if config.valid_dataset is not None:
        valid_dataset = load_sft_dataset(
            config.valid_dataset.path, config.valid_dataset.split, image_token_id
        )
    with SFTTrainer(config, train_dataset, valid_dataset) as trainer:
        trainer.train()


if __name__ == "__main__":
    main(sys.argv[1:])
