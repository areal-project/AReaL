# SPDX-License-Identifier: Apache-2.0

"""Train Ling on image-grounded completions collected by Geometry3K GRPO."""

import sys

from examples.vlm.ling32_flash.sft_data import load_trajectory_dataset

from areal import SFTTrainer
from areal.api.cli_args import SFTConfig, load_expr_config
from areal.utils.hf_utils import load_hf_processor_and_tokenizer


def main(args):
    config, _ = load_expr_config(args, SFTConfig)
    processor, _ = load_hf_processor_and_tokenizer(config.tokenizer_path)
    train_dataset = load_trajectory_dataset(
        config.train_dataset.path, config.train_dataset.split, processor
    )
    valid_dataset = None
    if config.valid_dataset is not None:
        valid_dataset = load_trajectory_dataset(
            config.valid_dataset.path, config.valid_dataset.split, processor
        )
    with SFTTrainer(config, train_dataset, valid_dataset) as trainer:
        trainer.train()


if __name__ == "__main__":
    main(sys.argv[1:])
