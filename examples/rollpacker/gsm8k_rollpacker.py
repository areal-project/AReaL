# SPDX-License-Identifier: Apache-2.0
"""GSM8K RLVR example for RollPacker.

Pair with ``examples/rollpacker/gsm8k_grpo_rollpacker.yaml`` (enabled) or
``examples/rollpacker/gsm8k_grpo_baseline.yaml`` (native synchronous baseline).
RollPacker is enabled purely by the YAML ``rollpacker`` section; this script is
identical for both runs so the A/B comparison isolates scheduling.
"""

import sys

from areal import PPOTrainer
from areal.api.cli_args import GRPOConfig, load_expr_config
from areal.dataset import get_custom_dataset
from areal.utils.hf_utils import load_hf_tokenizer


def main(args: list[str]) -> None:
    config, _ = load_expr_config(args, GRPOConfig)
    tokenizer = load_hf_tokenizer(config.tokenizer_path)

    train_dataset = get_custom_dataset(
        split="train",
        dataset_config=config.train_dataset,
        tokenizer=tokenizer,
    )
    valid_dataset = (
        get_custom_dataset(
            split="test",
            dataset_config=config.valid_dataset,
            tokenizer=tokenizer,
        )
        if config.valid_dataset is not None
        else None
    )

    workflow_kwargs = dict(
        reward_fn="areal.reward.gsm8k.gsm8k_reward_fn",
        gconfig=config.gconfig,
        tokenizer=config.tokenizer_path,
    )
    eval_workflow_kwargs = dict(
        workflow_kwargs,
        gconfig=config.eval_gconfig,
    )

    with PPOTrainer(
        config,
        train_dataset=train_dataset,
        valid_dataset=valid_dataset,
    ) as trainer:
        trainer.train(
            workflow="areal.workflow.rlvr.RLVRWorkflow",
            workflow_kwargs=workflow_kwargs,
            eval_workflow=(
                "areal.workflow.rlvr.RLVRWorkflow"
                if valid_dataset is not None
                else None
            ),
            eval_workflow_kwargs=eval_workflow_kwargs,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
