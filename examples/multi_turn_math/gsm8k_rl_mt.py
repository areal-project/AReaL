import asyncio
import math
import sys
from collections.abc import Callable

from openai.types.chat import ChatCompletion
from transformers import PreTrainedTokenizerFast

from examples.multi_turn_math.config import MultiTurnGRPOConfig

from areal import PPOTrainer, workflow_context
from areal.api import AsyncRewardWrapper, RolloutWorkflow
from areal.api.cli_args import GenerationHyperparameters, load_expr_config
from areal.dataset import get_custom_dataset
from areal.experimental.openai import ArealOpenAI
from areal.reward import get_math_verify_worker
from areal.utils import stats_tracker
from areal.utils.hf_utils import load_hf_tokenizer


def gsm8k_reward_fn(result, answer):
    worker = get_math_verify_worker()
    return worker.verify_with_deadline(str(result), str(answer))


class MultiTurnMathAgent:
    def __init__(
        self,
        gconfig: GenerationHyperparameters,
        reward_fn: Callable[[str, str], float | int],
        max_turns: int = 2,
        reward_max_workers: int | None = None,
        reward_timeout_seconds: float = 30.0,
    ):
        self.gconfig = gconfig
        self.max_turns = max_turns
        if reward_max_workers is not None and reward_max_workers < 1:
            raise ValueError("reward_max_workers must be positive")

        if (
            not math.isfinite(reward_timeout_seconds)
            or reward_timeout_seconds <= 0
        ):
            raise ValueError("reward_timeout_seconds must be positive")

        self.async_reward_fn = AsyncRewardWrapper(
            reward_fn,
            max_workers=reward_max_workers,
            timeout_seconds=reward_timeout_seconds,
            max_retries=0,
            raise_on_timeout=True,
        )
        self._reward_sem = asyncio.Semaphore(
            self.async_reward_fn.max_workers
        )

    async def run_agent(self, data, client: ArealOpenAI):
        messages = data["messages"].copy()
        for _ in range(self.max_turns):
            response: ChatCompletion = await client.chat.completions.create(
                messages=messages,
                **self.gconfig.to_openai_args_dict(),
            )
            message = response.choices[0].message
            messages.append(message)
            async with self._reward_sem:
                reward = await self.async_reward_fn(
                    result=message.content, answer=data["answer"]
                )
            client.set_reward(response.id, reward)
            if reward == 1:
                break
            else:
                messages.append(
                    {
                        "role": "user",
                        "content": "Your answer is either wrong or not parsable to the reward function. You may misunderstand the original question. "
                        "Please carefully read the original question, check the previous errors, and try to answer it again.",
                    }
                )
        return reward


class MultiturnRLVRWorkflow(RolloutWorkflow):
    def __init__(
        self,
        reward_fn: Callable[[str, str], float | int] | str,
        gconfig: GenerationHyperparameters,
        tokenizer: PreTrainedTokenizerFast | str,
        export_style: str = "concat",
        max_turns: int = 2,
        reward_max_workers: int | None = None,
        reward_timeout_seconds: float = 30.0,
    ):
        if isinstance(tokenizer, str):
            from areal.utils.hf_utils import load_hf_tokenizer

            tokenizer = load_hf_tokenizer(tokenizer)
        if isinstance(reward_fn, str):
            from areal.utils.dynamic_import import import_from_string

            reward_fn = import_from_string(reward_fn)
        self.tokenizer = tokenizer
        self.export_style = export_style
        if export_style not in ["individual", "concat"]:
            raise ValueError(f"Invalid export style: {export_style}")
        self.chat_template_type = "concat" if export_style == "concat" else "hf"
        # The SDK drops score_centering_top_k, so the client must carry it.
        self.score_centering_top_k = gconfig.score_centering_top_k
        self.lora_name = gconfig.lora_name

        # Search hyper-parameters
        self.agent = MultiTurnMathAgent(
            gconfig=gconfig.new(n_samples=1),
            reward_fn=reward_fn,
            max_turns=max_turns,
            reward_max_workers=reward_max_workers,
            reward_timeout_seconds=reward_timeout_seconds,
        )

    async def arun_episode(self, engine, data):
        client = ArealOpenAI(
            engine=engine,
            tokenizer=self.tokenizer,
            chat_template_type=self.chat_template_type,
            score_centering_top_k=self.score_centering_top_k,
            lora_name=self.lora_name,
        )

        # Collect single trajectory
        reward = await self.agent.run_agent(
            data=data,
            client=client,
        )
        stats_tracker.get(workflow_context.stat_scope()).scalar(reward=reward)

        client.apply_reward_discount(turn_discount=0.9)
        completions_with_reward = client.export_interactions(style=self.export_style)
        return completions_with_reward


def main(args):
    config, _ = load_expr_config(args, MultiTurnGRPOConfig)
    tokenizer = load_hf_tokenizer(config.tokenizer_path)

    train_dataset = get_custom_dataset(
        split="train",
        dataset_config=config.train_dataset,
        tokenizer=tokenizer,
    )

    valid_dataset = get_custom_dataset(
        split="test",
        dataset_config=config.valid_dataset,
        tokenizer=tokenizer,
    )

    max_turns = config.agent_run_args.get("max_turns", 2)

    workflow_kwargs = dict(
        reward_fn="examples.multi_turn_math.gsm8k_rl_mt.gsm8k_reward_fn",
        gconfig=config.gconfig,
        tokenizer=config.tokenizer_path,
        export_style=config.export_style,
        max_turns=max_turns,
        reward_max_workers=config.agent_run_args.get("reward_max_workers"),
        reward_timeout_seconds=config.agent_run_args.get(
            "reward_timeout_seconds", 30.0
        ),
    )
    eval_workflow_kwargs = workflow_kwargs.copy()
    eval_workflow_kwargs["gconfig"] = config.gconfig.new(temperature=0.6, n_samples=1)

    with PPOTrainer(
        config,
        train_dataset=train_dataset,
        valid_dataset=valid_dataset,
    ) as trainer:
        trainer.train(
            workflow="examples.multi_turn_math.gsm8k_rl_mt.MultiturnRLVRWorkflow",
            workflow_kwargs=workflow_kwargs,
            eval_workflow="examples.multi_turn_math.gsm8k_rl_mt.MultiturnRLVRWorkflow",
            eval_workflow_kwargs=eval_workflow_kwargs,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
