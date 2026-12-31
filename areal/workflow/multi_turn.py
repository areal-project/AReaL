# SPDX-License-Identifier: Apache-2.0

import uuid
from collections.abc import Callable
from typing import Any

import torch
from transformers import PreTrainedTokenizerFast

from areal import workflow_context
from areal.api import AsyncRewardWrapper, InferenceEngine, ModelRequest, RolloutWorkflow
from areal.api.cli_args import GenerationHyperparameters
from areal.utils import logging, stats_tracker
from areal.utils.hf_utils import apply_chat_template

logger = logging.getLogger("MultiTurnWorkflow")


class MultiTurnWorkflow(RolloutWorkflow):
    """Multi-attempt workflow that retries generation until the reward is positive."""

    def __init__(
        self,
        reward_fn: Callable[..., Any],
        gconfig: GenerationHyperparameters,
        tokenizer: PreTrainedTokenizerFast,
        max_turns: int,
        turn_discount: float,
    ):
        if max_turns <= 0:
            raise ValueError("max_turns must be positive")
        if not (0.0 < turn_discount <= 1.0):
            raise ValueError("turn_discount must be in (0, 1].")

        self.reward_fn = reward_fn
        self.gconfig = gconfig.new_with_stop_and_pad_token_ids(tokenizer)
        self.tokenizer = tokenizer
        self.max_turns = max_turns
        self.turn_discount = turn_discount
        self.async_reward_fn = AsyncRewardWrapper(reward_fn)

        # Create tokens that should be amended if the answer is incorrect.
        # This method eliminates the encode-decode inconsistency issue and cancels system prompts.
        # The probe starts with a user turn because some chat templates (e.g.
        # Qwen3.5) refuse to render a conversation without a user query.
        answer = "some random message."
        messages = [
            {"role": "user", "content": "some random question."},
            {"role": "assistant", "content": answer},
        ]
        s1 = apply_chat_template(self.tokenizer, messages, tokenize=False)
        messages += [
            {
                "role": "user",
                "content": "Your answer is either wrong or not parsable to the reward function. You may misunderstand the original question. "
                "Please carefully read the original question, check the previous errors, and try to answer it again.",
            }
        ]
        s2 = apply_chat_template(
            self.tokenizer, messages, tokenize=False, add_generation_prompt=True
        )
        # Templates may render the assistant turn differently once a user turn
        # follows it (Qwen3.5 drops the empty <think></think> block), so s1 is not
        # always a prefix of s2. Cut s2 where the assistant turn ends instead.
        turn_end = s1[s1.rindex(answer) + len(answer) :]
        cut = s2.index(answer) + len(answer)
        if not s2.startswith(turn_end, cut):
            raise ValueError(
                "Cannot locate the end of the assistant turn in the chat template."
            )
        self.multi_turn_prompt_ids = self.tokenizer.encode(
            s2[cut + len(turn_end) :], add_special_tokens=False
        )

    async def arun_episode(self, engine: InferenceEngine, data: dict[str, Any]):
        # Enforces `n_samples=1`
        # Placeholders for the results
        seq, logprobs, loss_mask, versions, turn_ids = [], [], [], [], []
        messages = data["messages"]
        # Convert the prompt into input_ids
        input_ids: list[int] = apply_chat_template(
            self.tokenizer,
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        # Run multi-turn rollout until correct
        t = 0
        reward = 0.0
        discount = 1.0
        prompt_str = ""
        completions_str = ""
        is_truncated = False
        while reward == 0.0 and t < self.max_turns:
            # Send generate request to get the response.
            req = ModelRequest(
                rid=uuid.uuid4().hex,
                input_ids=input_ids,
                gconfig=self.gconfig.new(n_samples=1),
                tokenizer=self.tokenizer,
            )
            resp = await engine.agenerate(req)
            # Only the final turn determines whether the trajectory itself was
            # truncated; a later turn supersedes an earlier length stop.
            is_truncated = resp.stop_reason == "length"
            # compute reward: 1 for correct and 0 otherwise
            prompt_str = self.tokenizer.decode(input_ids)
            completions_str = self.tokenizer.decode(resp.output_tokens)
            reward = await self.async_reward_fn(
                prompt_str,
                completions_str,
                resp.input_tokens,
                resp.output_tokens,
                **data,
            )
            # Amend results
            input_len = len(resp.input_tokens) - len(seq)
            assert len(seq) == 0 or resp.input_tokens[:-input_len] == seq, (
                seq,
                resp.input_tokens[:-input_len],
                len(seq),
                len(resp.input_tokens[:-input_len]),
            )
            seq += resp.input_tokens[-input_len:] + resp.output_tokens
            logprobs += [0.0] * input_len + resp.output_logprobs
            loss_mask += [0] * input_len + [1] * resp.output_len
            versions += [-1] * input_len + resp.output_versions
            turn_ids += [-1] * input_len + [t] * resp.output_len
            # Increase counter
            t += 1
            # Amend a prompt if the previous answer is incorrect
            if reward == 0.0 and t < self.max_turns:
                input_ids = input_ids + resp.output_tokens
                if (
                    resp.output_tokens
                    and resp.output_tokens[-1] != self.tokenizer.eos_token_id
                ):
                    input_ids += [self.tokenizer.eos_token_id]
                input_ids += self.multi_turn_prompt_ids
                discount *= self.turn_discount

        reward = float(reward * discount)

        # Log reward.
        stats_tracker.get(workflow_context.stat_scope()).scalar(
            reward=reward, num_turns=t
        )

        res = dict(
            input_ids=torch.tensor(seq, dtype=torch.int32),
            logprobs=torch.tensor(logprobs, dtype=torch.float32),
            loss_mask=torch.tensor(loss_mask, dtype=torch.int32),
            versions=torch.tensor(versions, dtype=torch.int32),
            turn_ids=torch.tensor(turn_ids, dtype=torch.int32),
            rewards=torch.tensor(reward, dtype=torch.float32),
            attention_mask=torch.ones(len(seq), dtype=torch.bool),
            is_truncated=torch.tensor(is_truncated, dtype=torch.bool),
        )
        return {k: v.unsqueeze(0) for k, v in res.items()}
