# SPDX-License-Identifier: Apache-2.0

import uuid
from collections.abc import Callable
from typing import Any, cast

import torch
from transformers import AutoProcessor, PreTrainedTokenizerFast

from areal import workflow_context
from areal.api import AsyncRewardWrapper, InferenceEngine, ModelRequest, ModelResponse
from areal.api.cli_args import GenerationHyperparameters
from areal.utils import logging, stats_tracker
from areal.utils.dynamic_import import import_from_string
from areal.utils.hf_utils import load_hf_processor_and_tokenizer
from areal.utils.image import image2base64
from areal.utils.perf_tracer import (
    atrace_session_phase,
    session_context,
    trace_session,
)
from areal.workflow.rlvr import RLVRWorkflow

logger = logging.getLogger("VisionRLVRWorkflow")


class VisionRLVRWorkflow(RLVRWorkflow):
    def __init__(
        self,
        reward_fn: Callable[..., Any] | str,
        gconfig: GenerationHyperparameters,
        tokenizer: PreTrainedTokenizerFast | str,
        processor: AutoProcessor | str,
        enable_thinking: bool,
    ):
        super().__init__(
            reward_fn,
            gconfig,
            tokenizer,
            enable_thinking,
        )
        if isinstance(processor, str):
            path = processor
            processor, _ = load_hf_processor_and_tokenizer(path)
            if processor is None:
                raise ValueError(f"Vision rollout requires a processor at {path}")
        self.processor = processor

    @staticmethod
    def _infer_mm_token_type_ids(processor: Any, input_ids: torch.Tensor):
        """Build modality IDs (0 text, 1 image, 2 video) from placeholder tokens.

        Matches what Qwen-VL processors return from transformers 5.3 onward, for
        older processors that do not return ``mm_token_type_ids``.
        """
        image_token_id = getattr(processor, "image_token_id", None)
        if image_token_id is None:
            return None
        token_types = torch.zeros_like(input_ids)
        token_types[input_ids == image_token_id] = 1
        video_token_id = getattr(processor, "video_token_id", None)
        if video_token_id is not None:
            token_types[input_ids == video_token_id] = 2
        return token_types

    @trace_session("reward")
    async def _compute_rewards(
        self,
        resp: ModelResponse,
        prompt_str: str,
        task_data: dict[str, Any],
    ) -> float:
        """Decode completion and compute reward.

        Traces reward phase execution for SessionTracer. Decodes output tokens
        to string, calls async reward function with keyword arguments, and logs
        metric to stats tracker.

        Returns
        -------
        float
            Reward value.
        """

        completions_str = self.tokenizer.decode(resp.output_tokens)
        reward = await self.async_reward_fn(
            prompt=prompt_str,
            completions=completions_str,
            prompt_ids=resp.input_tokens,
            completion_ids=resp.output_tokens,
            **task_data,
        )

        return reward

    @session_context()
    async def _collect_samples(
        self,
        engine: InferenceEngine,
        req: ModelRequest,
        prompt_str: str,
        task_data: dict[str, Any],
    ) -> tuple[ModelResponse, float]:
        """Generate one sample and compute its reward.

        Registers a new session for this sample, calls engine.agenerate,
        computes reward, and logs metrics. SessionTracer automatically
        tracks generate and reward phases via @trace_session decorators.

        Returns
        -------
        tuple[ModelResponse, float]
            Model response and reward value.
        """
        async with atrace_session_phase("generate"):
            resp = await engine.agenerate(req)

        reward = await self._compute_rewards(resp, prompt_str, task_data)

        stats_tracker.get(workflow_context.stat_scope()).scalar(reward=reward)

        return resp, reward

    async def arun_episode(
        self, engine: InferenceEngine, data: dict[str, Any]
    ) -> dict[str, torch.Tensor]:
        # NOTE: load reward function dynamically if given as string
        if isinstance(self.reward_fn, str):
            self.reward_fn = import_from_string(self.reward_fn)
            self.async_reward_fn = AsyncRewardWrapper(self.reward_fn)

        processor_callable = cast(Callable[..., dict[str, Any]], self.processor)

        is_ling = type(self.processor).__name__ == "BailingMM2Processor"

        def process_input() -> dict[str, Any]:
            images = data["images"]
            if is_ling:
                # SGLang runs the release's image resize before the HF processor.
                # Use the same two stages to keep patch counts and pixel values aligned.
                content = [{"type": "image", "image": image} for image in images]
                images, _, _ = self.processor.process_vision_info(
                    [{"content": content}]
                )
            return processor_callable(
                images=images,
                text=data["messages"],
                padding=False,
                return_tensors="pt",
            )

        processor_cache = workflow_context.get().processor_cache
        if processor_cache is None:
            processed_input = process_input()
        else:
            cache_key = processor_cache.make_key(
                "vision_rlvr",
                id(self.processor),
                id(data),
            )
            cached_input = await processor_cache.aget_or_compute(
                cache_key, process_input
            )
            # Containers remain private to each candidate. Tensor values are treated
            # as immutable and intentionally shared within the rollout group.
            processed_input = dict(cached_input)

        input_ids: list[int] = processed_input["input_ids"].tolist()[0]
        token_types = processed_input.get("mm_token_type_ids")
        if token_types is None:
            token_types = self._infer_mm_token_type_ids(
                self.processor, processed_input["input_ids"]
            )
        mm_token_type_ids = token_types.tolist()[0] if token_types is not None else None

        byte_images = image2base64(data["images"])
        if is_ling:
            byte_images = [
                "data:image/png;base64," + encoded for encoded in byte_images
            ]
        req = ModelRequest(
            rid=uuid.uuid4().hex,
            input_ids=input_ids,
            image_data=byte_images,
            vision_msg_vllm=[data["messages_chat"]]
            if "messages_chat" in data
            else None,
            gconfig=self.gconfig.new(n_samples=1),
            tokenizer=self.tokenizer,
            processor=self.processor,
        )

        prompt_str = self.tokenizer.decode(input_ids)

        # Generate single response and compute reward
        resp, reward = await self._collect_samples(engine, req, prompt_str, data)

        # Build result tensor dict with batch dim 1
        seq = resp.input_tokens + resp.output_tokens
        logprobs = [0.0] * resp.input_len + resp.output_logprobs
        loss_mask = [0] * resp.input_len + [1] * resp.output_len
        versions = [-1] * resp.input_len + resp.output_versions
        turn_ids = [-1] * resp.input_len + [0] * resp.output_len

        # Build multi-modal input
        multi_modal_input = [
            {
                "pixel_values": processed_input["pixel_values"],
            }
        ]
        if "image_grid_thw" in processed_input:
            multi_modal_input[0]["image_grid_thw"] = processed_input["image_grid_thw"]

        result = {
            "input_ids": torch.tensor(seq, dtype=torch.long).unsqueeze(0),
            "loss_mask": torch.tensor(loss_mask, dtype=torch.int32).unsqueeze(0),
            "logprobs": torch.tensor(logprobs, dtype=torch.float32).unsqueeze(0),
            "multi_modal_input": multi_modal_input,
            "versions": torch.tensor(versions, dtype=torch.int32).unsqueeze(0),
            "turn_ids": torch.tensor(turn_ids, dtype=torch.int32).unsqueeze(0),
            "attention_mask": torch.ones(len(seq), dtype=torch.bool).unsqueeze(0),
            "rewards": torch.tensor(reward, dtype=torch.float32).unsqueeze(0),
            "is_truncated": torch.tensor(
                [resp.stop_reason == "length"], dtype=torch.bool
            ),
        }
        if mm_token_type_ids is not None:
            result["mm_token_type_ids"] = torch.tensor(
                mm_token_type_ids + [0] * resp.output_len, dtype=torch.long
            ).unsqueeze(0)
        return result
