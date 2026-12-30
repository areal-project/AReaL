# SPDX-License-Identifier: Apache-2.0

"""Focused async-path regression tests for TIR workflow tool execution."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import tir_workflow as tir_workflow_module
from tir_workflow import TIRWorkflow
from tool_manager import ToolCallStatus, ToolRegistry, ToolRouter

from areal.api.cli_args import GenerationHyperparameters
from areal.api.io_struct import ModelResponse


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(ch) for ch in text]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


@pytest.mark.asyncio
async def test_tir_workflow_invokes_aexecute(monkeypatch):
    tokenizer = FakeTokenizer()
    workflow = object.__new__(TIRWorkflow)
    workflow.tokenizer = tokenizer
    workflow.max_turns = 3
    workflow.max_length = 512
    workflow.start_markers = ["```python"]
    workflow.end_markers = ["```"]
    workflow.async_reward_fn = lambda *args, **kwargs: _return_reward()

    async def _return_reward():
        return 1.0

    async def aexecute_tool_call(text: str):
        aexecute_calls.append(text)
        return "async-tool-result", ToolCallStatus.SUCCESS

    def execute_tool_call(text: str):
        raise AssertionError("sync execute_tool_call should not be used")

    aexecute_calls: list[str] = []

    workflow.tool_manager = SimpleNamespace(
        aexecute_tool_call=aexecute_tool_call,
        execute_tool_call=execute_tool_call,
    )

    responses = iter(
        [
            ModelResponse(
                output_tokens=tokenizer.encode("thinking```python"),
                output_logprobs=[0.0] * len("thinking```python"),
                output_versions=[1] * len("thinking```python"),
                stop_reason="stop",
            ),
            ModelResponse(
                output_tokens=tokenizer.encode("\nprint(1)\n```"),
                output_logprobs=[0.0] * len("\nprint(1)\n```"),
                output_versions=[1] * len("\nprint(1)\n```"),
                stop_reason="stop",
            ),
            ModelResponse(
                output_tokens=[tokenizer.eos_token_id],
                output_logprobs=[0.0],
                output_versions=[1],
                stop_reason="stop",
            ),
        ]
    )

    async def fake_generate_response(
        engine, context_ids, max_len, waiting_for_tool_start
    ):
        del engine, context_ids, max_len, waiting_for_tool_start
        response = next(responses)
        return response, response.stop_reason

    stats_calls: list[dict[str, int]] = []

    class FakeStatsTracker:
        def scalar(self, **kwargs):
            stats_calls.append(kwargs)

    monkeypatch.setattr(workflow, "_generate_response", fake_generate_response)
    monkeypatch.setattr(
        tir_workflow_module.stats_tracker, "get", lambda scope: FakeStatsTracker()
    )
    monkeypatch.setattr(
        tir_workflow_module.workflow_context, "stat_scope", lambda: "test"
    )

    result = await workflow._multi_round_response(
        engine=None, prompt_ids=tokenizer.encode("prompt"), data={}
    )

    assert result["rewards"].item() == 1.0
    assert stats_calls == [{"tool_call_count": 1, "tool_success_count": 1}]
    assert aexecute_calls == ["```python\nprint(1)\n```"]


@pytest.fixture
def tir_rollout(monkeypatch):
    workflow = object.__new__(TIRWorkflow)
    tokenizer = workflow.tokenizer = FakeTokenizer()
    workflow.gconfig = GenerationHyperparameters(max_new_tokens=32, max_tokens=512)
    workflow.max_length = 512
    workflow.start_markers = ["<calculator>"]
    workflow.end_markers = ["</calculator>"]
    router = ToolRouter(ToolRegistry(timeout=1, enabled_tools="calculator"))

    async def aexecute_tool_call(text):
        # Like ToolManager: text that matches no enabled tool is NOT_FOUND.
        if router.route(text) is None:
            return "Error: No suitable tool found", ToolCallStatus.NOT_FOUND
        return "4", ToolCallStatus.SUCCESS

    workflow.tool_manager = SimpleNamespace(
        router=router, aexecute_tool_call=AsyncMock(side_effect=aexecute_tool_call)
    )
    workflow.async_reward_fn = AsyncMock(return_value=1.0)
    tracker = Mock()
    monkeypatch.setattr(tir_workflow_module.stats_tracker, "get", lambda scope: tracker)
    monkeypatch.setattr(
        tir_workflow_module.workflow_context, "stat_scope", lambda: "test"
    )

    async def run(max_turns, chunks):
        workflow.max_turns = max_turns
        responses = iter(chunks)

        async def agenerate(req):
            chunk = next(responses)
            tokens = tokenizer.encode(chunk)
            assert tokens[-1] == tokenizer.eos_token_id or any(
                chunk.endswith(marker) for marker in req.gconfig.stop
            )
            return ModelResponse(
                output_tokens=tokens,
                output_logprobs=[-0.5] * len(tokens),
                output_versions=[1] * len(tokens),
                stop_reason="stop",
            )

        return await workflow._multi_round_response(
            engine=SimpleNamespace(agenerate=agenerate),
            prompt_ids=tokenizer.encode("prompt"),
            data={},
        )

    run.workflow = workflow
    return run, workflow.tool_manager.aexecute_tool_call, tracker


@pytest.mark.asyncio
async def test_tir_does_not_execute_beyond_tool_turn_budget(tir_rollout):
    """A third tool request is not dispatched or counted with a budget of two."""
    run, execute, tracker = tir_rollout
    chunks = ["<calculator>", "2+2</calculator>"]

    await run(2, chunks * 3)

    assert execute.await_count == 2
    tracker.scalar.assert_called_once_with(tool_call_count=2, tool_success_count=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("max_turns", [1, 2], ids=["at-budget", "below-budget"])
async def test_tir_generates_final_answer_after_tool_result(tir_rollout, max_turns):
    """The final answer is generated and trainable even at the call limit."""
    run, execute, tracker = tir_rollout
    start, end = "<calculator>", "2+2</calculator>"
    answer = "The answer is 4.\x01"

    result = await run(max_turns, [start, end, answer])

    execute.assert_awaited_once_with(start + end)
    tracker.scalar.assert_called_once_with(tool_call_count=1, tool_success_count=1)
    prompt, tool_result = "prompt", "\n```output\n4\n```\n"
    seq = FakeTokenizer().decode(result["input_ids"][0].tolist())
    assert seq == prompt + start + end + tool_result + answer
    assert result["loss_mask"][0].tolist() == (
        [0] * len(prompt)
        + [1] * len(start + end)
        + [0] * len(tool_result)
        + [1] * len(answer)
    )


@pytest.mark.asyncio
async def test_tir_unmatched_tool_text_at_budget_keeps_generating(tir_rollout):
    """Text that matches no tool at the limit is not a tool call; keep going."""
    run, execute, tracker = tir_rollout
    run.workflow.start_markers = ["<calculator>", "<python>"]
    run.workflow.end_markers = ["</calculator>", "</python>"]
    start, end = "<calculator>", "2+2</calculator>"
    unmatched_start, unmatched_end = "<python>", "2+2</calculator>"
    answer = "The answer is 4.\x01"

    result = await run(1, [start, end, unmatched_start, unmatched_end, answer])

    tracker.scalar.assert_called_once_with(tool_call_count=1, tool_success_count=1)
    seq = FakeTokenizer().decode(result["input_ids"][0].tolist())
    assert seq.endswith(unmatched_start + unmatched_end + answer)


@pytest.mark.asyncio
async def test_tir_stops_once_boxed_answer_is_generated(tir_rollout):
    """A chunk carrying a \\boxed{} answer ends the episode, even if the model
    then opens another tool call."""
    run, execute, tracker = tir_rollout
    answer_then_tool = "The answer is \\boxed{4}.<calculator>"

    result = await run(2, [answer_then_tool, "2+2</calculator>", "\x01"])

    execute.assert_not_awaited()
    tracker.scalar.assert_called_once_with(tool_call_count=0, tool_success_count=0)
    seq = FakeTokenizer().decode(result["input_ids"][0].tolist())
    assert seq == "prompt" + answer_then_tool
