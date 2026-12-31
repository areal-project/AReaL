import asyncio
from unittest.mock import AsyncMock, Mock, sentinel

import pytest

from examples.multi_turn_math import gsm8k_rl_mt


@pytest.mark.parametrize("lora_name", ["", "sc30b"])
@pytest.mark.parametrize("top_k", [0, 4])
def test_multiturn_workflow_forwards_lora_name(
    monkeypatch, lora_name, top_k
):
    gconfig = Mock(
        lora_name=lora_name,
        score_centering_top_k=top_k,
    )
    gconfig.new.return_value = gconfig

    agent = Mock()
    agent.run_agent = AsyncMock(return_value=1.0)

    monkeypatch.setattr(
        gsm8k_rl_mt,
        "MultiTurnMathAgent",
        Mock(return_value=agent),
    )

    client = Mock()
    client.export_interactions.return_value = sentinel.trajectory

    client_factory = Mock(return_value=client)

    monkeypatch.setattr(
        gsm8k_rl_mt,
        "ArealOpenAI",
        client_factory,
    )

    monkeypatch.setattr(gsm8k_rl_mt, "stats_tracker", Mock())
    monkeypatch.setattr(gsm8k_rl_mt, "workflow_context", Mock())

    workflow = gsm8k_rl_mt.MultiturnRLVRWorkflow(
        reward_fn=lambda *_: 0.0,
        gconfig=gconfig,
        tokenizer=sentinel.tokenizer,
        export_style="concat",
        max_turns=2,
    )

    result = asyncio.run(
        workflow.arun_episode(
            engine=sentinel.engine,
            data={},
        )
    )

    client_factory.assert_called_once_with(
        engine=sentinel.engine,
        tokenizer=sentinel.tokenizer,
        chat_template_type="concat",
        score_centering_top_k=top_k,
        lora_name=lora_name,
    )

    assert result is sentinel.trajectory



@pytest.mark.asyncio
async def test_multiturn_reward_concurrency_is_bounded(monkeypatch):
    active = 0
    peak = 0

    async def fake_reward(**kwargs):
        nonlocal active, peak

        active += 1
        peak = max(peak, active)

        try:
            await asyncio.sleep(0.01)
            return 1.0
        finally:
            active -= 1

    wrapper = AsyncMock(side_effect=fake_reward)
    wrapper.max_workers = 2

    factory = Mock(return_value=wrapper)

    monkeypatch.setattr(
        gsm8k_rl_mt, "AsyncRewardWrapper", factory
    )

    gconfig = Mock()
    gconfig.to_openai_args_dict.return_value = {}

    reward_fn = Mock()

    agent = gsm8k_rl_mt.MultiTurnMathAgent(
        gconfig=gconfig,
        reward_fn=reward_fn,
        max_turns=2,
        reward_max_workers=2,
        reward_timeout_seconds=30.0,
    )

    response = Mock(
        id="completion",
        choices=[Mock(message=Mock(content="42"))],
    )

    client = Mock()
    client.chat.completions.create = AsyncMock(
        return_value=response
    )

    data = {
        "messages": [{"role": "user", "content": "What is 6 * 7?"}],
        "answer": "42",
    }

    results = await asyncio.gather(
        *[agent.run_agent(data, client) for _ in range(6)]
    )

    assert results == [1.0] * 6
    assert peak == 2
    assert wrapper.await_count == 6

    factory.assert_called_once_with(
        reward_fn,
        max_workers=2,
        timeout_seconds=30.0,
        max_retries=0,
        raise_on_timeout=True,
    )


@pytest.mark.asyncio
async def test_multiturn_reward_timeout_is_not_scored_as_zero(
    monkeypatch,
):
    wrapper = AsyncMock(side_effect=TimeoutError())
    wrapper.max_workers = 1

    monkeypatch.setattr(
        gsm8k_rl_mt,
        "AsyncRewardWrapper",
        Mock(return_value=wrapper),
    )

    gconfig = Mock()
    gconfig.to_openai_args_dict.return_value = {}

    agent = gsm8k_rl_mt.MultiTurnMathAgent(
        gconfig=gconfig,
        reward_fn=Mock(),
        max_turns=2,
        reward_max_workers=1,
    )

    response = Mock(
        id="completion",
        choices=[Mock(message=Mock(content="42"))],
    )

    client = Mock()
    client.chat.completions.create = AsyncMock(
        return_value=response
    )

    data = {
        "messages": [{"role": "user", "content": "What is 6 * 7?"}],
        "answer": "42",
    }

    with pytest.raises(TimeoutError):
        await agent.run_agent(data, client)

    client.set_reward.assert_not_called()
