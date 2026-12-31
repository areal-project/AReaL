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
