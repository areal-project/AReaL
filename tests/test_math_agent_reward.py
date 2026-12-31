# SPDX-License-Identifier: Apache-2.0

"""Regression tests for argument ordering in math agent reward functions."""

import pytest

from areal.workflow.anthropic import claude_math_agent
from areal.workflow.anthropic import math_agent as anthropic_math_agent
from areal.workflow.langchain import math_agent as langchain_math_agent
from areal.workflow.openai import math_agent as openai_math_agent

REWARD_FNS = [
    pytest.param(openai_math_agent.math_reward_fn, id="openai"),
    pytest.param(anthropic_math_agent.math_reward_fn, id="anthropic"),
    pytest.param(claude_math_agent.math_reward_fn, id="claude"),
    pytest.param(langchain_math_agent.math_reward_fn, id="langchain"),
]


@pytest.mark.parametrize("reward_fn", REWARD_FNS)
@pytest.mark.parametrize(
    ("completion", "answer", "expected"),
    [
        # Interval predictions against inequality gold answers require verify(gold, ans).
        (r"\boxed{(1, 2)}", "$1 < x < 2$", 1.0),
        (r"\boxed{(3, \infty)}", "$x > 3$", 1.0),
        (r"\boxed{[3, \infty)}", r"$x \ge 3$", 1.0),
        (r"\boxed{(-\infty, 0)}", "$x < 0$", 1.0),
        (r"\boxed{[-2, 5]}", r"$-2 \le x \le 5$", 1.0),
        # Reversed argument order erroneously rewarded these mismatches.
        (r"\boxed{1 < x < 2}", "$(1, 2)$", 0.0),
        (r"\boxed{x > 3}", r"$(3, \infty)$", 0.0),
        (r"\boxed{x \ge 3}", r"$[3, \infty)$", 0.0),
        (r"\boxed{5}", "$0 = 5$", 0.0),
        # Standard symmetric math cases remain unchanged.
        ("The answer is 4", "4", 1.0),
        (r"\boxed{\frac{1}{2}}", "0.5", 1.0),
        (r"\boxed{42}", "43", 0.0),
        ("", "4", 0.0),
    ],
)
def test_math_reward_fn_uses_gold_then_prediction_order(
    reward_fn, completion: str, answer: str, expected: float
):
    assert reward_fn(completion, answer) == expected
