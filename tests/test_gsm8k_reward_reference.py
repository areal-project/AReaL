"""GSM8K rewards must compare against the final "####" answer of the reference."""

import pytest

from areal.reward.gsm8k import extract_gsm8k_final_answer, gsm8k_reward_fn

# GSM8K test split, row 1303. The worked steps say "convert the answer to
# weeks" before the 28-day intermediate result; the final answer is 4.
_ANSWER_WORD_SOLUTION = (
    "First find the number of holes the dog digs while Nate is on vacation: "
    "14 days * 6 holes/day = <<14*6=84>>84 holes\n"
    "Then find the net number of holes Nate fill in each day: "
    "9 holes/day - 6 holes/day = <<9-6=3>>3 holes/day\n"
    "Then divide the total number of holes by the daily decrease in the number "
    "of holes to find the number of days Nate spends filling in holes: "
    "84 holes / 3 holes/day = <<84/3=28>>28 days\n"
    "Then divide the number of days by the number of days per week to convert "
    "the answer to weeks: 28 days / 7 days/week = <<28/7=4>>4 weeks\n"
    "#### 4"
)


def _reward(completion: str, answer: str) -> float:
    return gsm8k_reward_fn(
        prompt=None,
        completions=completion,
        prompt_ids=[],
        completion_ids=[],
        answer=answer,
    )


def test_correct_final_answer_is_rewarded():
    assert _reward("So it takes \\boxed{4} weeks.", _ANSWER_WORD_SOLUTION) == 1.0


def test_intermediate_number_is_not_rewarded():
    assert _reward("So it takes \\boxed{28} days.", _ANSWER_WORD_SOLUTION) == 0.0


def test_thousands_separator_in_final_answer():
    solution = "Each box holds 250 items, 4 * 250 = <<4*250=1000>>1000\n#### 1,000"
    assert _reward("\\boxed{1000}", solution) == 1.0
    assert _reward("\\boxed{250}", solution) == 0.0


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (_ANSWER_WORD_SOLUTION, "4"),
        ("steps\n#### 1,234,567", "1234567"),
        ("steps\n#### -3", "-3"),
        ("steps\n#### 0.5", "0.5"),
        ("4", "4"),
        ("1/2", "1/2"),
        ("(1, 2)", "(1, 2)"),
        ("no marker here", "no marker here"),
        ("trailing marker ####", "trailing marker ####"),
    ],
)
def test_extract_gsm8k_final_answer(answer, expected):
    assert extract_gsm8k_final_answer(answer) == expected
