# SPDX-License-Identifier: Apache-2.0

import re

from areal.utils import logging

from . import get_math_verify_worker

logger = logging.getLogger("GSM8KReward")

# GSM8K reference solutions end with a "#### <final answer>" line.
_GSM8K_FINAL_ANSWER_MARKER = "####"
# Thousands separators such as "1,000" or "12,345,678".
_THOUSANDS_SEPARATOR = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


def extract_gsm8k_final_answer(answer: str) -> str:
    """Return the final answer of a GSM8K reference solution.

    GSM8K stores the full worked solution in the ``answer`` field, with the
    final answer after the last ``####`` marker. The worked steps contain many
    intermediate numbers, and math-verify can anchor on one of them (for
    example, after the word "answer" in "convert the answer to weeks") instead
    of the final value. Only the text after the marker is the reference.

    References without the marker, such as bare answers from other datasets,
    are returned unchanged.
    """
    if _GSM8K_FINAL_ANSWER_MARKER not in answer:
        return answer
    final = answer.rsplit(_GSM8K_FINAL_ANSWER_MARKER, 1)[-1].strip()
    if not final:
        return answer
    return _THOUSANDS_SEPARATOR.sub("", final)


def gsm8k_reward_fn(
    prompt, completions, prompt_ids, completion_ids, answer, **kwargs
) -> float:
    try:
        worker = get_math_verify_worker()
        return worker.verify(str(completions), extract_gsm8k_final_answer(str(answer)))
    except Exception:
        logger.warning("Exception in gsm8k_reward_fn", exc_info=True)
        return 0.0
