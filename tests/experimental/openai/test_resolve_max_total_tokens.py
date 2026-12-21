# SPDX-License-Identifier: Apache-2.0

import pytest

from areal.experimental.openai.client import (
    _DEFAULT_MAX_TOTAL_TOKENS,
    _resolve_max_total_tokens,
)


def test_engine_max_tokens_caps_total_length():
    out = _resolve_max_total_tokens(
        prompt_len=1000,
        max_new_tokens=100_000,
        engine_max_tokens=4096,
    )

    assert out == 4096


def test_fallback_ceiling_applies_when_engine_max_tokens_is_none():
    out = _resolve_max_total_tokens(
        prompt_len=1000,
        max_new_tokens=100_000,
        engine_max_tokens=None,
    )

    assert out == _DEFAULT_MAX_TOTAL_TOKENS


def test_returns_prompt_plus_generation_when_under_cap():
    out = _resolve_max_total_tokens(
        prompt_len=100,
        max_new_tokens=200,
        engine_max_tokens=4096,
    )

    assert out == 300


@pytest.mark.parametrize(
    ("engine_limit", "request_limit", "output_limit", "context", "expected"),
    [
        (None, None, None, 65536, 612),  # Keep the 512-token completion default.
        (None, None, None, 128, 128),
        (None, None, 65536, 65536, _DEFAULT_MAX_TOTAL_TOKENS),
        (None, 130, None, 160, 130),
        (125, 150, 80, 140, 125),
        (150, 140, 80, 125, 125),
        (150, 140, 2, 125, 102),
        (150, None, None, 125, 125),
    ],
)
def test_client_budget_preserves_defaults_and_tighter_limits(
    engine_limit, request_limit, output_limit, context, expected
):
    assert (
        _resolve_max_total_tokens(
            prompt_len=100,
            max_new_tokens=output_limit,
            engine_max_tokens=engine_limit,
            context_limit=context,
            max_total_tokens=request_limit,
        )
        == expected
    )
