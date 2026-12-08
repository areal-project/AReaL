# SPDX-License-Identifier: Apache-2.0
"""Optional opt-out for SGLang Qwen4 FP4 KV fake-quantization.

In SGLang 1.0, ``qwen4_exp.py`` enables ``_kv_fp4_round_trip`` on all Qwen4
full-attention layers whenever ``--kv-cache-dtype`` is not ``fp4_e4m3_block16``.
When aligning SGLang rollout logprobs with BF16 Megatron/HF training, setting
``sglang.kv_cache_dtype=bfloat16`` alone still quantizes K/V to 4-bit FP4 via
``_kv_fp4_round_trip``. Setting ``AREAL_DISABLE_QWEN4_KV_FP4_QUANT=1`` alongside
``kv_cache_dtype=bfloat16`` keeps K/V in native BF16 without modifying SGLang's
installed source files.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

from areal.utils import logging

logger = logging.getLogger("SGLangWrapper")

DISABLE_QWEN4_KV_FP4_QUANT_ENV = "AREAL_DISABLE_QWEN4_KV_FP4_QUANT"
_TRUTHY_VALUES = frozenset({"1", "true", "yes", "y", "on"})


def is_qwen4_kv_fp4_quant_disabled() -> bool:
    """Return True when ``AREAL_DISABLE_QWEN4_KV_FP4_QUANT`` opts out of FP4 KV."""
    raw = os.environ.get(DISABLE_QWEN4_KV_FP4_QUANT_ENV, "").strip().lower()
    return raw in _TRUTHY_VALUES


def _identity_kv_fp4_round_trip(x: Any, head_dim: int) -> Any:
    return x


_identity_kv_fp4_round_trip._areal_kv_fp4_opt_out = True  # type: ignore[attr-defined]


def install_qwen4_kv_fp4_quant_opt_out() -> bool:
    """Replace ``qwen4_exp._kv_fp4_round_trip`` with identity when opted in.

    Safe to call in every SGLang scheduler process: a no-op unless
    ``AREAL_DISABLE_QWEN4_KV_FP4_QUANT`` is truthy, idempotent across repeated
    calls, and gracefully skipped on SGLang versions without ``qwen4_exp``.
    """
    if not is_qwen4_kv_fp4_quant_disabled():
        return False

    try:
        qwen4_mod = importlib.import_module("sglang.srt.models.qwen4_exp")
    except ImportError:
        return False

    current = getattr(qwen4_mod, "_kv_fp4_round_trip", None)
    if not callable(current):
        return False
    if getattr(current, "_areal_kv_fp4_opt_out", False):
        return True

    qwen4_mod._kv_fp4_round_trip = _identity_kv_fp4_round_trip
    logger.info(
        "Disabled SGLang Qwen4 FP4 KV fake quantization "
        "(_kv_fp4_round_trip -> identity) via %s (pid=%s)",
        DISABLE_QWEN4_KV_FP4_QUANT_ENV,
        os.getpid(),
    )
    return True
