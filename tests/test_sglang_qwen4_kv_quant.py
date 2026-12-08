# SPDX-License-Identifier: Apache-2.0

import sys
from types import ModuleType

import pytest
import torch

from areal.engine.sglang_qwen4_kv_quant import (
    DISABLE_QWEN4_KV_FP4_QUANT_ENV,
    install_qwen4_kv_fp4_quant_opt_out,
    is_qwen4_kv_fp4_quant_disabled,
)


def _install_fake_qwen4_module(monkeypatch, orig_fn):
    sglang_pkg = ModuleType("sglang")
    srt_pkg = ModuleType("sglang.srt")
    models_pkg = ModuleType("sglang.srt.models")
    qwen4_mod = ModuleType("sglang.srt.models.qwen4_exp")
    if orig_fn is not None:
        qwen4_mod._kv_fp4_round_trip = orig_fn

    for name, mod in (
        ("sglang", sglang_pkg),
        ("sglang.srt", srt_pkg),
        ("sglang.srt.models", models_pkg),
        ("sglang.srt.models.qwen4_exp", qwen4_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return qwen4_mod


def test_qwen4_kv_fp4_opt_out_defaults_disabled(monkeypatch):
    monkeypatch.delenv(DISABLE_QWEN4_KV_FP4_QUANT_ENV, raising=False)
    calls = []

    def orig_round_trip(x, head_dim):
        calls.append(head_dim)
        return x * 0.0

    qwen4_mod = _install_fake_qwen4_module(monkeypatch, orig_round_trip)
    assert is_qwen4_kv_fp4_quant_disabled() is False
    assert install_qwen4_kv_fp4_quant_opt_out() is False
    assert qwen4_mod._kv_fp4_round_trip is orig_round_trip
    out = qwen4_mod._kv_fp4_round_trip(torch.ones(4), 256)
    assert calls == [256]
    torch.testing.assert_close(out, torch.zeros(4), rtol=0, atol=0)


@pytest.mark.parametrize("env_val", ["1", "true", "TRUE", "yes", "on"])
def test_qwen4_kv_fp4_opt_out_replaces_round_trip_idempotently(monkeypatch, env_val):
    monkeypatch.setenv(DISABLE_QWEN4_KV_FP4_QUANT_ENV, env_val)

    def orig_round_trip(x, head_dim):
        return x * 0.0

    qwen4_mod = _install_fake_qwen4_module(monkeypatch, orig_round_trip)
    assert is_qwen4_kv_fp4_quant_disabled() is True
    assert install_qwen4_kv_fp4_quant_opt_out() is True
    # Idempotent on repeated calls
    assert install_qwen4_kv_fp4_quant_opt_out() is True

    x = torch.arange(8, dtype=torch.bfloat16)
    out = qwen4_mod._kv_fp4_round_trip(x, 256)
    assert out is x


def test_qwen4_kv_fp4_opt_out_gracefully_skips_when_symbol_missing(monkeypatch):
    monkeypatch.setenv(DISABLE_QWEN4_KV_FP4_QUANT_ENV, "1")
    _install_fake_qwen4_module(monkeypatch, orig_fn=None)
    assert install_qwen4_kv_fp4_quant_opt_out() is False
