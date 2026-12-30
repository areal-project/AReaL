# SPDX-License-Identifier: Apache-2.0
"""Tests for shared environment-variable parsing helpers."""

import importlib.util
import logging as stdlib_logging
import os
import sys
import types
from pathlib import Path

import pytest

_ENVIRON_PATH = Path(__file__).parents[1] / "areal/utils/environ.py"


def _load_environ(monkeypatch):
    logging_mod = types.ModuleType("areal.utils.logging")
    logging_mod.getLogger = stdlib_logging.getLogger
    utils_mod = types.ModuleType("areal.utils")
    utils_mod.logging = logging_mod
    monkeypatch.setitem(sys.modules, "areal", types.ModuleType("areal"))
    monkeypatch.setitem(sys.modules, "areal.utils", utils_mod)
    monkeypatch.setitem(sys.modules, "areal.utils.logging", logging_mod)

    spec = importlib.util.spec_from_file_location("areal_test_environ", _ENVIRON_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_get_env_var_uses_primary_then_fallback(monkeypatch):
    environ = _load_environ(monkeypatch)
    monkeypatch.delenv("AREAL_TEST_PRIMARY", raising=False)
    monkeypatch.setenv("AREAL_TEST_LEGACY", "legacy")

    assert (
        environ.get_env_var(
            "AREAL_TEST_PRIMARY",
            fallback_names=("AREAL_TEST_LEGACY",),
        )
        == "legacy"
    )

    monkeypatch.setenv("AREAL_TEST_PRIMARY", "primary")
    assert (
        environ.get_env_var(
            "AREAL_TEST_PRIMARY",
            fallback_names=("AREAL_TEST_LEGACY",),
        )
        == "primary"
    )


def test_get_env_var_empty_value_fallback_is_configurable(monkeypatch):
    environ = _load_environ(monkeypatch)
    monkeypatch.setenv("AREAL_TEST_PRIMARY", "")
    monkeypatch.setenv("AREAL_TEST_LEGACY", "legacy")

    assert (
        environ.get_env_var(
            "AREAL_TEST_PRIMARY",
            fallback_names=("AREAL_TEST_LEGACY",),
        )
        == "legacy"
    )
    assert (
        environ.get_env_var(
            "AREAL_TEST_PRIMARY",
            fallback_names=("AREAL_TEST_LEGACY",),
            allow_empty=True,
        )
        == ""
    )


def test_get_bool_env_var_preserves_defaults_and_supports_opt_in_values(monkeypatch):
    environ = _load_environ(monkeypatch)
    monkeypatch.setenv("AREAL_TEST_BOOL", "yes")

    assert environ.get_bool_env_var("AREAL_TEST_BOOL") is False
    assert (
        environ.get_bool_env_var(
            "AREAL_TEST_BOOL",
            truthy_values=("true", "1", "yes", "on"),
            falsy_values=("false", "0", "no", "off"),
        )
        is True
    )


def test_get_bool_env_var_can_strip_legacy_dte_values(monkeypatch):
    environ = _load_environ(monkeypatch)
    monkeypatch.setenv("AREAL_TEST_BOOL", " on ")

    assert (
        environ.get_bool_env_var(
            "AREAL_TEST_BOOL",
            truthy_values=("true", "1", "yes", "on"),
            falsy_values=("false", "0", "no", "off"),
            strip_value=True,
        )
        is True
    )


def test_numeric_env_helpers_parse_supported_values(monkeypatch):
    environ = _load_environ(monkeypatch)
    monkeypatch.setenv("AREAL_TEST_FLOAT", "1.25")
    monkeypatch.setenv("AREAL_TEST_INT", "7")

    assert environ.get_float_env_var("AREAL_TEST_FLOAT", 0.0) == 1.25
    assert environ.get_int_env_var("AREAL_TEST_INT", 0) == 7


def test_numeric_env_helpers_use_defaults_for_invalid_values(monkeypatch):
    environ = _load_environ(monkeypatch)
    monkeypatch.setenv("AREAL_TEST_FLOAT", "many")
    monkeypatch.setenv("AREAL_TEST_INT", "several")

    assert environ.get_float_env_var("AREAL_TEST_FLOAT", 2.5) == 2.5
    assert environ.get_int_env_var("AREAL_TEST_INT", 3) == 3


def test_registry_names_and_metadata(monkeypatch):
    registry = _load_environ(monkeypatch).envs
    fields = registry.all_vars()
    names = [field.name for field in fields]
    aliases = [alias for field in fields for alias in field.fallback_names]
    assert len(fields) == 60
    assert len(aliases) == 10
    assert len(set(names + aliases)) == len(names + aliases)
    assert all(name.startswith(("AREAL_", "AWEX_", "DTE_")) for name in names)
    assert (
        tuple(item for group in registry.by_category().values() for item in group)
        == fields
    )
    for field in fields:
        assert getattr(registry, field.name) is field
        assert field.category and field.description and field.description_zh
        assert not callable(field.default) or field.default_display


def test_registry_aliases_blank_values_and_precedence(monkeypatch):
    registry = _load_environ(monkeypatch).envs
    flag = registry.DTE_DELTA_TRANSFER
    source = {flag.name: "  ", "AWEX_DELTA_TRANSFER": " On "}
    assert flag.is_set(environ=source) and flag.get(environ=source) is True
    source[flag.name] = " no "
    assert flag.get(environ=source) is False
    assert not flag.is_set(environ={flag.name: " "})
    suffixes = registry.DTE_DELTA_INVERSION_DENSE_PARAM_SUFFIXES
    source = {suffixes.name: "", suffixes.fallback_names[0]: "legacy"}
    assert suffixes.is_set(environ=source) and suffixes.get(environ=source) == ""


def test_registry_mapping_and_dynamic_defaults(monkeypatch):
    registry = _load_environ(monkeypatch).envs
    drop = registry.AREAL_SGLANG_DROP_LD_PRELOAD
    monkeypatch.setenv(drop.name, "0")
    assert drop.get(True, environ={}) is True
    assert drop.get(environ={drop.name: " Y "}) is True
    assert drop.get(True, environ={drop.name: ""}) is False
    timeout = registry.AWEX_COLOCATE_TIMEOUT_S
    assert timeout.get(3.5, environ={timeout.name: "bad"}) == 3.5
    assert timeout.get(environ={timeout.name: "1.25"}) == 1.25
    ranks = registry.AREAL_PERF_TRACER_RANKS
    assert ranks.matches(7, environ={})
    assert ranks.matches(3, environ={ranks.name: "0,2-4"})
    assert not ranks.matches(1, environ={ranks.name: "0,2-4"})


def test_registry_strict_parsing_and_literal_flags(monkeypatch):
    registry = _load_environ(monkeypatch).envs
    align = registry.AREAL_VLM_ALIGN_SGLANG
    assert align.get(environ={align.name: " N "}) is False
    with pytest.raises(
        ValueError,
        match="^Invalid AREAL_VLM_ALIGN_SGLANG boolean value; use true or false$",
    ):
        align.get(environ={align.name: "on"})
    block = registry.AREAL_FLEX_ATTENTION_BLOCK_SIZE
    assert block.get(environ={block.name: " 64 "}) == 64
    with pytest.raises(ValueError):
        block.get(environ={block.name: ""})
    window = registry.DTE_INVERSION_ALLREDUCE_WINDOW_MB
    with pytest.raises(ValueError):
        window.get(environ={window.fallback_names[0]: "bad"})
    admin = registry.AREAL_ALLOW_DEFAULT_ADMIN_KEY
    assert admin.get(environ={admin.name: " 1 "}) != "1"


def test_override_restores_missing_and_empty_values_on_error(monkeypatch):
    field = _load_environ(monkeypatch).envs.AREAL_IS_IN_CI
    monkeypatch.delenv(field.name, raising=False)
    with field.override(True):
        assert field.get() is True
        with field.override(None):
            assert not field.is_set()
        assert field.get() is True
    assert not field.is_set()
    monkeypatch.setenv(field.name, "")
    with pytest.raises(RuntimeError), field.override(False):
        raise RuntimeError
    assert field.is_set()
    assert os.environ[field.name] == ""


def test_env_var_forbids_direct_truth_or_length_checks(monkeypatch):
    flag = _load_environ(monkeypatch).envs.DTE_DELTA_TRANSFER
    with pytest.raises(
        TypeError,
        match=r"Use `envs\.DTE_DELTA_TRANSFER\.get\(\)` instead of `envs\.DTE_DELTA_TRANSFER`",
    ):
        bool(flag)
    with pytest.raises(
        TypeError,
        match=r"Use `envs\.DTE_DELTA_TRANSFER\.get\(\)` instead of `len\(envs\.DTE_DELTA_TRANSFER\)`",
    ):
        len(flag)


def test_weftmoe_worker_flags_require_explicit_opt_in(monkeypatch):
    env = _load_environ(monkeypatch)
    monkeypatch.setenv("AREAL_USE_WEFTMOE", "1")
    assert env.weftmoe_enabled()
    for flags in ({}, {"AREAL_USE_WEFTMOE": "true"}, {"AREAL_USE_WEFTMOE": "0"}):
        assert not env.weftmoe_enabled(flags)
        assert not env.weftmoe_fp8_enabled({**flags, "WEFTMOE_FP8": "1"})
    assert not env.weftmoe_fp8_enabled({"AREAL_USE_WEFTMOE": "1"})
    assert env.weftmoe_fp8_enabled({"AREAL_USE_WEFTMOE": "1", "WEFTMOE_FP8": "1"})


def test_weftmoe_reads_current_process_environment(monkeypatch):
    monkeypatch.delenv("AREAL_USE_WEFTMOE", raising=False)
    env = _load_environ(monkeypatch)
    monkeypatch.setattr(
        os, "environ", {**os.environ, "AREAL_USE_WEFTMOE": "1", "WEFTMOE_FP8": "1"}
    )
    assert env.weftmoe_enabled()
    assert env.weftmoe_fp8_enabled()
    assert not env.weftmoe_enabled({})
    assert not env.weftmoe_fp8_enabled({"AREAL_USE_WEFTMOE": "1"})
