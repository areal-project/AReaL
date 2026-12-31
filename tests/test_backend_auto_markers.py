# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

_CONFTEST_SRC = (Path(__file__).resolve().parent / "conftest.py").read_text()

_INI = """
[pytest]
markers =
    slow: slow test
    ci: must-run in CI
    sglang: SGLang backend test
    vllm: vLLM backend test
"""


def _setup_suite(pytester: pytest.Pytester) -> None:
    pytester.makeini(_INI)
    pytester.makeconftest(_CONFTEST_SRC)
    pytester.makepyfile(
        test_sglang_patch="""
import pytest

def test_sglang_plain():
    pass

@pytest.mark.slow
def test_sglang_slow_only():
    pass

@pytest.mark.slow
@pytest.mark.ci
def test_sglang_slow_ci():
    pass
""",
        test_vllm_mixed="""
import pytest

def test_vllm_plain():
    pass

@pytest.mark.sglang
def test_sglang_override_in_vllm_file():
    pass

@pytest.mark.parametrize(
    "case",
    [
        pytest.param("vllm_case"),
        pytest.param("sglang_case", marks=pytest.mark.sglang),
    ],
)
def test_param_override_in_vllm_file(case):
    pass

@pytest.mark.slow
@pytest.mark.ci
def test_vllm_slow_ci():
    pass
""",
        test_sglang_explicit_vllm_module="""
import pytest

pytestmark = pytest.mark.vllm

def test_module_override():
    pass
""",
        test_sglang_vllm_both="""
def test_both_backends():
    pass
""",
        test_neutral="""
def test_backend_agnostic():
    pass
""",
    )
    nested = pytester.path / "v2" / "inference_service"
    nested.mkdir(parents=True)
    (nested / "test_sglang_nested.py").write_text("def test_nested_sglang(): pass\n")
    (nested / "test_vllm_nested.py").write_text("def test_nested_vllm(): pass\n")


def _collected_nodeids(pytester: pytest.Pytester, markexpr: str) -> set[str]:
    result = pytester.runpytest_inprocess("--collect-only", "-q", "-m", markexpr)
    result.assert_outcomes()
    assert result.ret == pytest.ExitCode.OK
    return {line for line in result.outlines if "::" in line}


def test_auto_backend_markers_exclude_sglang_for_vllm_ci(
    pytester: pytest.Pytester,
) -> None:
    _setup_suite(pytester)

    selected = _collected_nodeids(pytester, "(not slow or ci) and not sglang")

    assert selected == {
        "test_vllm_mixed.py::test_vllm_plain",
        "test_vllm_mixed.py::test_param_override_in_vllm_file[vllm_case]",
        "test_vllm_mixed.py::test_vllm_slow_ci",
        "test_sglang_explicit_vllm_module.py::test_module_override",
        "v2/inference_service/test_vllm_nested.py::test_nested_vllm",
        "test_sglang_vllm_both.py::test_both_backends",
        "test_neutral.py::test_backend_agnostic",
    }


def test_auto_backend_markers_exclude_vllm_for_sglang_ci(
    pytester: pytest.Pytester,
) -> None:
    _setup_suite(pytester)

    selected = _collected_nodeids(pytester, "(not slow or ci) and not vllm")

    assert selected == {
        "test_sglang_patch.py::test_sglang_plain",
        "test_sglang_patch.py::test_sglang_slow_ci",
        "v2/inference_service/test_sglang_nested.py::test_nested_sglang",
        "test_vllm_mixed.py::test_sglang_override_in_vllm_file",
        "test_vllm_mixed.py::test_param_override_in_vllm_file[sglang_case]",
        "test_sglang_vllm_both.py::test_both_backends",
        "test_neutral.py::test_backend_agnostic",
    }
