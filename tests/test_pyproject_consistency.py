# SPDX-License-Identifier: Apache-2.0

import runpy
from copy import deepcopy
from pathlib import Path

import pytest

# This metadata checker does not need AReaL's optional training dependencies.
_Checker = runpy.run_path(
    str(Path(__file__).parents[1] / "areal/tools/check_pyproject_consistency.py")
)["_Checker"]


def test_scoped_overrides_allow_backend_differences_but_check_shared_packages():
    shared = {
        "package": {"name": "litellm", "version": "1.83.7"},
        "dependencies": ["tokenizers>=0.22.2,<0.24"],
    }
    backend = {
        "package": {"name": "sglang"},
        "dependencies": ["transformers<=5.16.1"],
    }
    checker = _Checker("sglang", "vllm")
    checker.check_override_deps([shared, backend], [deepcopy(shared)])
    assert not checker.errors

    changed = deepcopy(shared)
    changed["dependencies"] = ["tokenizers==0.22.2"]
    checker.check_override_deps([shared], [changed])
    assert checker.errors


def test_scoped_override_version_scope_must_match():
    override = {
        "package": {"name": "litellm", "version": "1.83.7"},
        "dependencies": ["tokenizers>=0.22.2,<0.24"],
    }
    changed = deepcopy(override)
    changed["package"]["version"] = "1.83.14"
    checker = _Checker("sglang", "vllm")
    checker.check_override_deps([override], [changed])
    assert checker.errors


def test_default_transformers_can_differ_but_qwen_group_must_match():
    a = {
        "dependency-groups": {
            "transformers-default": ["transformers==5.3.0"],
            "qwen-flash-next": ["transformers==5.16.1"],
        }
    }
    b = deepcopy(a)
    b["dependency-groups"]["transformers-default"] = ["transformers==5.7.0"]
    assert _Checker("sglang", "vllm").run(a, b) == 0

    b["dependency-groups"]["qwen-flash-next"] = ["transformers==5.3.0"]
    assert _Checker("sglang", "vllm").run(a, b) == 1


def test_backend_optional_deps_and_prerelease_can_differ_but_shared_deps_match():
    a = {
        "project": {
            "optional-dependencies": {
                "kernels": ["kernels>=0.14.1,<0.15"],
                "tms": ["torch_memory_saver>=0.0.9.post1"],
                "cuda-train": ["areal[kernels]", "shared-package==1"],
            }
        },
        "tool": {"uv": {"prerelease": "allow"}},
    }
    # Backend-specific optional deps and the prerelease policy may differ.
    b = deepcopy(a)
    b["project"]["optional-dependencies"]["kernels"] = ["kernels==0.12.2"]
    b["project"]["optional-dependencies"]["tms"] = ["torch_memory_saver==0.0.9"]
    del b["tool"]["uv"]["prerelease"]
    assert _Checker("sglang", "vllm").run(a, b) == 0

    # A shared, non-escapable dependency must still match.
    b["project"]["optional-dependencies"]["cuda-train"] = [
        "areal[kernels]",
        "shared-package==2",
    ]
    assert _Checker("sglang", "vllm").run(a, b) == 1


def _torch_uv(cuda: str) -> dict:
    index = f"pytorch-{cuda}"
    return {
        "tool": {
            "uv": {
                "index": [
                    {
                        "name": index,
                        "url": f"https://download.pytorch.org/whl/{cuda}",
                        "explicit": True,
                    }
                ],
                "sources": {
                    pkg: [{"index": index, "extra": "cuda"}]
                    for pkg in ("torch", "torchaudio", "torchvision")
                },
            }
        }
    }


def test_torch_index_can_differ_between_backends():
    assert _Checker("sglang", "vllm").run(_torch_uv("cu129"), _torch_uv("cu130")) == 0


def test_escapable_only_index_can_differ_regardless_of_name():
    # The exemption depends on which packages use the index, not on its name.
    a, b = _torch_uv("cu129"), _torch_uv("cu130")
    for cfg, cuda in ((a, "cu129"), (b, "cu130")):
        uv = cfg["tool"]["uv"]
        name = f"flashinfer-{cuda}"
        uv["index"].append(
            {"name": name, "url": f"https://example.invalid/{cuda}", "explicit": True}
        )
        uv["sources"]["flashinfer-python"] = [{"index": name}]
    assert _Checker("sglang", "vllm").run(a, b) == 0


def test_shared_index_mismatch_is_reported_once():
    a, b = _torch_uv("cu129"), _torch_uv("cu129")
    b["tool"]["uv"]["index"].append({"name": "extra", "url": "https://example.invalid"})
    checker = _Checker("sglang", "vllm")
    assert checker.run(a, b) == 1
    assert len([e for e in checker.errors if "tool.uv.index" in e]) == 1


def test_shared_index_must_match_even_when_torch_uses_it():
    a, b = _torch_uv("cu129"), _torch_uv("cu130")
    # A non-escapable package on the torch index makes that index shared.
    a["tool"]["uv"]["sources"]["triton"] = [{"index": "pytorch-cu129"}]
    b["tool"]["uv"]["sources"]["triton"] = [{"index": "pytorch-cu130"}]
    assert _Checker("sglang", "vllm").run(a, b) == 1


def test_non_torch_index_must_match():
    a, b = _torch_uv("cu129"), _torch_uv("cu129")
    b["tool"]["uv"]["index"].append({"name": "extra", "url": "https://example.invalid"})
    assert _Checker("sglang", "vllm").run(a, b) == 1


@pytest.mark.parametrize("explicit", [None, False])
def test_non_explicit_torch_only_index_must_match(explicit):
    # uv searches a non-explicit index for every package, so a backend-specific
    # divergence there is not safe even if only escapable packages pin it.
    a, b = _torch_uv("cu129"), _torch_uv("cu130")
    for cfg in (a, b):
        entry = cfg["tool"]["uv"]["index"][0]
        if explicit is None:
            del entry["explicit"]
        else:
            entry["explicit"] = explicit
    assert _Checker("sglang", "vllm").run(a, b) == 1
