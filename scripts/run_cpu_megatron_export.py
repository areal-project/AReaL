# SPDX-License-Identifier: Apache-2.0
"""Run the four HF export regressions without the Ascend training stack."""

import sys
from importlib import import_module
from types import ModuleType
from unittest.mock import patch

import pytest
import torch

from areal.infra.platforms import current_platform
from areal.utils import torch_npu_compat

TEST_FILE = "tests/test_megatron_critic_hf_export.py"
REQUIRED = {
    "test_critic_hf_export[True-False]",
    "test_critic_hf_export[False-False]",
    "test_critic_hf_export[True-True]",
    "test_actor_hf_export_keeps_lm_head",
}


class ExportResults:
    def __init__(self):
        self.passed = set()
        self.skipped = set()

    def pytest_runtest_logreport(self, report):
        if report.skipped:
            self.skipped.add(report.nodeid)
        elif report.when == "call" and report.passed:
            self.passed.add(report.nodeid.split("::")[-1])


def main():
    if current_platform.device_type != "cpu":
        raise RuntimeError("HF export regression tests require a CPU runner")
    torch.set_default_device("cpu")

    # The engine imports these training-only patches before defining its class.
    # Keep Megatron Core, Qwen2Bridge and the shard writer real.
    prefix = "areal.engine.megatron_utils."
    triton = ModuleType(prefix + "triton_l2norm_patch")
    args = ModuleType(prefix + "mindspeed_args_patch")
    args.ensure_mindspeed_args_sanitized = lambda: None
    # MCore must detect the absence of TE before mbridge installs its TE shim.
    # Fail here with the import traceback instead of a pytest importorskip.
    import_module("megatron.core")
    import_module("areal.utils.mbridge_compat")
    import_module("mbridge")

    results = ExportResults()
    with (
        patch.dict(sys.modules, {triton.__name__: triton, args.__name__: args}),
        patch.object(torch_npu_compat, "import_mindspeed_adaptor", return_value=None),
    ):
        status = pytest.main(
            ["-v", "-rs", "-p", "scripts.ci_test_report", TEST_FILE], plugins=[results]
        )
    if status:
        return status
    missing = REQUIRED - results.passed
    if missing or results.skipped:
        raise RuntimeError(
            f"HF export cases missing passes: {sorted(missing)}, "
            f"skipped: {sorted(results.skipped)}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
