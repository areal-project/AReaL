# SPDX-License-Identifier: Apache-2.0

"""Utilities for torch_memory_saver (TMS) configuration and setup.

This module handles the environment variable setup required for TMS to work
properly with LD_PRELOAD hooks.
"""

import os
from contextlib import nullcontext

try:
    from torch_memory_saver import torch_memory_saver
except ImportError:

    class MockTorchMemorySaver:
        def disable(self):
            return nullcontext()

        def pause(self):
            pass

        def resume(self):
            pass

    torch_memory_saver = MockTorchMemorySaver()


# TMS switches that do not depend on the environment the worker runs in.
TMS_INIT_ENV_VARS = {
    "TMS_INIT_ENABLE": "1",
    "TMS_INIT_ENABLE_CPU_BACKUP": "1",
}


# Prints what get_tms_preload_path() returns, for a shell inside a container.
# It skips areal's own imports, which take much longer.
TMS_PRELOAD_PATH_SCRIPT = (
    "from torch_memory_saver.utils import get_binary_path_from_package as get; "
    "print(get('torch_memory_saver_hook_mode_preload'))"
)


def get_tms_preload_path() -> str:
    """Get the path of the TMS LD_PRELOAD hook built for the installed torch.

    Call this in the environment the worker will run in. A role can use a
    container image with another CUDA major than the driver.
    """
    from torch_memory_saver.utils import get_binary_path_from_package

    # Let TMS pick the hook. CUDA wheels ship one build per CUDA major (`_cu12`,
    # `_cu13`), and the unsuffixed file in them is the CUDA 12 build, so
    # hard-coding it breaks CUDA 13 images.
    return str(get_binary_path_from_package("torch_memory_saver_hook_mode_preload"))


def get_tms_env_vars() -> dict[str, str]:
    """Get environment variables for torch_memory_saver (TMS)."""
    return {"LD_PRELOAD": get_tms_preload_path(), **TMS_INIT_ENV_VARS}


def is_tms_enabled() -> bool:
    return os.environ.get("TMS_INIT_ENABLE", "0") == "1"
