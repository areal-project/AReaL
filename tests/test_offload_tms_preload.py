# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from areal.utils.offload import get_tms_env_vars


def test_get_tms_env_vars_with_cuda_major_build_preloads_it():
    """Test that the TMS hook built for torch's CUDA major is preloaded when it ships."""
    torch = pytest.importorskip("torch")
    tms = pytest.importorskip("torch_memory_saver")
    if not torch.version.cuda:
        pytest.skip("not a CUDA build of torch")

    major = torch.version.cuda.split(".")[0]
    site_packages = Path(tms.__file__).resolve().parent.parent
    builds = sorted(
        site_packages.glob(f"torch_memory_saver_hook_mode_preload_cu{major}.*.so")
    )
    if not builds:
        pytest.skip(f"torch_memory_saver ships no CUDA {major} specific hook build")

    preload = Path(get_tms_env_vars()["LD_PRELOAD"]).resolve()
    assert preload == builds[0].resolve()
