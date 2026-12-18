# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys

import pytest

from areal.api.cli_args import MegatronEngineConfig


def test_checkpoint_writer_config():
    assert MegatronEngineConfig().checkpoint_writer == "mcore"
    MegatronEngineConfig(checkpoint_writer="streaming")
    with pytest.raises(ValueError, match="checkpoint_writer"):
        MegatronEngineConfig(checkpoint_writer="invalid")
    with pytest.raises(ValueError, match="async_save"):
        MegatronEngineConfig(checkpoint_writer="streaming", async_save=True)


@pytest.mark.slow
def test_streaming_checkpoint_round_trip(tmp_path):
    pytest.importorskip("megatron.core.dist_checkpointing.strategies.torch")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            "--module",
            "tests.torchrun.run_megatron_streaming_checkpoint",
            str(tmp_path),
        ],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"},
        check=True,
        timeout=240,
    )
