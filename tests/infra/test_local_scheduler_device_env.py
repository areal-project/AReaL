# SPDX-License-Identifier: Apache-2.0
"""Device visibility that LocalScheduler gives each worker.

Process launch, port allocation, host lookup, worker configuration and process
cleanup are all mocked, so these tests need no GPU and start no process.
"""

from unittest.mock import Mock, patch

import pytest

from areal.api import Job
from areal.api.cli_args import SchedulingSpec
from areal.infra.platforms.cuda import CudaPlatform
from areal.infra.platforms.xpu import XpuPlatform
from areal.infra.scheduler.local import LocalScheduler


def _launch_worker_commands(
    tmp_path, platform, node_gpu_devices, replicas, gpus_per_worker
):
    """Create workers with ``platform`` and return each worker's launch command."""
    fileroot = tmp_path / "fileroot"
    fileroot.mkdir()
    name_resolve_root = tmp_path / "name_resolve"
    name_resolve_root.mkdir()

    procs = [Mock(pid=100000 + i) for i in range(replicas)]
    for proc in procs:
        proc.poll.return_value = None
    ports = [[8000 + 2 * i, 8001 + 2 * i] for i in range(replicas)]

    with (
        patch("areal.infra.scheduler.local.current_platform", platform),
        patch("areal.infra.scheduler.local.gethostip", return_value="127.0.0.1"),
        patch("areal.infra.scheduler.local.find_free_ports", side_effect=ports),
        patch(
            "areal.infra.scheduler.local.subprocess.Popen", side_effect=procs
        ) as popen,
        patch("areal.infra.scheduler.local.kill_process_tree") as kill,
    ):
        scheduler = LocalScheduler(
            gpu_devices=node_gpu_devices,
            log_dir=str(tmp_path),
            experiment_name="test_exp",
            trial_name="test_trial",
            fileroot=str(fileroot),
            nfs_record_root=str(name_resolve_root),
        )
        job = Job(
            replicas=replicas,
            role="devtest",
            tasks=[
                SchedulingSpec(
                    cpu=1,
                    mem=1024,
                    gpu=gpus_per_worker,
                    port_count=2,
                    cmd="python -m areal.infra.rpc.rpc_server",
                )
            ],
        )
        with patch.object(scheduler, "_configure_worker", return_value=None):
            scheduler.create_workers(job)
        scheduler.delete_workers(None)

    assert kill.call_count == replicas
    return [popen_call.args[0] for popen_call in popen.call_args_list]


@pytest.mark.parametrize(
    ("node_gpu_devices", "replicas", "gpus_per_worker", "expected_offsets"),
    [
        ([0, 1], 2, 1, [0, 1]),
        ([0, 1, 2, 3], 2, 2, [0, 2]),
    ],
)
def test_xpu_workers_see_every_node_device(
    tmp_path, node_gpu_devices, replicas, gpus_per_worker, expected_offsets
):
    """Test that XPU workers share the node mask and differ only by offset."""
    cmds = _launch_worker_commands(
        tmp_path, XpuPlatform, node_gpu_devices, replicas, gpus_per_worker
    )

    node_mask = ",".join(map(str, node_gpu_devices))
    assert len(cmds) == replicas
    for cmd, offset in zip(cmds, expected_offsets):
        assert f"ZE_AFFINITY_MASK={node_mask} " in cmd
        assert f"AREAL_XPU_DEVICE_OFFSET={offset} " in cmd


@pytest.mark.parametrize(
    ("node_gpu_devices", "replicas", "gpus_per_worker", "expected_masks"),
    [
        ([0, 1], 2, 1, ["0", "1"]),
        ([0, 1, 2, 3], 2, 2, ["0,1", "2,3"]),
    ],
)
def test_cuda_workers_see_only_their_devices(
    tmp_path, node_gpu_devices, replicas, gpus_per_worker, expected_masks
):
    """Test that CUDA workers still get only their own devices and no offset."""
    cmds = _launch_worker_commands(
        tmp_path, CudaPlatform, node_gpu_devices, replicas, gpus_per_worker
    )

    assert len(cmds) == replicas
    for cmd, mask in zip(cmds, expected_masks):
        assert f"CUDA_VISIBLE_DEVICES={mask} " in cmd
        assert "AREAL_XPU_DEVICE_OFFSET" not in cmd
