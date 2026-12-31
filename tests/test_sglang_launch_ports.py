# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from areal.engine import sglang_remote


@pytest.fixture(autouse=True)
def _cuda_device_namespace(monkeypatch):
    monkeypatch.setattr(
        sglang_remote,
        "current_platform",
        SimpleNamespace(device_control_env_var="CUDA_VISIBLE_DEVICES"),
    )


@pytest.mark.parametrize(
    "communication_args",
    [
        {},
        {"nccl_port": None},
        {"nccl_port": 19001},
        {"dist_init_addr": "localhost:19002"},
    ],
)
def test_launch_server_allocates_only_unspecified_communication_port(
    monkeypatch, communication_args
):
    build_cmd = MagicMock(return_value=["sglang-server"])
    monkeypatch.setattr(sglang_remote.SGLangConfig, "build_cmd_from_args", build_cmd)
    monkeypatch.setattr(sglang_remote.subprocess, "Popen", MagicMock())
    choose_port = MagicMock(return_value=[19003])
    monkeypatch.setattr(sglang_remote, "find_free_ports", choose_port)
    args = {"port": 19000, **communication_args}

    sglang_remote.SGLangBackend().launch_server(args)

    launched_args = build_cmd.call_args.args[0]
    if communication_args.get("nccl_port") or communication_args.get("dist_init_addr"):
        choose_port.assert_not_called()
        for key, value in communication_args.items():
            assert launched_args[key] == value
    else:
        choose_port.assert_called_once_with(1, exclude_ports={19000})
        assert launched_args["nccl_port"] == 19003
    assert launched_args["port"] == 19000


@pytest.mark.parametrize("nnodes", [1, 8])
def test_colocated_launch_registers_unique_ranks_with_reordered_workers(
    monkeypatch, nnodes
):
    """Slurm placement overrides stale controller offsets for every TP rank."""
    from areal.engine.awex.plugins.sglang_plugin import _resolve_transfer_rank

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
    for name in ("AREAL_SGLANG_BASE_GPU_ID", "AWEX_TRANSFER_RANK", "RANK"):
        monkeypatch.delenv(name, raising=False)
    commands = []
    children = []
    monkeypatch.setattr(
        sglang_remote.SGLangConfig,
        "build_cmd_from_args",
        lambda args: commands.append(args.copy()) or ["sglang-server"],
    )
    monkeypatch.setattr(
        sglang_remote.subprocess,
        "Popen",
        lambda *args, **kwargs: children.append(kwargs["env"]) or MagicMock(),
    )
    ranks = []
    for node in range(nnodes):
        for local_id in range(2):
            monkeypatch.setenv("SLURM_LOCALID", str(local_id))
            sglang_remote.SGLangBackend().launch_server(
                {
                    "port": 19000,
                    "nccl_port": 19001,
                    "base_gpu_id": (1 - local_id) * 4,
                    "_awex_gpus_per_server": 4,
                }
            )
            base = commands[-1]["base_gpu_id"]
            monkeypatch.setenv(
                "AWEX_TRANSFER_RANK_BASE", children[-1]["AWEX_TRANSFER_RANK_BASE"]
            )
            ranks.extend(
                _resolve_transfer_rank(
                    infer_world_size=8 * nnodes,
                    gpu_id=base + tp_rank,
                    node_id=node,
                    nnodes=nnodes,
                    instance_world_size=4,
                    server_base_gpu_id=base,
                )
                for tp_rank in range(4)
            )

    assert ranks == list(range(8 * nnodes))


@pytest.mark.parametrize("nnodes", [1, 8])
@pytest.mark.parametrize("explicit_base", [None, "0"])
def test_colocated_isolated_replicas_keep_unique_transfer_ranks(
    monkeypatch, nnodes, explicit_base
):
    """Logical GPU zero must preserve each isolated replica's dense offset."""
    from areal.engine.awex.plugins.sglang_plugin import _resolve_transfer_rank

    for name in ("AWEX_TRANSFER_RANK", "RANK", "AREAL_SGLANG_BASE_GPU_ID"):
        monkeypatch.delenv(name, raising=False)
    if explicit_base is not None:
        monkeypatch.setenv("AREAL_SGLANG_BASE_GPU_ID", explicit_base)
    build_cmd = MagicMock(return_value=["sglang-server"])
    launch = MagicMock()
    monkeypatch.setattr(sglang_remote.SGLangConfig, "build_cmd_from_args", build_cmd)
    monkeypatch.setattr(sglang_remote.subprocess, "Popen", launch)
    ranks = []

    for node in range(nnodes):
        for replica in range(2):
            transfer_base = replica * 4
            monkeypatch.setenv(
                "CUDA_VISIBLE_DEVICES",
                ",".join(str(transfer_base + rank) for rank in range(4)),
            )
            monkeypatch.setenv("SLURM_LOCALID", str(1 - replica))
            sglang_remote.SGLangBackend().launch_server(
                {
                    "port": 19000,
                    "nccl_port": 19001,
                    "base_gpu_id": transfer_base,
                    "_awex_gpus_per_server": 4,
                }
            )
            assert build_cmd.call_args.args[0]["base_gpu_id"] == 0
            child_env = launch.call_args.kwargs["env"]
            assert child_env["AWEX_TRANSFER_RANK_BASE"] == str(transfer_base)
            monkeypatch.setenv(
                "AWEX_TRANSFER_RANK_BASE", child_env["AWEX_TRANSFER_RANK_BASE"]
            )
            ranks.extend(
                _resolve_transfer_rank(
                    infer_world_size=8 * nnodes,
                    gpu_id=tp_rank,
                    node_id=node,
                    nnodes=nnodes,
                    instance_world_size=4,
                    server_base_gpu_id=0,
                )
                for tp_rank in range(4)
            )

    assert ranks == list(range(8 * nnodes))


@pytest.mark.parametrize("visible_devices", ["2,5", "0,1,2,3,4,5,6,7"])
def test_colocated_launch_preserves_explicit_dense_transfer_base(
    monkeypatch, visible_devices
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible_devices)
    monkeypatch.setenv("SLURM_LOCALID", "1")
    monkeypatch.delenv("AREAL_SGLANG_BASE_GPU_ID", raising=False)
    build_cmd = MagicMock(return_value=["sglang-server"])
    launch = MagicMock()
    monkeypatch.setattr(sglang_remote.SGLangConfig, "build_cmd_from_args", build_cmd)
    monkeypatch.setattr(sglang_remote.subprocess, "Popen", launch)

    sglang_remote.SGLangBackend().launch_server(
        {
            "port": 19000,
            "nccl_port": 19001,
            "base_gpu_id": 0,
            "_awex_gpus_per_server": 2,
            "_awex_transfer_rank_base": 4,
        }
    )

    assert launch.call_args.kwargs["env"]["AWEX_TRANSFER_RANK_BASE"] == "4"
    assert "_awex_transfer_rank_base" not in build_cmd.call_args.args[0]


@pytest.mark.parametrize("top_k", [None, 30])
@pytest.mark.parametrize("retained_versions", [2, 17])
def test_launch_server_omits_legacy_mask_retention_from_final_command(
    monkeypatch, top_k, retained_versions
):
    """Serialize real configs, including legacy values, through the final argv."""
    config = sglang_remote.SGLangConfig(
        model_path="test-model",
        _sampling_mask_top_k=top_k,
        _sampling_mask_receivers=1,
        _sampling_mask_retained_versions=retained_versions,
    )
    args = sglang_remote.SGLangConfig.build_args(
        config, tp_size=1, base_gpu_id=0, port=19000
    )
    args["nccl_port"] = 19001
    child = MagicMock()
    monkeypatch.setattr(sglang_remote.subprocess, "Popen", child)

    sglang_remote.SGLangBackend().launch_server(args)

    command = child.call_args.args[0]
    assert "--model-path" in command
    assert "test-model" in command
    assert not any("sampling-mask-retained-versions" in arg for arg in command)
    if top_k is not None:
        assert "--skip-server-warmup" in command
        assert child.call_args.kwargs["env"]["AREAL_SAMPLING_MASK_TOP_K"] == str(top_k)


@pytest.mark.parametrize("installed", ["0.5.10.post1", "0.5.19", "0.5.20"])
def test_masked_dspark_launch_selects_native_worker(monkeypatch, installed):
    from areal.engine import sglang_sampling_mask_plugin as plugin

    monkeypatch.setattr(plugin, "version", lambda name: installed)
    launch = MagicMock()
    monkeypatch.setattr(sglang_remote.subprocess, "Popen", launch)
    args = dict(
        port=19000,
        nccl_port=19001,
        _sampling_mask_top_k=50,
        speculative_algorithm="DSPARK",
        dp_size=2,
        enable_dp_attention=True,
        cuda_graph_bs=[1, 2],
        mamba_scheduler_strategy="extra_buffer",
        torchao_config="",
    )
    backend = sglang_remote.SGLangBackend()
    if installed != "0.5.20":
        with pytest.raises(ValueError, match="requires SGLang 0.5.20"):
            backend.launch_server(args)
        launch.assert_not_called()
        return
    backend.launch_server(args)
    cmd = launch.call_args.args[0]
    assert "sglang.launch_server" in cmd
    assert cmd[cmd.index("--speculative-algorithm") + 1] == plugin.JOINT_DSPARK
    assert "--enable-dp-lm-head" in cmd
    assert "--cuda-graph-bs-decode" in cmd
    assert "--mamba-radix-cache-strategy" in cmd
    assert "--torchao-config" not in cmd
    assert (
        launch.call_args.kwargs["env"]["SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"]
        == "0"
    )


@pytest.mark.parametrize(
    ("algorithm", "top_k", "memory_saver", "configured_backup", "expected"),
    [
        ("DSPARK", None, True, False, True),
        ("DSPARK", 50, True, False, True),
        ("DSPARK", 50, False, False, False),
        (None, None, True, False, False),
        ("EAGLE", None, True, True, True),
    ],
)
def test_draft_backup_in_server_command(
    monkeypatch, algorithm, top_k, memory_saver, configured_backup, expected
):
    from areal.engine import sglang_sampling_mask_plugin as plugin

    monkeypatch.setattr(plugin, "version", lambda name: "0.5.20")
    launch = MagicMock()
    monkeypatch.setattr(sglang_remote.subprocess, "Popen", launch)
    sglang_remote.SGLangBackend().launch_server(
        dict(
            nccl_port=19001,
            speculative_algorithm=algorithm,
            _sampling_mask_top_k=top_k,
            enable_memory_saver=memory_saver,
            enable_draft_weights_cpu_backup=configured_backup,
        )
    )
    assert ("--enable-draft-weights-cpu-backup" in launch.call_args.args[0]) == expected
