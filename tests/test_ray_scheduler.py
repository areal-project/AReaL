# SPDX-License-Identifier: Apache-2.0

import gc
import json
import shlex
import sys
import threading
import time

import psutil
import pytest
import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

import areal.infra.scheduler.ray as ray_scheduler
from areal.api import Job, Worker
from areal.api.cli_args import (
    NameResolveConfig,
    SchedulingSpec,
    SchedulingStrategy,
    SchedulingStrategyType,
)
from areal.infra.scheduler.exceptions import (
    WorkerCreationError,
    WorkerNotFoundError,
)
from areal.infra.scheduler.ray import RayScheduler, RayWorkerInfo


def _scheduler(tmp_path, n_gpus_per_node: int = 8) -> RayScheduler:
    scheduler = object.__new__(RayScheduler)
    scheduler._n_gpus_per_node = n_gpus_per_node
    scheduler.experiment_name = "test_ray_scheduler"
    scheduler.trial_name = "trial"
    scheduler.fileroot = str(tmp_path)
    scheduler.enable_tms_offload = False
    scheduler.ray_device_resource = "GPU"
    scheduler.device_control_env_var = "CUDA_VISIBLE_DEVICES"
    scheduler.name_resolve_config = NameResolveConfig(
        type="nfs",
        nfs_record_root=str(tmp_path / "name_resolve"),
        etcd3_addr="localhost:2379",
    )
    scheduler.startup_timeout = 30.0
    scheduler.health_check_interval = 0.1
    scheduler.exp_config = None
    scheduler._worker_watches = {}
    scheduler._worker_watches_lock = threading.Lock()
    scheduler._workers = {}
    scheduler._launchers = {}
    scheduler._placement_groups = {}
    scheduler._multi_node_rollout = None
    scheduler._colocated_roles = {}
    return scheduler


def _worker_info(worker_id: str, role: str = "actor") -> RayWorkerInfo:
    return RayWorkerInfo(
        worker=Worker(
            id=worker_id,
            ip="127.0.0.1",
            worker_ports=["10000"],
            engine_ports=[],
        ),
        role=role,
        task_index=int(worker_id.rsplit("/", 1)[1]),
        launchers=[],
        spec=SchedulingSpec(cpu=1, gpu=1, mem=1),
    )


def _sleep_cmd(seconds: int = 60) -> str:
    return f'{sys.executable} -c "import time; time.sleep({seconds})"'


@pytest.fixture(autouse=True)
def _disable_scheduler_destructor(monkeypatch):
    monkeypatch.setattr(RayScheduler, "__del__", lambda self: None)
    yield
    gc.collect()


@pytest.fixture(scope="module")
def local_ray_cluster():
    ray.shutdown()
    try:
        ray.init(
            address="local",
            num_cpus=16,
            num_gpus=8,
            include_dashboard=False,
            ignore_reinit_error=True,
        )
    except Exception as e:
        pytest.skip(f"Unable to start local Ray cluster: {e}")
    yield
    ray.shutdown()


def test_ray_scheduler_rejects_cpu_only_cluster(monkeypatch):
    """Test that RayScheduler fails clearly on CPU-only clusters."""
    monkeypatch.setattr(ray_scheduler.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(ray_scheduler, "ray_resource_type", lambda: "CPU")

    with pytest.raises(RuntimeError, match="does not support CPU-only clusters"):
        RayScheduler(experiment_name="test-exp", trial_name="test-trial")


def test_prepare_worker_specs_expands_single_spec(tmp_path):
    """Test that a single scheduling spec expands to all replicas."""
    scheduler = _scheduler(tmp_path)
    spec = SchedulingSpec(cpu=1, gpu=1, mem=1)

    schedulings = scheduler._prepare_worker_specs("actor", 2, [spec])

    assert len(schedulings) == 2
    assert all(s.gpu == spec.gpu for s in schedulings)
    assert spec.env_vars == {}


def test_empty_scheduling_spec_fails(tmp_path):
    """Test that job with no scheduling specs fails."""
    scheduler = _scheduler(tmp_path)

    with pytest.raises(ValueError, match="No scheduling specs"):
        scheduler.create_workers(Job(role="empty_spec", replicas=2, tasks=[]))


def test_mismatched_spec_count_fails(tmp_path):
    """Test that mismatched spec count fails."""
    scheduler = _scheduler(tmp_path)
    job = Job(
        role="mismatched",
        replicas=3,
        tasks=[
            SchedulingSpec(cpu=1, gpu=1, mem=1),
            SchedulingSpec(cpu=2, gpu=1, mem=2),
        ],
    )

    with pytest.raises(ValueError, match="must be 1 or match"):
        scheduler.create_workers(job)


def test_zero_replicas_fails(tmp_path):
    """Test that zero replicas fails."""
    scheduler = _scheduler(tmp_path)
    job = Job(role="zero_replicas", replicas=0, tasks=[SchedulingSpec()])

    with pytest.raises(WorkerCreationError, match="replicas must be greater than 0"):
        scheduler.create_workers(job)


def test_additional_bash_cmds_fails(tmp_path):
    """Test that Ray rejects Slurm-style additional bash commands."""
    scheduler = _scheduler(tmp_path)
    job = Job(
        role="bash_cmd",
        replicas=1,
        tasks=[SchedulingSpec(additional_bash_cmds=["echo should-not-run"])],
    )

    with pytest.raises(ValueError, match="additional_bash_cmds"):
        scheduler.create_workers(job)


def test_build_node_plan_large_training_keeps_contiguous_node_groups(tmp_path):
    """Test full-node training creates contiguous node-sized bundles."""
    scheduler = _scheduler(tmp_path, n_gpus_per_node=8)
    spec = SchedulingSpec(cpu=1, gpu=1, mem=1)

    bundles, plan, nodes_per_worker = scheduler._build_node_plan(replicas=32, spec=spec)

    assert nodes_per_worker == 1
    assert [int(bundle["GPU"]) for bundle in bundles] == [8, 8, 8, 8]
    assert [item["workers"] for item in plan] == [8, 8, 8, 8]


def test_build_node_plan_partial_single_node_role(tmp_path):
    """Test partial-node Ray allocation builds one partial bundle."""
    scheduler = _scheduler(tmp_path, n_gpus_per_node=8)
    spec = SchedulingSpec(cpu=2, gpu=1, mem=3)

    bundles, plan, nodes_per_worker = scheduler._build_node_plan(replicas=6, spec=spec)

    assert nodes_per_worker == 1
    assert len(bundles) == 1
    assert int(bundles[0]["GPU"]) == 6
    assert bundles[0]["CPU"] == 12
    assert plan == [
        {"bundle_index": 0, "node_rank": 0, "workers": 6, "gpus_on_node": 6}
    ]


def test_build_node_plan_multi_node_instance_uses_head_and_worker_nodes(tmp_path):
    """Test multi-node workers reserve all nodes but start only the head worker."""
    scheduler = _scheduler(tmp_path, n_gpus_per_node=8)
    spec = SchedulingSpec(cpu=16, gpu=16, mem=32)

    bundles, plan, nodes_per_worker = scheduler._build_node_plan(replicas=2, spec=spec)

    assert nodes_per_worker == 2
    assert [int(bundle["GPU"]) for bundle in bundles] == [8, 8, 8, 8]
    assert [
        (item["worker_idx"], item["node_rank"], item["workers"]) for item in plan
    ] == [
        (0, 0, 1),
        (0, 1, 0),
        (1, 0, 1),
        (1, 1, 0),
    ]


def test_build_node_plan_multi_node_requires_even_cpu_mem_split(tmp_path):
    """Test multi-node workers require CPU and memory to split across nodes."""
    scheduler = _scheduler(tmp_path, n_gpus_per_node=8)
    spec = SchedulingSpec(cpu=15, gpu=16, mem=32)

    with pytest.raises(ValueError, match="evenly split CPU and memory"):
        scheduler._build_node_plan(replicas=1, spec=spec)


def test_launcher_worker_spec_defaults_to_rpc_server_and_auto_port():
    """Test launcher worker command defaults to rpc_server with port zero."""
    launcher_cls = (
        ray_scheduler.RayWorkerProcessLauncher.__ray_metadata__.modified_class
    )
    launcher = object.__new__(launcher_cls)
    launcher.env_vars = {"EXTRA_ENV": "1"}
    launcher.device_control_env_var = "CUDA_VISIBLE_DEVICES"

    worker = launcher._build_worker_spec(
        role="actor",
        worker_index=0,
        gpu_devices=["2", "3"],
        cmd=None,
        experiment_name="exp",
        trial_name="trial",
        name_resolve_type="nfs",
        nfs_record_root="/tmp/name_resolve",
        etcd3_addr="localhost:2379",
        fileroot=None,
    )

    assert worker["worker_id"] == "actor/0"
    assert worker["cmd"][:3] == [
        sys.executable,
        "-m",
        "areal.infra.rpc.rpc_server",
    ]
    assert "--port" in worker["cmd"]
    assert worker["cmd"][worker["cmd"].index("--port") + 1] == "0"
    assert worker["env"]["EXTRA_ENV"] == "1"
    assert worker["env"]["CUDA_VISIBLE_DEVICES"] == "2,3"


@pytest.mark.parametrize(
    "cmd",
    [
        "python -m areal.infra.rpc.rpc_server --port 1234",
        "python -m areal.infra.rpc.rpc_server --port=1234",
    ],
)
def test_launcher_worker_spec_rejects_custom_port_argument(cmd):
    """Test that custom commands cannot override scheduler-managed ports."""
    launcher_cls = (
        ray_scheduler.RayWorkerProcessLauncher.__ray_metadata__.modified_class
    )
    launcher = object.__new__(launcher_cls)
    launcher.env_vars = {}
    launcher.device_control_env_var = "CUDA_VISIBLE_DEVICES"

    with pytest.raises(RuntimeError, match="should not include --port"):
        launcher._build_worker_spec(
            role="actor",
            worker_index=0,
            gpu_devices=["0"],
            cmd=cmd,
            experiment_name="exp",
            trial_name="trial",
            name_resolve_type="nfs",
            nfs_record_root="/tmp/name_resolve",
            etcd3_addr="localhost:2379",
            fileroot=None,
        )


def test_launcher_actor_starts_and_stops_worker_processes(tmp_path, local_ray_cluster):
    """Test RayWorkerProcessLauncher as a real Ray actor."""
    launcher = ray_scheduler.RayWorkerProcessLauncher.options(
        num_cpus=1,
        num_gpus=2,
    ).remote(
        "actor",
        str(tmp_path / "actor.log"),
        str(tmp_path / "merged.log"),
        "GPU",
        "CUDA_VISIBLE_DEVICES",
        {},
    )
    node_info = ray.get(launcher.get_node_info.remote(), timeout=30)
    assert len(node_info["visible_devices"]) == 2

    ray.get(
        launcher.start_workers.remote(
            [
                dict(
                    role="actor",
                    worker_index=0,
                    gpu_devices=node_info["visible_devices"][:1],
                    cmd=_sleep_cmd(),
                    experiment_name="test_ray_scheduler",
                    trial_name="trial",
                    name_resolve_type="nfs",
                    nfs_record_root=str(tmp_path / "name_resolve"),
                    etcd3_addr="localhost:2379",
                    fileroot=str(tmp_path),
                ),
                dict(
                    role="actor",
                    worker_index=1,
                    gpu_devices=node_info["visible_devices"][1:],
                    cmd=_sleep_cmd(),
                    experiment_name="test_ray_scheduler",
                    trial_name="trial",
                    name_resolve_type="nfs",
                    nfs_record_root=str(tmp_path / "name_resolve"),
                    etcd3_addr="localhost:2379",
                    fileroot=str(tmp_path),
                ),
            ]
        ),
        timeout=30,
    )
    statuses = ray.get(
        launcher.worker_statuses.remote(["actor/0", "actor/1"]), timeout=30
    )
    assert statuses == {
        "actor/0": {"exists": True, "returncode": None},
        "actor/1": {"exists": True, "returncode": None},
    }

    ray.get(launcher.stop_all_processes.remote(), timeout=30)
    stopped = ray.get(
        launcher.worker_statuses.remote(["actor/0", "actor/1"]), timeout=30
    )
    assert stopped == {
        "actor/0": {"exists": False, "returncode": None},
        "actor/1": {"exists": False, "returncode": None},
    }
    ray.kill(launcher, no_restart=True)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux worker supervision")
def test_killing_ray_launcher_reaps_detached_worker(tmp_path, local_ray_cluster):
    worker_script = """
import json, os, signal, sys
from pathlib import Path

worker = os.getpid()
if os.fork() == 0:
    os.setsid()
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    Path(sys.argv[1]).write_text(json.dumps({"worker": worker, "child": os.getpid()}))
    while True:
        signal.pause()
while True:
    signal.pause()
"""
    pids_path = tmp_path / "pids.json"
    cmd = shlex.join([sys.executable, "-c", worker_script, str(pids_path)])
    launcher = ray_scheduler.RayWorkerProcessLauncher.options(
        num_cpus=1,
        scheduling_strategy=NodeAffinitySchedulingStrategy(
            ray.get_runtime_context().get_node_id(), soft=False
        ),
    ).remote(
        "actor",
        str(tmp_path / "actor.log"),
        str(tmp_path / "merged.log"),
        "GPU",
        "CUDA_VISIBLE_DEVICES",
        {},
    )
    pids = {}
    try:
        ray.get(
            launcher.start_workers.remote(
                [
                    {
                        "role": "actor",
                        "worker_index": 0,
                        "gpu_devices": [],
                        "cmd": cmd,
                        "experiment_name": "test_ray_scheduler",
                        "trial_name": "trial",
                        "name_resolve_type": "nfs",
                        "nfs_record_root": str(tmp_path),
                        "etcd3_addr": "localhost:2379",
                        "fileroot": str(tmp_path),
                    }
                ]
            ),
            timeout=30,
        )
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                pids = json.loads(pids_path.read_text())
                break
            except (FileNotFoundError, ValueError):
                time.sleep(0.02)
        assert set(pids) == {"worker", "child"}
        assert all(psutil.pid_exists(pid) for pid in pids.values())

        ray.kill(launcher, no_restart=True)

        deadline = time.monotonic() + 12
        while time.monotonic() < deadline and any(
            psutil.pid_exists(pid) for pid in pids.values()
        ):
            time.sleep(0.05)
        assert not any(psutil.pid_exists(pid) for pid in pids.values())
    finally:
        ray.kill(launcher, no_restart=True)
        for pid in pids.values():
            try:
                psutil.Process(pid).kill()
            except psutil.NoSuchProcess:
                pass


def test_create_workers_uses_real_ray_launchers_and_tracks_state(
    tmp_path, local_ray_cluster
):
    """Test worker creation records real Ray launchers and worker metadata."""
    scheduler = _scheduler(tmp_path, n_gpus_per_node=8)
    scheduler._destroy_engines_on_workers = lambda workers: None

    job = Job(
        role="actor",
        replicas=2,
        tasks=[SchedulingSpec(cpu=2, gpu=1, mem=1, cmd=_sleep_cmd())],
    )

    try:
        worker_ids = scheduler.create_workers(job)
        assert worker_ids == ["actor/0", "actor/1"]
        assert len(scheduler._launchers["actor"]) == 1
        assert [
            worker_info.worker.id for worker_info in scheduler._workers["actor"]
        ] == [
            "actor/0",
            "actor/1",
        ]

        launcher = scheduler._launchers["actor"][0]
        statuses = ray.get(launcher.worker_statuses.remote(worker_ids), timeout=30)
        assert statuses == {
            "actor/0": {"exists": True, "returncode": None},
            "actor/1": {"exists": True, "returncode": None},
        }
    finally:
        if "actor" in scheduler._workers:
            scheduler.delete_workers("actor")

    assert "actor" not in scheduler._workers
    assert "actor" not in scheduler._launchers
    assert "actor" not in scheduler._placement_groups


def test_create_workers_multi_node_only_starts_head_launcher(
    tmp_path, local_ray_cluster
):
    """Test multi-node worker creation starts only the head launcher process."""
    scheduler = _scheduler(tmp_path, n_gpus_per_node=4)
    scheduler._destroy_engines_on_workers = lambda workers: None

    job = Job(
        role="rollout",
        replicas=1,
        tasks=[SchedulingSpec(cpu=8, gpu=8, mem=2, cmd=_sleep_cmd())],
    )

    try:
        worker_ids = scheduler.create_workers(job)
        assert worker_ids == ["rollout/0"]
        worker_info = scheduler._workers["rollout"][0]
        assert len(worker_info.launchers) == 2

        head_status = ray.get(
            worker_info.launchers[0].worker_statuses.remote(["rollout/0"]),
            timeout=30,
        )
        non_head_status = ray.get(
            worker_info.launchers[1].worker_statuses.remote(["rollout/0"]),
            timeout=30,
        )
        assert head_status == {"rollout/0": {"exists": True, "returncode": None}}
        assert non_head_status == {"rollout/0": {"exists": False, "returncode": None}}
    finally:
        if "rollout" in scheduler._workers:
            scheduler.delete_workers("rollout")

    assert "rollout" not in scheduler._workers
    assert "rollout" not in scheduler._launchers
    assert "rollout" not in scheduler._placement_groups


def test_delete_all_workers_removes_multiple_roles(tmp_path, local_ray_cluster):
    """Test deleting all Ray workers clears every owned role."""
    scheduler = _scheduler(tmp_path, n_gpus_per_node=8)
    scheduler._destroy_engines_on_workers = lambda workers: None

    scheduler.create_workers(
        Job(
            role="role1",
            replicas=1,
            tasks=[SchedulingSpec(cpu=1, gpu=1, mem=1, cmd=_sleep_cmd())],
        )
    )
    scheduler.create_workers(
        Job(
            role="role2",
            replicas=1,
            tasks=[SchedulingSpec(cpu=1, gpu=1, mem=1, cmd=_sleep_cmd())],
        )
    )

    scheduler.delete_workers()

    assert scheduler._workers == {}
    assert scheduler._launchers == {}
    assert scheduler._placement_groups == {}


def test_create_workers_with_non_fork_colocation_reuses_target_workers(tmp_path):
    """Test non-fork colocation reuses existing target workers."""
    scheduler = _scheduler(tmp_path)
    scheduler._workers["actor"] = [
        _worker_info("actor/0", role="actor"),
        _worker_info("actor/1", role="actor"),
    ]
    job = Job(
        role="ref",
        replicas=2,
        tasks=[SchedulingSpec(cpu=1, gpu=1, mem=1)],
        scheduling_strategy=SchedulingStrategy(
            type=SchedulingStrategyType.colocation, target="actor", fork=False
        ),
    )

    worker_ids = scheduler.create_workers(job)

    assert worker_ids == ["actor/0", "actor/1"]
    assert "ref" not in scheduler._workers
    assert scheduler._colocated_roles["ref"] == "actor"


def test_create_workers_with_fork_colocation_delegates_to_fork_workers(
    tmp_path, monkeypatch
):
    """Test fork colocation delegates worker creation to fork_workers."""
    scheduler = _scheduler(tmp_path)
    scheduler._workers["actor"] = [
        _worker_info("actor/0", role="actor"),
        _worker_info("actor/1", role="actor"),
    ]
    called = []

    def fake_fork_workers(
        role: str,
        target_role: str,
        command: str | None = None,
        env_vars: list[dict[str, str]] | None = None,
    ):
        called.append((role, target_role, command, env_vars))
        return ["ref/0", "ref/1"]

    monkeypatch.setattr(scheduler, "fork_workers", fake_fork_workers)
    job = Job(
        role="ref",
        replicas=2,
        tasks=[
            SchedulingSpec(
                cpu=1,
                gpu=1,
                mem=1,
                env_vars={"ROLE_ENV": "ref"},
            )
        ],
        scheduling_strategy=SchedulingStrategy(
            type=SchedulingStrategyType.colocation, target="actor", fork=True
        ),
    )

    worker_ids = scheduler.create_workers(job)

    assert worker_ids == ["ref/0", "ref/1"]
    assert len(called) == 1
    role, target_role, command, env_vars = called[0]
    assert (role, target_role, command) == ("ref", "actor", None)
    assert env_vars is not None
    assert [env["ROLE_ENV"] for env in env_vars] == ["ref", "ref"]


def test_colocation_replica_mismatch_raises_error(tmp_path):
    """Test that colocation fails if replica count does not match target."""
    scheduler = _scheduler(tmp_path)
    scheduler._workers["actor"] = [_worker_info("actor/0", role="actor")]
    job = Job(
        role="ref",
        replicas=2,
        tasks=[SchedulingSpec(cpu=1, gpu=1, mem=1)],
        scheduling_strategy=SchedulingStrategy(
            type=SchedulingStrategyType.colocation, target="actor"
        ),
    )

    with pytest.raises(WorkerCreationError, match="Replica count mismatch"):
        scheduler.create_workers(job)


def test_colocation_target_not_found_raises_error(tmp_path):
    """Test that colocation fails if target role does not exist."""
    scheduler = _scheduler(tmp_path)
    job = Job(
        role="ref",
        replicas=2,
        tasks=[SchedulingSpec(cpu=1, gpu=1, mem=1)],
        scheduling_strategy=SchedulingStrategy(
            type=SchedulingStrategyType.colocation, target="missing"
        ),
    )

    with pytest.raises(WorkerNotFoundError):
        scheduler.create_workers(job)


def test_native_runtime_env_isolates_driver_paths_and_preserves_config(
    tmp_path, monkeypatch
):
    import copy

    scheduler = _scheduler(tmp_path)
    monkeypatch.setattr(
        ray_scheduler,
        "get_env_vars",
        lambda: {"PYTHONPATH": "/driver/site-packages", "SETTING": "driver"},
    )
    spec = SchedulingSpec(
        cpu=1,
        gpu=1,
        env_vars={"SETTING": "role"},
        ray_runtime_env={
            "container": {"image": "train:test", "run_options": ["--ipc=host"]},
            "env_vars": {"SETTING": "runtime", "IMAGE_ONLY": "yes"},
        },
    )
    original = copy.deepcopy(spec)
    prepared = scheduler._prepare_worker_specs("actor", 2, [spec])
    assert spec == original
    env = prepared[0].ray_runtime_env["env_vars"]
    assert "PYTHONPATH" not in env
    assert env["SETTING"] == "role"
    assert env["IMAGE_ONLY"] == "yes"
    assert prepared[0].env_vars == env
    spec.env_vars["PYTHONPATH"] = "/mounted/source"
    prepared = scheduler._prepare_worker_specs("actor", 1, [spec])
    assert prepared[0].ray_runtime_env["env_vars"]["PYTHONPATH"] == "/mounted/source"


@pytest.mark.parametrize(
    "field,value",
    [
        ("ray_runtime_env", {"image_uri": "other:test"}),
        ("gpu", 2),
        ("cpu", 2),
        ("env_vars", {"ROLE_ENV": "different"}),
    ],
)
def test_native_runtime_env_rejects_heterogeneous_role(tmp_path, field, value):
    import copy

    spec = SchedulingSpec(cpu=1, gpu=1, ray_runtime_env={"image_uri": "train:test"})
    other = copy.deepcopy(spec)
    setattr(other, field, value)
    with pytest.raises(ValueError, match="uniform"):
        _scheduler(tmp_path)._prepare_worker_specs("actor", 2, [spec, other])


@pytest.mark.parametrize("replicas,gpus", [(2, 4), (8, 1)])
@pytest.mark.parametrize("fork", [False, True])
def test_native_colocation_creates_image_launcher_without_more_gpus(
    tmp_path, monkeypatch, replicas, gpus, fork
):
    from types import SimpleNamespace

    scheduler = _scheduler(tmp_path)
    scheduler._workers["actor"] = [_worker_info(f"actor/{i}") for i in range(8)]
    node = dict(
        host="node-a", node_id="a" * 56, visible_devices=[str(i) for i in range(8)]
    )
    scheduler._launchers["actor"] = [
        SimpleNamespace(get_node_info=SimpleNamespace(remote=lambda: node))
    ]
    options_seen, batches = [], []

    def options(**kwargs):
        options_seen.append(kwargs)
        return SimpleNamespace(
            remote=lambda *args: SimpleNamespace(
                start_workers=SimpleNamespace(
                    remote=lambda batch: batches.append(batch)
                )
            )
        )

    monkeypatch.setattr(
        ray_scheduler, "RayWorkerProcessLauncher", SimpleNamespace(options=options)
    )
    monkeypatch.setattr(ray_scheduler.ray, "get", lambda refs, **kwargs: refs)
    job = Job(
        role="rollout",
        replicas=replicas,
        tasks=[
            SchedulingSpec(
                cpu=1, gpu=gpus, ray_runtime_env={"image_uri": "rollout:test"}
            )
        ],
        scheduling_strategy=SchedulingStrategy(
            type="colocation", target="actor", fork=fork
        ),
    )
    if not fork:
        with pytest.raises(
            WorkerCreationError, match="cannot reuse the target process"
        ):
            scheduler.create_workers(job)
        assert not options_seen
        assert not batches
        return
    assert scheduler.create_workers(job) == [f"rollout/{i}" for i in range(replicas)]
    assert len(options_seen) == 1
    opts = options_seen[0]
    assert opts["num_gpus"] == 0
    assert opts["runtime_env"]["image_uri"] == "rollout:test"
    assert opts["scheduling_strategy"].node_id == "a" * 56
    assert opts["scheduling_strategy"].soft is False
    assert [w["extra_env"]["SLURM_LOCALID"] for w in batches[0]] == list(
        map(str, range(replicas))
    )
    assert [w["gpu_devices"] for w in batches[0]] == [
        [str(j) for j in range(i * gpus, (i + 1) * gpus)] for i in range(replicas)
    ]


def test_colocation_env_only_runtime_cannot_override_process_reuse(tmp_path):
    scheduler = _scheduler(tmp_path)
    scheduler._workers["actor"] = [_worker_info("actor/0")]
    job = Job(
        role="rollout",
        replicas=1,
        tasks=[
            SchedulingSpec(
                cpu=1, gpu=1, ray_runtime_env={"env_vars": {"ROLE_ENV": "rollout"}}
            )
        ],
        scheduling_strategy=SchedulingStrategy(
            type="colocation", target="actor", fork=False
        ),
    )
    with pytest.raises(WorkerCreationError, match="cannot reuse the target process"):
        scheduler.create_workers(job)


def test_native_separation_passes_runtime_env_before_launcher_import(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    scheduler = _scheduler(tmp_path)
    options_seen = []
    node = dict(host="node-a", node_id="a" * 56, visible_devices=["0", "1"])
    launcher = SimpleNamespace(
        get_node_info=SimpleNamespace(remote=lambda: node),
        start_workers=SimpleNamespace(remote=lambda batch: None),
    )

    def options(**kwargs):
        options_seen.append(kwargs)
        return SimpleNamespace(remote=lambda *args: launcher)

    monkeypatch.setattr(
        ray_scheduler, "RayWorkerProcessLauncher", SimpleNamespace(options=options)
    )
    monkeypatch.setattr(ray_scheduler.ray, "get", lambda refs, **kwargs: refs)
    monkeypatch.setattr(scheduler, "_create_placement_group", lambda *args: object())
    monkeypatch.setattr(
        ray_scheduler, "PlacementGroupSchedulingStrategy", lambda **kwargs: kwargs
    )
    job = Job(
        role="actor",
        replicas=2,
        tasks=[
            SchedulingSpec(
                cpu=1,
                gpu=1,
                mem=1,
                env_vars={"PYTHONPATH": "/source"},
                ray_runtime_env={
                    "container": {
                        "image": "train:test",
                        "run_options": ["--device=/dev/nvidia0"],
                    }
                },
            )
        ],
    )
    assert scheduler.create_workers(job) == ["actor/0", "actor/1"]
    assert len(options_seen) == 1
    env = options_seen[0]["runtime_env"]
    assert env["container"] == job.tasks[0].ray_runtime_env["container"]
    assert env["env_vars"]["PYTHONPATH"] == "/source"
    assert "env_vars" not in job.tasks[0].ray_runtime_env


def test_tms_offload_leaves_hook_path_to_role_launcher(tmp_path, monkeypatch):
    """Test that the driver does not send its own TMS hook path to a role image."""
    from types import SimpleNamespace

    scheduler = _scheduler(tmp_path)
    scheduler.enable_tms_offload = True
    launches = []
    node = dict(host="node-a", node_id="a" * 56, visible_devices=["0"])
    launcher = SimpleNamespace(
        get_node_info=SimpleNamespace(remote=lambda: node),
        start_workers=SimpleNamespace(remote=lambda batch: None),
    )

    def options(**kwargs):
        def remote(*args):
            launches.append((kwargs["runtime_env"], args))
            return launcher

        return SimpleNamespace(remote=remote)

    monkeypatch.setattr(
        ray_scheduler, "RayWorkerProcessLauncher", SimpleNamespace(options=options)
    )
    monkeypatch.setattr(ray_scheduler.ray, "get", lambda refs, **kwargs: refs)
    monkeypatch.setattr(scheduler, "_create_placement_group", lambda *args: object())
    monkeypatch.setattr(
        ray_scheduler, "PlacementGroupSchedulingStrategy", lambda **kwargs: kwargs
    )
    spec = SchedulingSpec(
        cpu=1,
        gpu=1,
        mem=1,
        env_vars={"TMS_INIT_ENABLE": "0"},
        ray_runtime_env={"image_uri": "train:test"},
    )

    scheduler.create_workers(Job(role="actor", replicas=1, tasks=[spec]))

    ((runtime_env, init_args),) = launches
    env_vars, enable_tms_offload = init_args[-2:]
    assert enable_tms_offload is True
    assert "LD_PRELOAD" not in env_vars
    assert env_vars["TMS_INIT_ENABLE"] == "0"
    assert env_vars["TMS_INIT_ENABLE_CPU_BACKUP"] == "1"
    assert runtime_env["env_vars"] == env_vars


@pytest.mark.parametrize(
    "enable_tms_offload,env_vars,expected",
    [
        (True, {}, "/role/tms_hook.so"),
        (True, {"LD_PRELOAD": "/user/hook.so"}, "/user/hook.so"),
        (False, {}, None),
    ],
)
def test_launcher_resolves_tms_hook_for_its_workers(
    tmp_path, monkeypatch, enable_tms_offload, env_vars, expected
):
    """Test that workers preload the hook found where the launcher runs."""
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    monkeypatch.setattr(
        ray_scheduler, "get_tms_preload_path", lambda: "/role/tms_hook.so"
    )
    launcher_cls = (
        ray_scheduler.RayWorkerProcessLauncher.__ray_metadata__.modified_class
    )
    launcher = launcher_cls(
        "actor",
        str(tmp_path / "actor.log"),
        str(tmp_path / "merged.log"),
        "GPU",
        "CUDA_VISIBLE_DEVICES",
        env_vars,
        enable_tms_offload,
    )

    worker = launcher._build_worker_spec(
        role="actor",
        worker_index=0,
        gpu_devices=["0"],
        cmd=None,
        experiment_name="exp",
        trial_name="trial",
        name_resolve_type="nfs",
        nfs_record_root=str(tmp_path / "name_resolve"),
        etcd3_addr="localhost:2379",
        fileroot=None,
    )

    assert worker["env"].get("LD_PRELOAD") == expected


def test_native_cpu_colocation_fails_before_launch(tmp_path):
    scheduler = _scheduler(tmp_path)
    scheduler._workers["actor"] = [_worker_info("actor/0")]
    job = Job(
        role="ref",
        replicas=1,
        tasks=[SchedulingSpec(gpu=0, ray_runtime_env={"image_uri": "ref:test"})],
        scheduling_strategy=SchedulingStrategy(type="colocation", target="actor"),
    )
    with pytest.raises(WorkerCreationError, match="colocation requires GPUs"):
        scheduler.create_workers(job)


def test_grouped_colocation_rejects_duplicate_nodes_before_launch(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    scheduler = _scheduler(tmp_path)
    node = dict(host="node-a", node_id="a" * 56, visible_devices=["0", "1"])
    launcher = SimpleNamespace(get_node_info=SimpleNamespace(remote=lambda: node))
    scheduler._workers["actor"] = [_worker_info(f"actor/{i}") for i in range(4)]
    scheduler._launchers["actor"] = [launcher, launcher]
    monkeypatch.setattr(ray_scheduler.ray, "get", lambda refs, **kwargs: refs)
    job = Job(
        role="rollout",
        replicas=2,
        tasks=[SchedulingSpec(gpu=2, ray_runtime_env={"image_uri": "rollout:test"})],
        scheduling_strategy=SchedulingStrategy(type="colocation", target="actor"),
    )
    with pytest.raises(WorkerCreationError, match="one target launcher per node"):
        scheduler.create_workers(job)


def test_worker_watch_queries_only_unanswered_launchers_once(monkeypatch):
    from unittest.mock import Mock

    launchers = [Mock(), Mock()]
    refs = [launcher.worker_statuses.remote.return_value for launcher in launchers]
    watch = ray_scheduler._RayWorkerWatch(
        [(launcher, [f"rollout/{i}"]) for i, launcher in enumerate(launchers)]
    )
    wait = Mock(side_effect=[([refs[0]], [refs[1]]), (refs, [])])
    monkeypatch.setattr(ray, "wait", wait)
    statuses = [
        {"rollout/0": {"exists": True, "returncode": None}},
        {"rollout/1": {"exists": True, "returncode": -9, "pid": 42}},
    ]
    monkeypatch.setattr(ray, "get", lambda ref: statuses[refs.index(ref)])
    assert watch.poll() == {1}
    with pytest.raises(ray_scheduler.WorkerFailedError, match="rollout/1") as failure:
        watch.poll()
    assert failure.value.exit_code == -9
    launchers[1].worker_statuses.remote.assert_called_once()
    assert all(call.kwargs["timeout"] == 2 for call in wait.call_args_list)


def test_worker_watch_reports_transient_launcher_disconnect_as_unknown(monkeypatch):
    from unittest.mock import Mock

    launcher = Mock()
    watch = ray_scheduler._RayWorkerWatch([(launcher, ["rollout/0"])])
    monkeypatch.setattr(ray, "wait", lambda refs, **kwargs: (refs, []))
    monkeypatch.setattr(
        ray, "get", Mock(side_effect=ray.exceptions.RayActorError("disconnected"))
    )
    assert watch.poll() == {0}
    assert not watch.pending


def test_worker_watch_evicts_failed_client_ref_and_reports_other_launcher(monkeypatch):
    from concurrent.futures import Future
    from unittest.mock import Mock

    from ray.util.client.common import ClientObjectRef

    broken_id = Future()
    broken_id.set_exception(ConnectionError("status call failed to schedule"))
    broken_ref = ClientObjectRef(broken_id)
    failed_launcher, healthy_launcher = Mock(), Mock()
    retry_ref = Mock()
    failed_launcher.worker_statuses.remote.side_effect = [broken_ref, retry_ref]
    healthy_ref = healthy_launcher.worker_statuses.remote.return_value
    watch = ray_scheduler._RayWorkerWatch(
        [(failed_launcher, ["rollout/0"]), (healthy_launcher, ["rollout/1"])]
    )
    wait = Mock(side_effect=[([healthy_ref], []), ([retry_ref, healthy_ref], [])])
    monkeypatch.setattr(ray, "wait", wait)
    get = Mock(
        side_effect=[
            {"rollout/1": {"exists": True, "returncode": None}},
            {"rollout/0": {"exists": True, "returncode": None}},
            {"rollout/1": {"exists": True, "returncode": -9}},
        ]
    )
    monkeypatch.setattr(ray, "get", get)

    assert watch.poll() == {0}
    wait.assert_called_once_with([healthy_ref], num_returns=1, timeout=2)
    assert not watch.pending
    with pytest.raises(ray_scheduler.WorkerFailedError, match="rollout/1"):
        watch.poll()
    assert failed_launcher.worker_statuses.remote.call_count == 2


def test_worker_watch_checks_other_launcher_with_unresolved_client_ref(monkeypatch):
    from concurrent.futures import Future
    from unittest.mock import Mock

    from ray.util.client.common import ClientObjectRef

    scheduling_id = Future()
    pending_ref = ClientObjectRef(scheduling_id)
    delayed, dead = Mock(), Mock()
    delayed.worker_statuses.remote.return_value = pending_ref
    dead_ref = dead.worker_statuses.remote.return_value
    watch = ray_scheduler._RayWorkerWatch(
        [(delayed, ["rollout/0"]), (dead, ["rollout/1"])]
    )
    wait = Mock(return_value=([dead_ref], []))
    monkeypatch.setattr(ray, "wait", wait)
    monkeypatch.setattr(
        ray, "get", lambda ref: {"rollout/1": {"exists": True, "returncode": -9}}
    )

    watchdog = threading.Timer(2, scheduling_id.cancel)
    watchdog.start()
    try:
        with pytest.raises(ray_scheduler.WorkerFailedError, match="rollout/1"):
            watch.poll()
        wait.assert_called_once_with([dead_ref], num_returns=1, timeout=2)
        assert watch.pending[0] is pending_ref
        delayed.worker_statuses.remote.assert_called_once_with(["rollout/0"])
        assert not scheduling_id.done()
    finally:
        watchdog.cancel()
        scheduling_id.cancel()


def test_worker_watch_reads_client_status_without_ray_wait(monkeypatch):
    from concurrent.futures import Future
    from unittest.mock import Mock

    from ray.util.client.common import ClientObjectRef

    client_result = Future()
    client_ref = ClientObjectRef(Future())
    client_ref._id_future.set_result(b"id")
    monkeypatch.setattr(client_ref, "future", lambda: client_result)
    wait = Mock()
    monkeypatch.setattr(ray, "wait", wait)
    launcher = Mock()
    launcher.worker_statuses.remote.return_value = client_ref
    watch = ray_scheduler._RayWorkerWatch([(launcher, ["rollout/0"])])

    assert watch.poll() == {0}
    client_result.set_result({"rollout/0": {"exists": True, "returncode": -9}})
    with pytest.raises(ray_scheduler.WorkerFailedError, match="rollout/0"):
        watch.poll()
    wait.assert_not_called()
    launcher.worker_statuses.remote.assert_called_once_with(["rollout/0"])


@pytest.mark.skipif(sys.platform != "linux", reason="Guard supervision requires Linux")
@pytest.mark.parametrize("remove_alias", [None, "unsubscribe", "delete"])
def test_colocated_watches_notify_subscribers_and_include_owner_logs(
    monkeypatch, tmp_path, remove_alias
):
    from unittest.mock import Mock

    scheduler = _scheduler(tmp_path)
    launcher = Mock()
    info = _worker_info("actor/0", role="actor")
    info.launchers = [launcher]
    scheduler._workers["actor"] = [info]
    scheduler._launchers["actor"] = [launcher]
    scheduler._colocated_roles["rollout"] = "actor"
    log_tail = Mock(return_value="Guard crashed on rank 0")
    monkeypatch.setattr(scheduler, "_read_log_tail", log_tail)
    allow_exit = threading.Event()
    ref = launcher.worker_statuses.remote.return_value
    assert_started = threading.Event()

    def wait(refs, **kwargs):
        assert_started.set()
        assert allow_exit.wait(2)
        return [ref], []

    monkeypatch.setattr(ray, "wait", wait)
    monkeypatch.setattr(
        ray, "get", lambda _: {"actor/0": {"exists": True, "returncode": -9}}
    )
    alias_failure, owner_failure = Mock(), Mock()
    reported = threading.Event()

    def on_owner_failure(exc):
        owner_failure(exc)
        reported.set()

    stop_alias = scheduler.monitor_worker_failures("rollout", alias_failure)
    stop_owner = scheduler.monitor_worker_failures("actor", on_owner_failure)
    assert stop_alias is not None and stop_owner is not None
    try:
        assert assert_started.wait(2)
        assert list(scheduler._worker_watches) == ["actor"]
        scheduler._check_worker_process_status("actor")
        if remove_alias == "unsubscribe":
            stop_alias()
        elif remove_alias == "delete":
            scheduler.delete_workers("rollout")
        allow_exit.set()
        assert reported.wait(2)
        if remove_alias:
            alias_failure.assert_not_called()
        else:
            alias_failure.assert_called_once_with(owner_failure.call_args.args[0])
        with pytest.raises(ray_scheduler.WorkerFailedError, match="Guard crashed"):
            scheduler._check_worker_process_status("actor")
        log_tail.assert_called_once_with("actor")
        launcher.worker_statuses.remote.assert_called_once_with(["actor/0"])
    finally:
        allow_exit.set()
        stop_owner()
        stop_alias()
    assert not scheduler._worker_watches


@pytest.mark.skipif(sys.platform != "linux", reason="Guard supervision requires Linux")
def test_worker_monitor_survives_transport_error_and_reports_launcher_death(
    monkeypatch, tmp_path
):
    import threading
    from unittest.mock import Mock

    scheduler = _scheduler(tmp_path)
    scheduler.health_check_interval = 0.01
    launcher = Mock()
    info = _worker_info("rollout/0", role="rollout")
    info.launchers = [launcher]
    scheduler._workers["rollout"] = [info]
    scheduler._launchers["rollout"] = [launcher]
    first_ref, new_ref = Mock(), Mock()
    launcher.worker_statuses.remote.side_effect = [first_ref, new_ref]
    wait = Mock(side_effect=[ConnectionError("reconnecting"), ([new_ref], [])])
    monkeypatch.setattr(ray, "wait", wait)
    monkeypatch.setattr(ray, "get", Mock(side_effect=ray.exceptions.ActorDiedError()))
    failures = []
    failed = threading.Event()

    def on_failure(exc):
        failures.append(exc)
        failed.set()

    stop = scheduler.monitor_worker_failures("rollout", on_failure)
    try:
        assert failed.wait(2)
        assert len(failures) == 1
        assert isinstance(failures[0], ray_scheduler.LauncherFailedError)
        assert launcher.worker_statuses.remote.call_count == 2
        assert wait.call_args_list[0].args == ([first_ref],)
        assert wait.call_args_list[1].args == ([new_ref],)
    finally:
        stop()
        scheduler._workers.clear()
        scheduler._launchers.clear()


@pytest.mark.skipif(sys.platform != "linux", reason="Guard supervision requires Linux")
def test_worker_monitor_reports_guard_exit_on_local_ray(tmp_path, local_ray_cluster):
    import os
    import shlex
    import signal
    import threading
    import time

    scheduler = _scheduler(tmp_path)
    launcher = ray_scheduler.RayWorkerProcessLauncher.options(num_cpus=1).remote(
        "rollout",
        str(tmp_path / "rollout.log"),
        str(tmp_path / "merged.log"),
        "GPU",
        "CUDA_VISIBLE_DEVICES",
        {},
    )
    pid_file = tmp_path / "guard.pid"
    guard = tmp_path / "guard.py"
    guard.write_text(
        "import os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "tmp = Path(sys.argv[1]).with_suffix('.tmp')\n"
        "tmp.write_text(str(os.getpid()))\n"
        "tmp.replace(sys.argv[1])\n"
        "time.sleep(60)\n"
    )
    stop = None
    try:
        ray.get(
            launcher.start_workers.remote(
                [
                    dict(
                        role="rollout",
                        worker_index=0,
                        gpu_devices=[],
                        cmd=shlex.join([sys.executable, str(guard), str(pid_file)]),
                        experiment_name="test_ray_scheduler",
                        trial_name="trial",
                        name_resolve_type="nfs",
                        nfs_record_root=str(tmp_path / "name_resolve"),
                        etcd3_addr="localhost:2379",
                        fileroot=str(tmp_path),
                    )
                ]
            ),
            timeout=30,
        )
        info = _worker_info("rollout/0", role="rollout")
        info.launchers = [launcher]
        scheduler._workers["rollout"] = [info]
        scheduler._launchers["rollout"] = [launcher]
        failures = []
        failed = threading.Event()

        def on_failure(exc):
            failures.append(exc)
            failed.set()

        stop = scheduler.monitor_worker_failures("rollout", on_failure)
        assert stop is not None
        deadline = time.monotonic() + 5
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        pid = int(pid_file.read_text())
        os.kill(pid, signal.SIGKILL)
        assert failed.wait(5)
        assert len(failures) == 1
        assert isinstance(failures[0], ray_scheduler.WorkerFailedError)
        assert failures[0].exit_code == -signal.SIGKILL
        assert f"Guard PID {pid}" in str(failures[0])
    finally:
        if stop is not None:
            stop()
        try:
            ray.get(launcher.stop_all_processes.remote(), timeout=15)
        finally:
            ray.kill(launcher, no_restart=True)
            scheduler._workers.clear()
            scheduler._launchers.clear()
