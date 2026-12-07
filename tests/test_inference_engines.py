"""Test suite for remote inference engines (vLLM and SGLang)."""

import os
from types import SimpleNamespace

import pytest
import torch.distributed as dist

from tests.utils import get_model_path

from areal.api import RolloutWorkflow, WeightUpdateMeta
from areal.api.cli_args import (
    GenerationHyperparameters,
    InferenceEngineConfig,
    SGLangConfig,
    vLLMConfig,
)
from areal.utils import network
from areal.utils.data import concat_padded_tensors, get_batch_size
from areal.utils.hf_utils import load_hf_tokenizer
from areal.utils.pkg_version import is_available

MODEL_PATH = get_model_path(
    "/storage/openpsi/models/Qwen__Qwen3-0.6B/", "Qwen/Qwen3-0.6B"
)

IS_VLLM_INSTALLED = is_available("vllm")
IS_SGLANG_INSTALLED = is_available("sglang")


@pytest.mark.parametrize(
    ("env", "gpus_per_server", "fallback", "expected", "source"),
    [
        ({"CUDA_VISIBLE_DEVICES": "7"}, 1, 7, 0, "CUDA_VISIBLE_DEVICES"),
        (
            {"CUDA_VISIBLE_DEVICES": "4,5,6,7", "SLURM_LOCALID": "1"},
            4,
            4,
            0,
            "CUDA_VISIBLE_DEVICES",
        ),
        (
            {"CUDA_VISIBLE_DEVICES": "GPU-a,GPU-b"},
            2,
            2,
            0,
            "CUDA_VISIBLE_DEVICES",
        ),
        ({"SLURM_LOCALID": "2"}, 4, 0, 8, "SLURM_LOCALID"),
        (
            {
                "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
                "SLURM_LOCALID": "1",
            },
            4,
            0,
            4,
            "SLURM_LOCALID",
        ),
        (
            {
                "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
                "AREAL_SGLANG_BASE_GPU_ID": "4",
            },
            4,
            0,
            4,
            "AREAL_SGLANG_BASE_GPU_ID",
        ),
        ({}, 1, 6, 6, "controller fallback"),
    ],
)
def test_resolve_colocated_base_gpu_id_supports_scheduler_device_namespaces(
    env, gpus_per_server, fallback, expected, source
) -> None:
    """Colocated SGLang uses logical IDs under scheduler device isolation."""
    from areal.engine.sglang_remote import _resolve_colocated_base_gpu_id

    resolved, resolved_source = _resolve_colocated_base_gpu_id(
        env,
        gpus_per_server,
        fallback,
    )

    assert resolved == expected
    assert resolved_source == source


@pytest.mark.parametrize(
    ("env", "gpus_per_server", "fallback", "error"),
    [
        ({}, 0, 0, "gpus_per_server must be positive"),
        ({"SLURM_LOCALID": "-1"}, 1, 0, "SLURM_LOCALID must be non-negative"),
        (
            {"AREAL_SGLANG_BASE_GPU_ID": "-1"},
            1,
            0,
            "AREAL_SGLANG_BASE_GPU_ID must be non-negative",
        ),
        (
            {
                "CUDA_VISIBLE_DEVICES": "7",
                "AREAL_SGLANG_BASE_GPU_ID": "3",
            },
            1,
            7,
            "must be 0 when the worker has an isolated",
        ),
    ],
)
def test_resolve_colocated_base_gpu_id_rejects_invalid_namespaces(
    env, gpus_per_server, fallback, error
) -> None:
    """Invalid colocated GPU namespaces fail before SGLang starts."""
    from areal.engine.sglang_remote import _resolve_colocated_base_gpu_id

    with pytest.raises(ValueError, match=error):
        _resolve_colocated_base_gpu_id(env, gpus_per_server, fallback)


def test_sglang_uses_functional_health_check_by_default() -> None:
    from areal.engine.sglang_remote import SGLangBackend

    assert SGLangBackend().get_health_check_request().endpoint == "/health"


def test_sglang_awex_uses_metadata_readiness_check(monkeypatch) -> None:
    from areal.engine.sglang_remote import SGLangBackend

    backend = SGLangBackend()
    monkeypatch.setattr(
        "areal.engine.sglang_remote.SGLangConfig.build_cmd_from_args",
        lambda args: ["sglang.launch_server"],
    )
    monkeypatch.setattr(
        "areal.engine.sglang_remote.subprocess.Popen",
        lambda *args, **kwargs: SimpleNamespace(pid=1, poll=lambda: None),
    )

    backend.launch_server(
        {"model_path": "model", "awex_meta_server_addr": "127.0.0.1:1234"}
    )

    assert backend.get_health_check_request().endpoint == "/model_info"


def test_wait_for_server_raises_when_subprocess_exits() -> None:
    from areal.infra.remote_inf_engine import RemoteInfEngine

    engine = RemoteInfEngine(
        InferenceEngineConfig(setup_timeout=60),
        backend=SimpleNamespace(),
    )
    engine.check_health = lambda _: False
    process = SimpleNamespace(
        pid=123,
        args=["python3", "-m", "sglang.launch_server"],
        returncode=42,
        poll=lambda: 42,
    )

    with pytest.raises(RuntimeError, match="pid=123.*code 42"):
        engine._wait_for_server("127.0.0.1:1", process=process)


def test_awex_sglang_child_drops_training_ld_preload(monkeypatch) -> None:
    from areal.engine.sglang_remote import SGLangBackend

    backend = SGLangBackend()
    monkeypatch.setenv("LD_PRELOAD", "/tmp/torch_memory_saver.so")
    monkeypatch.setenv("TMS_INIT_ENABLE", "1")
    monkeypatch.setenv("TMS_INIT_ENABLE_CPU_BACKUP", "1")
    monkeypatch.delenv("AREAL_SGLANG_DROP_LD_PRELOAD", raising=False)
    monkeypatch.setenv("AWEX_META_SERVER_ADDR", "127.0.0.1:1234")

    captured = {}

    class Process:
        pid = 1

        def poll(self):
            return None

    def fake_popen(cmd, *, env, stdout, stderr):
        captured["cmd"] = cmd
        captured["env"] = env
        return Process()

    monkeypatch.setattr("areal.engine.sglang_remote.subprocess.Popen", fake_popen)
    monkeypatch.setattr(
        "areal.engine.sglang_remote.SGLangConfig.build_cmd_from_args",
        lambda args: ["sglang.launch_server"],
    )
    backend.launch_server({"model_path": "model"})

    assert "LD_PRELOAD" not in captured["env"]
    assert "TMS_INIT_ENABLE" not in captured["env"]
    assert "TMS_INIT_ENABLE_CPU_BACKUP" not in captured["env"]


def test_awex_sglang_child_enables_cuda_graph_memory_saver(monkeypatch) -> None:
    """AWEX enables graph region capture before the SGLang child starts."""
    from areal.engine.sglang_remote import SGLangBackend

    backend = SGLangBackend()
    monkeypatch.setenv("AWEX_META_SERVER_ADDR", "127.0.0.1:1234")
    monkeypatch.delenv("SGLANG_MEMORY_SAVER_CUDA_GRAPH", raising=False)
    captured = {}

    def fake_popen(cmd, *, env, stdout, stderr):
        captured["env"] = env
        return SimpleNamespace(pid=1, poll=lambda: None)

    monkeypatch.setattr("areal.engine.sglang_remote.subprocess.Popen", fake_popen)
    monkeypatch.setattr(
        "areal.engine.sglang_remote.SGLangConfig.build_cmd_from_args",
        lambda args: ["sglang.launch_server"],
    )

    backend.launch_server({"model_path": "model", "enable_memory_saver": True})

    assert captured["env"]["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] == "1"


def test_awex_sglang_child_preserves_dense_transfer_rank_base(monkeypatch) -> None:
    from areal.engine.sglang_remote import SGLangBackend

    captured = {}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    monkeypatch.setattr(
        "areal.engine.sglang_remote.SGLangConfig.build_cmd_from_args",
        lambda args: ["sglang.launch_server"],
    )
    monkeypatch.setattr(
        "areal.engine.sglang_remote.subprocess.Popen",
        lambda *args, **kwargs: captured.update(kwargs)
        or SimpleNamespace(pid=1, poll=lambda: None),
    )

    SGLangBackend().launch_server(
        {
            "model_path": "model",
            "awex_meta_server_addr": "127.0.0.1:1234",
            "base_gpu_id": 4,
            "_awex_gpus_per_server": 2,
        }
    )

    assert captured["env"]["AWEX_TRANSFER_RANK_BASE"] == "4"


def test_sglang_backend_propagates_admin_api_key_to_subprocess_env(monkeypatch) -> None:
    from areal.engine.sglang_remote import RemoteSGLangEngine

    captured = {}
    monkeypatch.delenv("SGLANG_ADMIN_API_KEY", raising=False)
    monkeypatch.setattr(
        "areal.engine.sglang_remote.SGLangConfig.build_cmd_from_args",
        lambda args: ["python3", "-m", "sglang.launch_server"],
    )
    monkeypatch.setattr(
        "areal.engine.sglang_remote.subprocess.Popen",
        lambda *args, **kwargs: captured.update(kwargs)
        or SimpleNamespace(pid=1, poll=lambda: None),
    )

    engine = RemoteSGLangEngine(
        InferenceEngineConfig(backend="sglang:d1", admin_api_key="test-sglang-admin")
    )
    engine._engine.backend.launch_server({"model_path": "model"})

    assert captured["env"]["SGLANG_ADMIN_API_KEY"] == "test-sglang-admin"


def test_apply_admin_api_key_from_env_populates_sglang_v1_server_args(
    monkeypatch,
) -> None:
    from areal.v2.inference_service.sglang.launch_server import (
        apply_admin_api_key_from_env,
    )

    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "env-admin-key")

    v1_args = SimpleNamespace(admin_api_key=None)
    assert apply_admin_api_key_from_env(v1_args) is True
    assert v1_args.admin_api_key == "env-admin-key"

    explicit_args = SimpleNamespace(admin_api_key="cli-admin-key")
    assert apply_admin_api_key_from_env(explicit_args) is False
    assert explicit_args.admin_api_key == "cli-admin-key"

    legacy_args = SimpleNamespace(model_path="model")
    assert apply_admin_api_key_from_env(legacy_args) is False
    assert not hasattr(legacy_args, "admin_api_key")


def test_remote_inf_engine_sends_admin_auth_header_on_control_requests(
    monkeypatch,
) -> None:
    from areal.infra.remote_inf_engine import HttpRequest, RemoteInfEngine

    captured_sessions: list[dict] = []
    captured_requests: list[tuple[str, str]] = []

    class FakeClientSession:
        def __init__(self, *args, **kwargs):
            captured_sessions.append(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    async def fake_arequest_with_retry(*, addr, endpoint, **kwargs):
        captured_requests.append((addr, endpoint))
        return {}

    monkeypatch.setattr(
        "areal.infra.remote_inf_engine.aiohttp.ClientSession", FakeClientSession
    )
    monkeypatch.setattr(
        "areal.infra.remote_inf_engine.arequest_with_retry", fake_arequest_with_retry
    )

    engine = RemoteInfEngine(
        InferenceEngineConfig(admin_api_key="secret-admin-key"),
        backend=SimpleNamespace(),
    )
    engine.addresses = ["127.0.0.1:30000"]
    engine._run_request_on_all_servers(
        HttpRequest(endpoint="/pause_generation", payload={})
    )

    assert captured_requests == [("127.0.0.1:30000", "/pause_generation")]
    assert captured_sessions[0]["headers"] == {
        "Authorization": "Bearer secret-admin-key"
    }


def _dummy_reward_fn(*args, **kwargs):
    """Dummy reward function for testing."""
    return 1.0


@pytest.fixture(
    params=[
        pytest.param({"backend": "vllm", "method": "init"}, marks=pytest.mark.vllm),
        pytest.param({"backend": "sglang", "method": "init"}, marks=pytest.mark.sglang),
        pytest.param(
            {"backend": "vllm", "method": "from_pretrained"},
            marks=pytest.mark.vllm_from_pretrained,
        ),
        pytest.param(
            {"backend": "sglang", "method": "from_pretrained"},
            marks=pytest.mark.sglang_from_pretrained,
        ),
    ],
    scope="module",
)
def inference_engine(request):
    """Fixture for remote inference engines only (vLLM and SGLang)."""
    backend = request.param["backend"]
    method = request.param["method"]

    # Skip if vLLM is not installed
    if backend == "vllm" and not IS_VLLM_INSTALLED:
        pytest.skip("vLLM is not installed")

    from areal.utils import seeding

    expr_name = f"test_remote_{backend}_engine"
    trial_name = "trial_0"

    seeding.set_random_seed(1, expr_name)

    dist_port = network.find_free_ports(1)[0]
    host = network.gethostip()

    # Configure SGLang (only when sglang is installed)
    sglang_args = None
    if IS_SGLANG_INSTALLED:
        sglang_config = SGLangConfig(
            skip_tokenizer_init=True,
            model_path=MODEL_PATH,
            mem_fraction_static=0.2,
            context_length=128,
        )
        sglang_args = SGLangConfig.build_args(
            sglang_config=sglang_config,
            tp_size=1,
            base_gpu_id=0,
            dist_init_addr=f"{host}:{dist_port}",
        )

    # Configure vLLM
    vllm_config = vLLMConfig(
        skip_tokenizer_init=False,
        model=MODEL_PATH,
        gpu_memory_utilization=0.2,
        max_model_len=128,
        enforce_eager=True,  # reduce launch overhead
    )
    vllm_args = vLLMConfig.build_args(
        vllm_config=vllm_config,
        tp_size=1,
        pp_size=1,
    )

    # Launch remote server and initialize engine
    if backend == "vllm":
        from areal.engine import RemotevLLMEngine

        engine_class = RemotevLLMEngine
        server_args = vllm_args
    else:  # sglang
        if not IS_SGLANG_INSTALLED:
            pytest.skip("SGLang is not installed")
        from areal.engine.sglang_remote import RemoteSGLangEngine

        engine_class = RemoteSGLangEngine
        server_args = sglang_args
    if method == "init":
        # Create engine instance for server management
        temp_config = InferenceEngineConfig(
            backend="sglang:d1",
            experiment_name=expr_name,
            trial_name=trial_name,
            setup_timeout=360,
        )
        server_manager = engine_class(temp_config)
    else:
        server_manager = engine_class.from_pretrained(
            tokenizer_path=MODEL_PATH,
            dp_size=1,
            experiment_name=expr_name,
            trial_name=trial_name,
            setup_timeout=360,
        )

    try:
        # Launch server via engine API
        server_info = server_manager.launch_server(server_args)

        # Set environment for remote engine
        os.environ["AREAL_LLM_SERVER_ADDRS"] = f"{server_info.host}:{server_info.port}"

        yield {
            "engine_class": engine_class,
            "expr_name": expr_name,
            "trial_name": trial_name,
            "host": host,
            "port": server_info.port,
        }
    finally:
        # Cleanup using engine API
        server_manager.destroy()


# ============================================================================
# Unified Tests
# ============================================================================


@pytest.mark.parametrize("n_samples", [1, 2, 4])
@pytest.mark.slow
@pytest.mark.ci
def test_rollout(inference_engine, n_samples):
    """Test engine rollout with different sample sizes."""
    from areal.workflow import RLVRWorkflow

    config = InferenceEngineConfig(
        backend="sglang:d1",
        experiment_name=inference_engine["expr_name"],
        trial_name=inference_engine["trial_name"],
        max_concurrent_rollouts=2,
        consumer_batch_size=2,
        enable_rollout_tracing=True,
        setup_timeout=360,
        max_head_offpolicyness=int(1e10),
    )

    engine = inference_engine["engine_class"](config)
    engine.initialize()

    gconfig = GenerationHyperparameters(max_new_tokens=16, greedy=False)
    tokenizer = load_hf_tokenizer(MODEL_PATH)

    workflow = RLVRWorkflow(
        reward_fn=_dummy_reward_fn,
        gconfig=gconfig,
        tokenizer=tokenizer,
        enable_thinking=False,
    )

    data = {
        "messages": [{"role": "user", "content": "Hello, how are you?"}],
    }
    result = engine.rollout_batch([data] * 2, workflow=workflow, group_size=n_samples)
    assert isinstance(result, list)
    concatenated = concat_padded_tensors(result)
    bs = get_batch_size(concatenated)
    assert bs == 2 * n_samples

    class NullWorkflow(RolloutWorkflow):
        async def arun_episode(self, engine, data):
            return None

    # Test workflow returning None
    result = engine.rollout_batch(
        [data] * 2,
        workflow=NullWorkflow(),
    )
    assert result == []

    engine.destroy()
    assert not dist.is_initialized()


@pytest.mark.parametrize("ofp", [0, 1, 4, 16])
@pytest.mark.parametrize("bs", [2, 4])
@pytest.mark.parametrize("n_samples", [2, 1])
@pytest.mark.slow
@pytest.mark.ci
def test_staleness_control(inference_engine, bs, ofp, n_samples):
    """Test engine staleness control mechanism."""
    from areal.workflow import RLVRWorkflow

    config = InferenceEngineConfig(
        backend="sglang:d1",
        experiment_name=inference_engine["expr_name"],
        trial_name=inference_engine["trial_name"],
        consumer_batch_size=bs,
        max_head_offpolicyness=ofp,
        enable_rollout_tracing=True,
        setup_timeout=360,
    )

    engine = inference_engine["engine_class"](config)
    engine.initialize()

    gconfig = GenerationHyperparameters(max_new_tokens=2, greedy=False)
    tokenizer = load_hf_tokenizer(MODEL_PATH)

    workflow = RLVRWorkflow(
        reward_fn=_dummy_reward_fn,
        gconfig=gconfig,
        tokenizer=tokenizer,
        enable_thinking=False,
    )
    data = {
        "messages": [{"role": "user", "content": "Hello, how are you?"}],
    }
    for _ in range(bs * 2):
        engine.submit(data, workflow=workflow, group_size=n_samples)

    if ofp < 1:
        # Due to controlled offpolicyness, not all requests are committed
        with pytest.raises(TimeoutError):
            engine.wait(count=bs * 2, timeout=10)
    else:
        results = engine.wait(count=bs * 2, timeout=10)
        result = concat_padded_tensors([r for r in results if r is not None])
        assert result["attention_mask"].shape[0] == bs * 2 * n_samples

    # Update model version
    engine.set_version(1)
    print("Updated model version", flush=True)

    # submit again
    for _ in range(bs * 2):
        engine.submit(data, workflow=workflow, group_size=n_samples)

    if ofp < 2:
        # Due to controlled offpolicyness, not all requests are committed
        with pytest.raises(TimeoutError):
            engine.wait(count=bs * 4, timeout=5)
    else:
        # 2 * bs samples haved been retrived above
        results_list = engine.wait(count=bs * 2, timeout=5)
        results = concat_padded_tensors([r for r in results_list if r is not None])
        assert results["attention_mask"].shape[0] == bs * 2 * n_samples

    engine.destroy()
    assert not dist.is_initialized()


@pytest.mark.slow
@pytest.mark.ci
def test_wait_for_task(inference_engine):
    """Test wait_for_task functionality with real inference engines."""
    from areal.workflow import RLVRWorkflow

    config = InferenceEngineConfig(
        backend="sglang:d1",
        experiment_name=inference_engine["expr_name"],
        trial_name=inference_engine["trial_name"],
        max_concurrent_rollouts=8,
        consumer_batch_size=4,
        setup_timeout=360,
        max_head_offpolicyness=int(1e10),
    )

    engine = inference_engine["engine_class"](config)
    engine.initialize()

    gconfig = GenerationHyperparameters(max_new_tokens=8, greedy=False, n_samples=1)
    tokenizer = load_hf_tokenizer(MODEL_PATH)

    workflow = RLVRWorkflow(
        reward_fn=_dummy_reward_fn,
        gconfig=gconfig,
        tokenizer=tokenizer,
        enable_thinking=False,
    )

    data = {"messages": [{"role": "user", "content": "Hello"}]}

    # Test 1: Wait for specific task
    task_id1 = engine.submit(data, workflow=workflow)
    task_id2 = engine.submit(data, workflow=workflow)
    task_id3 = engine.submit(data, workflow=workflow)

    result2 = engine.wait_for_task(task_id2, timeout=30.0)
    assert result2 is not None
    assert isinstance(result2, dict)

    result1 = engine.wait_for_task(task_id1, timeout=30.0)
    assert result1 is not None

    result3 = engine.wait_for_task(task_id3, timeout=30.0)
    assert result3 is not None

    # Test 2: Invalid task_id raises ValueError
    with pytest.raises(ValueError, match="never submitted"):
        engine.wait_for_task(999999, timeout=1.0)

    # Test 3: Timeout with raise_timeout=False returns None
    slow_task_id = engine.submit(data, workflow=workflow)
    # Immediately try to get it with very short timeout
    result = engine.wait_for_task(slow_task_id, timeout=0.001, raise_timeout=False)
    # Should timeout and return None (task hasn't completed yet)
    # But if it completed fast, that's ok too
    if result is None:
        # Now get it for real
        result = engine.wait_for_task(slow_task_id, timeout=30.0)
        assert result is not None

    # Test 4: Mix wait_for_task with regular wait()
    task_ids = [engine.submit(data, workflow=workflow) for _ in range(4)]

    # Get specific task
    specific_result = engine.wait_for_task(task_ids[1], timeout=30.0)
    assert specific_result is not None

    # Get remaining 3 with regular wait()
    remaining = engine.wait(count=3, timeout=30.0)
    assert len(remaining) == 3
    assert all(r is not None for r in remaining)

    engine.destroy()
    assert not dist.is_initialized()


@pytest.mark.slow
@pytest.mark.ci
def test_disk_update_weights_from_fsdp_engine(tmp_path_factory, inference_engine):
    """Test disk-based weight updates from FSDP engine to inference engine."""

    # setup FSDP engine
    from areal.api import FinetuneSpec
    from areal.api.cli_args import OptimizerConfig, TrainEngineConfig
    from areal.engine import FSDPEngine

    os.environ["WORLD_SIZE"] = "1"
    os.environ["RANK"] = "0"
    os.environ["LOCAL_RANK"] = "0"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "7777"

    engine_config = TrainEngineConfig(
        backend="fsdp:d1",
        experiment_name=inference_engine["expr_name"],
        trial_name=inference_engine["trial_name"],
        path=MODEL_PATH,
        optimizer=OptimizerConfig(),
    )
    train_engine = FSDPEngine(engine_config)
    train_engine.create_process_group()
    inf_engine = None
    try:
        ft_spec = FinetuneSpec(
            total_train_epochs=1, dataset_size=100, train_batch_size=2
        )
        train_engine.initialize(None, ft_spec)
        train_engine.model_version = 100

        # setup name resolve
        import areal.utils.name_resolve as name_resolve
        from areal.api.cli_args import NameResolveConfig

        nfs_record_root = tmp_path_factory.mktemp("nfs_record_path")
        name_resolve_config = NameResolveConfig(
            type="nfs", nfs_record_root=nfs_record_root
        )
        name_resolve.reconfigure(name_resolve_config)

        config = InferenceEngineConfig(
            backend="sglang:d1",
            experiment_name=inference_engine["expr_name"],
            trial_name=inference_engine["trial_name"],
        )
        # initialize inference engine
        inf_engine = inference_engine["engine_class"](config)
        inf_engine.initialize()
        inf_engine.set_version(100)

        # test update weights
        path = tmp_path_factory.mktemp("update_weights_from_disk")
        update_weight_meta = WeightUpdateMeta(type="disk", path=str(path))
        train_engine.connect_engine(inf_engine, update_weight_meta)
        train_engine.set_version(100)
        train_engine.update_weights(update_weight_meta)
    finally:
        train_engine.destroy()
        if inf_engine is not None:
            inf_engine.destroy()
        assert not dist.is_initialized()
