from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

import areal.engine.sglang_remote as sglang_remote_module
import areal.engine.vllm_remote as vllm_remote_module
from areal.engine.sglang_remote import SGLangBackend
from areal.engine.vllm_remote import VLLMBackend
from areal.trainer.rl_trainer import PPOTrainer

_PLACEMENT = {"_awex_gpus_per_server": 2, "base_gpu_id": 2, "nccl_port": 31000}


@pytest.fixture(autouse=True)
def _cuda_device_mask(monkeypatch):
    # The CPU platform has no device mask; placement only runs on accelerators.
    monkeypatch.setattr(
        vllm_remote_module.current_platform,
        "device_control_env_var",
        "CUDA_VISIBLE_DEVICES",
    )


def _consume(server_args, env):
    return VLLMBackend()._consume_colocation_placement(server_args, env)


def test_placement_keys_never_reach_the_vllm_command(monkeypatch):
    captured = {}

    def fake_popen(cmd, env, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = env
        return SimpleNamespace()

    monkeypatch.setattr(vllm_remote_module.subprocess, "Popen", fake_popen)
    monkeypatch.delenv("VLLM_PORT", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.delenv("SLURM_LOCALID", raising=False)
    VLLMBackend().launch_server({"model": "m", **_PLACEMENT})

    cmd = " ".join(captured["cmd"])
    assert "base-gpu-id" not in cmd
    assert "nccl-port" not in cmd
    assert "awex-gpus-per-server" not in cmd
    assert captured["env"]["VLLM_PORT"] == "31000"


def test_base_gpu_id_indexes_the_visible_devices():
    env = {"CUDA_VISIBLE_DEVICES": "4,5,6,7"}

    args = _consume({"model": "m", **_PLACEMENT}, env)

    assert args == {"model": "m"}
    assert env["CUDA_VISIBLE_DEVICES"] == "6,7"


def test_base_gpu_id_is_a_device_ordinal_without_a_mask():
    env = {}

    _consume(dict(_PLACEMENT), env)

    assert env["CUDA_VISIBLE_DEVICES"] == "2,3"


def test_a_pinned_single_device_is_left_alone():
    env = {"CUDA_VISIBLE_DEVICES": "5"}

    _consume({"_awex_gpus_per_server": 1, "base_gpu_id": 0}, env)

    assert env["CUDA_VISIBLE_DEVICES"] == "5"


def test_an_isolated_device_namespace_starts_at_its_first_device():
    # Same rule as SGLang: a mask exactly one server wide is already the placement.
    env = {"CUDA_VISIBLE_DEVICES": "4,5"}

    _consume(dict(_PLACEMENT), env)

    assert env["CUDA_VISIBLE_DEVICES"] == "4,5"


def test_a_pinned_single_device_cannot_host_a_tensor_parallel_server():
    with pytest.raises(ValueError, match="needs devices"):
        _consume(dict(_PLACEMENT), {"CUDA_VISIBLE_DEVICES": "5"})


def test_placement_beyond_the_visible_devices_is_rejected():
    with pytest.raises(ValueError, match="needs devices"):
        _consume(dict(_PLACEMENT), {"CUDA_VISIBLE_DEVICES": "4,5,6"})


def test_an_explicit_vllm_port_is_kept():
    env = {"VLLM_PORT": "40000"}

    _consume({"nccl_port": 31000}, env)

    assert env["VLLM_PORT"] == "40000"


def _launch_env(monkeypatch, module, backend, server_args):
    captured = {}

    def fake_popen(cmd, env, **kwargs):
        captured.update(env)
        return SimpleNamespace(pid=1, poll=lambda: None)

    monkeypatch.setattr(module.subprocess, "Popen", fake_popen)
    backend.launch_server(server_args)
    return captured


@pytest.mark.parametrize(
    ("sleep_mode", "user_value", "expected"),
    [(True, None, "1"), (True, "0", "0"), (False, None, None)],
)
def test_vllm_sleep_mode_enables_the_sleep_endpoints(
    monkeypatch, sleep_mode, user_value, expected
):
    name = "VLLM_SERVER_DEV_MODE"
    monkeypatch.delenv(name, raising=False)
    if user_value is not None:
        monkeypatch.setenv(name, user_value)

    env = _launch_env(
        monkeypatch,
        vllm_remote_module,
        VLLMBackend(),
        {"model": "m", "enable_sleep_mode": sleep_mode},
    )

    assert env.get(name) == expected


@pytest.mark.parametrize(
    ("memory_saver", "user_value", "expected"),
    [(True, None, "false"), (True, "true", "true"), (False, None, None)],
)
def test_sglang_health_does_not_generate_when_memory_can_be_released(
    monkeypatch, memory_saver, user_value, expected
):
    name = "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"
    monkeypatch.delenv(name, raising=False)
    if user_value is not None:
        monkeypatch.setenv(name, user_value)

    env = _launch_env(
        monkeypatch,
        sglang_remote_module,
        SGLangBackend(),
        {"model_path": "m", "enable_memory_saver": memory_saver},
    )

    assert env.get(name) == expected


def _trainer(offload_rollout: bool, backend: str):
    trainer = object.__new__(PPOTrainer)
    trainer._should_offload_rollout = offload_rollout
    trainer.rollout_alloc = SimpleNamespace(backend=backend)
    trainer.config = SimpleNamespace(
        actor=SimpleNamespace(_version="v1", weight_update_mode="disk")
    )
    trainer.critic = None
    trainer.eval_rollout = None
    manager = Mock()
    trainer.actor = manager.actor
    trainer.rollout = manager.rollout
    return trainer, manager


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
def test_colocated_disk_update_wakes_the_weight_pool_around_the_load(backend):
    trainer, manager = _trainer(offload_rollout=True, backend=backend)
    meta = SimpleNamespace(type="disk")

    trainer._update_weights_and_publish_version(meta, new_version=3)

    assert manager.mock_calls[:3] == [
        call.rollout.onload(tags=["weights"]),
        call.actor.update_weights(meta),
        call.rollout.offload(tags=["weights"]),
    ]


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
def test_the_weight_pool_is_released_even_when_the_load_fails(backend):
    trainer, manager = _trainer(offload_rollout=True, backend=backend)
    manager.actor.update_weights.side_effect = RuntimeError("load failed")

    with pytest.raises(RuntimeError, match="load failed"):
        trainer._update_weights_and_publish_version(
            SimpleNamespace(type="disk"), new_version=3
        )

    manager.rollout.offload.assert_called_once_with(tags=["weights"])


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
def test_a_separated_rollout_is_not_woken(backend):
    trainer, manager = _trainer(offload_rollout=False, backend=backend)

    trainer._update_weights_and_publish_version(
        SimpleNamespace(type="xccl"), new_version=3
    )

    manager.rollout.onload.assert_not_called()
    manager.rollout.offload.assert_not_called()


class _FakeTMS:
    def __init__(self):
        self.calls = []

    def pause(self):
        self.calls.append("pause")

    def resume(self):
        self.calls.append("resume")


@pytest.mark.parametrize("engine_path", ["fsdp", "megatron"])
def test_offload_and_onload_are_idempotent(monkeypatch, engine_path):
    if engine_path == "fsdp":
        import areal.engine.fsdp_engine as module

        engine = object.__new__(module.FSDPEngine)
    else:
        pytest.importorskip("megatron.core")
        import areal.engine.megatron_engine as module

        engine = object.__new__(module.MegatronEngine)
        engine._weight_residency = None
    tms = _FakeTMS()
    monkeypatch.setattr(module, "torch_memory_saver", tms)
    monkeypatch.setenv("TMS_INIT_ENABLE", "1")

    engine.is_offload = True
    engine.offload()
    engine.is_offload = False
    engine.onload()

    assert tms.calls == []
