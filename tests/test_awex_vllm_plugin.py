import sys
from types import ModuleType, SimpleNamespace

import areal.engine.vllm_remote as vllm_remote_module
from areal.engine.awex.plugins import vllm_plugin
from areal.engine.vllm_remote import VLLMBackend


def _launch(monkeypatch, server_args):
    captured = {}

    def fake_popen(cmd, env, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = env
        return SimpleNamespace()

    monkeypatch.setattr(vllm_remote_module.subprocess, "Popen", fake_popen)
    VLLMBackend().launch_server(server_args)
    return captured


def test_launch_server_moves_awex_args_to_env(monkeypatch):
    captured = _launch(
        monkeypatch,
        {
            "model": "m",
            "awex_colocate_mode": True,
            "awex_meta_server_addr": "10.0.0.1:1234",
            "_awex_transfer_rank_base": 4,
        },
    )

    assert not any("awex" in part for part in captured["cmd"])
    assert captured["env"]["AWEX_META_SERVER_ADDR"] == "10.0.0.1:1234"
    assert captured["env"]["AWEX_TRANSFER_RANK_BASE"] == "4"


def test_launch_server_without_awex_sets_no_awex_env(monkeypatch):
    monkeypatch.delenv("AWEX_META_SERVER_ADDR", raising=False)

    captured = _launch(monkeypatch, {"model": "m"})

    assert "AWEX_META_SERVER_ADDR" not in captured["env"]
    assert "AWEX_TRANSFER_RANK_BASE" not in captured["env"]


def test_abort_all_requests_pauses_generation():
    req = VLLMBackend().get_abort_all_request()

    assert req.endpoint == "/areal_pause_generation"
    assert req.method == "POST"


def _install_fake_registry(monkeypatch, models):
    registry = ModuleType("awex.models.registry")
    registry.ModelRegistry = SimpleNamespace(models=models)
    for name, module in (
        ("awex", ModuleType("awex")),
        ("awex.models", ModuleType("awex.models")),
        ("awex.models.registry", registry),
    ):
        monkeypatch.setitem(sys.modules, name, module)


def test_register_vllm_converters_reuses_sglang_converter(monkeypatch):
    sglang_qwen3, custom_vllm, ling = object(), object(), object()
    models = {
        "Qwen3ForCausalLM": {"sglang_converter": sglang_qwen3},
        "Qwen3MoeForCausalLM": {
            "sglang_converter": object(),
            "vllm_converter": custom_vllm,
        },
        "BailingMoeForCausalLM": {"sglang_converter": ling},
    }
    _install_fake_registry(monkeypatch, models)

    vllm_plugin.register_vllm_converters()

    assert models["Qwen3ForCausalLM"]["vllm_converter"] is sglang_qwen3
    assert models["Qwen3MoeForCausalLM"]["vllm_converter"] is custom_vllm
    assert "vllm_converter" not in models["BailingMoeForCausalLM"]


def test_awex_execute_sees_the_unwrapped_model(monkeypatch):
    class WorkerBase:
        def awex_execute(self, task):
            return task(self.model_runner.model)

    worker_base = ModuleType("vllm.v1.worker.worker_base")
    worker_base.WorkerBase = WorkerBase
    for name in ("vllm", "vllm.v1", "vllm.v1.worker"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.worker_base", worker_base)

    raw, wrapper = object(), object()
    runner = SimpleNamespace(model=wrapper, get_model=lambda: raw)
    worker = WorkerBase()
    worker.model_runner = runner

    vllm_plugin._unwrap_model_for_awex_execute()
    patched = WorkerBase.awex_execute
    vllm_plugin._unwrap_model_for_awex_execute()

    assert WorkerBase.awex_execute is patched
    assert worker.awex_execute(lambda model: model) is raw
    assert runner.model is wrapper
