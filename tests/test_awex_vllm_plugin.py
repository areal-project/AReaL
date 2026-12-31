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
    assert captured["env"]["VLLM_SERVER_DEV_MODE"] == "1"


def test_launch_server_explicit_awex_colocation(monkeypatch):
    key = "CUDA_VISIBLE_DEVICES"
    monkeypatch.setattr(
        vllm_remote_module,
        "current_platform",
        SimpleNamespace(device_type="cuda", device_control_env_var=key),
    )
    monkeypatch.setenv(key, "4,5,6,7")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "4,5,6,7")
    captured = _launch(
        monkeypatch,
        {
            "model": "m",
            "awex_colocate_mode": True,
            "awex_meta_server_addr": "10.0.0.1:1234",
            "base_gpu_id": 2,
            "_awex_transfer_rank_base": 6,
            "_awex_gpus_per_server": 2,
        },
    )
    assert captured["env"][key] == "6,7"
    assert "HIP_VISIBLE_DEVICES" not in captured["env"]
    assert captured["env"]["AWEX_TRANSFER_RANK_BASE"] == "6"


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


class _AwexPluginFinder:
    """Serve ``awex.vllm_plugin``, importable only through the legacy vLLM path."""

    def __init__(self, registered):
        self.registered = registered

    def find_spec(self, name, path=None, target=None):
        import importlib.util

        if name != "awex.vllm_plugin":
            return None
        return importlib.util.spec_from_loader(name, self)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        if "vllm.entrypoints.openai.engine.protocol" not in sys.modules:
            raise ImportError("No module named 'vllm.entrypoints.openai.engine'")
        module.register_awex_plugin = lambda: self.registered.append(True)


def test_awex_plugin_loads_after_vllm_moved_its_protocol(monkeypatch):
    awex = ModuleType("awex")
    awex.__path__ = []
    protocol = ModuleType("vllm.entrypoints.serve.engine.protocol")
    for name in (
        "vllm",
        "vllm.entrypoints",
        "vllm.entrypoints.serve",
        "vllm.entrypoints.serve.engine",
    ):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.serve.engine.protocol", protocol)
    monkeypatch.setitem(sys.modules, "awex", awex)
    monkeypatch.delitem(sys.modules, "awex.vllm_plugin", raising=False)
    monkeypatch.delitem(
        sys.modules, "vllm.entrypoints.openai.engine.protocol", raising=False
    )
    registered = []
    monkeypatch.setattr(
        sys, "meta_path", [_AwexPluginFinder(registered), *sys.meta_path]
    )

    vllm_plugin.load_awex_vllm_plugin()

    assert registered == [True]
    assert sys.modules["vllm.entrypoints.openai.engine.protocol"] is protocol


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


def _model(tied):
    embed = SimpleNamespace(weight=object())
    lm_head = embed if tied else SimpleNamespace(weight=object())
    return SimpleNamespace(
        model=SimpleNamespace(embed_tokens=embed),
        lm_head=lm_head,
        config=SimpleNamespace(tie_word_embeddings=False),
    )


def test_tie_flag_follows_vllm_tying_lm_head_to_the_embedding():
    tied, untied = _model(tied=True), _model(tied=False)

    assert vllm_plugin.tie_embeddings_flag_in_worker(tied, model_context={})
    assert tied.config.tie_word_embeddings is True
    assert not vllm_plugin.tie_embeddings_flag_in_worker(untied, model_context={})
    assert untied.config.tie_word_embeddings is False


class _Client:
    def __init__(self):
        self.objects = {}

    def put_object(self, key, value):
        self.objects[key] = value


def test_a_failed_reader_rejects_the_update_on_every_gpu(monkeypatch):
    common = ModuleType("awex.util.common")
    common.get_ip_address = lambda: "10.0.0.1"
    for name in ("awex", "awex.util"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "awex.util.common", common)
    monkeypatch.setattr(vllm_plugin, "resolve_physical_gpu_id", lambda i: i + 4)

    driver = object.__new__(vllm_plugin.AwexVLLMColocateDriver)
    driver._client = _Client()
    driver._engine_rank = 1
    driver._instance_world_size = 2
    driver._next_version = lambda: 3

    def fail():
        raise ValueError("missing_on_infer=['lm_head.weight']")

    driver._publish_infer_conf = fail
    driver._run()

    assert sorted(driver._client.objects) == [
        "weights_update_finished_10.0.0.1_4_3",
        "weights_update_finished_10.0.0.1_5_3",
    ]
    for ack in driver._client.objects.values():
        assert ack["ok"] is False
        assert "ValueError" in ack["error"]
