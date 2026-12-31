# SPDX-License-Identifier: Apache-2.0

import gc
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace

import pytest
import torch

from areal.api.cli_args import MegatronEngineConfig, PPOActorConfig
from areal.engine.awex.adapters.sglang_adapter import (
    AwexSGLangAdapter,
    _get_legacy_awex_hf_config,
    _get_router_dtype,
    _PhysicalDeviceMetaServerClient,
)
from areal.engine.awex.memory_saver import patch_tms_hook_mode
from areal.engine.awex.metadata import serialize_metadata_gc
from areal.engine.awex.plugins.sglang_plugin import (
    AwexSchedulerPlugin,
    _load_sglang_plugins_if_available,
    _resolve_transfer_rank,
    _writer_version_key,
)


def _mock_sglang_embedding_cache(monkeypatch, version, cache):
    import sys

    import areal.engine.awex.plugins.sglang_plugin as plugin_module

    cache_module = (
        "sglang.srt.managers.mm_schedule"
        if version == "0.5.19.dev125+g119b5ffe4"
        or plugin_module.pkg_version.compare_versions(version, "0.5.20") >= 0
        else "sglang.srt.managers.mm_utils"
    )
    monkeypatch.setattr(plugin_module, "find_spec", lambda _: None)
    monkeypatch.setattr(plugin_module.pkg_version, "get_version", lambda name: version)
    monkeypatch.setitem(
        sys.modules, cache_module, SimpleNamespace(embedding_cache=cache)
    )


def test_load_sglang_plugins_accepts_runtime_without_registry(monkeypatch):
    import areal.engine.awex.plugins.sglang_plugin as plugin_module

    def _missing_registry(name):
        assert name == "sglang.srt.plugins"
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(plugin_module.importlib, "import_module", _missing_registry)

    assert _load_sglang_plugins_if_available() is False


def test_event_loop_patch_supports_current_metrics_api():
    class Scheduler:
        def __init__(self):
            self.forward_ct_decode = 7
            self.event_loop_overlap = lambda: None
            self.event_loop_normal = lambda: None
            self.calls = []

        def report_decode_stats(
            self, can_run_cuda_graph, running_batch=None, num_accepted_tokens=0
        ):
            self.calls.append((can_run_cuda_graph, running_batch, num_accepted_tokens))

    scheduler = Scheduler()
    AwexSchedulerPlugin(scheduler)._patch_event_loop()
    scheduler.report_decode_stats(True, running_batch=object(), num_accepted_tokens=3)

    assert scheduler._areal_awex_last_decode_stats_ct == 7
    assert scheduler.calls[0][0] is True
    assert scheduler.calls[0][2] == 3


def test_native_scheduler_hook_preserves_loops_and_runs_once(monkeypatch):
    class Scheduler:
        _engine_paused = False

        def _apply_war_barrier(self):
            pass

        def event_loop_overlap(self):
            pass

        def event_loop_normal(self):
            pass

        def process_input_requests(self, requests):
            self._engine_paused = requests == ["pause"]
            return "processed"

    scheduler = Scheduler()
    native_overlap = scheduler.event_loop_overlap
    native_normal = scheduler.event_loop_normal
    plugin = AwexSchedulerPlugin(scheduler)
    calls = []
    monkeypatch.setattr(plugin, "process_awex_queue", lambda: calls.append(True))
    plugin._patch_event_loop()
    plugin._patch_event_loop()
    assert scheduler.process_input_requests([]) == "processed"
    assert calls == []
    assert scheduler.process_input_requests(["pause"]) == "processed"
    assert calls == [True]
    assert scheduler.event_loop_overlap == native_overlap
    assert scheduler.event_loop_normal == native_normal


def test_awex_config_preserves_nested_router_and_vision_metadata(monkeypatch):
    import areal.engine.awex.adapters.sglang_adapter as reader

    composite = object()

    def serialize(config):
        assert config is composite
        return {
            "text_config": {"router_dtype": "fp32"},
            "vision_config": {"hidden_size": 64},
        }

    monkeypatch.setattr(reader, "simple_hf_config", serialize)
    config = _get_legacy_awex_hf_config(
        SimpleNamespace(config=object()),
        SimpleNamespace(model_config=SimpleNamespace(hf_config=composite)),
    )
    assert config.vision_config.hidden_size == 64
    assert _get_router_dtype(config) == "fp32"
    assert config.architectures == ["SimpleNamespace"]


def test_v0520_adapter_uses_scheduler_parallel_gpu_id(monkeypatch):
    adapter = object.__new__(AwexSGLangAdapter)
    adapter._scheduler = SimpleNamespace(
        server_args=SimpleNamespace(tp_size=1, pp_size=1, dp_size=1),
        ps=SimpleNamespace(gpu_id=2, tp_rank=0, pp_rank=0),
    )
    adapter._legacy_instance_world_size = None
    adapter._legacy_instance_local_rank = None
    monkeypatch.setenv("LOCAL_RANK", "7")

    assert adapter._get_model_context()["local_rank"] == 2


def test_v0520_adapter_releases_memory_through_weight_updater(monkeypatch):
    import sys

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.io_struct",
        SimpleNamespace(
            ReleaseMemoryOccupationReqInput=lambda tags: SimpleNamespace(tags=tags),
            ResumeMemoryOccupationReqInput=lambda tags: SimpleNamespace(tags=tags),
        ),
    )
    calls = []
    updater = SimpleNamespace(
        release_memory_occupation=lambda req: calls.append(("release", req.tags)),
        resume_memory_occupation=lambda req: calls.append(("resume", req.tags)),
    )
    adapter = object.__new__(AwexSGLangAdapter)
    adapter._scheduler = SimpleNamespace(weight_updater=updater)
    adapter._released_tags = set()

    adapter.release_memory(["kv_cache"])
    adapter.release_memory(["kv_cache"])
    adapter.resume_memory(["kv_cache"])

    assert calls == [("release", ["kv_cache"]), ("resume", ["kv_cache"])]


def test_v0520_adapter_prefers_scheduler_plugin_memory_wrappers(monkeypatch):
    import sys

    class ReleaseOutput:
        pass

    class ResumeOutput:
        pass

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.io_struct",
        SimpleNamespace(
            ReleaseMemoryOccupationReqInput=lambda tags: SimpleNamespace(tags=tags),
            ResumeMemoryOccupationReqInput=lambda tags: SimpleNamespace(tags=tags),
            ReleaseMemoryOccupationReqOutput=ReleaseOutput,
            ResumeMemoryOccupationReqOutput=ResumeOutput,
        ),
    )

    calls = []

    class Updater:
        def __init__(self):
            # Simulate kv_cache already offloaded by an earlier path so the
            # plugin's idempotency filter must intercept duplicate releases.
            self.offload_tags = {"kv_cache"}

        def release_memory_occupation(self, req):
            calls.append(("raw_release", list(req.tags)))
            self.offload_tags.update(req.tags)

        def resume_memory_occupation(self, req):
            calls.append(("raw_resume", list(req.tags)))
            self.offload_tags.difference_update(req.tags)

    updater = Updater()
    scheduler = SimpleNamespace(weight_updater=updater)
    AwexSchedulerPlugin(scheduler)._patch_memory_transitions()

    adapter = object.__new__(AwexSGLangAdapter)
    adapter._scheduler = scheduler
    adapter._released_tags = set()

    # Must go through scheduler.release_memory_occupation (which sees kv_cache
    # is already in updater.offload_tags and skips raw_release).
    adapter.release_memory(["kv_cache"])
    assert calls == []

    # Resuming through adapter must still invoke scheduler.resume_memory_occupation.
    adapter.resume_memory(["kv_cache"])
    assert calls == [("raw_resume", ["kv_cache"])]
    assert updater.offload_tags == set()


def test_memory_transitions_are_idempotent(monkeypatch):
    import sys

    class ReleaseOutput:
        pass

    class ResumeOutput:
        pass

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.io_struct",
        SimpleNamespace(
            ReleaseMemoryOccupationReqOutput=ReleaseOutput,
            ResumeMemoryOccupationReqOutput=ResumeOutput,
        ),
    )

    class Scheduler:
        def __init__(self):
            self.offload_tags = set()
            self.calls = []

        def release_memory_occupation(self, request):
            self.calls.append(("release", list(request.tags)))
            self.offload_tags.update(request.tags)

        def resume_memory_occupation(self, request):
            self.calls.append(("resume", list(request.tags)))
            self.offload_tags.difference_update(request.tags)

    scheduler = Scheduler()
    AwexSchedulerPlugin(scheduler)._patch_memory_transitions()
    request = SimpleNamespace(tags=["kv_cache"])

    scheduler.release_memory_occupation(request)
    assert isinstance(scheduler.release_memory_occupation(request), ReleaseOutput)
    scheduler.resume_memory_occupation(request)
    assert isinstance(scheduler.resume_memory_occupation(request), ResumeOutput)

    assert scheduler.calls == [
        ("release", ["kv_cache"]),
        ("resume", ["kv_cache"]),
    ]


@pytest.mark.parametrize(
    "sglang_version", ["0.5.10.post1", "0.5.20", "0.5.21", "1.0.1"]
)
@pytest.mark.parametrize("separate_updater", [False, True])
@pytest.mark.parametrize("frozen_visual", [False, True])
def test_successful_flush_reencodes_images_after_weight_update(
    monkeypatch, separate_updater, frozen_visual, sglang_version
):
    embeddings = {}
    _mock_sglang_embedding_cache(monkeypatch, sglang_version, embeddings)
    flush_calls = []
    owner = SimpleNamespace(
        release_memory_occupation=lambda request: None,
        resume_memory_occupation=lambda request: None,
    )

    def flush_cache(empty_cache=True):
        flush_calls.append(empty_cache)
        return True

    owner.flush_cache = flush_cache
    scheduler = SimpleNamespace(flush_cache=flush_cache)
    if separate_updater:
        scheduler.weight_updater = owner
    else:
        scheduler = owner
    has_flush_wrapper = sglang_version != "0.5.10.post1"
    if has_flush_wrapper:
        scheduler.flush_wrapper = SimpleNamespace(_flush_cache=flush_cache)
    scheduler._request_dispatcher = SimpleNamespace(_mapping={"flush": flush_cache})
    plugin = AwexSchedulerPlugin(scheduler)
    plugin._visual_embeddings_frozen = frozen_visual
    plugin._patch_memory_transitions()
    patched_flush = scheduler.flush_cache
    plugin._patch_memory_transitions()
    assert scheduler.flush_cache is patched_flush

    version = 0
    encodes = []

    def image_embedding():
        if "same-image" not in embeddings:
            encodes.append(version)
            embeddings["same-image"] = version
        return embeddings["same-image"]

    assert image_embedding() == 0
    version = 59
    assert image_embedding() == 0
    assert scheduler._request_dispatcher._mapping["flush"](empty_cache=False)
    # First synchronization establishes the actor's frozen checkpoint too.
    assert embeddings == {}
    assert image_embedding() == 59
    version = 100
    if has_flush_wrapper:
        assert scheduler.flush_wrapper._flush_cache is patched_flush
        assert scheduler.flush_wrapper._flush_cache(empty_cache=False)
    else:
        assert scheduler.flush_cache(empty_cache=False)
    if frozen_visual:
        assert embeddings == {"same-image": 59}
        assert image_embedding() == 59
        assert encodes == [0, 59]
    else:
        assert embeddings == {}
        assert image_embedding() == 100
        assert encodes == [0, 59, 100]
    assert flush_calls == [False, False]
    assert owner.flush_cache is scheduler.flush_cache


@pytest.mark.parametrize("sglang_version", ["0.5.10.post1", "0.5.20", "0.5.21"])
@pytest.mark.parametrize("raises", [False, True])
def test_unsuccessful_flush_preserves_image_embeddings(
    monkeypatch, raises, sglang_version
):
    embeddings = {"same-image": object()}
    before = embeddings.copy()
    _mock_sglang_embedding_cache(monkeypatch, sglang_version, embeddings)

    def flush_cache():
        if raises:
            raise RuntimeError("flush failed")
        return False

    scheduler = SimpleNamespace(
        release_memory_occupation=lambda request: None,
        resume_memory_occupation=lambda request: None,
        flush_cache=flush_cache,
    )
    AwexSchedulerPlugin(scheduler)._patch_memory_transitions()

    if raises:
        with pytest.raises(RuntimeError, match="flush failed"):
            scheduler.flush_cache()
    else:
        assert scheduler.flush_cache() is False
    assert embeddings == before


@pytest.mark.parametrize(
    "sglang_version", ["0.5.10.post1", "0.5.19.dev125+g119b5ffe4", "0.5.20", "0.5.21"]
)
def test_successful_flush_accepts_uninitialized_image_cache(
    monkeypatch, sglang_version
):
    _mock_sglang_embedding_cache(monkeypatch, sglang_version, None)
    scheduler = SimpleNamespace(
        release_memory_occupation=lambda request: None,
        resume_memory_occupation=lambda request: None,
        flush_cache=lambda: True,
    )
    AwexSchedulerPlugin(scheduler)._patch_memory_transitions()

    assert scheduler.flush_cache() is True


def test_tms_preload_prefers_matching_cuda_major(tmp_path, monkeypatch):
    from areal.utils.offload import get_tms_env_vars

    package = SimpleNamespace(
        __file__=str(tmp_path / "torch_memory_saver" / "__init__.py")
    )
    monkeypatch.setitem(sys.modules, "torch_memory_saver", package)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    base = tmp_path / "torch_memory_saver_hook_mode_preload.abi3.so"
    matching = tmp_path / "torch_memory_saver_hook_mode_preload_cu13.abi3.so"
    (tmp_path / "torch_memory_saver_hook_mode_preload_cu12.abi3.so").touch()
    with pytest.raises(RuntimeError, match="does not exist"):
        get_tms_env_vars()
    base.touch()
    assert get_tms_env_vars()["LD_PRELOAD"] == str(base)
    matching.touch()
    assert get_tms_env_vars()["LD_PRELOAD"] == str(matching)


def test_tms_hook_mode_stays_preload_after_initialization(monkeypatch):
    import sys

    class Saver:
        def __init__(self):
            self._impl_ctor_kwargs = {}

        @property
        def hook_mode(self):
            raise AttributeError

        @hook_mode.setter
        def hook_mode(self, value):
            self._impl_ctor_kwargs["hook_mode"] = value

    saver = Saver()
    monkeypatch.setitem(
        sys.modules, "torch_memory_saver", SimpleNamespace(torch_memory_saver=saver)
    )
    monkeypatch.setenv("SGLANG_MEMORY_SAVER_CUDA_GRAPH", "1")

    patch_tms_hook_mode()
    saver.hook_mode = "torch"

    assert saver._impl_ctor_kwargs == {}


def test_awex_meta_client_uses_physical_device_for_colocate_identity():
    class Client:
        def __init__(self):
            self.calls = []

        def add_object_to_set(self, key, value):
            self.calls.append(("add", key, value))

        def get_object(self, key, *args, **kwargs):
            self.calls.append(("get", key, args, kwargs))

        def put_object(self, key, *args, **kwargs):
            self.calls.append(("put", key, args, kwargs))

        def get_object_then_delete(self, key, *args, **kwargs):
            self.calls.append(("delete", key, args, kwargs))

    client = Client()
    physical_client = _PhysicalDeviceMetaServerClient(client, physical_gpu_id=6)

    physical_client.add_object_to_set(
        "inference_device_rank_entries", ("10.0.0.1", 0, 6)
    )
    physical_client.get_object("training_serialized_weights_10.0.0.1_0_3")
    physical_client.put_object("weights_update_finished_10.0.0.1_0_3", True)
    physical_client.get_object_then_delete("write_finished_10.0.0.1_0_3")

    assert client.calls == [
        ("add", "inference_device_rank_entries", ("10.0.0.1", 6, 6)),
        ("get", "training_serialized_weights_10.0.0.1_6_3", (), {}),
        ("put", "weights_update_finished_10.0.0.1_6_3", (True,), {}),
        ("delete", "write_finished_10.0.0.1_6_3", (), {}),
    ]


def test_awex_weight_update_runs_without_grad_tracking():
    from areal.engine.awex.adapters.sglang_adapter import AwexSGLangAdapter

    grad_modes = []
    reader = SimpleNamespace(
        update_weights=lambda step_id: grad_modes.append(torch.is_grad_enabled())
    )
    instance = object.__new__(AwexSGLangAdapter)
    instance._legacy_engine_rank = 0
    instance._legacy_local_gpu_id = 0
    instance._initialized = True
    instance._qwen4_frozen_contract = None
    instance._qwen35_fp8_receiver = None
    instance._ensure_reader = lambda: reader
    instance._rebuild_derived_weights = lambda: None

    AwexSGLangAdapter.update_weights(instance, 1)

    assert grad_modes == [False]


@pytest.mark.parametrize("has_post_load", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_awex_update_refreshes_gemma_buffer_in_place(monkeypatch, has_post_load, dtype):
    """Raw receives must update fused norm values without replacing graph buffers."""
    import areal.engine.awex.adapters.sglang_adapter as adapter

    class GemmaRMSNorm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(8, dtype=dtype))
            self.register_buffer("gemma_weight", torch.ones(8, dtype=dtype))

    layernorm = ModuleType("sglang.srt.layers.layernorm")
    layernorm.GemmaRMSNorm = GemmaRMSNorm
    monkeypatch.setitem(sys.modules, layernorm.__name__, layernorm)
    monkeypatch.setattr(adapter, "_reapply_aiter_moe_layout", lambda model: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    model = torch.nn.Sequential(GemmaRMSNorm(), torch.nn.Linear(8, 8, dtype=dtype))
    if has_post_load:
        # Recompute after model hooks, even when a hook changes the source weight.
        model.post_load_weights = lambda: model[0].weight.add_(0.125)
    buffer = model[0].gemma_weight
    address = buffer.data_ptr()
    unrelated_weight = model[1].weight.detach().clone()
    instance = object.__new__(adapter.AwexSGLangAdapter)
    instance._legacy_engine_rank = 0
    instance._legacy_local_gpu_id = 0
    instance._initialized = True
    instance._qwen4_frozen_contract = None
    instance._qwen35_fp8_receiver = None
    instance._get_model = lambda: model
    instance._ensure_reader = lambda: SimpleNamespace(
        update_weights=lambda step_id: model[0].weight.fill_(step_id / 4)
    )

    for version in (1, 2):
        instance.update_weights(version)
        expected = version / 4 + 1 + (0.125 if has_post_load else 0)
        torch.testing.assert_close(
            buffer, torch.full_like(buffer, expected), rtol=0, atol=0
        )
        assert model[0].gemma_weight is buffer
        assert buffer.data_ptr() == address
    torch.testing.assert_close(model[1].weight, unrelated_weight, rtol=0, atol=0)


def test_transfer_rank_uses_global_rank_for_isolated_gpu(monkeypatch):
    monkeypatch.setenv("RANK", "7")
    monkeypatch.setenv("WORLD_SIZE", "8")

    assert (
        _resolve_transfer_rank(
            infer_world_size=8,
            gpu_id=0,
            node_id=0,
            nnodes=1,
            instance_world_size=1,
        )
        == 7
    )


@pytest.mark.parametrize(("tp_size", "pp_size"), [(4, 1), (1, 4)])
def test_scheduler_instance_world_size_includes_tp_and_pp(tp_size, pp_size):
    scheduler = SimpleNamespace(
        server_args=SimpleNamespace(tp_size=tp_size, pp_size=pp_size)
    )

    assert AwexSchedulerPlugin(scheduler)._instance_world_size() == 4


def test_transfer_rank_uses_scheduler_gpu_for_multi_gpu_server(monkeypatch):
    monkeypatch.setenv("RANK", "5")
    monkeypatch.setenv("WORLD_SIZE", "32")

    ranks = [
        _resolve_transfer_rank(
            infer_world_size=32,
            gpu_id=gpu_id,
            node_id=2,
            nnodes=4,
            instance_world_size=4,
        )
        for gpu_id in range(4)
    ]

    assert ranks == [16, 17, 18, 19]


def test_transfer_rank_uses_dense_base_for_noncontiguous_devices(monkeypatch):
    monkeypatch.setenv("AWEX_TRANSFER_RANK_BASE", "2")

    ranks = [
        _resolve_transfer_rank(
            infer_world_size=8,
            gpu_id=gpu_id,
            node_id=0,
            nnodes=1,
            instance_world_size=2,
        )
        for gpu_id in range(2)
    ]

    assert ranks == [2, 3]


def test_transfer_rank_falls_back_to_node_local_identity(monkeypatch):
    monkeypatch.delenv("AWEX_TRANSFER_RANK", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    assert (
        _resolve_transfer_rank(
            infer_world_size=16,
            gpu_id=3,
            node_id=1,
            nnodes=2,
            instance_world_size=1,
        )
        == 11
    )


def test_physical_gpu_id_uses_noncontiguous_visible_device(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5,6,7")
    scheduler = SimpleNamespace(gpu_id=1)
    gpu_id = AwexSchedulerPlugin(scheduler)._physical_gpu_id()

    assert gpu_id == 5
    assert _writer_version_key("10.0.0.1", gpu_id) == "awex_writer_version_10.0.0.1_5"


@pytest.mark.parametrize("node_id", [0, 1])
@pytest.mark.parametrize("isolated", [False, True])
@pytest.mark.parametrize("frozen_visual", [None, False, True, "true"])
def test_receiver_init_tp_servers_register_unique_ranks(
    monkeypatch, node_id, isolated, frozen_visual
):
    """Transfer ranks stay dense with both isolated and fully visible GPUs."""
    import awex.meta.meta_server as meta_server

    monkeypatch.delenv("AWEX_TRANSFER_RANK", raising=False)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "16")
    monkeypatch.setenv("SLURM_NODEID", str(node_id))
    monkeypatch.setenv("SLURM_NNODES", "2")
    train_info = {"train_world_size": 16}
    if frozen_visual is not None:
        train_info["frozen_visual_embeddings"] = frozen_visual
    client = SimpleNamespace(get_object=lambda *args, **kwargs: train_info)
    monkeypatch.setattr(meta_server, "MetaServerClient", lambda *args: client)
    registrations = []

    for first_gpu in range(0, 8, 2):
        monkeypatch.setenv("AWEX_TRANSFER_RANK_BASE", str(first_gpu))
        visible_devices = (
            f"{first_gpu},{first_gpu + 1}" if isolated else "0,1,2,3,4,5,6,7"
        )
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible_devices)
        base_gpu_id = 0 if isolated else first_gpu
        for logical_gpu in range(2):
            scheduler = SimpleNamespace(
                gpu_id=base_gpu_id + logical_gpu,
                server_args=SimpleNamespace(
                    tp_size=2, pp_size=1, base_gpu_id=base_gpu_id
                ),
            )
            plugin = AwexSchedulerPlugin(scheduler)
            plugin._receiver = SimpleNamespace(
                initialize=lambda **kwargs: registrations.append(kwargs)
            )

            plugin._init_receiver_from_meta_server("127.0.0.1:1")
            assert plugin._visual_embeddings_frozen is (frozen_visual is True)

    assert [r["transfer_rank"] for r in registrations] == list(
        range(node_id * 8, (node_id + 1) * 8)
    )
    assert [r["local_gpu_id"] for r in registrations] == list(range(8))


def test_physical_gpu_id_rejects_uuid_visible_device(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-deadbeef")

    with pytest.raises(ValueError, match="numeric CUDA_VISIBLE_DEVICES"):
        AwexSchedulerPlugin(SimpleNamespace(gpu_id=0))._physical_gpu_id()


def test_awex_rejects_megatron_without_ddp_flat_buffers():
    with pytest.raises(ValueError, match="requires megatron.wrap_with_ddp=true"):
        PPOActorConfig(
            backend="megatron:d1",
            weight_update_mode="awex",
            megatron=MegatronEngineConfig(wrap_with_ddp=False),
        )


@pytest.mark.parametrize(
    "installed", ["0.5.9", "0.5.10.post1", "0.5.18.dev10+g85b539146", "1.0.1"]
)
def test_supported_sglang_builds_are_accepted(monkeypatch, installed):
    import areal.engine.awex.plugins.sglang_plugin as plugin

    monkeypatch.setattr(plugin, "find_spec", lambda _: None)
    monkeypatch.setattr(plugin.pkg_version, "get_version", lambda name: installed)
    plugin.assert_supported_sglang_version()


@pytest.mark.parametrize("installed", ["0.5.19.dev126", "1.0.2"])
def test_unverified_sglang_build_is_rejected(monkeypatch, installed):
    import areal.engine.awex.plugins.sglang_plugin as plugin

    monkeypatch.setattr(plugin, "find_spec", lambda _: None)
    monkeypatch.setattr(plugin.pkg_version, "get_version", lambda name: installed)
    with pytest.raises(RuntimeError, match="Re-check Scheduler"):
        plugin.assert_supported_sglang_version()


def test_source_revision_takes_precedence_over_wheel_metadata(tmp_path, monkeypatch):
    from areal.engine.awex.plugins import sglang_plugin

    origin = tmp_path / "python" / "sglang" / "__init__.py"
    monkeypatch.setattr(
        sglang_plugin, "find_spec", lambda _: SimpleNamespace(origin=origin)
    )
    monkeypatch.setattr(sglang_plugin.pkg_version, "get_version", lambda _: "0.5.20")
    assert sglang_plugin._sglang_version() == "0.5.20"
    revision = tmp_path / "REVISION"
    for sha, version in (
        ("40ed760b140fdd70c9438becbd7f3d14a3f4519f", "0.0.0.dev0+g40ed760b"),
        ("11249fb587ad0d909e34990020a59767751e98da", "0.0.0.dev1+g11249fb58"),
        ("85b53914665f096aa58690d65b1a3de38c99fd80", "0.5.18.dev10+g85b539146"),
    ):
        revision.write_text(sha + "\n")
        assert sglang_plugin._sglang_version() == version
        sglang_plugin.assert_supported_sglang_version()
    revision.write_text("40ed760b" + "0" * 32)
    with pytest.raises(RuntimeError, match="source revision"):
        sglang_plugin.assert_supported_sglang_version()


@pytest.mark.parametrize(
    "visible,logical", [(None, 7), ("7", 0), ("4,5,6,7", 2), ("GPU-uuid", 0)]
)
def test_awex_reader_uses_model_device_independent_of_physical_ids(
    monkeypatch, visible, logical
):
    from areal.engine.awex.adapters.sglang_adapter import _DeviceBoundWeightsReader

    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    reader = _DeviceBoundWeightsReader.__new__(_DeviceBoundWeightsReader)
    reader._model_device = torch.device("cuda", logical)
    reader.transfer_rank = 7
    devices = []
    monkeypatch.setattr(torch.cuda, "set_device", devices.append)
    monkeypatch.setattr(torch, "tensor", lambda value, **kwargs: kwargs["device"])

    reader._set_device()

    assert devices == [reader._model_device]
    assert reader.barrier_device == logical
    assert reader.backend == "nccl"
    assert reader.ready_tensor == reader._model_device


def test_awex_reader_rejects_model_weights_still_on_cpu():
    from areal.engine.awex.adapters.sglang_adapter import _DeviceBoundWeightsReader

    with pytest.raises(RuntimeError, match="model weights resumed on CUDA"):
        _DeviceBoundWeightsReader(model=torch.nn.Linear(2, 2))


def test_receiver_initialization_failure_reaches_scheduler_loop():
    plugin = AwexSchedulerPlugin(SimpleNamespace())
    failure = SystemError("metadata tuple construction failed")
    plugin._initialization_error = failure
    with pytest.raises(
        RuntimeError, match="AWEX receiver initialization failed"
    ) as exc:
        plugin.process_awex_queue()
    assert exc.value.__cause__ is failure


def test_native_scheduler_surfaces_initialization_error_while_unpaused():
    calls = []
    scheduler = SimpleNamespace(
        _apply_war_barrier=lambda: None,
        _engine_paused=False,
        process_input_requests=lambda requests: calls.append(requests),
    )
    plugin = AwexSchedulerPlugin(scheduler)
    plugin._patch_event_loop()
    plugin._initialization_error = ValueError("invalid metadata")
    with pytest.raises(RuntimeError, match="AWEX receiver initialization failed"):
        scheduler.process_input_requests([])
    assert not calls


def test_scheduler_dispatcher_captures_gc_guard_and_registration_is_idempotent(
    monkeypatch,
):
    import sys

    import areal.engine.awex.plugins.sglang_plugin as plugin_module

    class Scheduler:
        def __init__(self):
            self.dispatch = {"freeze": self.handle_freeze_gc}

        def handle_freeze_gc(self, request):
            return request

    original_freeze = Scheduler.handle_freeze_gc
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.scheduler",
        SimpleNamespace(Scheduler=Scheduler),
    )
    # Qwen lifecycle hooks install before Scheduler construction without an env.
    from areal.models.mcore import qwen4_exp_awex_memory, qwen4_exp_frozen_state

    calls = []
    monkeypatch.setattr(
        qwen4_exp_frozen_state,
        "install_static_state_hooks",
        lambda updater: calls.append("static"),
    )
    monkeypatch.setattr(
        qwen4_exp_awex_memory,
        "install_kv_residency_hooks",
        lambda updater, scheduler: calls.append("kv"),
    )
    updater = SimpleNamespace(
        _export_static_state=lambda model: {},
        _import_static_state=lambda model, state: None,
        SchedulerWeightUpdaterManager=object,
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.scheduler_components",
        SimpleNamespace(weight_updater=updater),
    )
    monkeypatch.setattr(plugin_module, "assert_supported_sglang_version", lambda: None)
    monkeypatch.setattr(AwexSchedulerPlugin, "bind", lambda self: None)
    monkeypatch.setattr(
        plugin_module, "_patch_execute_task_in_model_worker", lambda *a: None
    )
    plugin_module.register_awex_plugin()
    assert calls == ["static", "kv"]
    guarded = Scheduler.handle_freeze_gc
    assert guarded.__wrapped__ is original_freeze
    plugin_module.register_awex_plugin()
    assert Scheduler.handle_freeze_gc is guarded
    scheduler = Scheduler()
    assert scheduler.dispatch["freeze"].__func__ is guarded
    assert scheduler.dispatch["freeze"]("request") == "request"


def test_gc_scan_waits_until_metadata_tuple_is_complete():
    building = threading.Event()
    scan_requested = threading.Event()
    events = []
    marker = object()

    @serialize_metadata_gc
    def build_metadata():
        def dimensions():
            yield marker
            building.set()
            assert scan_requested.wait(5)
            yield 2

        result = tuple(dimensions())
        events.append("metadata complete")
        return result

    @serialize_metadata_gc
    def freeze_gc():
        # Holding references to a growing tuple here would cause SystemError
        # when tuple(dimensions()) resizes its allocation after iteration.
        retained = gc.get_referrers(marker)
        events.append("GC scan")
        return retained

    def request_scan():
        assert building.wait(5)
        scan_requested.set()
        return freeze_gc()

    with ThreadPoolExecutor(max_workers=2) as pool:
        metadata = pool.submit(build_metadata)
        scan = pool.submit(request_scan)
        assert metadata.result(timeout=10) == (marker, 2)
        scan.result(timeout=10)
    assert events == ["metadata complete", "GC scan"]


def test_metadata_gc_guard_releases_lock_after_failure():
    import pytest

    @serialize_metadata_gc
    def fail():
        raise ValueError("metadata failed")

    @serialize_metadata_gc
    def succeed():
        return "ready"

    with pytest.raises(ValueError, match="metadata failed"):
        fail()
    assert succeed() == "ready"


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("location", ["scheduler", "worker", "runner", "worker_direct"])
def test_legacy_model_worker_callback_preserves_native_tp_rank(rank, location):
    from areal.engine.awex.plugins.sglang_plugin import (
        _patch_execute_task_in_model_worker,
    )

    runner = SimpleNamespace(model=object())
    worker = SimpleNamespace(model_runner=runner)
    scheduler = SimpleNamespace(
        tp_worker=worker, server_args=SimpleNamespace(tp_size=4)
    )
    owner = {
        "scheduler": scheduler,
        "worker": worker,
        "runner": runner,
        "worker_direct": worker,
    }[location]
    if location == "worker_direct":
        owner.tp_rank = rank
        owner.tp_size = 4
    else:
        owner.ps = SimpleNamespace(tp_rank=rank, tp_size=4)
    plugin = AwexSchedulerPlugin(scheduler)
    _patch_execute_task_in_model_worker(scheduler, plugin)
    task = SimpleNamespace(
        kwargs={}, task_func=lambda **kwargs: kwargs["model_context"]
    )

    context = scheduler.execute_task_in_model_worker(task)

    assert context["tp_rank"] == rank
    assert context["tp_size"] == 4


@pytest.mark.parametrize("rank", [None, -1, 4])
def test_legacy_model_worker_callback_rejects_unresolved_or_invalid_tp_rank(rank):
    from areal.engine.awex.plugins.sglang_plugin import (
        _patch_execute_task_in_model_worker,
    )

    scheduler = SimpleNamespace(
        tp_rank=rank,
        server_args=SimpleNamespace(tp_size=4),
        tp_worker=SimpleNamespace(model_runner=SimpleNamespace(model=object())),
    )
    plugin = AwexSchedulerPlugin(scheduler)
    _patch_execute_task_in_model_worker(scheduler, plugin)
    task = SimpleNamespace(kwargs={}, task_func=lambda **kwargs: kwargs)

    with pytest.raises(RuntimeError, match="valid AWEX inference TP rank"):
        scheduler.execute_task_in_model_worker(task)


def test_legacy_model_worker_callback_allows_single_rank_without_parallel_state():
    from areal.engine.awex.plugins.sglang_plugin import (
        _patch_execute_task_in_model_worker,
    )

    scheduler = SimpleNamespace(
        server_args=SimpleNamespace(tp_size=1),
        tp_worker=SimpleNamespace(model_runner=SimpleNamespace(model=object())),
    )
    plugin = AwexSchedulerPlugin(scheduler)
    _patch_execute_task_in_model_worker(scheduler, plugin)
    task = SimpleNamespace(
        kwargs={}, task_func=lambda **kwargs: kwargs["model_context"]
    )
    assert scheduler.execute_task_in_model_worker(task)["tp_rank"] == 0


@pytest.mark.parametrize("invalid", [False, True])
def test_qwen_frozen_verification_precedes_worker_start(monkeypatch, invalid):
    model = type("Qwen4ExpForConditionalGeneration", (), {})()
    scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(model_runner=SimpleNamespace(model=model))
    )
    plugin = AwexSchedulerPlugin(scheduler)
    calls = []

    def prepare(addr):
        calls.append("verify")
        if invalid:
            raise ValueError("frozen weight mismatch")

    plugin._receiver = SimpleNamespace(prepare_frozen_weights=prepare)
    monkeypatch.setenv("AWEX_META_SERVER_ADDR", "localhost:1234")
    monkeypatch.setattr(
        plugin, "_start_background_worker", lambda addr: calls.append("start")
    )
    monkeypatch.setattr(plugin, "_patch_event_loop", lambda: calls.append("loop"))
    if invalid:
        with pytest.raises(ValueError, match="frozen weight mismatch"):
            plugin.bind()
        assert calls == ["verify"]
    else:
        plugin.bind()
        assert calls == ["verify", "start", "loop"]


@pytest.mark.parametrize("separate_updater", [False, True])
@pytest.mark.parametrize("tags", [["weights"], None, []])
def test_native_memory_dispatch_restores_frozen_draft(separate_updater, tags):
    """Native dispatch restores private buffers without reverting shared updates."""
    target = torch.nn.Linear(4, 4, bias=False)
    draft = torch.nn.Linear(4, 4, bias=False)
    draft.register_parameter("shared", target.weight)
    draft.register_buffer("derived", torch.arange(4), persistent=False)
    expected = draft.weight.detach().clone()
    derived = draft.derived.clone()
    pointers = draft.weight.data_ptr(), draft.derived.data_ptr()

    class Request:
        def __init__(self, tags):
            self.tags = tags

    class Owner:
        def __init__(self):
            self.offload_tags = set()

        def release_memory_occupation(self, request):
            self.offload_tags.update(request.tags or ["weights", "kv_cache"])
            with torch.no_grad():
                draft.weight.zero_()
                draft.derived.zero_()

        def resume_memory_occupation(self, request):
            self.offload_tags.difference_update(request.tags or ["weights", "kv_cache"])
            with torch.no_grad():
                target.weight.add_(1)

    owner = Owner()
    scheduler = SimpleNamespace(weight_updater=owner) if separate_updater else owner
    scheduler.tp_worker = SimpleNamespace(model_runner=SimpleNamespace(model=target))
    scheduler.draft_worker = SimpleNamespace(
        _draft_worker=SimpleNamespace(draft_runner=SimpleNamespace(model=draft))
    )
    scheduler._request_dispatcher = SimpleNamespace(
        _mapping={Request: owner.release_memory_occupation}
    )
    plugin = AwexSchedulerPlugin(scheduler)
    plugin._patch_memory_transitions()
    plugin._patch_memory_transitions()
    for _ in range(3):
        scheduler._request_dispatcher._mapping[Request](Request(tags))
        scheduler.resume_memory_occupation(Request(tags))
        torch.testing.assert_close(draft.weight, expected, rtol=0, atol=0)
        torch.testing.assert_close(draft.derived, derived, rtol=0, atol=0)
        torch.testing.assert_close(draft.shared, target.weight, rtol=0, atol=0)
        assert pointers == (draft.weight.data_ptr(), draft.derived.data_ptr())


@pytest.mark.parametrize(
    "arch, mixed",
    [("BailingMoeV3VLForConditionalGeneration", True), ("OtherModel", False)],
)
def test_packed_reader_selects_transport_from_underlying_model(
    monkeypatch, arch, mixed
):
    from areal.engine.awex import ling32
    from areal.engine.awex.adapters import sglang_adapter

    adapter = AwexSGLangAdapter.__new__(AwexSGLangAdapter)
    adapter._legacy_reader = None
    adapter._legacy_meta_server_client = SimpleNamespace(get_object=lambda *a, **kw: {})
    adapter._legacy_infer_params_meta = {}
    adapter._legacy_infer_conf = {}
    adapter._legacy_engine_rank = 0
    adapter._legacy_num_infer_engines = 1
    adapter._legacy_meta_server_addr = "localhost:1234"
    adapter._legacy_local_gpu_id = 0
    adapter._qwen4_frozen_contract = None
    adapter._qwen35_fp8_receiver = object()
    adapter._get_model = lambda: type(arch, (), {})()
    adapter._get_model_context = lambda: {}
    monkeypatch.setattr(ling32, "validate_metadata", lambda *_: None)
    monkeypatch.setattr(
        sglang_adapter,
        "_DeviceBoundWeightsReader",
        lambda **kw: SimpleNamespace(
            **kw, meta_server_client=None, initialize=lambda: None
        ),
    )

    reader = adapter._ensure_reader()
    assert reader.model is adapter._qwen35_fp8_receiver
    assert reader.mixed_dtype_experts is mixed
