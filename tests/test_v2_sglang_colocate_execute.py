# SPDX-License-Identifier: Apache-2.0

import sys
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest

from areal.engine.awex.adapters.sglang_adapter import AwexSGLangAdapter
from areal.v2.inference_service.sglang.bridge import SGLangBridgeBackend
from areal.v2.inference_service.vllm.bridge import VLLMBridgeBackend


def test_execute_colocate_update_resumes_weights_before_reader():
    events = []

    adapter = AwexSGLangAdapter(SimpleNamespace())
    adapter._colocate_init_fingerprint = ("pair",)
    adapter._initialized = True
    adapter.wait_for_training_offloaded = lambda version=None: events.append("wait")
    adapter.resume_memory = lambda tags: events.append(("resume", tuple(tags)))
    adapter._rebuild_derived_weights = lambda: events.append("post_load")
    adapter._legacy_instance_local_rank = 0
    adapter._legacy_engine_rank = 2
    adapter._legacy_meta_server_client = SimpleNamespace(
        add_object_to_set=lambda key, value: events.append(("finished", key, value))
    )

    reader = SimpleNamespace(
        update_weights=lambda step_id: events.append(("transfer", step_id))
    )

    def ensure_reader():
        events.append("build_reader")
        return reader

    adapter._ensure_reader = ensure_reader

    with mock.patch("areal.engine.awex.adapters.sglang_adapter.torch") as torch_mock:
        torch_mock.cuda.synchronize.side_effect = lambda: events.append("quiesce")
        AwexSGLangAdapter.execute_colocate_weight_update(adapter, version=3)

    assert events == [
        "wait",
        ("resume", ("weights",)),
        "quiesce",
        "build_reader",
        ("transfer", 3),
        "post_load",
        ("finished", "finished_weights_update_engines", 2),
    ]


class TestResumeMemoryIgnoresLocallyTrackedTags:
    """The colocate handover releases inference memory outside this adapter."""

    @staticmethod
    def _adapter():
        adapter = AwexSGLangAdapter(SimpleNamespace())
        adapter._colocate_init_fingerprint = ("pair",)
        adapter._scheduler = mock.Mock(
            spec_set=["release_memory_occupation", "resume_memory_occupation"]
        )
        return adapter

    @staticmethod
    def _resume(adapter, tags):
        io_struct = ModuleType("sglang.srt.managers.io_struct")
        io_struct.ResumeMemoryOccupationReqInput = SimpleNamespace
        with mock.patch.dict(sys.modules, {"sglang.srt.managers.io_struct": io_struct}):
            AwexSGLangAdapter.resume_memory(adapter, tags)

    def test_resume_issues_request_when_release_was_not_observed(self):
        adapter = self._adapter()

        self._resume(adapter, ["weights"])

        adapter._scheduler.resume_memory_occupation.assert_called_once()
        req = adapter._scheduler.resume_memory_occupation.call_args.args[0]
        assert req.tags == ["weights"]

    def test_resume_skips_only_tags_sglang_cannot_serve(self):
        adapter = self._adapter()

        self._resume(adapter, ["optimizer"])

        adapter._scheduler.resume_memory_occupation.assert_not_called()

    def test_resume_passes_through_every_supported_tag(self):
        adapter = self._adapter()

        self._resume(adapter, ["weights", "kv_cache", "cuda_graph"])

        req = adapter._scheduler.resume_memory_occupation.call_args.args[0]
        assert set(req.tags) == AwexSGLangAdapter._SGLANG_MEMORY_TAGS

    def test_release_skips_unsupported_optimizer_tag(self):
        adapter = self._adapter()
        io_struct = ModuleType("sglang.srt.managers.io_struct")
        io_struct.ReleaseMemoryOccupationReqInput = SimpleNamespace
        with mock.patch.dict(sys.modules, {"sglang.srt.managers.io_struct": io_struct}):
            adapter.release_memory(["optimizer"])
        adapter._scheduler.release_memory_occupation.assert_not_called()


@pytest.mark.parametrize("nested", [False, True], ids=["scheduler", "weight-updater"])
def test_colocate_memory_rpc_owner_and_tags(nested):
    owner = mock.Mock(
        spec_set=["release_memory_occupation", "resume_memory_occupation"]
    )
    scheduler = SimpleNamespace(weight_updater=owner) if nested else owner
    adapter = AwexSGLangAdapter(scheduler)
    adapter._colocate_init_fingerprint = ("pair",)
    io_struct = ModuleType("sglang.srt.managers.io_struct")
    io_struct.ReleaseMemoryOccupationReqInput = SimpleNamespace
    io_struct.ResumeMemoryOccupationReqInput = SimpleNamespace
    with mock.patch.dict(sys.modules, {"sglang.srt.managers.io_struct": io_struct}):
        adapter.release_memory(["kv_cache", "optimizer"])
        adapter.release_memory(["kv_cache"])
        adapter.resume_memory(["weights", "kv_cache", "optimizer"])
    owner.release_memory_occupation.assert_called_once_with(
        SimpleNamespace(tags=["kv_cache"])
    )
    owner.resume_memory_occupation.assert_called_once_with(
        SimpleNamespace(tags=["weights", "kv_cache"])
    )
    assert not adapter._released_tags


def test_partial_offload_preserves_tags_or_rejects_unsupported_backend():
    tags = ["kv_cache", "cuda_graph"]
    request = SGLangBridgeBackend().get_offload_request(tags=tags)
    assert request.payload == {"tags": tags}
    with pytest.raises(NotImplementedError, match="tags"):
        VLLMBridgeBackend().get_offload_request(tags=tags)
