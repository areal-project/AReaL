# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from types import SimpleNamespace

import pytest

from areal.engine import sglang_model_patches as startup
from areal.engine import sglang_qwen_vl_cpu as patch


@pytest.fixture
def cpu_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE", "areal.engine.sglang_processors"
    )
    root = tmp_path / "sglang"
    qwen = (
        "class Processor:\n"
        + patch.DECODE_OLD
        + "    def configure(self):\n"
        + "        self.max_pixels = 16777216 // 16\n"
        + "    def resize(self):\n"
        + "        return True\n"
    ).encode()
    base = (
        "class Base:\n"
        "    def process(self):\n"
        "        if True:\n"
        + patch.NATIVE_DEVICE
        + '                return "cpu"\n'
        + '            return "cuda:0"\n'
    ).encode()
    expected_qwen = qwen.replace(patch.DECODE_OLD.encode(), patch.DECODE_NEW.encode())
    expected_base = base.replace(
        patch.NATIVE_DEVICE.encode(), patch.LEGACY_CPU_DEVICE.encode()
    )
    for name, data in [
        ("EXPECTED_SHA256", qwen),
        ("PATCHED_SHA256", expected_qwen),
        ("BASE_EXPECTED_SHA256", base),
        ("LEGACY_CPU_SHA256", expected_base),
    ]:
        monkeypatch.setattr(patch, name, hashlib.sha256(data).hexdigest())
    for relative, source in [
        (patch.TARGET_RELATIVE, qwen),
        (patch.BASE_RELATIVE, base),
    ]:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source)
    monkeypatch.setattr(startup, "installed_sglang_root", lambda: root)
    return root, qwen, base


@pytest.mark.parametrize("processor_package", [None, "third_party.processor"])
@pytest.mark.parametrize("alignment", [None, "false", "true"])
def test_qwen_server_without_opt_in_preserves_existing_installation(
    cpu_runtime, tmp_path, monkeypatch, processor_package, alignment
):
    root, qwen, base = cpu_runtime
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    for name, value in (
        ("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE", processor_package),
        ("AREAL_VLM_ALIGN_SGLANG", alignment),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr(
        startup, "installed_sglang_root", lambda: pytest.fail("SGLang was accessed")
    )

    startup.apply_model_patches(
        ["--model-path", str(model), "--linear-attn-decode-backend", "triton"]
    )

    assert (root / patch.TARGET_RELATIVE).read_bytes() == qwen
    assert (root / patch.BASE_RELATIVE).read_bytes() == base
    assert not (root / ".areal-sglang-patches.lock").exists()


@pytest.mark.parametrize("model_type", patch.MODEL_TYPES)
def test_cpu_profile_keeps_native_resize_and_budget(cpu_runtime, tmp_path, model_type):
    root, qwen, base = cpu_runtime
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": model_type}))

    startup.apply_model_patches(
        ["--model", str(model), "--linear-attn-decode-backend", "triton"]
    )
    qwen_path = root / patch.TARGET_RELATIVE
    base_path = root / patch.BASE_RELATIVE
    assert qwen_path.read_bytes() == patch.patched_source(qwen)
    assert base_path.read_bytes() == base
    assert base_path.read_bytes() == patch.patched_base_source(base)
    namespace = {}
    exec(compile(qwen_path.read_bytes(), "qwen_vl.py", "exec"), namespace)
    processor = namespace["Processor"]()
    processor.configure()
    assert processor.max_pixels == 1048576
    assert processor.resize()
    assert processor.gpu_image_decode is False

    namespace = {
        "_is_cpu": False,
        "get_global_server_args": lambda: SimpleNamespace(rl_on_policy_target=None),
    }
    exec(compile(base_path.read_bytes(), "base_processor.py", "exec"), namespace)
    processor = namespace["Base"]()
    processor.model_type = model_type
    assert processor.process() == "cuda:0"
    processor.model_type = "llama"
    assert processor.process() == "cuda:0"

    mtimes = (qwen_path.stat().st_mtime_ns, base_path.stat().st_mtime_ns)
    startup.apply_model_patches(
        ["--model-path", str(model), "--linear-attn-decode-backend", "triton"]
    )
    assert (qwen_path.stat().st_mtime_ns, base_path.stat().st_mtime_ns) == mtimes


def test_unknown_base_source_does_not_partially_install(cpu_runtime, tmp_path):
    root, qwen, _ = cpu_runtime
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    target = root / patch.BASE_RELATIVE
    target.write_bytes(b"# unknown source\n")
    with pytest.raises(RuntimeError, match="Unknown SGLang"):
        startup.apply_model_patches(
            ["--model-path", str(model), "--linear-attn-decode-backend", "triton"]
        )
    assert (root / patch.TARGET_RELATIVE).read_bytes() == qwen
    assert target.read_bytes() == b"# unknown source\n"


@pytest.mark.parametrize("model_type", patch.MODEL_TYPES)
def test_existing_cpu_hf_override_is_restored_to_native_dispatch(
    cpu_runtime, tmp_path, model_type
):
    root, qwen, base = cpu_runtime
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": model_type}))
    base_path = root / patch.BASE_RELATIVE
    legacy = base.replace(
        patch.NATIVE_DEVICE.encode(), patch.LEGACY_CPU_DEVICE.encode()
    )
    base_path.write_bytes(legacy)

    startup.apply_model_patches(
        ["--model", str(model), "--linear-attn-decode-backend", "triton"]
    )

    assert base_path.read_bytes() == base
    assert (root / patch.TARGET_RELATIVE).read_bytes() == patch.patched_source(qwen)
    namespace = {
        "_is_cpu": False,
        "get_global_server_args": lambda: SimpleNamespace(rl_on_policy_target=None),
    }
    exec(compile(base_path.read_bytes(), "base_processor.py", "exec"), namespace)
    processor = namespace["Base"]()
    processor.model_type = model_type
    assert processor.process() == "cuda:0"
    namespace["_is_cpu"] = True
    assert processor.process() == "cpu"
    namespace["_is_cpu"] = False
    namespace["get_global_server_args"] = lambda: SimpleNamespace(
        rl_on_policy_target="target"
    )
    assert processor.process() == "cpu"


@pytest.mark.parametrize("processor_opt_in", [False, True])
def test_gdn_protection_is_independent_of_cpu_processor_opt_in(
    cpu_runtime, tmp_path, monkeypatch, processor_opt_in
):
    """Qwen3.5 keeps default GDN protection with either processor selection."""
    from areal.engine import sglang_gdn_decode_padding as gdn

    root, qwen, base = cpu_runtime
    if not processor_opt_in:
        monkeypatch.delenv("SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE")
    source = (
        "class Kernel:\n    def decode(self):\n"
        "        if self.use_state_pool:\n            pass\n" + gdn.PINNED_OLD
    ).encode()
    target = root / gdn.TARGET_RELATIVE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source)
    patched = source.replace(gdn.PINNED_OLD.encode(), gdn.PINNED_NEW.encode())
    monkeypatch.setattr(
        gdn,
        "_PATCHES",
        {
            hashlib.sha256(source).hexdigest(): (
                gdn.PINNED_OLD,
                gdn.PINNED_NEW,
                hashlib.sha256(patched).hexdigest(),
            )
        },
    )
    monkeypatch.setattr(gdn, "validate_flashinfer_version", lambda: None)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))

    startup.apply_model_patches(
        ["--model-path", str(model), "--linear-attn-decode-backend", "flashinfer"]
    )

    assert target.read_bytes() == gdn.patched_source(source)
    assert (root / patch.TARGET_RELATIVE).read_bytes() == (
        patch.patched_source(qwen) if processor_opt_in else qwen
    )
    assert (root / patch.BASE_RELATIVE).read_bytes() == base


def test_areal_qwen_image_processor_loads_without_multimodal_processor_output(
    monkeypatch,
):
    import asyncio
    import importlib
    import sys
    from dataclasses import dataclass, field
    from types import ModuleType

    import torch

    from areal.utils.sglang_image import IMAGE_SPANS_KEY

    class Qwen4ExpForConditionalGeneration:
        pass

    class Qwen4MoeForConditionalGeneration:
        pass

    class UnrelatedModel:
        pass

    @dataclass
    class FakeMMItem:
        feature: torch.Tensor
        model_specific_data: dict[str, object] = field(default_factory=dict)
        offsets: list[tuple[int, int]] = field(default_factory=list)
        pad_value: int = 999

        def is_image(self) -> bool:
            return True

    batch = torch.arange(256, dtype=torch.float32)

    class FakeQwenVLImageProcessor:
        models = [
            Qwen4ExpForConditionalGeneration,
            Qwen4MoeForConditionalGeneration,
            UnrelatedModel,
        ]
        gpu_image_decode = True
        vision_start_token_id = 10
        vision_end_token_id = 12
        mm_tokens = SimpleNamespace(image_token_id=11)

        def __init__(self, return_mode: str = "dict"):
            self._return_mode = return_mode

        async def process_mm_data_async(
            self, image_data, input_text, request_obj, *args, **kwargs
        ):
            item = FakeMMItem(
                feature=batch[16:32],
                model_specific_data={"image_grid_thw": torch.tensor([[1, 2, 2]])},
                offsets=[(1, 2)],
            )
            if self._return_mode == "dict":
                return {
                    "input_ids": list(input_text),
                    "mm_items": [item],
                    "padded_input_ids": list(input_text),
                }
            if self._return_mode == "none":
                return None
            if self._return_mode == "slotted":

                class SlottedOutput:
                    __slots__ = (
                        "input_ids",
                        "mm_items",
                        "padded_input_ids",
                        "mrope_positions",
                        "mrope_position_delta",
                    )

                    def __init__(self, input_ids, mm_items):
                        self.input_ids = input_ids
                        self.mm_items = mm_items
                        self.padded_input_ids = list(input_ids)
                        self.mrope_positions = None
                        self.mrope_position_delta = 0

                return SlottedOutput(list(input_text), [item])

            @dataclass
            class FakeOutput:
                input_ids: list[int]
                mm_items: list[FakeMMItem]
                mrope_positions: torch.Tensor | None = None
                mrope_position_delta: int = 0

            return FakeOutput(input_ids=list(input_text), mm_items=[item])

        def _compute_image_only_mrope_positions_from_offsets(
            self, input_len, mm_items, dtype, device
        ):
            return torch.zeros((3, 1, input_len), dtype=dtype, device=device), 0

    sglang_pkg = ModuleType("sglang")
    srt_pkg = ModuleType("sglang.srt")
    managers_pkg = ModuleType("sglang.srt.managers")
    # SGLang 1.0 omits MultimodalProcessorOutput from schedule_batch
    schedule_batch_mod = ModuleType("sglang.srt.managers.schedule_batch")
    mm_pkg = ModuleType("sglang.srt.multimodal")
    processors_pkg = ModuleType("sglang.srt.multimodal.processors")
    qwen_vl_mod = ModuleType("sglang.srt.multimodal.processors.qwen_vl")
    qwen_vl_mod.QwenVLImageProcessor = FakeQwenVLImageProcessor

    for name, mod in (
        ("sglang", sglang_pkg),
        ("sglang.srt", srt_pkg),
        ("sglang.srt.managers", managers_pkg),
        ("sglang.srt.managers.schedule_batch", schedule_batch_mod),
        ("sglang.srt.multimodal", mm_pkg),
        ("sglang.srt.multimodal.processors", processors_pkg),
        ("sglang.srt.multimodal.processors.qwen_vl", qwen_vl_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(
        sys.modules, "areal.engine.sglang_processors.qwen_vl", raising=False
    )

    mod = importlib.import_module("areal.engine.sglang_processors.qwen_vl")
    proc_cls = mod.AReaLQwenImageProcessor

    assert mod.MultimodalProcessorOutput is None
    assert proc_cls.gpu_image_decode is False
    assert Qwen4ExpForConditionalGeneration in proc_cls.models
    assert Qwen4MoeForConditionalGeneration in proc_cls.models
    assert UnrelatedModel not in proc_cls.models

    # Dict return (SGLang 1.0), normal path without spans
    proc = proc_cls(return_mode="dict")
    out = asyncio.run(
        proc.process_mm_data_async(
            ["img"], [1, 11, 2], SimpleNamespace(video_data=None, audio_data=None)
        )
    )
    assert isinstance(out, dict)
    assert out["mm_items"][0].feature.untyped_storage().nbytes() == 16 * 4

    # Dict return (SGLang 1.0), explicit real-image spans path
    spans_req = SimpleNamespace(
        video_data=None,
        audio_data=None,
        mm_sampling_kwargs={IMAGE_SPANS_KEY: [[1, 2]]},
    )
    out_spans = asyncio.run(
        proc.process_mm_data_async(["img"], [1, 11, 11, 2], spans_req)
    )
    assert out_spans["input_ids"] == [1, 11, 11, 2]
    assert out_spans["padded_input_ids"] == [1, 999, 999, 2]
    assert out_spans["mm_items"][0].offsets == [(1, 2)]
    assert out_spans["mrope_positions"].shape == (3, 4)

    # Dataclass return without padded_input_ids field
    proc_dc = proc_cls(return_mode="dataclass")
    out_dc = asyncio.run(
        proc_dc.process_mm_data_async(["img"], [1, 11, 11, 2], spans_req)
    )
    assert out_dc.input_ids == [1, 11, 11, 2]
    assert out_dc.mm_items[0].offsets == [(1, 2)]
    assert out_dc.mrope_positions.shape == (3, 4)

    # Slotted non-dataclass output (e.g. SGLang 1.0 MultimodalProcessorOutput)
    proc_slot = proc_cls(return_mode="slotted")
    out_slot = asyncio.run(
        proc_slot.process_mm_data_async(
            ["img"], [1, 11, 2], SimpleNamespace(video_data=None, audio_data=None)
        )
    )
    assert out_slot.mm_items[0].feature.untyped_storage().nbytes() == 16 * 4
    out_slot_spans = asyncio.run(
        proc_slot.process_mm_data_async(["img"], [1, 11, 11, 2], spans_req)
    )
    assert out_slot_spans.input_ids == [1, 11, 11, 2]
    assert out_slot_spans.padded_input_ids == [1, 999, 999, 2]
    assert out_slot_spans.mm_items[0].offsets == [(1, 2)]

    # None return passthrough
    proc_none = proc_cls(return_mode="none")
    assert (
        asyncio.run(
            proc_none.process_mm_data_async(
                ["img"], [1, 11, 2], SimpleNamespace(video_data=None, audio_data=None)
            )
        )
        is None
    )
