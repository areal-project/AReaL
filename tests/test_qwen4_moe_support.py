# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from areal.api.cli_args import GRPOConfig, load_expr_config
from areal.engine.core.model import (
    SequencePackingMode,
    is_moe_model,
    is_qwen4_architecture,
    is_qwen4_model,
    is_valid_vision_model,
    resolve_sequence_packing_mode,
)
from areal.engine.megatron_utils.qwen4_exp_mrope import (
    require_qwen4_exp_vision_runtime,
)
from areal.models.mcore.qwen4_exp_awex_binding import register_qwen4_awex
from areal.models.mcore.qwen4_exp_awex_contract import (
    FrozenCheckpoint,
    visual_segments,
)


def test_qwen4_moe_registered_as_vision_moe_with_wrapper_thd():
    assert is_valid_vision_model("qwen4_moe")
    assert is_moe_model("qwen4_moe")
    assert is_qwen4_model("qwen4_moe")
    assert is_qwen4_model("qwen4_exp")
    assert not is_qwen4_model("qwen3_5_moe")

    assert is_qwen4_architecture(["Qwen4MoeForConditionalGeneration"])
    assert is_qwen4_architecture(["Qwen4ExpForConditionalGeneration"])
    assert not is_qwen4_architecture(["Qwen3_5MoeForConditionalGeneration"])

    assert (
        resolve_sequence_packing_mode("qwen4_moe", "mcore-bridge")
        == SequencePackingMode.WRAPPER_THD
    )


def test_register_qwen4_awex_dispatches_moe_and_exp_independently(monkeypatch):
    calls: list[tuple[str, object, object]] = []

    fake_exp_mod = ModuleType("awex.models.qwen4_exp")
    fake_exp_mod.register_qwen4_exp_awex = (
        lambda *, mcore_binder=None, sglang_binder=None: calls.append(
            ("exp", mcore_binder, sglang_binder)
        )
    )
    fake_moe_mod = ModuleType("awex.models.qwen4_moe")
    fake_moe_mod.register_qwen4_moe_awex = (
        lambda *, mcore_binder=None, sglang_binder=None: calls.append(
            ("moe", mcore_binder, sglang_binder)
        )
    )

    monkeypatch.setitem(sys.modules, "awex.models.qwen4_exp", fake_exp_mod)
    monkeypatch.setitem(sys.modules, "awex.models.qwen4_moe", fake_moe_mod)

    mcore_binder = object()
    sglang_binder = object()
    register_qwen4_awex(
        "Qwen4MoeForConditionalGeneration",
        mcore_binder=mcore_binder,
        sglang_binder=sglang_binder,
    )
    register_qwen4_awex(
        "Qwen4ExpForConditionalGeneration",
        mcore_binder=mcore_binder,
    )

    assert calls == [
        ("moe", mcore_binder, sglang_binder),
        ("exp", mcore_binder, None),
    ]

    with pytest.raises(ValueError, match="Unsupported Qwen4 AWEX architecture"):
        register_qwen4_awex("Qwen3MoeForCausalLM")


def test_frozen_checkpoint_accepts_qwen4_moe_architecture(tmp_path: Path):
    config = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {"split_ngram_parts": 2},
    }
    index = {
        "weight_map": {
            "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight": "model-00001.safetensors",
            "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_1.weight": "model-00002.safetensors",
            "model.visual.patch_embed.proj.weight": "model-00001.safetensors",
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))

    checkpoint = FrozenCheckpoint(tmp_path, language_model_only=False)

    assert checkpoint.architecture == "Qwen4MoeForConditionalGeneration"
    assert checkpoint.contract.ple_table_names == frozenset(
        {"model.layers.2.ple.ple_embedding.ngram_embedding.weight"}
    )
    assert checkpoint.contract.visual_parameter_names == frozenset(
        {"model.visual.patch_embed.proj.weight"}
    )


def test_qwen4_mrope_runtime_prefers_qwen4_moe_and_falls_back_to_qwen4_exp(monkeypatch):
    class FakeMoeModel:
        @staticmethod
        def get_rope_index(*args, **kwargs):
            return None

        @staticmethod
        def get_vision_position_ids(*args, **kwargs):
            return None

    class FakeExpModel:
        @staticmethod
        def get_rope_index(*args, **kwargs):
            return None

        @staticmethod
        def get_vision_position_ids(*args, **kwargs):
            return None

    moe_mod = ModuleType("transformers.models.qwen4_moe.modeling_qwen4_moe")
    moe_mod.Qwen4MoeModel = FakeMoeModel
    exp_mod = ModuleType("transformers.models.qwen4_exp.modeling_qwen4_exp")
    exp_mod.Qwen4ExpModel = FakeExpModel

    monkeypatch.setitem(
        sys.modules, "transformers.models.qwen4_moe.modeling_qwen4_moe", moe_mod
    )
    monkeypatch.setitem(
        sys.modules, "transformers.models.qwen4_exp.modeling_qwen4_exp", exp_mod
    )
    assert require_qwen4_exp_vision_runtime("qwen4_moe") is FakeMoeModel
    assert require_qwen4_exp_vision_runtime("qwen4_exp") is FakeExpModel

    monkeypatch.setitem(
        sys.modules, "transformers.models.qwen4_moe.modeling_qwen4_moe", None
    )
    assert require_qwen4_exp_vision_runtime("qwen4_moe") is FakeExpModel


@pytest.mark.parametrize(
    ("recipe_path", "expected_version"),
    [
        ("examples/vlm/qwen4_35b_a3b_megatron_geometry3k_grpo.yaml", "v1"),
        ("examples/vlm/qwen4_35b_a3b_megatron_geometry3k_grpo_v2.yaml", "v2"),
    ],
)
def test_qwen4_vlm_recipes_parse_as_valid_grpo_configs(
    recipe_path: str, expected_version: str
):
    cfg, _ = load_expr_config(["--config", recipe_path], GRPOConfig)
    assert cfg.actor.path == "Qwen/Qwen4-35B-A3B"
    assert cfg.actor.weight_update_mode == "awex"
    assert cfg.actor.megatron.bridge_type == "mcore-bridge"
    assert cfg.actor.megatron.freeze_ple_table is True
    assert cfg.rollout._version == expected_version
    assert cfg.actor._version == expected_version
    assert cfg.rollout.agent.tool_call_parser == "qwen4"
    assert cfg.rollout.agent.reasoning_parser == "qwen4"
    assert cfg.rollout.agent.chat_template_kwargs == {"reasoning_effort": "high"}


def test_visual_segments_supports_sglang_v1_tp_group_layout():
    class FakeGroup:
        def __init__(self, rank_in_group: int, world_size: int):
            self.rank_in_group = rank_in_group
            self.world_size = world_size

    class QKVParallelLinear:
        def __init__(self):
            self.tp_group = FakeGroup(rank_in_group=1, world_size=2)
            self.kv_tp_group = FakeGroup(rank_in_group=1, world_size=2)
            self.total_num_heads = 16
            self.total_num_kv_heads = 16
            self.head_size = 72
            self.v_head_size = 72

    segments, local_shape = visual_segments(
        QKVParallelLinear(),
        "model.visual.blocks.0.attn.qkv_proj.weight",
        (3 * 16 * 72, 1152),
    )
    assert local_shape == (3 * 8 * 72, 1152)
    assert segments == [
        (0, 576, 1152, 0),
        (0, 1728, 2304, 576),
        (0, 2880, 3456, 1152),
    ]

    class ColumnParallelLinear:
        def __init__(self):
            self.tp_group = None
            self.output_partition_sizes = [4304]

    col_segments, col_shape = visual_segments(
        ColumnParallelLinear(),
        "model.visual.blocks.0.mlp.linear_fc1.weight",
        (4304, 1152),
    )
    assert col_shape == (4304, 1152)
    assert col_segments == [(0, 0, 4304, 0)]


def test_sglang_adapter_model_context_includes_attn_cp_axes():
    from types import SimpleNamespace

    from areal.engine.awex.adapters.sglang_adapter import AwexSGLangAdapter

    scheduler = SimpleNamespace(
        server_args=SimpleNamespace(tp_size=2, pp_size=1, dp_size=1),
        tp_rank=1,
        pp_rank=0,
        attn_tp_rank=1,
        attn_tp_size=2,
        attn_dp_rank=0,
        local_rank=1,
    )
    adapter = AwexSGLangAdapter(scheduler)
    ctx = adapter._get_model_context()
    assert ctx["attn_cp_rank"] == 0
    assert ctx["attn_cp_size"] == 1

    scheduler.ps = SimpleNamespace(attn_cp_rank=1, attn_cp_size=2)
    ctx_cp = adapter._get_model_context()
    assert ctx_cp["attn_cp_rank"] == 1
    assert ctx_cp["attn_cp_size"] == 2


def test_sglang_adapter_config_proxy_derives_enable_dp_attention_on_v1():
    from types import SimpleNamespace

    from areal.engine.awex.adapters.sglang_adapter import AwexSGLangAdapter

    scheduler = SimpleNamespace(
        server_args=SimpleNamespace(
            tp_size=2,
            pp_size=1,
            dp_size=1,
            attn_dp_size=1,
            enable_dp_lm_head=False,
            moe_dense_tp_size=1,
            ep_size=1,
        )
    )
    adapter = AwexSGLangAdapter(scheduler)
    cfg = adapter._awex_infer_engine_config()
    assert cfg.enable_dp_attention is False
    assert cfg.tp_size == 2

    scheduler.server_args.attn_dp_size = 2
    assert adapter._awex_infer_engine_config().enable_dp_attention is True


def test_sglang_v1_paused_loop_hook_and_retract_idle(monkeypatch):
    from areal.engine.awex.plugins.sglang_plugin import (
        AwexSchedulerPlugin,
        _is_scheduler_paused,
        _retract_memory_idle,
    )

    events: list[str] = []

    class FakeSGLangV1Scheduler:
        def __init__(self):
            self.pause_state = SimpleNamespace(paused=True)
            self.waiting_queue = ["parked_req"]
            self.server_args = SimpleNamespace(tp_size=1, pp_size=1)
            self.tp_worker = SimpleNamespace(model_runner=SimpleNamespace(gpu_id=3))

        def is_fully_idle(self, ignore_waiting: bool = False) -> bool:
            return bool(ignore_waiting)

        def ingest_requests(self):
            events.append("ingest")

        def _record_scheduler_state_for_paused_engine(self):
            events.append("record_paused")

    scheduler = FakeSGLangV1Scheduler()
    assert _is_scheduler_paused(scheduler) is True

    with _retract_memory_idle(scheduler, scheduler):
        assert scheduler.is_fully_idle() is True
    assert scheduler.waiting_queue == ["parked_req"]

    plugin = AwexSchedulerPlugin(scheduler)
    plugin._paused_poll_interval_s = 0.0
    monkeypatch.setattr(
        plugin, "process_awex_queue", lambda: events.append("awex_queue")
    )
    plugin._patch_event_loop()

    scheduler.ingest_requests()
    scheduler._record_scheduler_state_for_paused_engine()
    assert events == ["ingest", "record_paused", "awex_queue"]


def test_qwen4_awex_memory_sglang_v1_pause_and_idle():
    from areal.models.mcore.qwen4_exp_awex_memory import (
        _is_scheduler_paused,
        _manager_is_idle_for_release,
    )

    scheduler = SimpleNamespace(pause_state=SimpleNamespace(paused=True))
    manager = SimpleNamespace(
        scheduler=scheduler,
        is_fully_idle=lambda ignore_waiting=False: bool(ignore_waiting),
    )
    assert _is_scheduler_paused(scheduler) is True
    assert _manager_is_idle_for_release(manager) is True


def test_parallel_attr_resolves_runner_and_device_gpu_id(monkeypatch):
    from areal.engine.awex.parallel import resolve_scheduler_parallel_attr

    scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(model_runner=SimpleNamespace(gpu_id=5))
    )
    assert resolve_scheduler_parallel_attr(scheduler, "gpu_id") == 5

    fake_rt = SimpleNamespace(
        get_parallel=lambda: SimpleNamespace(tp_rank=1, dp_rank=0),
        get_device=lambda: SimpleNamespace(gpu_id=7),
    )
    monkeypatch.setitem(sys.modules, "sglang", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "sglang.srt", SimpleNamespace(runtime_context=fake_rt)
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.runtime_context", fake_rt)

    bare_scheduler = SimpleNamespace()
    assert resolve_scheduler_parallel_attr(bare_scheduler, "tp_rank") == 1
    assert resolve_scheduler_parallel_attr(bare_scheduler, "gpu_id") == 7


def test_v2_rpc_proxy_uses_sglang_v1_sock_send_recv(monkeypatch):
    from areal.v2.inference_service.sglang.rpc_proxy import RpcProxy

    class FakeRpcReqInput:
        def __init__(self, method, parameters=None):
            self.method = method
            self.parameters = parameters

    class FakeRpcReqOutput:
        def __init__(self, success=True, message=""):
            self.success = success
            self.message = message

    sent: list[object] = []
    fake_io = SimpleNamespace(
        RpcReqInput=FakeRpcReqInput,
        RpcReqOutput=FakeRpcReqOutput,
        sock_send=lambda sock, obj: sent.append((sock, obj)),
        sock_recv=lambda sock, flags=0: FakeRpcReqOutput(success=True),
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.io_struct", fake_io)
    monkeypatch.setitem(
        sys.modules, "sglang.srt.managers", SimpleNamespace(io_struct=fake_io)
    )

    import areal.v2.inference_service.sglang.rpc_proxy as rpc_mod

    monkeypatch.setattr(rpc_mod, "RpcReqInput", FakeRpcReqInput)
    monkeypatch.setattr(rpc_mod, "RpcReqOutput", FakeRpcReqOutput)

    proxy = object.__new__(RpcProxy)
    proxy._rpc_socket = object()
    proxy._result_pull = None
    proxy.collective_rpc("awex_report_parallelism")
    assert len(sent) == 1
    assert sent[0][1].method == "awex_report_parallelism"


def test_qwen4_vl_image_token_count_compat(monkeypatch):
    import torch

    from areal.engine.sglang_processors._token_counts import (
        install_qwen_vl_image_token_count_compat,
        resolve_qwen_vl_image_token_counts,
    )

    class FakeImageProcessor:
        merge_size = 2

        def get_number_of_image_patches(self, height, width, images_kwargs=None):
            return (height // 16) * (width // 16)

    qwen4_processor = SimpleNamespace(image_processor=FakeImageProcessor())
    pil_like = SimpleNamespace(height=64, width=96)
    tensor_img = torch.zeros((3, 32, 64))
    assert resolve_qwen_vl_image_token_counts(
        qwen4_processor, [pil_like, tensor_img]
    ) == [6, 2]

    in_tree_calls: list[list[tuple[int, int]]] = []
    in_tree_processor = SimpleNamespace(
        _get_num_multimodal_tokens=lambda image_sizes: (
            in_tree_calls.append(image_sizes)
            or SimpleNamespace(num_image_tokens=[11, 13])
        )
    )
    assert resolve_qwen_vl_image_token_counts(
        in_tree_processor, [pil_like, tensor_img]
    ) == [11, 13]
    assert in_tree_calls == [[(64, 96), (32, 64)]]

    orig_calls: list[object] = []

    class FakeQwenVLImageProcessor:
        def __init__(self, processor):
            self._processor = processor

        def resolve_image_token_counts(self, images):
            orig_calls.append(images)
            return [99]

    fake_mod = SimpleNamespace(QwenVLImageProcessor=FakeQwenVLImageProcessor)
    monkeypatch.setitem(sys.modules, "sglang", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "sglang.srt", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "sglang.srt.multimodal", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "sglang.srt.multimodal.processors", SimpleNamespace()
    )
    monkeypatch.setitem(
        sys.modules, "sglang.srt.multimodal.processors.qwen_vl", fake_mod
    )

    assert install_qwen_vl_image_token_count_compat() is True
    assert install_qwen_vl_image_token_count_compat() is True
    assert FakeQwenVLImageProcessor(qwen4_processor).resolve_image_token_counts(
        [pil_like]
    ) == [6]
    assert FakeQwenVLImageProcessor(in_tree_processor).resolve_image_token_counts(
        [pil_like]
    ) == [99]
    assert len(orig_calls) == 1


def test_sglang_config_moe_runner_backend_forwarding():
    from areal.api.cli_args import SGLangConfig

    default_args = SGLangConfig.build_args(
        SGLangConfig(model_path="Qwen/Qwen4-35B-A3B"), tp_size=2, base_gpu_id=0
    )
    assert "moe_runner_backend" not in default_args
    assert "--moe-runner-backend" not in SGLangConfig.build_cmd_from_args(default_args)

    triton_args = SGLangConfig.build_args(
        SGLangConfig(model_path="Qwen/Qwen4-35B-A3B", moe_runner_backend="triton"),
        tp_size=2,
        base_gpu_id=0,
    )
    assert triton_args["moe_runner_backend"] == "triton"
    triton_cmd = SGLangConfig.build_cmd_from_args(triton_args)
    backend_idx = triton_cmd.index("--moe-runner-backend")
    assert triton_cmd[backend_idx + 1] == "triton"


def test_qwen4_example_configs_enable_moe_permute_fusion():
    import yaml

    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "examples/vlm/qwen4_35b_a3b_megatron_geometry3k_grpo.yaml",
        "examples/vlm/qwen4_35b_a3b_megatron_geometry3k_grpo_v2.yaml",
    ):
        cfg = yaml.safe_load((repo_root / rel).read_text(encoding="utf-8"))
        assert cfg["actor"]["megatron"]["moe_permute_fusion"] is True
        assert cfg["sglang"]["kv_cache_dtype"] == "bfloat16"
        env_vars = cfg["actor"]["scheduling_spec"][0]["env_vars"]
        assert env_vars["AREAL_DISABLE_QWEN4_KV_FP4_QUANT"] == "1"
