# SPDX-License-Identifier: Apache-2.0
"""Exercise bridge registration without teaching the engine another model name."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("megatron.core")
pytest.importorskip("mbridge")

from areal.api import FinetuneSpec, MegatronParallelStrategy
from areal.api.cli_args import MegatronEngineConfig, TrainEngineConfig
from areal.engine.core.model import SequencePackingMode
from areal.engine.megatron_engine import MegatronEngine
from areal.engine.megatron_utils import packed_context_parallel as packing
from areal.engine.megatron_utils.checkpointer import (
    CheckpointMetadata,
    MegatronCheckpointManager,
)
from areal.models.mcore import registry
from areal.models.mcore.mcore_bridge_adapter import MCoreBridgeAdapter
from areal.models.mcore.model_layout import ModelLayout, resolve_model_layout
from areal.models.mcore.packed_sft import PackedSFTAdapter, configure_packed_sft


class ExampleBridge:
    model_layout = ModelLayout(SequencePackingMode.MODEL_THD, vision=True)

    def __init__(self, hf_config, *, path, config, packed_sft):
        self.hf_config = hf_config
        self.config = SimpleNamespace(sequence_parallel=True)
        self.packed_sft_adapter = PackedSFTAdapter() if packed_sft else None

    def checkpoint_metadata(self, parallel):
        return CheckpointMetadata(
            "example", {"tp": parallel.tensor_parallel_size}, Mock()
        )


def test_registered_bridge_owns_layout_sft_and_checkpoint(monkeypatch, tmp_path):
    # An unrelated model must never parse Ling's options, even on the same worker.
    monkeypatch.setenv("AREAL_LING_KEEP_LAYERS", "unused")
    architecture = "ExampleForConditionalGeneration"
    monkeypatch.setitem(registry.MBRIDGE_FACTORIES, architecture, ExampleBridge)
    hf = SimpleNamespace(model_type="example", architectures=[architecture])
    mcore = MegatronEngineConfig(bridge_type="mbridge")
    bridge = registry.build_mbridge(
        hf, path=str(tmp_path), config=mcore, packed_sft=True
    )
    layout = resolve_model_layout(hf, "mbridge", bridge)
    assert layout is bridge.model_layout
    assert layout.vision and not layout.chunked_vision_head
    assert not layout.supports_replay(bridge.config, layout.packing)
    parallel = MegatronParallelStrategy(tensor_parallel_size=2)
    spec = FinetuneSpec(
        1, 2, 1, packed_sft_files=("example.arrow",), supervised_lm_head=True
    )

    def configure():
        return configure_packed_sft(
            bridge,
            spec,
            SimpleNamespace(is_critic=False, megatron=mcore),
            bridge.config,
            parallel,
            model_owned_thd=layout.packing == SequencePackingMode.MODEL_THD,
            tree_training=False,
        )

    adapter, effective = configure()
    assert adapter is bridge.packed_sft_adapter and adapter.supervised_only
    assert effective is mcore
    assert adapter.preferred_fp8_rows_per_shard is None
    assert adapter.plan_images({}) is None
    parallel.context_parallel_size = 2
    bridge.config.cp_partition_mode = "contiguous"
    with pytest.raises(ValueError, match="zigzag"):
        configure()
    bridge.config.cp_partition_mode = "zigzag"
    spec.expert_placement_csv = "unsupported"
    with pytest.raises(ValueError, match="expert_placement"):
        configure()
    spec.expert_placement_csv = None
    spec.packed_sft_files = ()
    with pytest.raises(ValueError, match="SFT actor adapter"):
        configure()
    spec.is_sft = True
    assert configure()[0] is adapter
    mcore.enable_mtp_training = True
    with pytest.raises(ValueError, match="without MTP"):
        configure()
    mcore.enable_mtp_training = False
    spec.supervised_lm_head = False
    assert configure()[0] is adapter and not adapter.supervised_only
    spec.is_sft = False
    assert configure()[0] is None

    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    extra = registry.checkpoint_metadata_for(bridge, hf, parallel)
    manager = MegatronCheckpointManager(
        [SimpleNamespace(sharded_state_dict=dict)], None, None, model_metadata=extra
    )
    state = manager.generate_state_dict(with_optimizer=False, with_rng=False)
    assert state["example"].data == {"tp": 2}
    assert state["example"].replica_id == 0
    assert manager.generate_state_dict(
        with_optimizer=False, with_rng=False, is_loading=True
    ) == {"model": {}}
    manager.model_metadata = CheckpointMetadata("model", {}, Mock())
    with pytest.raises(ValueError, match="Duplicate checkpoint key"):
        manager.generate_state_dict(with_optimizer=False, with_rng=False)


@pytest.mark.parametrize(
    "architecture, v3",
    [
        ("BailingMoeV3ForCausalLM", True),
        ("BailingMoeV2_5ForCausalLM", False),
        ("BailingHybridForCausalLM", False),
        (None, False),
    ],
)
def test_shared_model_type_uses_exact_architecture(
    monkeypatch, tmp_path, architecture, v3
):
    hf = SimpleNamespace(
        model_type="bailing_hybrid",
        architectures=[architecture] if architecture else None,
    )
    fallback = Mock()
    monkeypatch.setattr(registry.mbridge.AutoBridge, "from_pretrained", fallback)
    ctor = Mock()
    monkeypatch.setattr(registry, "BailingV3Bridge", ctor)
    bridge = registry.build_mbridge(
        hf, path=str(tmp_path), config=MegatronEngineConfig(), packed_sft=False
    )
    assert bridge is (ctor.return_value if v3 else fallback.return_value)
    assert ctor.call_count == int(v3)
    assert fallback.call_count == int(not v3)


def test_shared_layout_does_not_imply_shared_capabilities():
    ling = resolve_model_layout(
        SimpleNamespace(
            model_type="bailing_moe_v3_vl",
            architectures=["BailingMoeV3VLForConditionalGeneration"],
        ),
        "mbridge",
    )
    qwen = resolve_model_layout(
        SimpleNamespace(model_type="qwen3_5"), "megatron-bridge"
    )
    assert ModelLayout(SequencePackingMode.PADDED).use_padded_seq
    assert not ModelLayout(SequencePackingMode.PADDED, vision=True).use_padded_seq
    assert ling.packing == qwen.packing == SequencePackingMode.MODEL_THD
    assert qwen.chunked_vision_head and not ling.chunked_vision_head
    assert ling.replay_dense_prefix == 0 and qwen.replay_dense_prefix is None
    assert (
        registry.fp8_training_policy(
            "megatron-bridge", SimpleNamespace(model_type="qwen3_5_moe")
        )
        is None
    )


def test_batch_keys_cannot_select_an_output_processor_or_override_packing(monkeypatch):
    monkeypatch.setattr(packing.mpu, "is_pipeline_last_stage", lambda **kw: False)
    batch = dict(
        input_ids=torch.arange(6),
        cu_seqlens=torch.tensor([0, 2, 6], dtype=torch.int32),
        max_seqlen=4,
        packed_image_plan=object(),
        sft_rows=object(),
        sft_padding_mask=object(),
        sft_num_tokens=6,
        flat_packed_positions=True,
    )
    model = Mock(return_value=torch.ones(1))
    packing.packed_context_parallel_forward(
        model, batch, is_vision_model=True, use_model_packed_seq=True
    )
    kwargs = model.call_args.kwargs
    assert kwargs["input_ids"].shape == (2, 4)
    assert set(kwargs) == {
        "input_ids",
        "position_ids",
        "attention_mask",
        "packed_seq_params",
    }
    for key in ("input_ids", "output_processor", "loss_mask", "packed_seq_params"):
        with pytest.raises(ValueError, match="reserved"):
            packing.packed_context_parallel_forward(
                model,
                batch,
                use_model_packed_seq=True,
                forward_plan=packing.PackedForwardPlan({key: object()}),
            )
    model.assert_called_once()


@pytest.mark.parametrize("weight_format", ["hf", "dcp"])
def test_bridge_cache_is_invalidated_before_weight_load(weight_format):
    engine = object.__new__(MegatronEngine)
    engine.bridge_type = "mcore-bridge"
    engine.bridge = object.__new__(MCoreBridgeAdapter)
    engine.bridge.hf_config = SimpleNamespace(architectures=["OtherModel"])
    with pytest.raises(NotImplementedError, match="explicit Qwen4Exp"):
        engine.connect_engine(object(), SimpleNamespace(type="awex"))
    events = []
    engine.bridge.frozen_binder = SimpleNamespace(
        invalidate=lambda: events.append("invalidate")
    )
    engine._checkpoint_aware_context = lambda **kw: nullcontext()
    engine.checkpointer = SimpleNamespace(
        load_checkpoint=lambda *a, **kw: events.append("load"),
        load_model_weights_only=lambda fn: fn(),
    )
    engine._load_model_from_hf = lambda path: events.append("load")
    engine.load(
        SimpleNamespace(weight_format=weight_format, path="source", with_optim=False)
    )
    assert events == ["invalidate", "load"]


def test_awex_frozen_cache_belongs_to_one_bridge(monkeypatch, tmp_path):
    pytest.importorskip("awex")
    from areal.models.mcore import qwen4_exp_awex_binding as binding

    contract = SimpleNamespace(language_model_only=True)
    monkeypatch.setattr(
        binding, "FrozenCheckpoint", lambda *args: SimpleNamespace(contract=contract)
    )
    engine = object.__new__(MegatronEngine)
    engine.bridge_type = "mbridge"
    with pytest.raises(ValueError, match="requires mcore-bridge"):
        binding.actor_frozen_binder(engine)
    engine.bridge_type = "mcore-bridge"
    engine.config = SimpleNamespace(path=tmp_path)
    engine.mcore_config = SimpleNamespace(
        freeze_ple_table=True, language_model_only=True
    )
    engine.bridge = object.__new__(MCoreBridgeAdapter)
    engine.bridge.hf_config = SimpleNamespace(
        architectures=["Qwen4ExpForConditionalGeneration"]
    )
    engine.bridge.prepare_awex(engine)
    binder = binding.actor_frozen_binder(engine)
    assert binder is engine.bridge.frozen_binder
    binder._validated_identity = object()
    engine.bridge.invalidate_weight_cache()
    assert binder._validated_identity is None
    assert object.__new__(MCoreBridgeAdapter).frozen_binder is None


def test_mcore_bridge_owns_position_and_optimizer_overrides(monkeypatch):
    from areal.engine.megatron_utils import qwen4_exp_mrope
    from areal.models.mcore import mcore_bridge_adapter

    adapter = object.__new__(MCoreBridgeAdapter)
    adapter.hf_config = SimpleNamespace(model_type="other")
    adapter.config = SimpleNamespace(position_embedding_type="rope")
    opts = dict(processor=None, language_model_only=False)
    assert adapter.prepare_positions({}, **opts) is None
    assert adapter.optimizer_overrides(None) is None
    adapter.hf_config.model_type = "qwen4_exp"
    monkeypatch.setattr(
        mcore_bridge_adapter,
        "qwen4_exp_optimizer_overrides",
        lambda cfg: {"override": cfg},
    )
    assert adapter.optimizer_overrides(1) == {"override": 1}
    batch = {"position_ids": torch.zeros(1, 5, 3)}
    monkeypatch.setattr(
        qwen4_exp_mrope, "prepare_qwen4_exp_mrope_inputs", lambda data, **kw: batch
    )
    with pytest.raises(ValueError, match="require mrope"):
        adapter.prepare_positions({}, **opts)
    adapter.config.position_embedding_type = "mrope"
    assert adapter.prepare_positions({}, **opts) is batch


@pytest.mark.parametrize("has_hook", [False, True])
def test_text_positions_fall_back_when_bridge_does_not_prepare_them(
    monkeypatch, has_hook
):
    """Text models retain default positions when the hook is absent or returns None."""
    engine = MegatronEngine(TrainEngineConfig(path="example"))
    engine.parallel_strategy = MegatronParallelStrategy()
    engine.sequence_packing_mode = SequencePackingMode.WRAPPER_THD
    engine.logger = Mock()
    engine.bridge = SimpleNamespace()
    if has_hook:
        engine.bridge.prepare_positions = Mock(return_value=None)
    monkeypatch.setattr(packing.mpu, "get_data_parallel_group", lambda: None)
    batch = engine._prepare_mb_list(
        dict(
            input_ids=torch.tensor([[3, 2, 1, 0]]),
            attention_mask=torch.tensor([[1, 1, 1, 0]]),
        )
    )
    if has_hook:
        engine.bridge.prepare_positions.assert_called_once()
    torch.testing.assert_close(batch.mbs[0]["position_ids"], torch.arange(3))


@pytest.mark.parametrize("rank, local_ids", [(0, [0, 1, 6, 7]), (1, [2, 3, 4, 5])])
def test_wrapper_owned_vision_uses_cp_on_a_new_bridge(monkeypatch, rank, local_ids):
    """An mbridge model can supply three-axis positions before packing and CP."""
    from areal.engine import megatron_engine as module

    engine = MegatronEngine(
        TrainEngineConfig(
            path="example", megatron=MegatronEngineConfig(bridge_type="mbridge")
        )
    )
    engine.parallel_strategy = MegatronParallelStrategy(context_parallel_size=2)
    engine.logger = Mock()
    engine.processor = object()
    positions = torch.arange(8).view(1, 8, 1) + torch.tensor([0, 10, 20])
    engine.bridge = SimpleNamespace(
        model_layout=ModelLayout(SequencePackingMode.WRAPPER_THD, vision=True),
        prepare_positions=Mock(
            side_effect=lambda batch, **kw: dict(batch, position_ids=positions)
        ),
    )
    engine.hf_config = SimpleNamespace(model_type="example")
    engine.sequence_packing_mode = engine.model_layout.packing
    engine.is_vision_model = engine.model_layout.vision
    engine.use_padded_seq = False
    engine.tf_config = SimpleNamespace(num_moe_experts=None)
    engine._ensure_ready = lambda: None
    engine.process_group_initialized = True
    engine._cpu_group = object()
    engine.device, engine.dtype = "cpu", torch.bfloat16
    engine.model = [Mock(vp_stage=0, return_value=torch.ones(4, 1, 2))]
    raw = dict(
        input_ids=torch.arange(8).view(1, 8),
        attention_mask=torch.ones(1, 8, dtype=torch.bool),
        multi_modal_input=[{"pixel_values": torch.ones(2, 4)}],
    )
    monkeypatch.setattr(module.mpu, "get_data_parallel_group", lambda: None)
    batch = engine._prepare_mb_list(raw)
    engine.bridge.prepare_positions.assert_called_once_with(
        raw, processor=engine.processor, language_model_only=False
    )
    assert "position_ids" not in raw

    def schedule(**kwargs):
        kwargs["forward_step_func"](kwargs["data_iterator"], kwargs["model"])

    monkeypatch.setattr(module, "get_forward_backward_func", lambda: schedule)
    monkeypatch.setattr(
        module, "validate_transport_padding", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(module.mpu, "get_context_parallel_world_size", lambda: 2)
    monkeypatch.setattr(module.mpu, "get_context_parallel_rank", lambda: rank)
    monkeypatch.setattr(module.mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(module.mpu, "is_pipeline_last_stage", lambda **kw: False)
    engine.forward_backward_batch(batch, lambda *_: None, forward_only=True)
    kw = engine.model[0].call_args.kwargs
    # The wrapper represents page padding as a separate segment after the real row.
    local_length = batch.padded_to_lengths[0] // 2
    assert kw["input_ids"].shape == (1, local_length)
    assert kw["position_ids"].shape == (3, 1, local_length)
    count = len(local_ids)
    torch.testing.assert_close(kw["input_ids"][0, :count], torch.tensor(local_ids))
    torch.testing.assert_close(
        kw["position_ids"][:, :, :count], positions[:, local_ids].permute(2, 0, 1)
    )
    torch.testing.assert_close(
        kw["pixel_values"], raw["multi_modal_input"][0]["pixel_values"]
    )
    assert kw["packed_seq_params"].qkv_format == "thd"
