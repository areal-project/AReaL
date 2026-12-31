# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from areal.engine.megatron_engine import MegatronEngine
from areal.engine.r3.asserts import R3Error
from areal.engine.r3.config import R3MoEConfig


def _fake_engine(
    routed_experts: torch.Tensor,
    *,
    routing_valid: torch.Tensor | None = None,
    num_moe_layers: int = 2,
    topk: int = 2,
    num_moe_experts: int = 4,
) -> MegatronEngine:
    engine = object.__new__(MegatronEngine)
    engine._r3_enabled = True
    engine.enable_tree_training = False
    engine.is_vision_model = False
    engine.use_padded_seq = False
    engine.device = torch.device("cpu")
    engine._r3_pending_routed_experts = routed_experts
    engine._r3_pending_valid = (
        torch.ones(
            routed_experts.shape[0],
            dtype=torch.bool,
        )
        if routing_valid is None
        else routing_valid
    )
    engine._r3_moe_config = R3MoEConfig(
        num_layers=num_moe_layers,
        num_moe_layers=num_moe_layers,
        topk=topk,
        moe_layer_indices=tuple(range(num_moe_layers)),
        global_to_moe_index={idx: idx for idx in range(num_moe_layers)},
    )
    engine._r3_num_moe_experts = num_moe_experts
    return engine


def _fake_mb_list(batch_size: int) -> SimpleNamespace:
    return SimpleNamespace(
        forward_indices=None,
        mbs=[{"cu_seqlens": torch.tensor([0, batch_size], dtype=torch.int32)}],
        group_lens=[batch_size],
        padding_lengths=[0],
        padded_to_lengths=[batch_size],
    )


def test_prepare_r3_forward_context_rejects_layer_topk_mismatch():
    routed = torch.ones(1, 4, 3, 2, dtype=torch.int32)
    engine = _fake_engine(routed, num_moe_layers=2, topk=2)

    with pytest.raises(R3Error, match="layer/topk dims do not match"):
        engine._prepare_r3_forward_context(_fake_mb_list(batch_size=1))


@pytest.mark.parametrize("bad_expert_id", [-1, 4])
def test_prepare_r3_forward_context_rejects_expert_id_out_of_range(
    bad_expert_id: int,
):
    routed = torch.ones(1, 4, 2, 2, dtype=torch.int32)
    routed[0, 0, 0, 0] = bad_expert_id
    engine = _fake_engine(routed, num_moe_experts=4)

    with pytest.raises(R3Error, match="outside Megatron MoE range"):
        engine._prepare_r3_forward_context(_fake_mb_list(batch_size=1))


def test_prepare_r3_forward_context_records_batch_validity_stats():
    routed = torch.ones(3, 4, 2, 2, dtype=torch.int32)
    valid = torch.tensor([True, False, True])
    engine = _fake_engine(routed, routing_valid=valid)
    mb_list = SimpleNamespace(
        forward_indices=[2, 0, 1],
        mbs=[
            {"cu_seqlens": torch.tensor([0, 4, 8], dtype=torch.int32)},
            {"cu_seqlens": torch.tensor([0, 4], dtype=torch.int32)},
        ],
        group_lens=[8, 4],
        padding_lengths=[2, 0],
        padded_to_lengths=[10, 4],
    )

    context = engine._prepare_r3_forward_context(mb_list)

    assert context["valid_mbs"][0].tolist() == [True, True]
    assert context["valid_mbs"][1].tolist() == [False]
    assert context["real_tokens_by_mb"] == [8, 4]
    stats = context["stats"]
    assert stats["batches_with_side_channel"] == 1
    assert stats["logical_microbatches"] == 2
    assert stats["samples_total"] == 3
    assert stats["routing_valid_samples"] == 2
    assert stats["routing_invalid_samples"] == 1
    assert stats["routing_valid_fraction"] == pytest.approx(2 / 3)
    assert stats["tokens_real"] == 12
    assert stats["tokens_padded"] == 14
    assert stats["tokens_padding"] == 2


def test_begin_r3_microbatch_replay_counts_no_router_stage():
    routed = torch.ones(1, 4, 2, 2, dtype=torch.int32)
    engine = _fake_engine(routed)
    engine._r3_router_groups = {0: []}
    context = engine._prepare_r3_forward_context(_fake_mb_list(batch_size=1))

    replay = engine._begin_r3_microbatch_replay(
        context,
        vp_stage=0,
        mb_idx=0,
        mb_input=SimpleNamespace(orig_mb={}),
        forward_only=True,
        sequence_parallel=False,
    )

    assert replay is None
    assert context["stats"]["mode_no_router_microbatches"] == 1
    assert context["stats"]["no_router_real_tokens"] == 1
    assert context["stats"]["router_stage_microbatches"] == 0


def test_begin_r3_microbatch_replay_counts_invalid_record_fallback(monkeypatch):
    routed = torch.ones(1, 4, 2, 2, dtype=torch.int32)
    engine = _fake_engine(routed, routing_valid=torch.tensor([False]))
    ref = object()
    engine._r3_router_groups = {0: [ref]}
    context = engine._prepare_r3_forward_context(_fake_mb_list(batch_size=1))
    actions = []
    monkeypatch.setattr(
        "areal.engine.megatron_engine.set_router_replay_action",
        lambda refs, action: actions.append((refs, action)),
    )

    replay_refs, mode = engine._begin_r3_microbatch_replay(
        context,
        vp_stage=0,
        mb_idx=0,
        mb_input=SimpleNamespace(orig_mb={}),
        forward_only=False,
        sequence_parallel=False,
    )

    assert replay_refs == [ref]
    assert mode == "record"
    assert actions == [([ref], "RECORD")]
    stats = context["stats"]
    assert stats["router_stage_microbatches"] == 1
    assert stats["skipped_microbatches"] == 1
    assert stats["invalid_samples"] == 1
    assert stats["skip_invalid_sample"] == 1
    assert stats["mode_record_microbatches"] == 1
    assert stats["record_real_tokens"] == 1


def test_initialize_r3_router_replay_rejects_effective_moe_router_fusion():
    engine = object.__new__(MegatronEngine)
    engine._r3_enabled = True
    engine.model = []
    engine.tf_config = SimpleNamespace(moe_router_fusion=True)

    with pytest.raises(R3Error, match="moe_router_fusion=True"):
        engine._initialize_r3_router_replay()


def test_prepare_r3_forward_context_transport_padding_keeps_routing_aligned():
    """Transport rows must not borrow a real sample's expert choices."""
    routed = torch.ones(1, 4, 2, 2, dtype=torch.int32)
    engine = _fake_engine(routed)
    mb_list = SimpleNamespace(
        forward_indices=[1, 0],
        transport_dummy_count=1,
        mbs=[{"cu_seqlens": torch.tensor([0, 4, 8], dtype=torch.int32)}],
        group_lens=[8],
        padding_lengths=[0],
        padded_to_lengths=[8],
    )
    context = engine._prepare_r3_forward_context(mb_list)
    assert context["routed_mbs"][0].device.type == "cpu"
    torch.testing.assert_close(context["routed_mbs"][0][1], routed[0], rtol=0, atol=0)
    torch.testing.assert_close(
        context["valid_mbs"][0],
        torch.tensor([False, True]),
        rtol=0,
        atol=0,
    )


def test_begin_r3_replay_transfers_only_local_slabs_after_cpu_layout(monkeypatch):
    """Packing must see CPU data; global routing never moves to the target device."""
    from areal.engine import megatron_engine as module
    from areal.engine.r3.layout import prepare_native_replay_slabs

    routed = torch.ones(1, 4, 2, 2, dtype=torch.int32)
    engine = _fake_engine(routed)
    engine.device = torch.device("meta")
    refs = [object()]
    engine._r3_router_groups = {0: refs}
    engine._r3_local_moe_indices = {0: [1]}
    context = engine._prepare_r3_forward_context(_fake_mb_list(batch_size=1))
    cu = torch.tensor([0, 4], dtype=torch.int32)
    mb_input = SimpleNamespace(
        orig_mb={"cu_seqlens": cu}, padded_mb={"cu_seqlens": cu}, old_cu_seqlens=cu
    )
    monkeypatch.setattr(module.mpu, "get_context_parallel_world_size", lambda: 1)
    calls = []

    def prepare(routes, valid, mb, layers, **kwargs):
        assert routes.device.type == "cpu"
        assert valid.device.type == "cpu"
        assert mb.padded_mb["cu_seqlens"].device.type == "cpu"
        calls.append("prepare")
        return prepare_native_replay_slabs(routes, valid, mb, layers, **kwargs)

    def set_targets(actual_refs, targets):
        assert actual_refs is refs
        assert len(targets) == 1
        assert targets[0].shape == (4, 2)
        assert targets[0].device.type == "meta"
        assert targets[0].dtype == torch.long
        calls.append("transfer")

    monkeypatch.setattr(module, "prepare_native_replay_slabs", prepare)
    monkeypatch.setattr(module, "set_target_indices", set_targets)
    monkeypatch.setattr(module, "set_router_replay_action", lambda *args: None)
    result = engine._begin_r3_microbatch_replay(
        context,
        vp_stage=0,
        mb_idx=0,
        mb_input=mb_input,
        forward_only=True,
        sequence_parallel=False,
    )
    assert result == (refs, "replay")
    assert calls == ["prepare", "transfer"]


def test_finish_r3_forward_only_releases_native_backward_queue():
    """Logprob microbatches must not retain targets for an unused backward."""
    from megatron.core.transformer.moe.router_replay import RouterReplay

    from areal.engine.r3.discovery import NativeRouterReplayRef
    from areal.engine.r3.orchestration import set_router_replay_action

    replay = RouterReplay()
    ref = NativeRouterReplayRef(0, "router", torch.nn.Identity(), replay)
    try:
        replay.set_target_indices(torch.ones(4, 2, dtype=torch.long))
        set_router_replay_action([ref], "REPLAY_FORWARD")
        engine = object.__new__(MegatronEngine)
        engine._finish_r3_microbatch_replay([ref], "replay", forward_only=True)
        assert replay.replay_backward_list == []
        assert replay.target_topk_idx is None
        assert replay.router_replay_action is None
    finally:
        replay.clear_global_router_replay_instances()


def test_ragged_replay_preserves_row_views_after_forward_reorder():
    routed = torch.ones(2, 4, 2, 2, dtype=torch.int32)
    engine = _fake_engine(routed)
    engine._r3_pending_routed_experts = (routed[0, :2], routed[1])
    mb_list = SimpleNamespace(
        forward_indices=[1, 0],
        mbs=[{"cu_seqlens": torch.tensor([0, 4, 6])}],
        group_lens=[6],
        padding_lengths=[0],
        padded_to_lengths=[6],
    )
    context = engine._prepare_r3_forward_context(mb_list)
    rows = context["routed_mbs"][0]
    assert [len(row) for row in rows] == [4, 2]
    assert rows[0].data_ptr() == routed[1].data_ptr()


def test_ling_r3_model_packing_with_dense_prefix_and_zigzag_cp(monkeypatch):
    from areal.engine.core.model import resolve_sequence_packing_mode
    from areal.engine.megatron_utils import packed_context_parallel as packing
    from areal.engine.r3.layout import prepare_native_replay_slabs

    engine = _fake_engine(
        torch.ones(2, 64, 68, 8, dtype=torch.int32),
        num_moe_layers=68,
        topk=8,
        num_moe_experts=512,
    )
    engine.is_vision_model = True
    engine.bridge_cls = "mbridge"
    engine.hf_config = SimpleNamespace(
        model_type="bailing_moe_v3_vl",
        architectures=["BailingMoeV3VLForConditionalGeneration"],
        text_config=SimpleNamespace(first_k_dense_replace=4),
    )
    engine.tf_config = SimpleNamespace(
        num_layers=72, moe_layer_freq=[0] * 4 + [1] * 68, moe_enable_routing_replay=True
    )
    engine.sequence_packing_mode = resolve_sequence_packing_mode(
        engine.hf_config.model_type, engine.bridge_cls
    )
    routes = tuple(
        torch.arange(s * 68 * 8, dtype=torch.int32).reshape(s, 68, 8) % 511
        for s in (31, 63)
    )
    engine._r3_pending_routed_experts = routes
    orig = torch.tensor([0, 31, 94], dtype=torch.int32)
    padded = torch.tensor([0, 32, 96], dtype=torch.int32)
    mb_list = SimpleNamespace(
        forward_indices=None,
        mbs=[{"cu_seqlens": orig}],
        group_lens=[94],
        padding_lengths=[2],
        padded_to_lengths=[96],
    )
    context = engine._prepare_r3_forward_context(mb_list)
    item = SimpleNamespace(
        orig_mb={"cu_seqlens": orig},
        padded_mb={"cu_seqlens": padded},
        old_cu_seqlens=orig,
    )
    monkeypatch.setattr(packing.mpu, "get_context_parallel_world_size", lambda: 16)
    expected = torch.cat([routes[0], routes[0][-1:], routes[1], routes[1][-1:]])
    for rank in range(16):
        monkeypatch.setattr(packing.mpu, "get_context_parallel_rank", lambda: rank)
        indices = [
            rank,
            31 - rank,
            32 + rank * 2,
            33 + rank * 2,
            94 - rank * 2,
            95 - rank * 2,
        ]
        for start, end in [(0, 16), (16, 33), (33, 50), (50, 68)]:
            result = prepare_native_replay_slabs(
                context["routed_mbs"][0],
                context["valid_mbs"][0],
                item,
                list(range(start, end)),
                sequence_parallel=False,
            )
            torch.testing.assert_close(
                torch.stack(result.slabs, dim=1),
                expected[indices, start:end].long(),
                rtol=0,
                atol=0,
            )
    engine.tf_config.moe_layer_freq[0] = 1
    with pytest.raises(R3Error, match="LingVL"):
        engine._validate_r3_packing()
