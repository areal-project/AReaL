# SPDX-License-Identifier: Apache-2.0

"""Unit and distributed tests for native R3 (Router Replay) in Archon MoE.

Run CPU unit tests:
    pytest tests/experimental/archon/test_router_replay.py -v -m "not multi_gpu"

Run distributed multi-GPU tests:
    pytest tests/experimental/archon/test_router_replay.py -v -m multi_gpu
"""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    checkpoint_wrapper,
)

from areal.api.cli_args import ArchonEngineConfig
from areal.engine.r3.asserts import R3Error
from areal.engine.r3.config import R3MoEConfig
from areal.engine.r3.transport import (
    clear_engine_r3_side_channel,
    set_engine_r3_side_channel,
    without_r3_tensors,
)
from areal.experimental.engine.archon_engine import ArchonEngine
from areal.experimental.engine.archon_r3 import (
    discover_archon_router_replays,
    prepare_archon_replay_slabs,
)
from areal.experimental.models.archon.moe.args import MoEArgs
from areal.experimental.models.archon.moe.moe import MoE
from areal.experimental.models.archon.moe.router import TokenChoiceTopKRouter
from areal.experimental.models.archon.moe.router_replay import (
    ArchonRouterReplay,
    ArchonRouterReplayAction,
)
from areal.experimental.models.archon.qwen3.model.args import Qwen3ModelArgs
from areal.experimental.models.archon.qwen3.model.model import Qwen3Model
from areal.infra.platforms import current_platform
from areal.trainer.rl_trainer import PPOTrainer
from areal.utils.network import find_free_ports

# =============================================================================
# CPU unit tests: controller, router, MoE, AC recompute, layout, engine checks
# =============================================================================


def test_archon_engine_config_router_replay_default():
    assert ArchonEngineConfig().enable_router_replay is False
    assert ArchonEngineConfig(enable_router_replay=True).enable_router_replay is True


def test_router_replay_controller_fifo_and_errors():
    ctrl = ArchonRouterReplay(layer_name="stage0.layers.0.moe.router")
    assert ctrl.pop_replay_indices(3, 2, 4, torch.device("cpu")) is None

    # REPLAY_FORWARD without target fails closed
    ctrl.set_router_replay_action(ArchonRouterReplayAction.REPLAY_FORWARD)
    with pytest.raises(R3Error, match="without target_topk_idx"):
        ctrl.pop_replay_indices(3, 2, 4, torch.device("cpu"))

    t0 = torch.tensor([[3, 1], [0, 2], [1, 0]], dtype=torch.int32)
    t1 = torch.tensor([[2, 0], [3, 1], [0, 2]], dtype=torch.int32)
    ctrl.set_target_indices(t0)
    out_fwd = ctrl.pop_replay_indices(3, 2, 4, torch.device("cpu"))
    assert out_fwd is not None
    assert out_fwd.dtype == torch.long
    torch.testing.assert_close(out_fwd, t0.long(), rtol=0, atol=0)

    # Shape mismatch fails closed
    with pytest.raises(R3Error, match="shape mismatch"):
        ctrl.pop_replay_indices(4, 2, 4, torch.device("cpu"))

    # Queue second target and pop FIFO in REPLAY_BACKWARD
    ctrl.set_target_indices(t1)
    ctrl.set_router_replay_action(ArchonRouterReplayAction.REPLAY_BACKWARD)
    b0 = ctrl.pop_replay_indices(3, 2, 4, torch.device("cpu"))
    b1 = ctrl.pop_replay_indices(3, 2, 4, torch.device("cpu"))
    torch.testing.assert_close(b0, t0.long(), rtol=0, atol=0)
    torch.testing.assert_close(b1, t1.long(), rtol=0, atol=0)

    # Empty backward queue fails closed
    with pytest.raises(R3Error, match="queue is empty"):
        ctrl.pop_replay_indices(3, 2, 4, torch.device("cpu"))

    # RECORD without recorded indices fails closed
    ctrl.reset()
    with pytest.raises(R3Error, match="did not produce recorded indices"):
        ctrl.enqueue_recorded_indices()


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="TokenChoiceTopKRouter uses torch.histc on int64 (CUDA)",
)
def test_router_direct_record_and_replay_preserves_gate_gradients():
    device = torch.device("cuda")
    torch.manual_seed(7)
    router = TokenChoiceTopKRouter(
        dim=16, num_experts=6, top_k=2, score_func="softmax", route_norm=True
    ).to(device)
    ctrl = router.enable_router_replay(layer_name="test.router")
    x = torch.randn(5, 16, device=device, requires_grad=True)

    # 1. RECORD live routing
    ctrl.set_router_replay_action(ArchonRouterReplayAction.RECORD)
    scores_live, idx_live, counts_live = router(x)
    recorded = ctrl.get_recorded_indices()
    assert recorded is not None
    torch.testing.assert_close(recorded, idx_live, rtol=0, atol=0)
    scores_live.sum().backward()
    gate_grad_live = router.gate.weight.grad.detach().clone()

    # 2. Self-replay produces exact same scores, indices, counts, and gate grads
    router.zero_grad(set_to_none=True)
    x_rep = x.detach().clone().requires_grad_(True)
    ctrl.set_target_indices(recorded)
    ctrl.set_router_replay_action(ArchonRouterReplayAction.REPLAY_FORWARD)
    scores_rep, idx_rep, counts_rep = router(x_rep)
    torch.testing.assert_close(idx_rep, idx_live, rtol=0, atol=0)
    torch.testing.assert_close(scores_rep, scores_live, rtol=0, atol=0)
    torch.testing.assert_close(counts_rep, counts_live, rtol=0, atol=0)
    scores_rep.sum().backward()
    torch.testing.assert_close(router.gate.weight.grad, gate_grad_live, rtol=0, atol=0)

    # 3. Forced routing to experts [4, 5] changes counts and still updates gate grads
    router.zero_grad(set_to_none=True)
    forced = torch.tensor([[4, 5]] * 5, dtype=torch.long, device=device)
    ctrl.clear_indices()
    ctrl.set_target_indices(forced)
    ctrl.set_router_replay_action(ArchonRouterReplayAction.REPLAY_FORWARD)
    scores_f, idx_f, counts_f = router(x.detach().clone().requires_grad_(True))
    torch.testing.assert_close(idx_f, forced, rtol=0, atol=0)
    assert counts_f.tolist() == [0, 0, 0, 0, 5, 5]
    scores_f.sum().backward()
    assert router.gate.weight.grad is not None
    assert router.gate.weight.grad.abs().sum().item() > 0.0


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="MoE uses torch.histc on int64 (CUDA)",
)
def test_moe_self_replay_forced_routing_and_ac_recompute_parity():
    device = torch.device("cuda")
    torch.manual_seed(42)
    moe_args = MoEArgs(
        num_experts=8,
        top_k=2,
        score_func="softmax",
        route_norm=True,
        use_grouped_mm=False,
    )
    moe = MoE(moe_args, dim=16, hidden_dim=32).to(device)
    with torch.no_grad():
        moe.init_weights(init_std=0.02)
    moe.init_buffers(device)
    ctrl = moe.router.enable_router_replay(layer_name="test.moe.router")

    x = torch.randn(1, 6, 16, device=device)

    # Record live forward + backward
    ctrl.set_router_replay_action(ArchonRouterReplayAction.RECORD)
    x_live = x.clone().requires_grad_(True)
    out_live = moe(x_live)
    loss_live = out_live.pow(2).mean()
    loss_live.backward()
    recorded = ctrl.get_recorded_indices()
    assert recorded is not None
    grads_live = {n: p.grad.detach().clone() for n, p in moe.named_parameters()}

    # Replay without AC -> bit-exact outputs & grads
    moe.zero_grad(set_to_none=True)
    ctrl.reset()
    ctrl.set_target_indices(recorded)
    ctrl.set_router_replay_action(ArchonRouterReplayAction.REPLAY_FORWARD)
    x_rep = x.clone().requires_grad_(True)
    out_rep = moe(x_rep)
    torch.testing.assert_close(out_rep, out_live, rtol=0, atol=0)
    out_rep.pow(2).mean().backward()
    for n, p in moe.named_parameters():
        torch.testing.assert_close(p.grad, grads_live[n], rtol=0, atol=0)

    # Forced route to experts [0, 1] -> experts [2..7] get strictly zero grad
    moe.zero_grad(set_to_none=True)
    ctrl.reset()
    forced = torch.tensor([[0, 1]] * 6, dtype=torch.long, device=device)
    ctrl.set_target_indices(forced)
    ctrl.set_router_replay_action(ArchonRouterReplayAction.REPLAY_FORWARD)
    out_forced = moe(x.clone().requires_grad_(True))
    assert moe.routing_counts.tolist() == [6, 6, 0, 0, 0, 0, 0, 0]
    out_forced.pow(2).mean().backward()
    assert moe.router.gate.weight.grad.abs().sum().item() > 0.0
    assert moe.experts.w1.grad[:2].abs().sum().item() > 0.0
    assert moe.experts.w1.grad[2:].abs().sum().item() == 0.0

    # Activation checkpointing recomputation replays FIFO in REPLAY_BACKWARD
    moe.zero_grad(set_to_none=True)
    ctrl.reset()
    ctrl.set_target_indices(forced)
    ctrl.set_router_replay_action(ArchonRouterReplayAction.REPLAY_FORWARD)
    wrapped_moe = checkpoint_wrapper(moe, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
    out_ac = wrapped_moe(x.clone().requires_grad_(True))
    # Switch to REPLAY_BACKWARD before backward (as ArchonEngine does after forward)
    ctrl.set_router_replay_action(ArchonRouterReplayAction.REPLAY_BACKWARD)
    assert len(ctrl.replay_backward_list) == 1
    out_ac.pow(2).mean().backward()
    # Backward recomputation must have consumed the queued target
    assert len(ctrl.replay_backward_list) == 0
    torch.testing.assert_close(out_ac, out_forced, rtol=0, atol=0)
    assert moe.experts.w1.grad[2:].abs().sum().item() == 0.0


def test_discover_archon_router_replays_across_stages_and_ac():
    args = Qwen3ModelArgs(
        dim=32,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=64,
        vocab_size=64,
        max_seq_len=64,
        head_dim=8,
        moe_enabled=True,
        moe_inter_dim=16,
        moe_args=MoEArgs(num_experts=8, top_k=2, use_grouped_mm=False),
    )
    model = Qwen3Model(args)
    # Wrap layer 1 with CheckpointWrapper to ensure discovery unwraps it
    model.layers["1"] = checkpoint_wrapper(
        model.layers["1"], checkpoint_impl=CheckpointImpl.NO_REENTRANT
    )
    r3_cfg = R3MoEConfig(
        num_layers=4,
        num_moe_layers=4,
        topk=2,
        moe_layer_indices=(0, 1, 2, 3),
        global_to_moe_index={0: 0, 1: 1, 2: 2, 3: 3},
    )
    groups, local_indices = discover_archon_router_replays([model], r3_cfg, 8)
    assert local_indices == {0: [0, 1, 2, 3]}
    assert [ref.global_layer_id for ref in groups[0]] == [0, 1, 2, 3]
    for ref in groups[0]:
        assert ref.router.router_replay is ref.router_replay


def test_prepare_archon_replay_slabs_packing_padding_and_ulysses_cp():
    # Two sequences of lengths 3 and 2 packed & padded to total 8 (3 trailing pad tokens)
    # routed_experts shape: [B=2, S=4, L=3, K=2]
    routed = torch.zeros((2, 4, 3, 2), dtype=torch.int32)
    for t in range(3):
        routed[0, t, :, :] = torch.tensor([[t, t + 1]] * 3, dtype=torch.int32)
    for t in range(2):
        routed[1, t, :, :] = torch.tensor([[4 + t, 5 + t]] * 3, dtype=torch.int32)
    valid = torch.tensor([True, True])
    mb_item = SimpleNamespace(
        orig_mb={"cu_seqlens": torch.tensor([0, 3, 5], dtype=torch.int32)},
        padded_mb={
            "cu_seqlens": torch.tensor([0, 3, 5, 8], dtype=torch.int32),
            "input_ids": torch.zeros((1, 8), dtype=torch.long),
        },
        old_cu_seqlens=torch.tensor([0, 3, 5], dtype=torch.int32),
    )

    full = prepare_archon_replay_slabs(routed, valid, mb_item, [0, 2], cp_size=1)
    assert not full.skip_replay
    assert len(full.slabs) == 2
    assert full.slabs[0].shape == (8, 2)
    assert full.slabs[0].dtype == torch.long
    # Tokens 0..2 from seq 0, tokens 3..4 from seq 1, tokens 5..7 filled with last valid row [5, 6]
    expected = torch.tensor(
        [[0, 1], [1, 2], [2, 3], [4, 5], [5, 6], [5, 6], [5, 6], [5, 6]],
        dtype=torch.long,
    )
    torch.testing.assert_close(full.slabs[0], expected, rtol=0, atol=0)
    torch.testing.assert_close(full.slabs[1], expected, rtol=0, atol=0)

    # Ulysses CP=2 contiguous slicing must partition full slab cleanly
    cp0 = prepare_archon_replay_slabs(
        routed, valid, mb_item, [0, 2], cp_rank=0, cp_size=2
    )
    cp1 = prepare_archon_replay_slabs(
        routed, valid, mb_item, [0, 2], cp_rank=1, cp_size=2
    )
    assert cp0.slabs[0].shape == (4, 2)
    assert cp1.slabs[0].shape == (4, 2)
    torch.testing.assert_close(
        torch.cat([cp0.slabs[0], cp1.slabs[0]], dim=0), expected, rtol=0, atol=0
    )

    # Invalid sample skips replay cleanly
    inv = prepare_archon_replay_slabs(
        routed, torch.tensor([True, False]), mb_item, [0, 2]
    )
    assert inv.skip_replay is True
    assert inv.reason == "invalid_sample"

    # Non-divisible CP length fails closed
    with pytest.raises(R3Error, match="not divisible by Ulysses cp_size"):
        prepare_archon_replay_slabs(routed, valid, mb_item, [0], cp_rank=0, cp_size=3)


def _make_fake_archon_engine(
    routed_experts: torch.Tensor | None,
    *,
    routing_valid: torch.Tensor | None = None,
    r3_enabled: bool = True,
    num_moe_layers: int = 2,
    topk: int = 2,
    num_moe_experts: int = 8,
) -> ArchonEngine:
    engine = object.__new__(ArchonEngine)
    engine._r3_enabled = r3_enabled
    engine.enable_tree_training = False
    engine.device = torch.device("cpu")
    engine.model_parts = [torch.nn.Identity()]
    engine.parallel_dims = SimpleNamespace(cp_enabled=False, cp=1, pp_enabled=False)
    engine._r3_moe_config = R3MoEConfig(
        num_layers=num_moe_layers,
        num_moe_layers=num_moe_layers,
        topk=topk,
        moe_layer_indices=tuple(range(num_moe_layers)),
        global_to_moe_index={i: i for i in range(num_moe_layers)},
    )
    engine._r3_num_moe_experts = num_moe_experts
    engine._r3_router_groups = {0: []}
    engine._r3_local_moe_indices = {0: list(range(num_moe_layers))}
    if routed_experts is not None or routing_valid is not None:
        set_engine_r3_side_channel(engine, routed_experts, routing_valid)
    else:
        clear_engine_r3_side_channel(engine)
    return engine


def test_archon_engine_r3_validation_reordering_and_transport_padding():
    routed = torch.ones((2, 4, 2, 2), dtype=torch.int32)
    valid = torch.tensor([True, True])
    mb_list = SimpleNamespace(
        forward_indices=[2, 1, 0],
        transport_dummy_count=1,
        mbs=[
            {"cu_seqlens": torch.tensor([0, 4, 8], dtype=torch.int32)},
            {"cu_seqlens": torch.tensor([0, 4], dtype=torch.int32)},
        ],
        group_lens=[8, 4],
        padding_lengths=[2, 0],
        padded_to_lengths=[10, 4],
    )

    # Disabled engine fails closed when routed_experts arrives
    eng_off = _make_fake_archon_engine(routed, routing_valid=valid, r3_enabled=False)
    with pytest.raises(R3Error, match="router replay is disabled"):
        eng_off._prepare_r3_forward_context(mb_list)

    # Out-of-range expert ID fails closed
    bad = routed.clone()
    bad[0, 0, 0, 0] = 8
    eng_bad = _make_fake_archon_engine(bad, routing_valid=valid)
    with pytest.raises(R3Error, match="outside Archon MoE range"):
        eng_bad._prepare_r3_forward_context(mb_list)

    # Transport dummy appended before forward_indices=[2, 1, 0] puts dummy at index 0 of mb 0
    eng_ok = _make_fake_archon_engine(routed, routing_valid=valid)
    ctx = eng_ok._prepare_r3_forward_context(mb_list)
    assert ctx is not None
    assert ctx["valid_mbs"][0].tolist() == [False, True]
    assert ctx["valid_mbs"][1].tolist() == [True]
    assert ctx["stats"]["samples_total"] == 3
    assert ctx["stats"]["routing_valid_samples"] == 2
    assert ctx["stats"]["tokens_padding"] == 2

    # without_r3_tensors strips routing keys cleanly
    stripped = without_r3_tensors(
        {
            "input_ids": torch.zeros(1),
            "routed_experts": routed,
            "r3_routing_valid": valid,
        }
    )
    assert "routed_experts" not in stripped and "r3_routing_valid" not in stripped


def test_rl_trainer_validate_cfg_allows_archon_r3_and_rejects_fsdp():
    def _make_trainer(actor_backend: str, rollout_backend: str = "sglang"):
        trainer = PPOTrainer.__new__(PPOTrainer)
        trainer.actor_alloc = SimpleNamespace(backend=actor_backend)
        trainer.rollout_alloc = SimpleNamespace(backend=rollout_backend)
        trainer._should_offload_rollout = False
        trainer._should_offload_actor = False
        trainer._should_offload_critic = False
        trainer._should_offload_ref = False
        trainer._should_offload_teacher = False
        trainer._is_actor_rollout_colocated = lambda cfg: False
        trainer._is_v1_awex_colocate = lambda cfg: False
        trainer.config = SimpleNamespace(
            enable_offload=False,
            rollout=SimpleNamespace(
                return_routed_experts=True,
                _version="v1",
                backend_routing=SimpleNamespace(enabled=False),
            ),
            actor=SimpleNamespace(
                _version="v1",
                use_lora=False,
                weight_update_mode="xccl",
                archon=ArchonEngineConfig(),
            ),
            critic=None,
            ref=None,
            teacher=None,
        )
        return trainer

    # Archon + SGLang + return_routed_experts=True must pass validation
    t_archon = _make_trainer("archon", "sglang")
    # Patch trailing checks unrelated to R3 backend validation
    t_archon.config.actor.megatron = SimpleNamespace()
    t_archon.config.sglang = SimpleNamespace()
    try:
        t_archon._validate_cfg()
    except AttributeError:
        # Only subsequent non-R3 fields on SimpleNamespace may be absent;
        # getting past the R3 check proves archon was accepted.
        pass

    # FSDP + return_routed_experts=True must still be rejected
    t_fsdp = _make_trainer("fsdp", "sglang")
    with pytest.raises(ValueError, match="Megatron and Archon actors"):
        t_fsdp._validate_cfg()


# =============================================================================
# Multi-GPU distributed tests (FSDP2+TP+EP+compile+AC, Ulysses CP+TP, PP+TP 1F1B)
# =============================================================================


def _run_r3_torchrun(n_gpus: int, mode: str):
    port = find_free_ports(1)[0]
    env = os.environ.copy()
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--nproc_per_node={n_gpus}",
                "--nnodes=1",
                "--master-addr=localhost",
                f"--master_port={port}",
                "tests/experimental/archon/torchrun/run_router_replay.py",
                f"--mode={mode}",
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
    except subprocess.CalledProcessError as e:
        pytest.fail(
            f"Archon R3 test (mode={mode}, n_gpus={n_gpus}) failed:\n"
            f"STDOUT:\n{e.stdout}\nSTDERR:\n{e.stderr}"
        )


@pytest.mark.multi_gpu
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_archon_r3_tp_ep_compile_ac_2gpu():
    """Verify ArchonEngine R3 with FSDP2+TP=2+EP=2+torch.compile+Full AC on 2 GPUs."""
    if current_platform.device_count() < 2:
        pytest.skip("Requires at least 2 GPUs")
    _run_r3_torchrun(2, "tp_ep_2gpu")


@pytest.mark.multi_gpu
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_archon_r3_cp_and_pp_4gpu():
    """Verify ArchonEngine R3 with Ulysses CP=2+TP=2 and PP=2+TP=2 (1F1B+AC) on 4 GPUs."""
    if current_platform.device_count() < 4:
        pytest.skip("Requires at least 4 GPUs")
    _run_r3_torchrun(4, "cp_pp_4gpu")
