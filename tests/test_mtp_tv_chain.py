# SPDX-License-Identifier: Apache-2.0

"""Unit tests for streaming-LSE TV MTP distillation, 2-step chain BPTT,
chunked LM-head backward, grouped gradient clipping, and decoupled MTP LR."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from areal.api.cli_args import MegatronEngineConfig
from areal.engine.megatron_utils import mtp_tv
from areal.engine.megatron_utils.mtp_grad_clip import (
    apply_mtp_absolute_lr,
    build_mtp_optimizer_kwargs,
    clip_grads_grouped,
    collect_mtp_param_ids,
    install_mtp_optimizer_patches,
    mark_and_validate_mtp_param_groups,
)
from areal.engine.megatron_utils.mtp_tv import (
    MtpTVConfig,
    _compute_tv_surrogate_loss,
    build_pos1_pos2_alignment,
    compute_chunk_teacher_distribution,
    compute_chunk_tv_grad_h,
    extract_mtp_layer_chunks,
    install_lazy_mtp_tv_asserts,
    set_active_mtp_tv_config,
    shift_input_ids_left_by_one,
    shift_pos2_ids,
    validate_mtp_tv_preconditions,
)
from areal.engine.vllm_remote import _sum_prometheus_per_pos_counter
from areal.utils.functional.loss_aggregation import PolicyGradientReduction


def test_streaming_lse_and_teacher_topk_matches_dense_fullvocab():
    torch.manual_seed(0)
    rows, hidden, vocab, topk = 17, 16, 257, 16
    h = torch.randn(rows, hidden, dtype=torch.float32)
    w = torch.randn(vocab, hidden, dtype=torch.float32)

    p_stream, idx_stream, lse_stream = compute_chunk_teacher_distribution(
        h, w, topk=topk, col_chunk_size=64
    )

    logits_ref = h @ w.t()
    lse_ref = torch.logsumexp(logits_ref, dim=-1)
    top_vals_ref, idx_ref = torch.topk(logits_ref, k=topk, dim=-1)
    p_ref = torch.exp(top_vals_ref - lse_ref.unsqueeze(-1))

    torch.testing.assert_close(lse_stream, lse_ref, rtol=1e-5, atol=1e-5)
    assert torch.equal(idx_stream, idx_ref)
    torch.testing.assert_close(p_stream, p_ref, rtol=1e-5, atol=1e-5)
    assert (p_stream.sum(dim=-1) < 1.0).all()


def test_analytical_tv_gradient_matches_autograd_and_zero_row_sum():
    torch.manual_seed(42)
    rows, hidden, vocab, topk = 8, 12, 130, 16
    t_h = torch.randn(rows, hidden, dtype=torch.float32)
    s_h = torch.randn(rows, hidden, dtype=torch.float32, requires_grad=True)
    w = torch.randn(vocab, hidden, dtype=torch.float32, requires_grad=True)
    row_mask = torch.tensor([1, 1, 0, 1, 1, 0, 1, 1], dtype=torch.float32)

    p_topk, top_idx, _ = compute_chunk_teacher_distribution(
        t_h, w, topk=topk, col_chunk_size=32
    )

    loss_row, dh_hard, diag_hard = compute_chunk_tv_grad_h(
        s_h,
        p_topk,
        top_idx,
        row_mask,
        w,
        tau=0.0,
        col_chunk_size=32,
        diagnostics=True,
    )
    _, dh_smooth, diag_smooth = compute_chunk_tv_grad_h(
        s_h,
        p_topk,
        top_idx,
        row_mask,
        w,
        tau=1e-4,
        col_chunk_size=32,
        diagnostics=True,
    )

    assert diag_hard["max_abs_grad_row_sum"] < 1e-5
    assert diag_smooth["max_abs_grad_row_sum"] < 1e-5
    assert w.grad is None

    z_ref = s_h @ w.detach().t()
    q_ref = torch.softmax(z_ref, dim=-1)
    q_top_ref = torch.gather(q_ref, -1, top_idx)
    tv_ref = 1.0 - torch.minimum(p_topk, q_top_ref).sum(dim=-1)
    torch.testing.assert_close(loss_row, tv_ref.detach(), rtol=1e-5, atol=1e-5)

    ((tv_ref * row_mask).sum() / row_mask.sum()).backward()
    torch.testing.assert_close(dh_hard, s_h.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(dh_smooth, s_h.grad, rtol=2e-3, atol=1e-4)


def test_packed_shift_domain_guards_and_fail_closed():
    ids = torch.tensor([[10, 11, 12, 13, 20, 21, 22]], dtype=torch.long)
    psp = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 4, 7], dtype=torch.int32))

    shifted = shift_input_ids_left_by_one(ids, packed_seq_params=psp)
    assert shifted.tolist() == [[11, 12, 13, 13, 21, 22, 22]]
    assert not torch.equal(shifted, ids)

    # Missing cu_seqlens in packed_seq_params must fail closed.
    bad_psp = SimpleNamespace(cu_seqlens_q=None, cu_seqlens_q_padded=None)
    with pytest.raises(RuntimeError, match="cu_seqlens"):
        shift_input_ids_left_by_one(ids, packed_seq_params=bad_psp)

    # Domain mismatch (unpadded shorter cu_seqlens against padded ids) must fail closed.
    short_cu_psp = SimpleNamespace(
        cu_seqlens_q=torch.tensor([0, 3, 5], dtype=torch.int32),
        cu_seqlens_q_padded=None,
    )
    with pytest.raises(RuntimeError, match="Misaligned"):
        shift_pos2_ids({"input_ids": ids, "packed_seq_params": short_cu_psp})

    # Degenerate cu_seqlens (len < 2) must fail closed.
    with pytest.raises(RuntimeError, match="Degenerate"):
        shift_pos2_ids(
            {"input_ids": ids, "cu_seqlens": torch.tensor([7], dtype=torch.int32)}
        )

    # Strict shift_pos2_ids refuses missing cu_seqlens.
    with pytest.raises(RuntimeError, match="cu_seqlens is None"):
        shift_pos2_ids({"input_ids": ids})

    # Dense 2D [B, S] layout shifts per row independently when non-packed.
    ids_2d = torch.tensor([[1, 2, 3], [7, 8, 9]], dtype=torch.long)
    shifted_2d = shift_input_ids_left_by_one(ids_2d, packed_seq_params=None)
    assert shifted_2d.tolist() == [[2, 3, 3], [8, 9, 9]]


def test_mid_sequence_hole_and_segment_gates():
    mask = torch.tensor([1, 1, 1, 0, 1, 1, 1, 1, 1, 1], dtype=torch.long)
    seg = torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=torch.long)

    align = build_pos1_pos2_alignment(mask, seg, pos1_strict_mask=True)
    assert align.pos.tolist() == [0, 1, 2, 4, 5, 6, 7, 8, 9]
    assert align.m2.tolist() == [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    assert align.m1.tolist() == [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0]

    # Negative segment id in compressed domain must fail closed.
    with pytest.raises(RuntimeError, match="Negative segment id"):
        build_pos1_pos2_alignment(
            torch.tensor([1, 1, 1], dtype=torch.long),
            torch.tensor([0, -1, 0], dtype=torch.long),
        )


def test_surrogate_forward_parity_and_single_bptt_isolation():
    torch.manual_seed(7)
    n_tok, hidden, vocab = 12, 16, 64
    trunk_param = nn.Parameter(torch.randn(n_tok, hidden))
    mtp_layer = nn.Linear(hidden, hidden, bias=False)
    lm_head_w = nn.Parameter(torch.randn(vocab, hidden))

    h1 = mtp_layer(trunk_param.detach())
    h2 = mtp_layer(h1)

    align = build_pos1_pos2_alignment(
        torch.ones(n_tok, dtype=torch.long),
        torch.zeros(n_tok, dtype=torch.long),
        pos1_strict_mask=True,
    )

    cfg = MtpTVConfig(
        enabled=True,
        two_step_chain=True,
        proj_chunk_size=4,
        col_chunk_size=32,
        topk=16,
        weight=0.1,
    )

    loss, diag = _compute_tv_surrogate_loss(
        trunk_param.detach(),
        h1,
        h2,
        align,
        lm_head_w,
        None,
        cfg=cfg,
    )

    assert abs(float(loss.item()) - diag["mtp_real_loss"] * 0.1) < 1e-6

    loss.backward()
    assert trunk_param.grad is None
    assert lm_head_w.grad is None
    assert mtp_layer.weight.grad is not None
    grad_chain = mtp_layer.weight.grad.clone()
    assert grad_chain.norm().item() > 0.0

    # Verify depth-2 contributes through BPTT and keeps gradient scale consistent.
    mtp_layer.zero_grad()
    cfg_pos1 = MtpTVConfig(**{**cfg.__dict__, "two_step_chain": False})
    h1_only = mtp_layer(trunk_param.detach())
    loss_pos1, _ = _compute_tv_surrogate_loss(
        trunk_param.detach(),
        h1_only,
        None,
        align,
        lm_head_w,
        None,
        cfg=cfg_pos1,
    )
    loss_pos1.backward()
    grad_pos1 = mtp_layer.weight.grad.clone()
    assert not torch.allclose(grad_chain, grad_pos1)
    ratio = grad_chain.norm().item() / max(grad_pos1.norm().item(), 1e-12)
    assert 0.2 < ratio < 5.0


def test_global_denom_perfect_alignment_equals_exact_tail_floor():
    """Under global full-vocab denominator, q == p achieves exact floor L_TV = P_tail."""
    torch.manual_seed(99)
    trunk = torch.randn(10, 8)
    h1_aligned = trunk.roll(-1, dims=0).clone().requires_grad_(True)
    w = torch.randn(32, 8)
    align = build_pos1_pos2_alignment(
        torch.ones(10, dtype=torch.long), torch.zeros(10, dtype=torch.long)
    )
    cfg = MtpTVConfig(enabled=True, two_step_chain=False, topk=8, col_chunk_size=16)

    p_ref, _, _ = compute_chunk_teacher_distribution(
        trunk.index_select(0, align.target1_idx),
        w,
        topk=8,
        col_chunk_size=16,
    )
    valid = align.m1 > 0
    expected_p_tail = float((1.0 - p_ref.sum(dim=-1))[valid].mean().item())

    _, d_aligned = _compute_tv_surrogate_loss(
        trunk, h1_aligned, None, align, w, None, cfg=cfg
    )
    _, d_reversed = _compute_tv_surrogate_loss(
        trunk.flip(0), h1_aligned, None, align, w, None, cfg=cfg
    )

    assert expected_p_tail > 0.0
    assert abs(d_aligned["mtp_pos1_loss"] - expected_p_tail) < 1e-5
    assert d_reversed["mtp_pos1_loss"] > d_aligned["mtp_pos1_loss"] + 0.1


def test_multi_depth_chunk_extraction_with_vp_offset():
    x2 = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    main1, mtps1 = extract_mtp_layer_chunks(x2, n_layers=1, offset=0)
    ref_main, ref_mtp = torch.chunk(x2, 2, dim=0)
    assert len(mtps1) == 1
    assert torch.equal(main1, ref_main)
    assert torch.equal(mtps1[0], ref_mtp)

    x5 = torch.arange(50, dtype=torch.float32).reshape(10, 5)
    main5, mtps5 = extract_mtp_layer_chunks(x5, n_layers=2, offset=2)
    chunks5 = list(torch.chunk(x5, 5, dim=0))
    assert len(mtps5) == 2
    assert torch.equal(main5, chunks5[0])
    assert torch.equal(mtps5[0], chunks5[3])
    assert torch.equal(mtps5[1], chunks5[4])


def test_tp2_sequence_parallel_hidden_gather_and_align(monkeypatch):
    h_rank0 = torch.randn(128, 1, 8, requires_grad=True)
    h_rank1 = torch.randn(128, 1, 8)
    mask = torch.ones(1, 256, dtype=torch.long)

    monkeypatch.setattr(mtp_tv, "_tp_rank_world", lambda group: (0, 2))

    def fake_all_gather(out_list, src, group=None):
        out_list[0].copy_(src)
        out_list[1].copy_(h_rank1)

    monkeypatch.setattr(mtp_tv.dist, "all_gather", fake_all_gather)
    gathered_teacher = mtp_tv._gather_sp_hidden_if_needed(
        h_rank0, mask, tp_group=object(), detach=True
    )
    assert gathered_teacher.shape == (256, 1, 8)
    flat_t, mask_1d, _ = mtp_tv._align_hidden_and_mask(gathered_teacher, mask)
    assert flat_t.shape == (256, 8)
    assert mask_1d.shape == (256,)

    seen_flags = []

    def fake_sp_gather(src, *, tensor_parallel_output_grad=True, group=None):
        seen_flags.append(tensor_parallel_output_grad)
        return torch.cat([src, h_rank1], dim=0)

    fake_tp_mod = types.ModuleType("megatron.core.tensor_parallel")
    fake_tp_mod.gather_from_sequence_parallel_region = fake_sp_gather
    fake_core = sys.modules.get("megatron.core") or types.ModuleType("megatron.core")
    monkeypatch.setitem(sys.modules, "megatron.core", fake_core)
    monkeypatch.setitem(sys.modules, "megatron.core.tensor_parallel", fake_tp_mod)
    monkeypatch.setattr(fake_core, "tensor_parallel", fake_tp_mod, raising=False)

    gathered_student = mtp_tv._gather_sp_hidden_if_needed(
        h_rank0, mask, tp_group=object(), detach=False
    )
    assert seen_flags == [False]
    assert gathered_student.shape == (256, 1, 8)
    (gathered_student * torch.ones_like(gathered_student)).sum().backward()
    torch.testing.assert_close(h_rank0.grad, torch.ones_like(h_rank0))


def test_preconditions_and_lazy_install():
    cfg = MtpTVConfig(enabled=True, weight=0.1)
    set_active_mtp_tv_config(cfg)
    try:
        chunk_cfg = SimpleNamespace(
            hidden_dropout=0.0,
            attention_dropout=0.0,
            mtp_loss_scaling_factor=0.1,
        )
        calls = []
        engine = SimpleNamespace(
            mcore_config=SimpleNamespace(fused_linear_cross_entropy=False),
            model=[SimpleNamespace(config=chunk_cfg)],
            train_batch=lambda *a, **k: calls.append(1) or {"ok": 1.0},
        )
        assert install_lazy_mtp_tv_asserts(engine) is True
        assert chunk_cfg.mtp_loss_scaling_factor == 0.1
        engine.train_batch()
        assert chunk_cfg.mtp_loss_scaling_factor == 0.0
        assert calls == [1]

        bad_drop_engine = SimpleNamespace(
            mcore_config=SimpleNamespace(fused_linear_cross_entropy=False),
            model=[
                SimpleNamespace(
                    config=SimpleNamespace(hidden_dropout=0.1, attention_dropout=0.0)
                )
            ],
        )
        with pytest.raises(RuntimeError, match="dropout=0"):
            validate_mtp_tv_preconditions(bad_drop_engine)

        bad_fused_engine = SimpleNamespace(
            mcore_config=SimpleNamespace(fused_linear_cross_entropy=True),
            model=[],
        )
        with pytest.raises(RuntimeError, match="fused_linear_cross_entropy"):
            validate_mtp_tv_preconditions(bad_fused_engine)
    finally:
        set_active_mtp_tv_config(None)


def test_chunked_lm_head_cli_args_and_denominator_override_equivalence():
    cfg = MegatronEngineConfig(
        bridge_type="megatron-bridge",
        enable_mtp_training=True,
        lm_head_loss_chunk_size=0,
        chunked_lm_head_size=1024,
        mtp_loss_type="tv",
        mtp_tv_two_step_chain=True,
        mtp_grad_clip_mode="grouped",
        mtp_lr=5.0e-6,
    )
    assert cfg.chunked_lm_head_size == 1024
    assert cfg.mtp_loss_type == "tv"
    assert cfg.mtp_lr == 5.0e-6

    with pytest.raises(ValueError, match="chunked_lm_head_size must be non-negative"):
        MegatronEngineConfig(chunked_lm_head_size=-1)
    with pytest.raises(ValueError, match="mutually exclusive"):
        MegatronEngineConfig(
            enable_chunked_logits=True,
            lm_head_loss_chunk_size=512,
            chunked_lm_head_size=1024,
        )
    with pytest.raises(ValueError, match="mtp_loss_type"):
        MegatronEngineConfig(mtp_loss_type="invalid")
    with pytest.raises(ValueError, match="mtp_grad_clip_mode"):
        MegatronEngineConfig(mtp_grad_clip_mode="invalid")
    with pytest.raises(ValueError, match="mtp_lr must be finite and non-negative"):
        MegatronEngineConfig(mtp_lr=-1e-6)

    torch.manual_seed(11)
    losses = torch.randn(23, dtype=torch.float32)
    mask = torch.tensor(
        [1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1]
    )
    red = PolicyGradientReduction(mode="token-mean")
    full_mean = red.aggregate(losses, mask)
    full_denom = mask.bool().count_nonzero().clamp_min(1)
    chunk_sum = sum(
        red.aggregate(
            losses[i : i + 5], mask[i : i + 5], denominator_override=full_denom
        )
        for i in range(0, 23, 5)
    )
    torch.testing.assert_close(chunk_sum, full_mean, rtol=1e-6, atol=1e-6)

    with pytest.raises(ValueError, match="token-mean"):
        PolicyGradientReduction(mode="seq-mean").aggregate(
            losses, mask, denominator_override=full_denom
        )


def test_grouped_grad_clip_inline_step_and_decoupled_mtp_lr():
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = nn.Linear(4, 4, bias=False)
            self.mtp = nn.Module()
            self.mtp.fc = nn.Linear(4, 4, bias=False)
            self.mtp.norm = nn.LayerNorm(4)

    model = TinyModel()
    mtp_ids = collect_mtp_param_ids([model])
    assert id(model.mtp.fc.weight) in mtp_ids
    assert id(model.decoder.weight) not in mtp_ids

    # 1. Verify build_mtp_optimizer_kwargs even when policy_lr == 0.0.
    def fake_get_opt(config, model_chunks, scale_lr_cond=None, lr_mult=1.0):
        return None

    kw = build_mtp_optimizer_kwargs(
        fake_get_opt, SimpleNamespace(lr=0.0), [model], mtp_lr=5.0e-6
    )
    assert "scale_lr_cond" in kw and kw["lr_mult"] != 1.0
    assert kw["scale_lr_cond"]("mtp.fc.weight", model.mtp.fc.weight) is True
    assert kw["scale_lr_cond"]("decoder.weight", model.decoder.weight) is False

    # 1b. Verify config_overrides path emits a dict (not OptimizerConfig dataclass)
    # so Megatron-Core's check_config_overrides_consistency (`field in override`) passes.
    def fake_get_opt_overrides(config, model_chunks, config_overrides=None):
        return None

    fake_param_key_mod = types.ModuleType("megatron.core.optimizer.optimizer_config")

    class _FakeParamKey:
        def __init__(self, attr: str):
            self.attr = attr

    fake_param_key_mod.ParamKey = _FakeParamKey
    prev_mcore = {
        k: sys.modules.get(k)
        for k in (
            "megatron",
            "megatron.core",
            "megatron.core.optimizer",
            "megatron.core.optimizer.optimizer_config",
        )
    }
    sys.modules["megatron"] = types.ModuleType("megatron")
    sys.modules["megatron.core"] = types.ModuleType("megatron.core")
    sys.modules["megatron.core.optimizer"] = types.ModuleType("megatron.core.optimizer")
    sys.modules["megatron.core.optimizer.optimizer_config"] = fake_param_key_mod
    try:
        kw_ov = build_mtp_optimizer_kwargs(
            fake_get_opt_overrides, SimpleNamespace(lr=5e-7), [model], mtp_lr=5.0e-6
        )
        assert "config_overrides" in kw_ov
        ((param_key, override_val),) = kw_ov["config_overrides"].items()
        assert isinstance(param_key, _FakeParamKey)
        assert param_key.attr == "_areal_is_mtp_param"
        assert isinstance(override_val, dict)
        assert "max_lr" in override_val and override_val["max_lr"] == 5.0e-6
        assert "min_lr" in override_val and override_val["min_lr"] == 5.0e-6
        assert getattr(model.mtp.fc.weight, "_areal_is_mtp_param", False) is True
        assert getattr(model.decoder.weight, "_areal_is_mtp_param", False) is False
    finally:
        for k, prev in prev_mcore.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev

    # 2. Fail closed if MTP and policy params share a param_group.
    mixed_opt = SimpleNamespace(
        param_groups=[
            {"params": [model.decoder.weight, model.mtp.fc.weight], "lr": 5e-7}
        ],
        model_float16_groups=[[model.decoder.weight, model.mtp.fc.weight]],
        shard_fp32_from_float16_groups=[[model.decoder.weight, model.mtp.fc.weight]],
    )
    with pytest.raises(RuntimeError, match="mixed in the same optimizer param_group"):
        mark_and_validate_mtp_param_groups(mixed_opt, [model])

    # 3. Direct optimizer.step() grouped clipping + decoupled absolute mtp_lr.
    pol_p = model.decoder.weight
    mtp_w = model.mtp.fc.weight
    mtp_ln = model.mtp.norm.weight
    pol_p.grad = torch.full_like(pol_p, 0.81 / 4.0)  # norm = 0.81
    mtp_w.grad = torch.full_like(mtp_w, 35.0 / 4.0)  # norm = 35.0
    mtp_ln.grad = torch.zeros_like(mtp_ln)

    order = []

    class FakeSubOpt:
        def __init__(self):
            self.config = SimpleNamespace(clip_grad=1.0, log_num_zeros_in_grad=False)
            self.model_float16_groups = [[pol_p], [mtp_w], [mtp_ln]]
            self.shard_fp32_from_float16_groups = [[pol_p], [mtp_w], [mtp_ln]]
            self.param_groups = [
                {"params": [pol_p], "lr": 5e-7, "wd_mult": 1.0, "weight_decay": 0.01},
                {
                    "params": [mtp_w],
                    "lr": 5e-7,
                    "wd_mult": 1.0,
                    "weight_decay": 0.01,
                    "lr_mult": 10.0,
                },
                {
                    "params": [mtp_ln],
                    "lr": 5e-7,
                    "wd_mult": 0.0,
                    "weight_decay": 0.0,
                    "lr_mult": 10.0,
                },
            ]

        def step_with_ready_grads(self):
            order.append("step_with_ready_grads")
            return True

    class FakeChainedOptimizer:
        def __init__(self, sub):
            self.chained_optimizers = [sub]
            self.config = sub.config
            self.param_groups = sub.param_groups

        def prepare_grads(self):
            order.append("prepare_grads")
            return False

        def step_with_ready_grads(self):
            return self.chained_optimizers[0].step_with_ready_grads()

        def step(self):
            raise AssertionError("Inline-clipping step() should have been replaced")

    sub = FakeSubOpt()
    chained = FakeChainedOptimizer(sub)
    assert (
        install_mtp_optimizer_patches(
            chained,
            [model],
            grad_clip_mode="grouped",
            mtp_lr=5.0e-6,
        )
        is True
    )

    assert sub.param_groups[0]["is_mtp"] is False
    assert sub.param_groups[1]["is_mtp"] is True
    assert sub.param_groups[2]["is_mtp"] is True
    assert sub.param_groups[1]["lr"] == 5.0e-6
    assert sub.param_groups[1]["weight_decay"] == 0.01
    assert sub.param_groups[2]["weight_decay"] == 0.0

    # Simulate policy scheduler decaying all groups to 0, then re-enforcing mtp_lr.
    for g in chained.param_groups:
        g["lr"] = 0.0
    assert apply_mtp_absolute_lr(chained, 5.0e-6) == 2
    assert sub.param_groups[0]["lr"] == 0.0
    assert sub.param_groups[1]["lr"] == 5.0e-6

    # Grouped clipping intercepts optimizer.step() directly.
    ok, returned_norm, _ = chained.step()
    assert ok is True
    assert order == ["prepare_grads", "step_with_ready_grads"]
    assert abs(returned_norm - 0.81) < 1e-4
    assert abs(pol_p.grad.norm().item() - 0.81) < 1e-4
    assert abs(mtp_w.grad.norm().item() - 1.0) < 1e-3
    assert abs(chained._areal_mtp_opt_stats["policy_grad_norm"] - 0.81) < 1e-4
    assert abs(chained._areal_mtp_opt_stats["mtp_grad_norm"] - 35.0) < 1e-3

    # Standalone clip_grads_grouped parity check.
    pol_p.grad = torch.full_like(pol_p, 0.81 / 4.0)
    mtp_w.grad = torch.full_like(mtp_w, 21.6 / 4.0)
    p_norm, m_norm = clip_grads_grouped([pol_p], [mtp_w], max_norm=1.0)
    assert abs(p_norm - 0.81) < 1e-4
    assert abs(m_norm - 21.6) < 1e-3


def test_multi_chunk_tv_surrogate_matches_single_chunk_and_autograd():
    """Chunking with ragged final chunks must match single-chunk & exact autograd grads."""
    torch.manual_seed(123)
    n, hidden, vocab, topk = 11, 10, 97, 16  # 11 tokens -> chunks [4, 4, 3]
    trunk = torch.randn(n, hidden, dtype=torch.float32)
    w = torch.randn(vocab, hidden, dtype=torch.float32)
    mask = torch.ones(n, dtype=torch.long)
    seg = torch.zeros(n, dtype=torch.long)
    align = build_pos1_pos2_alignment(mask, seg)

    for two_step in (False, True):
        h1_multi = torch.randn(n, hidden, dtype=torch.float32, requires_grad=True)
        h2_multi = (
            torch.randn(n, hidden, dtype=torch.float32, requires_grad=True)
            if two_step
            else None
        )
        h1_single = h1_multi.detach().clone().requires_grad_(True)
        h2_single = (
            h2_multi.detach().clone().requires_grad_(True)
            if h2_multi is not None
            else None
        )

        cfg_multi = MtpTVConfig(
            enabled=True,
            two_step_chain=two_step,
            proj_chunk_size=4,
            col_chunk_size=32,
            topk=topk,
            weight=0.25,
            diagnostics=True,
        )
        cfg_single = MtpTVConfig(
            enabled=True,
            two_step_chain=two_step,
            proj_chunk_size=64,
            col_chunk_size=32,
            topk=topk,
            weight=0.25,
            diagnostics=True,
        )

        loss_multi, diag_multi = _compute_tv_surrogate_loss(
            trunk, h1_multi, h2_multi, align, w, None, cfg=cfg_multi
        )
        loss_multi.backward()

        loss_single, diag_single = _compute_tv_surrogate_loss(
            trunk, h1_single, h2_single, align, w, None, cfg=cfg_single
        )
        loss_single.backward()

        torch.testing.assert_close(loss_multi, loss_single, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(h1_multi.grad, h1_single.grad, rtol=1e-5, atol=1e-5)
        assert abs(diag_multi["pos1_tv_ub"] - diag_single["pos1_tv_ub"]) < 1e-5
        assert (
            abs(diag_multi["pos1_trunc_bound"] - diag_single["pos1_trunc_bound"]) < 1e-5
        )
        if two_step:
            assert h2_multi is not None and h2_single is not None
            torch.testing.assert_close(
                h2_multi.grad, h2_single.grad, rtol=1e-5, atol=1e-5
            )
        else:
            # Verify multi-chunk analytical gradient matches exact dense autograd
            # of the global-mean forward loss real_scalar * weight.
            h1_ref = h1_multi.detach().clone().requires_grad_(True)
            p_t, idx_t, _ = compute_chunk_teacher_distribution(
                trunk.index_select(0, align.target1_idx),
                w,
                topk=topk,
                col_chunk_size=32,
            )
            q_full = torch.softmax(h1_ref @ w.t(), dim=-1)
            q_k = torch.gather(q_full, -1, idx_t)
            tv_row = 1.0 - torch.minimum(p_t, q_k).sum(dim=-1)
            ref_loss = (tv_row * align.m1).sum() / align.m1.sum() * 0.25
            ref_loss.backward()
            torch.testing.assert_close(loss_multi, ref_loss, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(h1_multi.grad, h1_ref.grad, rtol=1e-4, atol=1e-4)


def test_grouped_clip_filters_shared_and_tp_duplicate_from_norm_but_still_clips_all():
    """Shared & TP-duplicate params must be excluded from norm but still clipped."""

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder_unique = nn.Parameter(torch.ones(4, 4))
            self.decoder_dup = nn.Parameter(torch.ones(4, 4))
            self.mtp = nn.Module()
            self.mtp.unique = nn.Parameter(torch.ones(4, 4))
            self.mtp.shared_p = nn.Parameter(torch.ones(4, 4))
            self.decoder_dup.is_tp_duplicate = True
            self.mtp.shared_p.shared = True

    model = FakeModel()
    pol_u = torch.ones(16, dtype=torch.float32)
    pol_d = torch.ones(16, dtype=torch.float32)
    mtp_u = torch.ones(16, dtype=torch.float32)
    mtp_s = torch.ones(16, dtype=torch.float32)
    pol_u.grad = torch.full_like(pol_u, 0.8 / 4.0)  # norm = 0.8
    pol_d.grad = torch.full_like(pol_d, 6.0 / 4.0)  # norm = 6.0 (excluded from norm)
    mtp_u.grad = torch.full_like(mtp_u, 10.0 / 4.0)  # norm = 10.0
    mtp_s.grad = torch.full_like(mtp_s, 20.0 / 4.0)  # norm = 20.0 (excluded from norm)

    # Path A: reuse Megatron-Core sub_opt.get_main_grads_for_grad_norm() directly.
    class FakeSubOptWithMegatronFilter:
        def __init__(self):
            self.config = SimpleNamespace(clip_grad=1.0)
            self.model_float16_groups = [
                [model.decoder_unique, model.decoder_dup],
                [model.mtp.unique, model.mtp.shared_p],
            ]
            self.shard_fp32_from_float16_groups = [[pol_u, pol_d], [mtp_u, mtp_s]]
            self.param_groups = [
                {"params": [pol_u, pol_d], "lr": 5e-7},
                {"params": [mtp_u, mtp_s], "lr": 5e-6},
            ]

        def get_main_grads_for_grad_norm(self):
            # Megatron filters out TP-duplicate and shared params from norm list.
            return [pol_u.grad, mtp_u.grad]

        def prepare_grads(self):
            return False

        def step_with_ready_grads(self):
            return True

        def step(self):
            raise AssertionError("Original step() should be wrapped by grouped clip.")

    sub = FakeSubOptWithMegatronFilter()
    assert install_mtp_optimizer_patches(sub, [model], grad_clip_mode="grouped") is True
    ok, returned_norm, _ = sub.step()
    assert ok is True
    # Norm reflects ONLY non-duplicate / non-shared params (0.8 and 10.0, not sqrt(0.8^2+6^2) or sqrt(10^2+20^2)).
    assert abs(returned_norm - 0.8) < 1e-4
    assert abs(sub._areal_mtp_opt_stats["policy_grad_norm"] - 0.8) < 1e-4
    assert abs(sub._areal_mtp_opt_stats["mtp_grad_norm"] - 10.0) < 1e-3
    # Policy norm (0.8) <= max_norm (1.0) -> neither policy grad is scaled.
    assert abs(pol_u.grad.norm().item() - 0.8) < 1e-4
    assert abs(pol_d.grad.norm().item() - 6.0) < 1e-4
    # MTP norm (10.0) > max_norm (1.0) -> BOTH mtp_u AND mtp_s are scaled by 1.0 / 10.0.
    assert abs(mtp_u.grad.norm().item() - 1.0) < 1e-3
    assert abs(mtp_s.grad.norm().item() - 2.0) < 1e-3

    # Path B: metadata fallback when get_main_grads_for_grad_norm is absent.
    pol_u.grad = torch.full_like(pol_u, 0.8 / 4.0)
    pol_d.grad = torch.full_like(pol_d, 6.0 / 4.0)
    mtp_u.grad = torch.full_like(mtp_u, 10.0 / 4.0)
    mtp_s.grad = torch.full_like(mtp_s, 20.0 / 4.0)
    p_norm, m_norm = clip_grads_grouped(
        [pol_u, pol_d],
        [mtp_u, mtp_s],
        max_norm=1.0,
        policy_model_params=[model.decoder_unique, model.decoder_dup],
        mtp_model_params=[model.mtp.unique, model.mtp.shared_p],
    )
    assert abs(p_norm - 0.8) < 1e-4
    assert abs(m_norm - 10.0) < 1e-3
    assert abs(mtp_u.grad.norm().item() - 1.0) < 1e-3
    assert abs(mtp_s.grad.norm().item() - 2.0) < 1e-3

    # Verify cross-microbatch diagnostic aggregation (weighted mean + max + token sums).
    mb_batch: dict = {}
    mtp_tv._accumulate_mtp_tv_diag(
        mb_batch,
        {
            "mtp_pos1_loss": 0.20,
            "mtp_pos2_loss": 0.40,
            "mtp_valid_tokens_p1": 100.0,
            "mtp_valid_tokens_p2": 80.0,
            "mtp_real_loss": 0.25,
            "pos1_trunc_bound": 0.001,
            "pos1_max_abs_grad_row_sum": 1e-5,
        },
    )
    mtp_tv._accumulate_mtp_tv_diag(
        mb_batch,
        {
            "mtp_pos1_loss": 0.10,
            "mtp_pos2_loss": 0.20,
            "mtp_valid_tokens_p1": 300.0,
            "mtp_valid_tokens_p2": 240.0,
            "mtp_real_loss": 0.15,
            "pos1_trunc_bound": 0.003,
            "pos1_max_abs_grad_row_sum": 2e-6,
        },
    )
    d_out = mb_batch["mtp_tv_diag"]
    assert abs(d_out["mtp_valid_tokens_p1"] - 400.0) < 1e-6
    assert abs(d_out["mtp_valid_tokens_p2"] - 320.0) < 1e-6
    assert abs(d_out["mtp_pos1_loss"] - 0.125) < 1e-6  # (0.2*100 + 0.1*300)/400
    assert abs(d_out["mtp_pos2_loss"] - 0.25) < 1e-6  # (0.4*80 + 0.2*240)/320
    assert abs(d_out["pos1_trunc_bound"] - 0.0025) < 1e-6
    assert abs(d_out["pos1_max_abs_grad_row_sum"] - 1e-5) < 1e-9


def test_vllm_per_pos_prometheus_parser_and_mal_consistency():
    sample_metrics = """
# HELP vllm:spec_decode_num_accepted_tokens_per_pos_total Accepted tokens per draft pos
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 837.9
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="1"} 647.5
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="2"} 475.9
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="3"} 337.9
"""
    per_pos = _sum_prometheus_per_pos_counter(
        sample_metrics, "vllm:spec_decode_num_accepted_tokens_per_pos"
    )
    assert sorted(per_pos.keys()) == [0, 1, 2, 3]
    drafts = 1000.0
    rates = [per_pos[i] / drafts for i in range(4)]
    mal = 1.0 + sum(rates)
    avg_rate = sum(rates) / 4.0
    assert abs(avg_rate - (mal - 1.0) / 4.0) < 1e-9
    assert abs(mal - 3.2992) < 1e-4
