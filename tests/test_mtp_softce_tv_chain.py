# SPDX-License-Identifier: Apache-2.0

"""Real-entrypoint unit tests for Soft-CE / TV two-step chained MTP training.

Every test invokes production functions directly (Pitfall 4 guard: never test
hand-copied formulas) and validates all five silent pitfalls & two hazards:
- Streaming column-chunked LSE & top-K equivalence against full-vocab dense ref
- Analytical TV (hard & tau-smoothed) and Soft-CE gradients + zero row-sum check
- Pitfall 1: Packed cu_seqlens_q left-shift watermark & fail-closed on None
- Pitfall 2: Compressed-domain pos-2 mask with mid-sequence mask=0 holes
- Pitfall 3: Straight-through surrogate forward==real, no double /N1, single
  BPTT backward propagating pos-2 grads into Pass 1 while trunk & lm_head stay 0
- Grouped policy/MTP grad clipping & displacement rescaling (device & CPU swap)
- vLLM per-position Prometheus scraping (p1..p4 & MAL = 1 + sum p_j consistency)
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from areal.api.cli_args import MegatronEngineConfig
from areal.engine.megatron_utils.mtp_grad_clip import (
    MtpDisplacementRescaler,
    clip_grads_grouped,
    collect_mtp_param_ids,
)
from areal.engine.megatron_utils.softce.engine_patch import (
    MtpSoftceConfig,
    _compute_surrogate_loss_on_compressed,
    build_pos1_pos2_alignment,
    compute_chunk_teacher_distribution,
    compute_chunk_tv_or_softce_grad_h,
    extract_mtp_layer_chunks,
    install_asserts,
    install_lazy_asserts,
    shift_input_ids_left_by_one,
    shift_pos2_ids,
)
from areal.engine.vllm_remote import _sum_prometheus_per_pos_counter
from areal.utils.functional.loss_aggregation import PolicyGradientReduction


def test_streaming_lse_and_teacher_topk_matches_dense_fullvocab():
    torch.manual_seed(0)
    rows, hidden, vocab, topk = 17, 16, 257, 16
    h = torch.randn(rows, hidden, dtype=torch.float32)
    w = torch.randn(vocab, hidden, dtype=torch.float32)

    # Global-denominator full-vocab streaming with small col_chunk forces multiple tiles.
    p_stream, idx_stream, lse_stream = compute_chunk_teacher_distribution(
        h, w, topk=topk, col_chunk=64, global_denom=True
    )

    logits_ref = h @ w.t()
    lse_ref = torch.logsumexp(logits_ref, dim=-1)
    top_vals_ref, idx_ref = torch.topk(logits_ref, k=topk, dim=-1)
    p_ref = torch.exp(top_vals_ref - lse_ref.unsqueeze(-1))

    torch.testing.assert_close(lse_stream, lse_ref, rtol=1e-5, atol=1e-5)
    assert torch.equal(idx_stream, idx_ref)
    torch.testing.assert_close(p_stream, p_ref, rtol=1e-5, atol=1e-5)
    # Full-vocab denominator means sum(p_topk) < 1 whenever vocab > topk.
    assert (p_stream.sum(dim=-1) < 1.0).all()

    # Non-global denominator renormalizes top-K to sum to 1.
    p_renorm, _, _ = compute_chunk_teacher_distribution(
        h, w, topk=topk, col_chunk=64, global_denom=False
    )
    torch.testing.assert_close(
        p_renorm.sum(dim=-1), torch.ones(rows), rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("loss_type", ["tv", "softce"])
def test_analytical_gradient_matches_autograd_and_zero_row_sum(loss_type):
    torch.manual_seed(42)
    rows, hidden, vocab, topk = 8, 12, 130, 16
    t_h = torch.randn(rows, hidden, dtype=torch.float32)
    s_h = torch.randn(rows, hidden, dtype=torch.float32, requires_grad=True)
    w = torch.randn(vocab, hidden, dtype=torch.float32, requires_grad=True)
    row_mask = torch.tensor([1, 1, 0, 1, 1, 0, 1, 1], dtype=torch.float32)

    p_topk, top_idx, _ = compute_chunk_teacher_distribution(
        t_h, w, topk=topk, col_chunk=32, global_denom=True
    )

    # Use tiny tau for TV autograd check (smooth step matches exact analytical derivative).
    tau = 1e-4 if loss_type == "tv" else 0.0
    loss_row, dh_analytic, diag = compute_chunk_tv_or_softce_grad_h(
        s_h,
        p_topk,
        top_idx,
        row_mask,
        w,
        loss_type=loss_type,
        tau=tau,
        col_chunk=32,
        tvdiag=True,
    )

    # Zero row-sum conservation of softmax Jacobian (Section 3.2 & Section 5).
    assert diag["max_abs_grad_row_sum"] < 1e-5
    # Detached lm_head must receive zero gradient.
    assert w.grad is None

    # Reference via PyTorch autograd (with w detached).
    z_ref = s_h @ w.detach().t()
    log_q_ref = torch.log_softmax(z_ref, dim=-1)
    q_ref = torch.exp(log_q_ref)
    q_top_ref = torch.gather(q_ref, -1, top_idx)
    log_q_top_ref = torch.gather(log_q_ref, -1, top_idx)
    nv = row_mask.sum()

    if loss_type == "tv":
        # Check exact hard TV forward value.
        tv_ref = 1.0 - torch.minimum(p_topk, q_top_ref).sum(dim=-1)
        torch.testing.assert_close(loss_row, tv_ref.detach(), rtol=1e-5, atol=1e-5)
        # Hard TV autograd matches analytical tau=0 gradient away from p_k == q_k ties.
        _, dh_hard, diag_hard = compute_chunk_tv_or_softce_grad_h(
            s_h,
            p_topk,
            top_idx,
            row_mask,
            w,
            loss_type="tv",
            tau=0.0,
            col_chunk=32,
            tvdiag=True,
        )
        assert diag_hard["max_abs_grad_row_sum"] < 1e-5
        ((tv_ref * row_mask).sum() / nv).backward()
        torch.testing.assert_close(dh_hard, s_h.grad, rtol=1e-4, atol=1e-5)
        # Smooth tau=1e-4 stays very close to hard TV gradient away from ties.
        torch.testing.assert_close(dh_analytic, s_h.grad, rtol=2e-3, atol=1e-4)
    else:
        ce_ref = -(p_topk * log_q_top_ref).sum(dim=-1)
        torch.testing.assert_close(loss_row, ce_ref.detach(), rtol=1e-5, atol=1e-5)
        ((ce_ref * row_mask).sum() / nv).backward()
        torch.testing.assert_close(dh_analytic, s_h.grad, rtol=1e-5, atol=1e-5)


def test_pitfall1_packed_shift_watermark_and_fail_closed():
    # Two packed segments of lengths 4 and 3.
    ids = torch.tensor([[10, 11, 12, 13, 20, 21, 22]], dtype=torch.long)
    psp = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 4, 7], dtype=torch.int32))

    shifted = shift_input_ids_left_by_one(ids, packed_seq_params=psp)
    # Segment 0: [11, 12, 13, 13]; Segment 1: [21, 22, 22] (clamp-repeat tail).
    assert shifted.tolist() == [[11, 12, 13, 13, 21, 22, 22]]
    assert not torch.equal(shifted, ids)

    # Fail-closed when packed_seq_params lacks cu_seqlens_q (never silently skip!).
    bad_psp = SimpleNamespace(cu_seqlens_q=None, cu_seqlens_q_padded=None)
    with pytest.raises(RuntimeError, match="T41-POS2-SHIFT-GUARD"):
        shift_input_ids_left_by_one(ids, packed_seq_params=bad_psp)

    # B2 domain-consistency guard: unpadded shorter cu_seqlens against padded ids MUST raise!
    short_cu_psp = SimpleNamespace(
        cu_seqlens_q=torch.tensor([0, 3, 5], dtype=torch.int32),
        cu_seqlens_q_padded=None,
    )
    with pytest.raises(RuntimeError, match="misaligned"):
        shift_pos2_ids({"input_ids": ids, "packed_seq_params": short_cu_psp})

    # Degenerate cu_seqlens (len < 2) MUST raise.
    with pytest.raises(RuntimeError, match="degenerate"):
        shift_pos2_ids(
            {"input_ids": ids, "cu_seqlens": torch.tensor([7], dtype=torch.int32)}
        )

    # Strict shift_pos2_ids refuses None cus (no silent dense fallback).
    with pytest.raises(RuntimeError, match="ids/cus None"):
        shift_pos2_ids({"input_ids": ids})

    # Dense 2D [B, S] layout shifts per row independently when explicitly non-packed.
    ids_2d = torch.tensor([[1, 2, 3], [7, 8, 9]], dtype=torch.long)
    shifted_2d = shift_input_ids_left_by_one(ids_2d, packed_seq_params=None)
    assert shifted_2d.tolist() == [[2, 3, 3], [8, 9, 9]]


def test_pitfall2_mid_sequence_hole_and_segment_gate_zero_pos2():
    # Segment 0 (indices 0..6): response at [0, 1, 2, (HOLE at 3), 4, 5, 6]
    # Segment 1 (indices 7..9): response at [7, 8, 9]
    mask = torch.tensor([1, 1, 1, 0, 1, 1, 1, 1, 1, 1], dtype=torch.long)
    seg = torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=torch.long)

    align = build_pos1_pos2_alignment(mask, seg, pos1_strict_mask=True)
    # Compressed pos = [0, 1, 2, 4, 5, 6, 7, 8, 9]
    assert align.pos.tolist() == [0, 1, 2, 4, 5, 6, 7, 8, 9]

    # Check Pos 2 validity (requires pos[k+2] - pos[k] == 2 AND same segment):
    # k=0 (pos=0 -> pos[2]=2): diff=2, seg 0==0 -> VALID (1)
    # k=1 (pos=1 -> pos[3]=4): diff=3 (crosses hole at 3!) -> INVALID (0)
    # k=2 (pos=2 -> pos[4]=5): diff=3 (crosses hole at 3!) -> INVALID (0)
    # k=3 (pos=4 -> pos[5]=6): diff=2, seg 0==0 -> VALID (1)
    # k=4 (pos=5 -> pos[6]=7): diff=2, seg 0!=1 (crosses segment!) -> INVALID (0)
    # k=5 (pos=6 -> pos[7]=8): diff=2, seg 0!=1 -> INVALID (0)
    # k=6 (pos=7 -> pos[8]=9): diff=2, seg 1==1 -> VALID (1)
    # k=7, 8: out of bounds -> INVALID (0)
    assert align.m2.tolist() == [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]

    # Check Pos 1 strict mask: row k=2 (pos=2 -> pos[3]=4) crosses hole -> 0;
    # row k=5 (pos=6 -> pos[6]=7) crosses segment -> 0; last row k=8 -> 0.
    assert align.m1.tolist() == [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0]


def test_pitfall3_surrogate_forward_parity_and_single_bptt_isolation():
    torch.manual_seed(7)
    n_tok, hidden, vocab = 12, 16, 64
    trunk_param = nn.Parameter(torch.randn(n_tok, hidden))
    mtp_layer = nn.Linear(hidden, hidden, bias=False)
    lm_head_w = nn.Parameter(torch.randn(vocab, hidden))

    # Pass 1 receives detached trunk hidden; Pass 2 consumes non-detached h1.
    h1 = mtp_layer(trunk_param.detach())
    h2 = mtp_layer(h1)

    mask = torch.ones(n_tok, dtype=torch.long)
    seg = torch.zeros(n_tok, dtype=torch.long)
    align = build_pos1_pos2_alignment(mask, seg, pos1_strict_mask=True)

    cfg = MtpSoftceConfig(
        wiring=True,
        loss_type="tv",
        pos2=True,
        proj_chunk=4,  # 3 chunks to verify no double /N1 across chunks
        col_chunk=32,
        topk=16,
        weight=0.1,
        drain=False,
    )

    loss, diag = _compute_surrogate_loss_on_compressed(
        trunk_param.detach(),
        h1,
        h2,
        align,
        lm_head_w,
        None,
        cfg=cfg,
        loss_scale=1.0,
    )

    # Straight-through: forward value MUST equal detached real_scalar * weight.
    assert abs(float(loss.item()) - diag["mtp_real_loss"] * 0.1) < 1e-6

    # Single BPTT backward: mtp_layer receives non-zero grad (including pos-2 path),
    # while trunk_param and lm_head_w receive ZERO gradient.
    loss.backward()
    assert trunk_param.grad is None
    assert lm_head_w.grad is None
    assert mtp_layer.weight.grad is not None
    grad_chain = mtp_layer.weight.grad.clone()
    assert grad_chain.norm().item() > 0.0

    # Verify pos-2 actually contributes through BPTT back into Pass 1 (differing from pos2=False).
    mtp_layer.zero_grad()
    cfg_pos1 = MtpSoftceConfig(**{**cfg.__dict__, "pos2": False})
    h1_only = mtp_layer(trunk_param.detach())
    loss_pos1, _ = _compute_surrogate_loss_on_compressed(
        trunk_param.detach(),
        h1_only,
        None,
        align,
        lm_head_w,
        None,
        cfg=cfg_pos1,
        loss_scale=1.0,
    )
    loss_pos1.backward()
    grad_pos1 = mtp_layer.weight.grad.clone()
    assert not torch.allclose(grad_chain, grad_pos1)
    # Gradient norms must be of the same order (no N1 collapse from double division!).
    ratio = grad_chain.norm().item() / max(grad_pos1.norm().item(), 1e-12)
    assert 0.2 < ratio < 5.0


def test_grouped_grad_clip_and_displacement_rescaler_device_and_swap():
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = nn.Linear(4, 4, bias=False)
            self.mtp = nn.Module()
            self.mtp.fc = nn.Linear(4, 4, bias=False)

    model = TinyModel()
    mtp_ids = collect_mtp_param_ids([model])
    assert id(model.mtp.fc.weight) in mtp_ids
    assert id(model.decoder.weight) not in mtp_ids

    # Replicate Section 3.5 magnitude ratio: policy ~0.81, MTP ~21.6 (~27x).
    policy_p = model.decoder.weight
    mtp_p = model.mtp.fc.weight
    policy_p.grad = torch.full_like(policy_p, 0.81 / 4.0)  # L2 norm = 0.81
    mtp_p.grad = torch.full_like(mtp_p, 21.6 / 4.0)  # L2 norm = 21.6

    p_norm, m_norm = clip_grads_grouped([policy_p], [mtp_p], max_norm=1.0)
    assert abs(p_norm - 0.81) < 1e-4
    assert abs(m_norm - 21.6) < 1e-3
    # Policy grad MUST remain untouched (0.81 < 1.0), NOT crushed to 0.0375!
    assert abs(policy_p.grad.norm().item() - 0.81) < 1e-4
    # MTP grad clipped down to ~1.0.
    assert abs(mtp_p.grad.norm().item() - 1.0) < 1e-3

    # Test displacement rescaling (k=10) in CPU/swap-optimizer authority mode:
    with torch.no_grad():
        mtp_p.fill_(1.0)
        cpu_auth = torch.full_like(mtp_p, 1.0, dtype=torch.float32)

    fake_sub_opt = SimpleNamespace(
        model_float16_groups=[[policy_p, mtp_p]],
        shard_fp32_from_float16_groups=[[policy_p.detach().float().clone(), cpu_auth]],
    )
    rescaler = MtpDisplacementRescaler(
        fake_sub_opt, mtp_ids, lr_mult=10.0, swap_optimizer=True
    )
    rescaler.capture_snapshot()

    # Simulate an optimizer step shifting cpu_auth by +0.01 (1.0 -> 1.01).
    with torch.no_grad():
        cpu_auth.add_(0.01)

    # Skipped step must NOT rescale.
    delta_skip = rescaler.apply_after_step(update_successful=False)
    assert delta_skip == 0.0
    torch.testing.assert_close(cpu_auth, torch.full_like(cpu_auth, 1.01))

    # Successful step rescales displacement by 10x: 1.0 + 10 * 0.01 = 1.10,
    # updates CPU authority fp32 AND copies back to model param.
    with torch.no_grad():
        cpu_auth.fill_(1.0)
        mtp_p.fill_(1.0)
    rescaler.capture_snapshot()
    with torch.no_grad():
        cpu_auth.add_(0.01)
    delta_ok = rescaler.apply_after_step(update_successful=True)
    assert delta_ok > 0.0
    torch.testing.assert_close(cpu_auth, torch.full_like(cpu_auth, 1.10), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(mtp_p.data, torch.full_like(mtp_p, 1.10), rtol=1e-5, atol=1e-5)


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
    # Self-consistency: avg_rate == (MAL - 1) / 4 (Section 6.2).
    assert abs(avg_rate - (mal - 1.0) / 4.0) < 1e-9
    assert abs(mal - 3.2992) < 1e-4


def test_chunked_lm_head_cli_args_and_denominator_override_equivalence():
    # Compatible with enable_mtp_training=True; rejects negative & lm_head_loss_chunk_size>0.
    cfg = MegatronEngineConfig(
        bridge_type="megatron-bridge",
        enable_mtp_training=True,
        lm_head_loss_chunk_size=0,
        chunked_lm_head_size=1024,
    )
    assert cfg.chunked_lm_head_size == 1024

    with pytest.raises(ValueError, match="chunked_lm_head_size must be non-negative"):
        MegatronEngineConfig(chunked_lm_head_size=-1)

    with pytest.raises(ValueError, match="mutually exclusive"):
        MegatronEngineConfig(
            enable_chunked_logits=True,
            lm_head_loss_chunk_size=512,
            chunked_lm_head_size=1024,
        )

    # Numerical equivalence: sum of chunk means with full denominator_override == full mean.
    torch.manual_seed(11)
    losses = torch.randn(23, dtype=torch.float32)
    mask = torch.tensor([1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1])
    red = PolicyGradientReduction(mode="token-mean")
    full_mean = red.aggregate(losses, mask)
    full_denom = mask.bool().count_nonzero().clamp_min(1)
    chunk_sum = sum(
        red.aggregate(losses[i : i + 5], mask[i : i + 5], denominator_override=full_denom)
        for i in range(0, 23, 5)
    )
    torch.testing.assert_close(chunk_sum, full_mean, rtol=1e-6, atol=1e-6)

    # Non-token-mean mode rejects denominator_override.
    with pytest.raises(ValueError, match="token-mean"):
        PolicyGradientReduction(mode="seq-mean").aggregate(
            losses, mask, denominator_override=full_denom
        )


def test_multi_depth_chunk_extraction_with_vp_offset():
    # n_layers=1, offset=0 -> exact parity with chunk(2).
    x2 = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    main1, mtps1 = extract_mtp_layer_chunks(x2, n_layers=1, offset=0)
    ref_main, ref_mtp = torch.chunk(x2, 2, dim=0)
    assert len(mtps1) == 1
    assert torch.equal(main1, ref_main)
    assert torch.equal(mtps1[0], ref_mtp)

    # n_layers=2, offset=2 -> total_chunks = 1 + 2 + 2 = 5, returns chunks[-2:].
    x5 = torch.arange(50, dtype=torch.float32).reshape(10, 5)
    main5, mtps5 = extract_mtp_layer_chunks(x5, n_layers=2, offset=2)
    chunks5 = list(torch.chunk(x5, 5, dim=0))
    assert len(mtps5) == 2
    assert torch.equal(main5, chunks5[0])
    assert torch.equal(mtps5[0], chunks5[3])
    assert torch.equal(mtps5[1], chunks5[4])


def test_segment_sentinel_and_hard_asserts_and_mutation_probes(monkeypatch):
    # Negative segment id in compressed domain triggers [T41-POS2-SEG-SENTINEL].
    mask = torch.tensor([1, 1, 1], dtype=torch.long)
    bad_seg = torch.tensor([0, -1, 0], dtype=torch.long)
    with pytest.raises(RuntimeError, match="T41-POS2-SEG-SENTINEL"):
        build_pos1_pos2_alignment(mask, bad_seg)

    # Hard asserts & lazy install (Section 6).
    monkeypatch.setenv("AREAL_MTP_WIRING", "1")
    monkeypatch.setenv("AREAL_MTP_SOFTCE_NATIVE", "1")
    monkeypatch.setenv("AREAL_MTP_WEIGHT", "0.1")
    monkeypatch.setenv("T41_MTP_LOSS_TYPE", "tv")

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
    assert install_lazy_asserts(engine) is True
    # Assert hasn't run before first train_batch.
    assert chunk_cfg.mtp_loss_scaling_factor == 0.1
    engine.train_batch()
    # First train_batch zeroes native hard-CE scaling factor.
    assert chunk_cfg.mtp_loss_scaling_factor == 0.0
    assert calls == [1]

    # Non-zero dropout fails closed.
    bad_drop_engine = SimpleNamespace(
        mcore_config=SimpleNamespace(fused_linear_cross_entropy=False),
        model=[SimpleNamespace(config=SimpleNamespace(hidden_dropout=0.1, attention_dropout=0.0))],
    )
    with pytest.raises(RuntimeError, match="dropout=0"):
        install_asserts(bad_drop_engine)

    # fused_linear_cross_entropy=True fails closed.
    bad_fused_engine = SimpleNamespace(
        mcore_config=SimpleNamespace(fused_linear_cross_entropy=True),
        model=[],
    )
    with pytest.raises(RuntimeError, match="fused_linear_cross_entropy"):
        install_asserts(bad_fused_engine)

    # Mutation probes alter computed TV loss relative to unmutated baseline.
    # Under global full-vocab denominator (T41_B1_GLOBAL_DENOM=1), perfect
    # alignment q == p has exact floor L_TV^(K) = 1 - sum_{k in K} p_k = P_tail
    # (NOT 0, because top-K probabilities are not renormalized inside top-K).
    torch.manual_seed(99)
    trunk = torch.randn(10, 8)
    h1 = trunk.roll(-1, dims=0).clone().requires_grad_(True)
    w = torch.randn(32, 8)
    align = build_pos1_pos2_alignment(
        torch.ones(10, dtype=torch.long), torch.zeros(10, dtype=torch.long)
    )
    base_cfg = MtpSoftceConfig(
        wiring=True, loss_type="tv", pos2=False, topk=8, col_chunk=16, global_denom=True
    )
    mut_rev_cfg = MtpSoftceConfig(**{**base_cfg.__dict__, "mutate_reverse": True})
    mut_shift_cfg = MtpSoftceConfig(**{**base_cfg.__dict__, "mutate_shift": True})

    p_ref, _, _ = compute_chunk_teacher_distribution(
        trunk.index_select(0, align.target1_idx),
        w,
        topk=8,
        col_chunk=16,
        global_denom=True,
    )
    valid = align.m1 > 0
    expected_p_tail = float((1.0 - p_ref.sum(dim=-1))[valid].mean().item())

    _, d_base = _compute_surrogate_loss_on_compressed(
        trunk, h1, None, align, w, None, cfg=base_cfg
    )
    _, d_mut_rev = _compute_surrogate_loss_on_compressed(
        trunk, h1, None, align, w, None, cfg=mut_rev_cfg
    )
    _, d_mut_shift = _compute_surrogate_loss_on_compressed(
        trunk, h1, None, align, w, None, cfg=mut_shift_cfg
    )

    # Exact alignment matches the theoretical global-denom floor P_tail (> 0).
    assert expected_p_tail > 0.0
    assert abs(d_base["mtp_pos1_loss"] - expected_p_tail) < 1e-5
    # Both mutation probes corrupt alignment and push TV strictly above the P_tail floor.
    assert d_mut_rev["mtp_pos1_loss"] > d_base["mtp_pos1_loss"] + 0.1
    assert d_mut_shift["mtp_pos1_loss"] > d_base["mtp_pos1_loss"] + 0.1


def test_tp2_sequence_parallel_hidden_gather_and_align(monkeypatch):
    import sys
    import types

    from areal.engine.megatron_utils.softce import engine_patch as ep

    # Simulate TP=2 SP-sharded hidden (128, 1, 8) vs full mask (1, 256).
    h_rank0 = torch.randn(128, 1, 8, requires_grad=True)
    h_rank1 = torch.randn(128, 1, 8)
    mask = torch.ones(1, 256, dtype=torch.long)

    monkeypatch.setattr(ep, "_tp_rank_world", lambda group: (0, 2))

    # 1. Detached teacher gather via dist.all_gather.
    def fake_all_gather(out_list, src, group=None):
        out_list[0].copy_(src)
        out_list[1].copy_(h_rank1)

    monkeypatch.setattr(ep.dist, "all_gather", fake_all_gather)
    gathered_teacher = ep._gather_sp_hidden_if_needed(
        h_rank0, mask, tp_group=object(), detach=True
    )
    assert gathered_teacher.shape == (256, 1, 8)
    flat_t, mask_1d, _ = ep._align_hidden_and_mask(gathered_teacher, mask)
    assert flat_t.shape == (256, 8)
    assert mask_1d.shape == (256,)

    # 2. Differentiable student gather calls gather_from_sequence_parallel_region
    # with tensor_parallel_output_grad=False (no 2x reduce_scatter double-count).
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

    gathered_student = ep._gather_sp_hidden_if_needed(
        h_rank0, mask, tp_group=object(), detach=False
    )
    assert seen_flags == [False]
    assert gathered_student.shape == (256, 1, 8)
    dh_full = torch.ones_like(gathered_student)
    (gathered_student * dh_full).sum().backward()
    # Exact 1x gradient back to rank 0's local SP shard.
    torch.testing.assert_close(h_rank0.grad, torch.ones_like(h_rank0))


def test_mindspeed_swap_optimizer_param_to_cpu_states_map_and_storage_zero():
    """Verify MindSpeed SwapOptimizer lookup & storage=0 safety in capture/apply."""
    mtp_p = nn.Parameter(torch.full((8,), 1.0, dtype=torch.bfloat16))
    # Simulate MindSpeed SwapOptimizer: main_p storage has been resized to 0,
    # while CPU fp32 authority lives inside optimizer.param_to_cpu_states_map.
    main_p_swapped = torch.empty((4,), dtype=torch.float32)
    main_p_swapped.untyped_storage().resize_(0)
    assert main_p_swapped.untyped_storage().size() == 0

    cpu_auth = torch.full((4,), 1.0, dtype=torch.float32)
    shard_f16 = torch.full((4,), 1.0, dtype=torch.bfloat16)

    sync_called = []
    fake_model_chunk = SimpleNamespace(
        start_param_sync=lambda force_sync=False: sync_called.append(force_sync)
    )
    inner_opt = SimpleNamespace(
        param_to_cpu_states_map={main_p_swapped: {"param": cpu_auth, "exp_avg": torch.zeros(4)}}
    )
    fake_sub_opt = SimpleNamespace(
        optimizer=inner_opt,
        model_float16_groups=[[mtp_p]],
        shard_fp32_from_float16_groups=[[main_p_swapped]],
        shard_float16_groups=[[shard_f16]],
        _copy_main_params_to_model_params=lambda: (_ for _ in ()).throw(
            AssertionError("Must NOT call _copy_main_params_to_model_params when swapped out!")
        ),
    )

    rescaler = MtpDisplacementRescaler(
        fake_sub_opt,
        {id(mtp_p)},
        models=[fake_model_chunk],
        lr_mult=10.0,
        swap_optimizer=True,
    )
    # Must NOT crash on main_p_swapped with storage=0!
    rescaler.capture_snapshot()

    # Simulate optimizer step shifting CPU fp32 shard by +0.01 (1.0 -> 1.01).
    with torch.no_grad():
        cpu_auth.add_(0.01)

    delta = rescaler.apply_after_step(update_successful=True)
    assert delta > 0.0
    # CPU fp32 authority updated to 1.0 + 10 * 0.01 = 1.10.
    torch.testing.assert_close(cpu_auth, torch.full((4,), 1.10), rtol=1e-5, atol=1e-5)
    # Live bf16 shard view updated to ~1.10 and DDP param sync triggered!
    torch.testing.assert_close(
        shard_f16.float(), torch.full((4,), 1.10), rtol=1e-2, atol=1e-2
    )
    assert sync_called == [True]

    # Also verify 1D flat CPU/main_param -> 2D model_param reshape on copy_ (EZ1007 regression).
    mtp_2d = nn.Parameter(torch.full((4, 6), 1.0, dtype=torch.bfloat16))
    main_1d_swapped = torch.empty((24,), dtype=torch.float32)
    main_1d_swapped.untyped_storage().resize_(0)
    cpu_1d = torch.full((24,), 1.0, dtype=torch.float32)
    opt_2d = SimpleNamespace(
        optimizer=SimpleNamespace(param_to_cpu_states_map={main_1d_swapped: cpu_1d}),
        model_float16_groups=[[mtp_2d]],
        shard_fp32_from_float16_groups=[[main_1d_swapped]],
    )
    rescaler_2d = MtpDisplacementRescaler(
        opt_2d, {id(mtp_2d)}, lr_mult=10.0, swap_optimizer=True
    )
    rescaler_2d.capture_snapshot()
    with torch.no_grad():
        cpu_1d.add_(0.01)
    delta_2d = rescaler_2d.apply_after_step(update_successful=True)
    assert delta_2d > 0.0
    assert mtp_2d.shape == (4, 6)
    torch.testing.assert_close(
        mtp_2d.data.float(), torch.full((4, 6), 1.10), rtol=1e-2, atol=1e-2
    )

    # Also verify fallback storage=0 guard when swap_map is missing (no ERR01003 crash).
    fake_sub_opt_no_map = SimpleNamespace(
        model_float16_groups=[[mtp_p]],
        shard_fp32_from_float16_groups=[[main_p_swapped]],
    )
    rescaler_fallback = MtpDisplacementRescaler(
        fake_sub_opt_no_map, {id(mtp_p)}, lr_mult=10.0, swap_optimizer=True
    )
    rescaler_fallback.capture_snapshot()
    assert len(rescaler_fallback._snapshots) == 1
    assert rescaler_fallback._snapshots[0].snap_fp32.numel() == mtp_p.numel()


def test_chained_optimizer_grouped_clip_is_live_not_dead_code():
    """Verify ChainedOptimizer.step() (which inlines clipping in MCore) runs grouped clip."""
    from areal.engine.megatron_utils.mtp_grad_clip import (
        MtpOptPatchConfig,
        install_mtp_optimizer_patches,
    )

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = nn.Linear(4, 4, bias=False)
            self.mtp = nn.Module()
            self.mtp.fc = nn.Linear(4, 4, bias=False)

    model = TinyModel()
    policy_p = model.decoder.weight
    mtp_p = model.mtp.fc.weight
    policy_p.grad = torch.full_like(policy_p, 0.81 / 4.0)  # norm = 0.81
    mtp_p.grad = torch.full_like(mtp_p, 35.0 / 4.0)  # norm = 35.0

    order = []

    class FakeSubOpt:
        def __init__(self):
            self.config = SimpleNamespace(clip_grad=1.0, log_num_zeros_in_grad=False)
            self.model_float16_groups = [[policy_p, mtp_p]]
            self.shard_fp32_from_float16_groups = [[policy_p, mtp_p]]

        def step_with_ready_grads(self):
            order.append("step_with_ready_grads")
            return True

    class FakeChainedOptimizer:
        """Models MCore optimizer.py:1451 where step() inlines clipping & never calls clip_grad_norm."""

        def __init__(self, sub):
            self.chained_optimizers = [sub]
            self.config = sub.config

        def prepare_grads(self):
            order.append("prepare_grads")
            return False

        def step_with_ready_grads(self):
            return self.chained_optimizers[0].step_with_ready_grads()

        def step(self):
            raise AssertionError("Unpatched inline-clipping step() should have been replaced!")

    chained = FakeChainedOptimizer(FakeSubOpt())
    cfg = MtpOptPatchConfig(grad_clip_mode="grouped", lr_mult=1.0)
    assert install_mtp_optimizer_patches(chained, [model], cfg=cfg) is True

    ok, returned_norm, _ = chained.step()
    assert ok is True
    assert order == ["prepare_grads", "step_with_ready_grads"]
    # Returned grad_norm tracks policy_norm (0.81), NOT global/MTP norm (35.0).
    assert abs(returned_norm - 0.81) < 1e-4
    # Policy grad MUST remain untouched (0.81), NOT crushed 35x by MTP!
    assert abs(policy_p.grad.norm().item() - 0.81) < 1e-4
    # MTP grad clipped independently to ~1.0.
    assert abs(mtp_p.grad.norm().item() - 1.0) < 1e-3
    assert abs(chained._areal_mtp_opt_stats["policy_grad_norm"] - 0.81) < 1e-4
    assert abs(chained._areal_mtp_opt_stats["mtp_grad_norm"] - 35.0) < 1e-3


def test_decoupled_absolute_mtp_lr_param_group_mode(monkeypatch):
    """Verify decoupled absolute mtp_lr via dedicated optimizer param_groups."""
    from areal.engine.megatron_utils.mtp_grad_clip import (
        MtpOptPatchConfig,
        apply_mtp_absolute_lr,
        build_mtp_optimizer_kwargs,
        install_mtp_optimizer_patches,
        mark_and_validate_mtp_param_groups,
        resolve_mtp_absolute_lr,
    )

    # 1. CLI config validation.
    cfg_ok = MegatronEngineConfig(
        bridge_type="megatron-bridge",
        enable_mtp_training=True,
        mtp_lr=5.0e-6,
        mtp_weight_decay=0.02,
    )
    assert cfg_ok.mtp_lr == 5.0e-6
    assert cfg_ok.mtp_weight_decay == 0.02
    with pytest.raises(ValueError, match="mtp_lr must be finite and non-negative"):
        MegatronEngineConfig(mtp_lr=-1e-6)
    with pytest.raises(ValueError, match="mtp_weight_decay must be finite and non-negative"):
        MegatronEngineConfig(mtp_weight_decay=-0.1)

    # Env fallback when YAML mtp_lr is None.
    monkeypatch.setenv("AREAL_MTP_LR", "7.5e-6")
    assert resolve_mtp_absolute_lr(None) == 7.5e-6
    assert resolve_mtp_absolute_lr(5.0e-6) == 5.0e-6

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = nn.Linear(4, 4, bias=False)
            self.mtp = nn.Module()
            self.mtp.fc = nn.Linear(4, 4, bias=False)
            self.mtp.norm = nn.LayerNorm(4)

    model = TinyModel()

    # 2. build_mtp_optimizer_kwargs: scale_lr_cond works even when policy_lr == 0.0!
    def fake_get_opt_classic(config, model_chunks, scale_lr_cond=None, lr_mult=1.0):
        return None

    kw = build_mtp_optimizer_kwargs(
        fake_get_opt_classic,
        SimpleNamespace(lr=0.0),
        [model],
        mtp_lr=5.0e-6,
    )
    assert "scale_lr_cond" in kw and kw["lr_mult"] != 1.0
    assert kw["scale_lr_cond"]("mtp.fc.weight", model.mtp.fc.weight) is True
    assert kw["scale_lr_cond"]("decoder.weight", model.decoder.weight) is False

    # 3. Fail-closed when policy and MTP params are mixed in one param_group.
    mixed_opt = SimpleNamespace(
        param_groups=[{"params": [model.decoder.weight, model.mtp.fc.weight], "lr": 5e-7}],
        model_float16_groups=[[model.decoder.weight, model.mtp.fc.weight]],
        shard_fp32_from_float16_groups=[[model.decoder.weight, model.mtp.fc.weight]],
    )
    with pytest.raises(RuntimeError, match="mixed in the same optimizer param_group"):
        mark_and_validate_mtp_param_groups(mixed_opt, [model])

    # 4. Clean separation: policy lr decays to 0 while MTP stays at exact 5e-6;
    #    wd_mult=0.0 (LayerNorm) keeps weight_decay=0.0 while wd_mult=1.0 gets mtp_wd;
    #    and displacement rescaler is disabled even if T41_MTP_LR_MULT=10 is set!
    pol_p = model.decoder.weight
    mtp_w = model.mtp.fc.weight
    mtp_ln = model.mtp.norm.weight
    pol_p.grad = torch.full_like(pol_p, 0.8 / 4.0)
    mtp_w.grad = torch.full_like(mtp_w, 12.0 / 4.0)
    mtp_ln.grad = torch.zeros_like(mtp_ln)

    step_calls = []

    class FakeSubOpt:
        def __init__(self):
            self.model_float16_groups = [[pol_p], [mtp_w], [mtp_ln]]
            self.shard_fp32_from_float16_groups = [[pol_p], [mtp_w], [mtp_ln]]
            self.param_groups = [
                {"params": [pol_p], "lr": 5e-7, "wd_mult": 1.0, "weight_decay": 0.01},
                {"params": [mtp_w], "lr": 5e-7, "wd_mult": 1.0, "weight_decay": 0.01, "lr_mult": 10.0},
                {"params": [mtp_ln], "lr": 5e-7, "wd_mult": 0.0, "weight_decay": 0.0, "lr_mult": 10.0},
            ]

        def step_with_ready_grads(self):
            step_calls.append("step")
            with torch.no_grad():
                mtp_w.add_(0.01)
            return True

    class FakeChainedOpt:
        def __init__(self, sub):
            self.chained_optimizers = [sub]
            self.param_groups = sub.param_groups

        def clip_grad_norm(self, clip_grad):
            raise AssertionError("Should be patched")

        def step(self):
            gn = self.clip_grad_norm(1.0)
            ok = self.chained_optimizers[0].step_with_ready_grads()
            return ok, gn, 0

    sub = FakeSubOpt()
    chained = FakeChainedOpt(sub)
    # Deliberately pass lr_mult=10.0 alongside mtp_lr=5e-6 to verify NO double-scaling!
    cfg_both = MtpOptPatchConfig(grad_clip_mode="grouped", lr_mult=10.0)
    assert (
        install_mtp_optimizer_patches(
            chained, [model], cfg=cfg_both, mtp_lr=5.0e-6, mtp_weight_decay=0.02
        )
        is True
    )
    assert sub.param_groups[0]["is_mtp"] is False
    assert sub.param_groups[1]["is_mtp"] is True
    assert sub.param_groups[2]["is_mtp"] is True
    assert sub.param_groups[0]["lr"] == 5e-7
    assert sub.param_groups[1]["lr"] == 5.0e-6
    assert sub.param_groups[1]["weight_decay"] == 0.02
    assert sub.param_groups[2]["lr"] == 5.0e-6
    assert sub.param_groups[2]["weight_decay"] == 0.0

    # Simulate policy scheduler decaying ALL groups to 0.0, then re-enforcing mtp_lr.
    for g in chained.param_groups:
        g["lr"] = 0.0
    updated = apply_mtp_absolute_lr(chained, 5.0e-6, 0.02)
    assert updated == 2
    assert sub.param_groups[0]["lr"] == 0.0
    assert sub.param_groups[1]["lr"] == 5.0e-6
    assert sub.param_groups[2]["lr"] == 5.0e-6

    # Verify grouped clip still works AND displacement rescaler did NOT multiply +0.01 by 10!
    before = mtp_w.detach().clone()
    ok, gn, _ = chained.step()
    assert ok is True
    assert abs(gn - 0.8) < 1e-4
    torch.testing.assert_close(mtp_w.detach() - before, torch.full_like(mtp_w, 0.01))
