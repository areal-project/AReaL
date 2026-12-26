# SPDX-License-Identifier: Apache-2.0
"""Exercise the packed loss through the Megatron forward-step callback."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("megatron.core")

from areal.utils.data import MicroBatchList, align_mb_list_sequences


def _pack():
    ids = torch.tensor([2, 4, 7, 0, 1, 3, 6, 7, 4, 2, 0, 7])
    valid = torch.tensor([0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0], dtype=torch.bool)
    mb = dict(
        input_ids=ids,
        loss_mask=valid,
        cu_seqlens=torch.tensor([0, 3, 8, 12], dtype=torch.int32),
        max_seqlen=5,
    )
    batches = MicroBatchList(data={}, mb_spec=None, mbs=[mb], group_lens=[len(ids)])
    align_mb_list_sequences(batches, seq_align_to=4, pack_align_to=16)
    batches.padded_mbs[0]["sft_pack_indices"] = [0, 1, 2]
    return batches


@pytest.mark.parametrize("supervised", [False, True])
@pytest.mark.parametrize("entropy_grad", [False, True])
@pytest.mark.parametrize("ling", [True, False])
@pytest.mark.parametrize("prepacked", [False, True])
def test_packed_sft_scalar_unpad_preserves_loss_and_vocab_stats(
    monkeypatch, supervised, entropy_grad, ling, prepacked
):
    pytest.importorskip("mbridge")
    from areal.api.cli_args import MegatronEngineConfig
    from areal.dataset import packed_sft
    from areal.engine import megatron_engine as mod
    from areal.models.mcore.ling_sft import LingPackedSFT
    from areal.models.mcore.packed_sft import PackedSFTAdapter

    batches = _pack()
    item = next(iter(batches))
    padded = item.padded_mb
    if not prepacked:
        del padded["sft_pack_indices"]
        padded["mm_token_type_ids"] = torch.zeros_like(padded["input_ids"])
    monkeypatch.setenv("AREAL_LING_PACKED_ROPE", "1")
    inputs = item.orig_mb
    mask = inputs["loss_mask"]
    positions = torch.tensor([0, 1, 2, 4, 5, 6, 7, 8, 12, 13, 14, 15])
    logits = torch.randn(
        16, 8, requires_grad=True, generator=torch.Generator().manual_seed(21)
    )
    engine = mod.MegatronEngine.__new__(mod.MegatronEngine)
    engine._ensure_ready = lambda: None
    engine._r3_enabled = False
    engine._r3_pending_routed_experts = engine._r3_pending_valid = None
    engine._pack_reader = packed_sft.PackedSFTReader((), alignment=4)
    engine._packed_sft_adapter = LingPackedSFT() if ling else PackedSFTAdapter()
    engine.tf_config = SimpleNamespace(num_moe_experts=8)
    engine.config = SimpleNamespace(
        is_critic=False,
        temperature=1.0,
        logprobs_chunk_size=16,
        megatron=MegatronEngineConfig(entropy_requires_grad=entropy_grad),
    )
    engine.mcore_config = engine._packed_sft_adapter.configure(
        SimpleNamespace(supervised_lm_head=supervised, expert_placement_csv=None),
        engine.config,
        engine.tf_config,
        SimpleNamespace(tensor_parallel_size=1),
    )
    engine.process_group_initialized = True
    engine._cpu_group = object()
    engine.is_vision_model = True
    engine.enable_tree_training = False
    engine.device = "cpu"
    engine.dtype = torch.bfloat16
    engine.model = [object()]
    engine.bridge_cls = "mbridge"
    engine.hf_config = SimpleNamespace(
        model_type="bailing_moe_v3_vl" if ling else "example"
    )
    engine.use_padded_seq = False
    engine.use_model_packed_seq = True
    engine.sequence_packing_mode = mod.SequencePackingMode.MODEL_THD
    monkeypatch.setattr(mod, "validate_transport_padding", lambda *a, **k: None)
    monkeypatch.setattr(mod.mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mod.mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(mod.mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mod.mpu, "is_pipeline_last_stage", lambda **kw: True)
    monkeypatch.setattr(mod.mpu, "is_pipeline_first_stage", lambda **kw: False)

    def load_vision(*a, **kw):
        assert prepacked
        return {}

    monkeypatch.setattr(packed_sft, "load_pack_vision", load_vision)
    monkeypatch.setattr(mod.mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mod.mpu, "get_tensor_and_context_parallel_rank", lambda: 0)

    def model(**kw):
        if ling:
            assert kw["input_ids"].ndim == 1 and kw["flat_packed_positions"]
            assert "mm_token_type_ids" not in kw
        if not supervised:
            assert "output_processor" not in kw
            return logits.unsqueeze(0)
        return kw["output_processor"](
            hidden_states=logits.unsqueeze(1),
            output_layer=lambda hidden, **kw: (hidden, None),
            output_weight=None,
            runtime_gather_output=None,
            scale_logits=lambda x: x,
            context=kw["output_processor_context"],
        )

    engine.model = [model]

    def schedule(**kwargs):
        output, callback = kwargs["forward_step_func"](
            kwargs["data_iterator"], kwargs["model"]
        )
        assert output.shape == (int(mask.sum()) if supervised else len(logits), 8)
        loss, _ = callback(output)
        loss.backward()

    monkeypatch.setattr(mod, "get_forward_backward_func", lambda: schedule)
    if ling and supervised and not entropy_grad:
        # Evaluation must not run through another worker's patched FLA globals.
        from areal.models.mcore.ling_fla_compat import use_kernels

        target = SimpleNamespace(kernel="native")
        with use_kernels([(target, "kernel", "patched")]):
            with pytest.raises(RuntimeError, match="Concurrent"):
                engine.forward_backward_batch(
                    batches, lambda *_: None, forward_only=True
                )
        assert target.kernel == "native"
    monkeypatch.setattr(
        mod, "unpad_logits", lambda *args, **kwargs: pytest.fail("per-row unpad")
    )
    reference = logits.detach().clone().requires_grad_()
    real = reference[positions]
    lp = real.log_softmax(-1)
    expected = -lp[mask, inputs["input_ids"].roll(-1)[mask]].mean()
    if entropy_grad:
        expected = expected - (lp.exp() * lp).sum(-1)[mask].mean()
    expected.backward()

    def loss_fn(logp, entropy, batch, **stats):
        assert logp.shape == mask.shape and not any(k.startswith("_cp_") for k in batch)
        assert "_projection_plan" not in batch
        assert batch.get("vocab_stats_supervised_only", False) == supervised
        assert not any(metric.requires_grad for metric in stats.values())
        if not supervised:
            expected_lp = lp.gather(1, inputs["input_ids"].roll(-1)[:, None]).squeeze(1)
            torch.testing.assert_close(logp, expected_lp)
        keep = mask if supervised else torch.ones_like(mask)
        torch.testing.assert_close(entropy[keep], -(lp.exp() * lp).sum(-1)[keep])
        for name, tensor in zip(
            ("min", "max", "mean", "norm"),
            (real.amin(-1), real.amax(-1), real.mean(-1), real.norm(dim=-1)),
            strict=True,
        ):
            torch.testing.assert_close(
                stats[f"vocab_{name}_logits"][keep], tensor[keep]
            )
        loss = -logp[mask].mean()
        if entropy_grad:
            assert entropy.requires_grad
            loss = loss + entropy[mask].mean()
        torch.testing.assert_close(loss, expected)
        return loss

    engine.forward_backward_batch(
        batches,
        lambda out, inp: engine._compute_logprobs_and_loss(
            out, inp, loss_fn, lambda b: b["loss_mask"].sum(), mask.sum()
        ),
    )
    if prepacked:
        assert padded["sft_pack_indices"] == [0, 1, 2]
    else:
        assert "mm_token_type_ids" in padded
    torch.testing.assert_close(logits.grad, reference.grad, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("pad_to_maximum", [False, True])
def test_ordinary_sft_plans_aligned_rows_and_keeps_boundaries(
    monkeypatch, pad_to_maximum
):
    pytest.importorskip("mbridge")
    from areal.api import MegatronParallelStrategy
    from areal.api.cli_args import MicroBatchSpec, TrainEngineConfig
    from areal.engine import megatron_engine as mod
    from areal.models.mcore.ling_sft import LingPackedSFT
    from areal.models.mcore.packed_sft_head import plan_dense_rows
    from areal.trainer.sft.lm_engine import _align_loss_mask
    from areal.utils.data import collate_samples_to_list, concat_batch

    monkeypatch.setenv("AREAL_LING_PACKED_ROPE", "1")
    monkeypatch.setattr(mod.mpu, "get_data_parallel_group", lambda: None)
    monkeypatch.setattr(mod.mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mod.mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(mod.mpu, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(mod.mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mod.mpu, "get_tensor_and_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(mod.mpu, "is_pipeline_last_stage", lambda: True)
    engine = mod.MegatronEngine(
        TrainEngineConfig(
            path="example",
            mb_spec=MicroBatchSpec(max_tokens_per_mb=4352),
            pad_to_maximum=pad_to_maximum,
        )
    )
    engine.logger = Mock()
    engine.parallel_strategy = MegatronParallelStrategy(tensor_parallel_size=2)
    engine.is_vision_model = True
    engine.sequence_packing_mode = mod.SequencePackingMode.MODEL_THD
    engine.tf_config = SimpleNamespace(sequence_parallel=True)
    engine.enable_fp8 = True
    engine.fp8_config = SimpleNamespace(
        recipe="blockwise", only_routed_experts_fp8=False
    )
    adapter = engine._packed_sft_adapter = LingPackedSFT()
    adapter.supervised_only = True
    # The longest row has an active first token. Neither row may wrap around.
    rows = [
        dict(
            input_ids=torch.arange(n),
            loss_mask=[1] + [0] * (n - 2) + [1],
            multi_modal_input=[],
            mm_token_type_ids=torch.zeros(n, dtype=torch.long),
        )
        for n in (2015, 2031)
    ]
    data, _ = concat_batch(collate_samples_to_list(rows))
    _align_loss_mask(data)
    assert data["input_token_loss_mask"][:, 0].all()
    assert data["loss_mask"].sum() == 2
    batches = engine._prepare_mb_list(data, allow_transport_padding=True)
    # 4046 real tokens, 4064 mandatory, 4096 preferred (less than 2% extra).
    assert batches.padded_to_lengths == [4352 if pad_to_maximum else 4096]
    item = next(iter(batches))
    orig = item.orig_mb
    assert not orig["loss_mask"][orig["cu_seqlens"][1:] - 1].any()
    dense = plan_dense_rows(item, cp=1, rank=0)
    assert torch.equal(item.padded_mb["input_ids"][dense.indices], orig["input_ids"])

    def plan(training=True):
        return adapter.plan_forward(
            item._replace(padded_mb=dict(item.padded_mb)),
            training=training,
            gather_cp_output=False,
        )

    forward = plan()
    assert forward.flat_input_ids
    assert forward.model_kwargs["pack_nonpad_token_count"] == 4046
    expected = torch.ones_like(item.padded_mb["input_ids"], dtype=torch.bool)
    expected[dense.indices] = False
    assert torch.equal(forward.model_kwargs["padding_mask"][0], expected.chunk(2)[0])
    assert sorted(forward.projection_plan.labels.tolist()) == [2014, 2030]
    assert plan(training=False).projection_plan is None
    orig["loss_mask"].zero_()
    item.padded_mb["loss_mask"].zero_()
    assert plan().projection_plan is None


def test_supervised_stats_exclude_unprojected_positions(monkeypatch):
    from areal.trainer.sft import lm_engine
    from areal.utils.stats_tracker import DistributedStatsTracker

    tracker = DistributedStatsTracker()
    monkeypatch.setattr(lm_engine, "stats_tracker", tracker)
    batch = dict(next(iter(_pack())).orig_mb, vocab_stats_supervised_only=True)
    v = batch["loss_mask"].float() * 7
    lm_engine.compute_packed_sft_loss(-v, v, batch, v, v, v, v)
    metrics = tracker.export()
    assert "vocab_min_logits/min" not in metrics
    assert metrics["supervised_vocab_min_logits/min"] == 7
    assert metrics["supervised_vocab_mean_logits/avg"] == 7
    assert metrics["n_tokens"] == 12 and metrics["n_valid_tokens"] == 5


@pytest.mark.parametrize(("tp", "cp"), [(8, 1), (4, 2), (2, 4), (1, 8), (3, 2)])
def test_head_plan_routes_labels_across_padding_and_cp(tp, cp):
    from areal.models.mcore.ling_sft_head import plan_supervised_rows
    from areal.utils.data import tensor_container_to

    batches = _pack()
    align_mb_list_sequences(batches, seq_align_to=2 * tp * cp)
    item = next(iter(batches))
    batch = item.padded_mb
    ids = batch["input_ids"]
    idx = torch.arange(ids.numel())
    chunks = [
        row.chunk(2 * cp) for row in idx.split(batch["cu_seqlens"].diff().tolist())
    ]
    layout = torch.cat(
        [part for c in range(cp) for row in chunks for part in (row[c], row[-1 - c])]
    )
    plans = [
        tensor_container_to(plan_supervised_rows(item, tp=tp, cp=cp, rank=r), "cpu")
        for r in range(tp * cp)
    ]
    parts = [
        indices[plan.local_indices].split(plan.send_counts)
        for indices, plan in zip(layout.chunk(tp * cp), plans, strict=True)
    ]
    selected = []
    for r, plan in enumerate(plans):
        assert plan.recv_counts == [q.send_counts[r] for q in plans]
        selected.extend([q[r] for q in parts])
    selected = torch.cat(selected)
    assert torch.equal(selected.sort().values, batch["loss_mask"].nonzero().flatten())
    labels = torch.cat([plan.labels for plan in plans[::tp]])[: len(selected)]
    assert torch.equal(labels, ids[selected + 1])
    assert torch.equal(labels, item.orig_mb["input_ids"][plans[0].original_indices + 1])


def _check_distributed_head(rank, size, url):
    from datetime import timedelta
    from unittest.mock import patch

    import torch.distributed as dist
    from torch.distributed._functional_collectives import all_gather_tensor_autograd

    from areal.models.mcore import packed_sft_head as head
    from areal.models.mcore.ling_sft import LingPackedSFT
    from areal.models.mcore.vocab_parallel_head import ChunkedLMHeadOutput
    from areal.utils.functional.vocab_parallel import _vocab_parallel_logprobs_entropy

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=size,
        init_method=url,
        timeout=timedelta(seconds=45),
    )
    try:
        for tp in (2**i for i in range(size.bit_length())):
            cp = size // tp
            for c in range(cp):
                group = dist.new_group(list(range(c * tp, (c + 1) * tp)))
                if c == rank // tp:
                    tp_group = group
            for t in range(tp):
                group = dist.new_group(list(range(t, size, tp)))
                if t == rank % tp:
                    cp_group = group
            with patch.multiple(
                head.mpu,
                get_tensor_model_parallel_group=lambda: tp_group,
                get_context_parallel_group=lambda: cp_group,
                get_tensor_and_context_parallel_group=lambda: dist.group.WORLD,
                get_tensor_model_parallel_world_size=lambda: tp,
                get_context_parallel_world_size=lambda: cp,
            ):
                for single in (False, True):
                    batches = _pack()
                    if single:
                        batches.mbs[0]["loss_mask"].zero_()
                        batches.mbs[0]["loss_mask"][10] = True
                    align_mb_list_sequences(batches, seq_align_to=2 * size)
                    item = next(iter(batches))
                    plan = head.plan_supervised_rows(item, tp=tp, cp=cp, rank=rank)
                    cu = item.padded_mb["cu_seqlens"]
                    orig = item.orig_mb
                    pos = torch.arange(int(cu[-1]))
                    chunks = [
                        row.chunk(2 * cp) for row in pos.split(cu.diff().tolist())
                    ]
                    local = torch.cat(
                        [
                            part
                            for row in chunks
                            for part in (row[rank // tp], row[-1 - rank // tp])
                        ]
                    ).chunk(tp)[rank % tp]
                    real = torch.cat(
                        [
                            row[:n]
                            for row, n in zip(
                                pos.split(cu.diff().tolist()),
                                orig["cu_seqlens"].diff(),
                                strict=True,
                            )
                        ]
                    )
                    dense = head.plan_dense_rows(item, cp=cp, rank=rank // tp)
                    cp_rows = torch.cat(
                        [
                            part
                            for row in chunks
                            for part in (row[rank // tp], row[-1 - rank // tp])
                        ]
                    )
                    vals = cp_rows.float().requires_grad_()
                    result = head.restore_dense_rows(
                        dense,
                        vals,
                        dense.labels.float() + vals - vals.detach(),
                        vals.square(),
                    )
                    torch.testing.assert_close(result[0], real.float())
                    torch.testing.assert_close(
                        result[1], orig["input_ids"].roll(-1).float()
                    )
                    torch.testing.assert_close(result[2], real.float().square())
                    ((result[0] + result[1]).sum() / cp).backward()
                    torch.testing.assert_close(
                        vals.grad, 2 * torch.isin(cp_rows, real).float()
                    )
                    gen = torch.Generator().manual_seed(543)
                    x = torch.randn(len(pos), 1, 4, generator=gen, requires_grad=True)
                    w = torch.randn(16, 4, generator=gen, requires_grad=True)
                    xx = x.detach()[local].requires_grad_()
                    ww = w.detach().chunk(tp)[rank % tp].contiguous().requires_grad_()

                    def project(h, weight, runtime_gather_output):
                        h = all_gather_tensor_autograd(h, 0, tp_group) if tp > 1 else h
                        return torch.nn.functional.linear(h, weight), None

                    logits = head.project_supervised_rows(
                        hidden_states=xx,
                        output_layer=project,
                        output_weight=ww,
                        scale_logits=lambda x: x,
                        runtime_gather_output=None,
                        context=plan,
                    )[0]
                    lp, ent = _vocab_parallel_logprobs_entropy(
                        logits, plan.labels, tp_group
                    )
                    v = logits.detach()
                    out = head.restore_supervised_rows(
                        plan, lp, ent, v.amin(1), v.amax(1), v.mean(1), v.norm(dim=-1)
                    )
                    ref = torch.nn.functional.linear(x[real, 0], w)
                    ref_lp = ref.log_softmax(-1)
                    targets = orig["input_ids"].roll(-1)
                    m = orig["loss_mask"]
                    expected = [
                        ref_lp.gather(1, targets[:, None])[:, 0],
                        -(ref_lp.exp() * ref_lp).sum(-1),
                        ref.amin(1),
                        ref.amax(1),
                        ref.mean(1),
                        ref.norm(dim=-1),
                    ]
                    # Both dense evaluation and padded training should give
                    # the same full-vocabulary metrics as supervised projection.
                    shard = ref.detach().chunk(tp, dim=-1)[rank % tp]
                    scores = ChunkedLMHeadOutput(
                        *expected[:2],
                        shard.amin(1),
                        shard.amax(1),
                        shard.mean(1),
                        shard.norm(dim=-1),
                    )
                    evaluated = LingPackedSFT.restore_output(scores, None)
                    torch.testing.assert_close(
                        evaluated, tuple(expected), atol=2e-6, rtol=1e-5
                    )
                    shard = torch.nn.functional.linear(
                        x.detach()[cp_rows, 0], ww.detach()
                    )
                    padded = ChunkedLMHeadOutput(
                        vals,
                        vals,
                        shard.amin(1),
                        shard.amax(1),
                        shard.mean(1),
                        shard.norm(dim=-1),
                    )
                    dense_output = LingPackedSFT.restore_output(padded, dense)
                    torch.testing.assert_close(
                        dense_output[2:], tuple(expected[2:]), atol=2e-6, rtol=1e-5
                    )
                    assert not any(
                        v.requires_grad for v in (*out[2:], *dense_output[2:])
                    )
                    for got, want in zip(out, expected, strict=True):
                        torch.testing.assert_close(
                            got[m], want[m], atol=2e-6, rtol=1e-5
                        )
                        assert not got[~m].any()
                    # Match AReaL's replicated-loss scaling and MCore CP sum.
                    ((out[1][m] - out[0][m]).mean() / cp).backward()
                    ((expected[1][m] - expected[0][m]).mean()).backward()
                    dist.all_reduce(ww.grad, group=cp_group)
                    torch.testing.assert_close(
                        ww.grad, w.grad.chunk(tp)[rank % tp], rtol=1e-5, atol=2e-6
                    )
                    torch.testing.assert_close(
                        xx.grad, x.grad[local], rtol=1e-5, atol=2e-6
                    )
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
def test_supervised_rows_with_empty_senders_and_receivers(tmp_path):
    if not torch.distributed.is_gloo_available():
        pytest.skip("Requires Gloo")
    torch.multiprocessing.start_processes(
        _check_distributed_head,
        args=(4, (tmp_path / "rows").as_uri()),
        nprocs=4,
        join=True,
        start_method="fork",
    )


def test_aligned_dense_rows_need_no_unpadding():
    from areal.models.mcore.ling_sft_head import plan_dense_rows, restore_dense_rows

    batches = _pack()
    align_mb_list_sequences(batches, seq_align_to=1)
    item = next(iter(batches))
    plan = plan_dense_rows(item, cp=1, rank=0)
    assert plan.indices is None
    assert torch.equal(plan.labels, item.orig_mb["input_ids"].roll(-1))
    x = torch.randn(12)
    assert restore_dense_rows(plan, x, x)[0] is x
