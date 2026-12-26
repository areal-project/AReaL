# SPDX-License-Identifier: Apache-2.0
"""Compare packed Ling router gradients to one unpadded token stream."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

pytest.importorskip("megatron.core")
from megatron.core import recompute
from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.moe import moe_logging
from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer

from areal.engine.megatron_utils import packed_context_parallel as packing
from areal.models.mcore import ling_moe
from areal.utils.data import MicroBatchList, align_mb_list_sequences


@pytest.fixture(autouse=True)
def isolate_aux_state(monkeypatch):
    monkeypatch.setattr(MoEAuxLossAutoScaler, "main_loss_backward_scale", None)
    monkeypatch.setattr(moe_logging, "_MOE_METRICS_TRACKER", None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))


def _router(shards, per_token=False):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        num_moe_experts=8,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_z_loss_coeff=2e-3,
        moe_router_load_balancing_type="none",
        moe_router_topk=2,
        add_bias_linear=False,
        moe_router_dtype="fp32",
        use_cpu_initialization=True,
        calculate_per_token_loss=per_token,
    )
    group = SimpleNamespace(size=lambda: shards, rank=lambda: 0)
    groups = SimpleNamespace(tp=group, cp=group, tp_cp=group, tp_dp_cp=group)
    router = ling_moe.LingTopKRouter(config=config, pg_collection=groups)
    router.set_layer_number(1)
    return router


def _pack(lengths, alignment, block):
    # Token id 0 and masked prompt positions are real tokens.
    ids = torch.arange(sum(lengths)) % 13
    mb = dict(
        input_ids=ids,
        loss_mask=ids > 5,
        cu_seqlens=torch.tensor([0, *lengths]).cumsum(0, dtype=torch.int32),
        max_seqlen=max(lengths),
    )
    batches = MicroBatchList(data={}, mb_spec=None, mbs=[mb], group_lens=[ids.numel()])
    align_mb_list_sequences(batches, seq_align_to=alignment, pack_align_to=block)
    return next(iter(batches))


def _run_layer(monkeypatch, router, params, mask, scores):
    # Exercise the production layer scope and MCore routing, omitting attention
    # and expert GEMMs. Fail if the ordinary path adds a per-layer collective.
    def mlp(self, hidden, inference_context, padding_mask, packed_seq_params):
        return router.routing(hidden, padding_mask.transpose(0, 1))

    monkeypatch.setattr(TransformerLayer, "_forward_mlp", mlp)
    layer = ling_moe.LingMoETransformerLayer.__new__(ling_moe.LingMoETransformerLayer)
    return layer._forward_mlp(scores, padding_mask=mask, packed_seq_params=params)


@pytest.mark.parametrize(
    ("tp", "cp", "lengths", "block"),
    [
        (1, 1, [5, 9], 32),
        (8, 1, [2276], 1024),
        (2, 4, [53, 97, 41], 256),
        (1, 4, [33, 19], 128),
    ],
)
@pytest.mark.parametrize("per_token", [False, True])
def test_sharded_router_matches_unpadded_reference(
    monkeypatch, tp, cp, lengths, block, per_token
):
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda *a, **kw: pytest.fail("unexpected sync")
    )
    monkeypatch.setattr(ling_moe.mpu, "get_context_parallel_world_size", lambda: cp)
    monkeypatch.setattr(
        ling_moe.mpu, "get_tensor_model_parallel_world_size", lambda: tp
    )
    monkeypatch.setattr(packing.mpu, "is_pipeline_last_stage", lambda **kw: False)
    from megatron.core.models.gpt.gpt_model import GPTModel

    from areal.models.mcore.ling_sft import LingPackedSFT
    from areal.models.mcore.ling_vl_bridge import LingVLGPTModel

    # Exercise the entire adapter → THD wrapper → Ling forward path. Replace
    # only the remaining GPT layers so we can inspect the real replay metadata.
    monkeypatch.setenv("AREAL_LING_PACKED_ROPE", "1")
    adapter = LingPackedSFT()
    model = LingVLGPTModel.__new__(LingVLGPTModel)
    torch.nn.Module.__init__(model)
    model.pre_process = False
    model._vl_config = SimpleNamespace(
        image_token_id=19,
        video_token_id=20,
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )
    monkeypatch.setattr(
        GPTModel,
        "forward",
        lambda self, ids, positions, mask, **kw: (
            kw["packed_seq_params"],
            kw["padding_mask"],
        ),
    )
    router = _router(tp * cp, per_token)
    item = _pack(lengths, 16, block)
    batch = item.padded_mb
    # A separate index stream with -1 for padding provides the reference.
    indices = torch.full_like(batch["input_ids"], -1)
    for i, n in enumerate(lengths):
        start = batch["cu_seqlens"][i]
        indices[start : start + n] = torch.arange(n) + sum(lengths[:i])
    refs = torch.randn(sum(lengths), 8, requires_grad=True)
    expected_loss = refs.logsumexp(-1).square().sum() * router.config.moe_z_loss_coeff
    if not per_token:
        expected_loss = expected_loss / len(refs)
    expected_grad = torch.autograd.grad(expected_loss, refs)[0]
    valid_counts = []
    for c in range(cp):
        monkeypatch.setattr(ling_moe.mpu, "get_context_parallel_rank", lambda c=c: c)
        chunks = [
            row.chunk(2 * cp)
            for row in indices.split(batch["cu_seqlens"].diff().tolist())
        ]
        local = torch.cat([part for row in chunks for part in (row[c], row[-1 - c])])
        for t, idx in enumerate(local.chunk(tp)):
            monkeypatch.setattr(
                ling_moe.mpu, "get_tensor_model_parallel_rank", lambda t=t: t
            )
            ling_moe.prepare_ling_padding(item, sequence_parallel=tp > 1)

            params, mask = packing.packed_context_parallel_forward(
                model,
                batch,
                forward_plan=adapter.plan_forward(
                    item, training=True, gather_cp_output=False
                ),
                is_vision_model=True,
                use_model_packed_seq=True,
            )
            assert params.pack_nonpad_token_count == sum(lengths)
            torch.testing.assert_close(mask[0], idx < 0)
            valid = idx >= 0
            valid_counts.append(int(valid.sum()))
            scores = refs.detach()[idx].clone()
            scores[~valid] = 10.0
            scores = scores.unsqueeze(1).requires_grad_()
            probs, routes = _run_layer(monkeypatch, router, params, mask, scores)
            # Ignore the main loss to isolate the auxiliary gradient.
            (probs.sum() * 0).backward()
            torch.testing.assert_close(
                scores.grad[valid, 0], expected_grad[idx[valid]], rtol=2e-5, atol=1e-10
            )
            assert not scores.grad[~valid].any()
            assert (routes.sum(1) == 2).all()
    assert sum(valid_counts) == sum(lengths)
    if tp == 8:
        assert valid_counts == [384] * 5 + [356, 0, 0]
    assert router.local_tokens_per_expert.sum() == 2 * len(refs)
    metrics = moe_logging.get_moe_metrics_tracker().metrics
    torch.testing.assert_close(
        metrics["z_loss"].values[0] / (tp * cp), refs.logsumexp(-1).square().mean()
    )


def test_router_spec_and_unmasked_path():
    spec = ModuleSpec(
        module=TransformerLayer,
        submodules=SimpleNamespace(
            mlp=get_moe_module_spec(use_te=False, num_experts=8, moe_grouped_gemm=False)
        ),
    )
    ling_moe.configure_ling_moe(spec)
    assert spec.module is ling_moe.LingMoETransformerLayer
    assert spec.submodules.mlp.keywords["submodules"].router is ling_moe.LingTopKRouter
    dense = ModuleSpec(
        module=TransformerLayer, submodules=SimpleNamespace(mlp=object())
    )
    ling_moe.configure_ling_moe(dense)
    assert dense.module is TransformerLayer
    item = _pack([16, 32], 16, 16)
    ling_moe.prepare_ling_padding(item, sequence_parallel=False)
    assert "router_padding_mask" not in item.padded_mb
    router = _router(2)
    scores = torch.randn(5, 8, requires_grad=True)
    output = router.apply_z_loss(scores)
    reference = TopKRouter.apply_z_loss(router, scores)
    for y in (output, reference):
        torch.testing.assert_close(y, scores)
    torch.testing.assert_close(
        torch.autograd.grad(output.sum(), scores),
        torch.autograd.grad(reference.sum(), scores),
    )


def test_full_recompute_keeps_each_pack_denominator(monkeypatch):
    router = _router(2)
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda *a, **kw: pytest.fail("unexpected sync")
    )
    layer = ling_moe.LingMoETransformerLayer.__new__(ling_moe.LingMoETransformerLayer)
    torch.nn.Module.__init__(layer)
    layer.layer_number = 1
    layer.config = router.config
    monkeypatch.setattr(
        layer, "_forward_attention", lambda **kw: (kw["hidden_states"], None)
    )

    def mlp(self, hidden, inference_context, padding_mask, packed_seq_params):
        return router.apply_z_loss(hidden, padding_mask.flatten())

    monkeypatch.setattr(TransformerLayer, "_forward_mlp", mlp)
    monkeypatch.setattr(
        recompute.tensor_parallel,
        "checkpoint",
        lambda fn, distribute, *args: checkpoint(fn, *args, use_reentrant=True),
    )
    block = SimpleNamespace(
        layers=[layer],
        num_layers_per_pipeline_rank=1,
        config=SimpleNamespace(
            fp8=None,
            fp4=None,
            recompute_method="uniform",
            recompute_num_layers=1,
            distribute_saved_activations=False,
        ),
    )
    pending = []
    for n, scale in ((13, 1.0), (10, 4 / 3)):
        x = torch.randn(8, 8, requires_grad=True)
        mask = torch.arange(8) >= n - 8
        params = PackedSeqParams()
        params.pack_nonpad_token_count = n
        params.pack_z_loss_scale = scale
        out = recompute.checkpointed_forward(
            block,
            x,
            None,
            None,
            None,
            None,
            None,
            params,
            False,
            padding_mask=mask.unsqueeze(0),
        )
        pending.append((x, mask, n, scale, out))
    for x, mask, n, scale, out in reversed(pending):
        (out.sum() * 0).backward()
        target = (
            x[~mask].logsumexp(-1).square().sum()
            * router.config.moe_z_loss_coeff
            * scale
            / n
        )
        torch.testing.assert_close(x.grad, torch.autograd.grad(target, x)[0])
        assert ling_moe._PACK_NONPAD_TOKENS.get() is None
        assert ling_moe._PACK_Z_LOSS_SCALE.get() == 1.0


def test_selective_moe_replay_and_disabled_loss(monkeypatch):
    router = _router(2)
    x = torch.randn(6, 8, requires_grad=True)
    mask = torch.arange(6) >= 2
    calls = []

    def reduce(count, group):
        assert group is router.tp_cp_group
        calls.append(True)
        count.add_(6)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    z = router.apply_z_loss(x, mask)
    (z.sum() * 0).backward()
    assert len(calls) == 1
    expected = x[:2].logsumexp(-1).square().sum() * router.config.moe_z_loss_coeff / 8
    torch.testing.assert_close(x.grad, torch.autograd.grad(expected, x)[0])
    with torch.no_grad():
        assert router.apply_z_loss(x, mask) is x
    router.eval()
    assert router.apply_z_loss(x, mask) is x
    router.train()
    for coeff in (0.0, None):
        router.config.moe_z_loss_coeff = coeff
        assert router.apply_z_loss(x, mask) is x
    assert len(calls) == 1


def test_placed_router_preserves_logical_metrics_and_gradients():
    spec = ModuleSpec(
        module=TransformerLayer,
        submodules=SimpleNamespace(
            mlp=get_moe_module_spec(use_te=False, num_experts=8)
        ),
    )
    for _ in range(2):
        ling_moe.configure_ling_moe(spec, placed=True)
    cls = spec.submodules.mlp.func
    assert cls is ling_moe.PlacedLingMoELayer
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.router = _router(1)
    layer.config = layer.router.config
    layer.router.config.moe_router_num_groups = 4
    layer.router.config.moe_router_group_topk = 2
    order = torch.tensor([0, 6, 4, 3, 2, 1, 5, 7])
    layer.register_buffer("physical_to_logical", order, persistent=False)
    assert "physical_to_logical" not in layer.state_dict()
    x = torch.randn(25, 1, 8, requires_grad=True)
    w = torch.randn(8, 8, requires_grad=True)
    mask = torch.arange(25).view(25, 1) >= 22
    observed = []
    layer.router.register_forward_hook(
        lambda _router, _args, result: observed.append(result[1].clone())
    )
    reference, routes = layer.router(x, mask)
    counts = layer.router.local_tokens_per_expert.clone()
    placed, physical = layer.route(x, mask)
    torch.testing.assert_close(placed, reference[:, order])
    torch.testing.assert_close(physical, routes[:, order])
    torch.testing.assert_close(observed[-1], routes)
    torch.testing.assert_close(layer.router.local_tokens_per_expert, 2 * counts)
    a = reference @ w
    b = placed @ w[order]
    torch.testing.assert_close(a, b)
    args = (x, w, layer.router.weight)
    for expected, actual in zip(
        torch.autograd.grad(a.square().sum(), args),
        torch.autograd.grad(b.square().sum(), args),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("per_token", [False, True])
def test_planned_padding_preserves_router_gradients_and_counts(monkeypatch, per_token):
    from areal.models.mcore.ling_sft import LingPackedSFT
    from areal.utils.data import TRANSPORT_DUMMY_KEY

    monkeypatch.setattr(ling_moe.mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(ling_moe.mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(ling_moe.mpu, "is_pipeline_last_stage", lambda: False)
    router = _router(1, per_token)
    adapter = LingPackedSFT()
    observed = []

    def mlp(self, hidden, inference_context, padding_mask, packed_seq_params):
        output = router.routing(hidden, padding_mask.transpose(0, 1))
        observed.append(adapter.routing_counts(output))
        return output

    monkeypatch.setattr(TransformerLayer, "_forward_mlp", mlp)
    layer = ling_moe.LingMoETransformerLayer.__new__(ling_moe.LingMoETransformerLayer)
    # One completely aligned pack on DP0 and an empty slot on DP1.
    for dummy in (False, True):
        item = _pack([1 if dummy else 16], 16, 16)
        if dummy:
            item.orig_mb[TRANSPORT_DUMMY_KEY] = True
        batches = MicroBatchList(
            data={"sft_pack_counts": (1, 2)},
            mb_spec=None,
            mbs=[item.orig_mb],
            group_lens=[item.orig_mb["input_ids"].numel()],
            padded_mbs=[item.padded_mb],
            padding_lengths=[0],
        )
        adapter.prepare_padding(batches, sequence_parallel=False)
        plan = adapter.plan_forward(item, training=True, gather_cp_output=False)
        params = SimpleNamespace(**plan.model_kwargs)
        assert params.pack_nonpad_token_count == (0 if dummy else 16)
        assert params.pack_z_loss_scale == 2
        assert params.padding_mask.eq(dummy).all()
        scores = torch.randn(16, 1, 8, requires_grad=True)
        probs, routes = layer._forward_mlp(
            scores, padding_mask=params.padding_mask, packed_seq_params=params
        )
        assert (routes.sum(1) == 2).all()
        (probs.sum() * 0).backward()
        if dummy:
            assert not scores.grad.any()
            assert not observed[-1].any()
        else:
            reference = scores.logsumexp(-1).square()
            expected_loss = (
                reference.sum() if per_token else reference.mean()
            ) * router.config.moe_z_loss_coeff
            gradient = torch.autograd.grad(expected_loss, scores)[0]
            torch.testing.assert_close(
                scores.grad if per_token else scores.grad / 2,
                gradient,
                rtol=2e-5,
                atol=1e-9,
            )
            assert observed[-1].sum() == 32
        assert ling_moe._PACK_Z_LOSS_SCALE.get() == 1.0
    assert router.local_tokens_per_expert.sum() == 32
    z = moe_logging.get_moe_metrics_tracker().metrics["z_loss"].values[0] / 2
    torch.testing.assert_close(z, reference.mean(), rtol=2e-5, atol=1e-7)
