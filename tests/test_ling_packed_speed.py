# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from areal.models.mcore import ling_fla_compat as compat
from areal.models.mcore import ling_kda_tuning as tuning
from areal.models.mcore.ling_vl_rope import packed_ling_positions


def _positions(ids, cu, images=None, videos=None):
    return packed_ling_positions(
        torch.tensor(ids),
        torch.tensor(cu, dtype=torch.int32),
        image_id=10,
        video_id=11,
        merge=2,
        images=images,
        videos=videos,
    )[:, 0]


def test_packed_text_positions_include_alignment_and_reset_per_row():
    actual = _positions([3, 5, 6, 0, 0, 2, 2], [0, 5, 7])
    torch.testing.assert_close(
        actual, torch.tensor([[0, 1, 2, 3, 4, 0, 1]]).expand(3, -1), rtol=0, atol=0
    )


def test_interleaved_image_video_and_adjacent_rows():
    # A 2x3 image, two 1x2 video frames separated by text, and an image
    # ending the row. The following row starts with another image.
    ids = [1] + [10] * 6 + [2, 11, 11, 3, 11, 11, 10, 10, 10, 10, 4]
    images = torch.tensor([[1, 4, 6], [1, 4, 2], [1, 2, 4]])
    actual = _positions(ids, [0, 15, 18], images, torch.tensor([[2, 2, 4]]))
    expected = torch.tensor(
        [
            [0, 1, 1, 1, 1, 1, 1, 4, 5, 5, 7, 8, 8, 10, 10, 0, 0, 2],
            [0, 1, 1, 1, 2, 2, 2, 4, 5, 5, 7, 8, 8, 10, 11, 0, 0, 2],
            [0, 1, 2, 3, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 0, 1, 2],
        ]
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("grids", [[[1, 2, 2]], [[1, 3, 4]], [[1, 2, 4], [1, 2, 2]]])
def test_inconsistent_grids_rejected(grids):
    with pytest.raises(RuntimeError, match="Ling"):
        _positions([10, 10], [0, 2], images=torch.tensor(grids))


def _legacy(x, T, D, NB: tl.constexpr):  # noqa: F821
    return x, T, D


def _changed(x, T, D, NB: tl.constexpr):  # noqa: F821
    return x, T, D, NB


class _Kernel:
    keys = ["D", "NB"]

    def __init__(self, fn):
        self.base_fn = fn

    def __getitem__(self, grid):
        return lambda **kw: (grid, kw)


def test_legacy_l2norm_canonicalizes_only_unused_nb_in_both_directions():
    mod = SimpleNamespace(
        l2norm_fwd_kernel=_Kernel(_legacy), l2norm_bwd_kernel=_Kernel(_legacy)
    )
    original = mod.l2norm_fwd_kernel, mod.l2norm_bwd_kernel
    updates = compat._l2norm_updates(mod)
    with compat.use_kernels(updates):
        assert not compat._l2norm_updates(mod)
        for kernel in (mod.l2norm_fwd_kernel, mod.l2norm_bwd_kernel):
            for t in (65535, 65536, 65537, 2097152):
                grid = (t + 15) // 16
                assert kernel[grid](T=t, D=128, NB=(t + 65535) // 65536) == (
                    grid,
                    dict(T=t, D=128, NB=1),
                )
    assert (mod.l2norm_fwd_kernel, mod.l2norm_bwd_kernel) == original
    with pytest.raises(RuntimeError, match="aborted"), compat.use_kernels(updates):
        assert mod.l2norm_fwd_kernel is updates[0][2]
        raise RuntimeError("aborted")
    assert (mod.l2norm_fwd_kernel, mod.l2norm_bwd_kernel) == original


def test_overlapping_fla_workers_never_restore_foreign_kernels():
    """An incompatible schedule fails before it sees another trainer's patches."""
    from concurrent.futures import ThreadPoolExecutor

    target = SimpleNamespace(kernel="original")

    def run(kernel):
        with compat.use_kernels([(target, "kernel", kernel)] if kernel else []):
            return target.kernel

    with ThreadPoolExecutor(max_workers=1) as pool:
        with compat.use_kernels([(target, "kernel", "first")]):
            for kernel in ("second", None):
                with pytest.raises(RuntimeError, match="Concurrent"):
                    pool.submit(run, kernel).result(timeout=5)
            with pytest.raises(RuntimeError, match="Concurrent"):
                compat.kernel_updates(
                    reuse=True, prune=False, device=torch.device("cpu")
                )
            assert target.kernel == "first"
        with compat.use_kernels([]):
            assert pool.submit(run, None).result(timeout=5) == "original"
            with pytest.raises(RuntimeError, match="Concurrent"):
                pool.submit(run, "second").result(timeout=5)
        assert pool.submit(run, "second").result(timeout=5) == "second"
    assert target.kernel == "original"


def test_l2norm_does_not_replace_new_or_unrecognized_kernels():
    old = _Kernel(_legacy)
    mod = SimpleNamespace(l2norm_fwd_kernel=old, l2norm_bwd_kernel=_Kernel(_changed))
    with pytest.raises(RuntimeError, match="Unrecognized"):
        compat._l2norm_updates(mod)
    assert mod.l2norm_fwd_kernel is old
    new = SimpleNamespace(keys=["D"])
    mod = SimpleNamespace(l2norm_fwd_kernel=new, l2norm_bwd_kernel=new)
    compat._l2norm_updates(mod)
    assert mod.l2norm_bwd_kernel is new


class _Heuristics:
    def __getitem__(self, grid):
        return lambda **kw: self.fn


def test_prune_preserves_full_tuner_for_other_shapes_and_dtypes():
    kernel = _Heuristics()
    configs = [
        SimpleNamespace(kwargs={"BK": bk, "BV": 128}, num_warps=2, num_stages=s)
        for bk in (32, 64)
        for s in (2, 3, 4)
    ]
    kernel.fn = SimpleNamespace(
        keys=["BT", "TRANSPOSE_STATE"], configs=configs, cache={"seen": 1}
    )
    search = compat._PackedSearch(kernel, {(32, 128, 2)})
    q = torch.empty(1, dtype=torch.bfloat16)
    kwargs = dict(
        H=8, K=128, V=128, BT=64, TRANSPOSE_STATE=False, cu_seqlens=object(), q=q, v=q
    )
    for heads in (8, 16):
        selected = search[None](**(kwargs | dict(H=heads)))
        assert len(selected.configs) == 3 and selected.cache == {}
        assert selected.keys == ["BT", "TRANSPOSE_STATE", "H"]
    for change in (
        dict(H=4),
        dict(H=32),
        dict(K=64),
        dict(V=64),
        dict(BT=32),
        dict(q=q.float()),
        dict(v=q.float()),
        dict(cu_seqlens=None),
        dict(TRANSPOSE_STATE=True),
    ):
        assert search[None](**(kwargs | change)) is kernel.fn
    assert kernel.fn.keys == ["BT", "TRANSPOSE_STATE"]
    assert len(kernel.fn.configs) == 6 and kernel.fn.cache == {"seen": 1}


def test_kda_pruning_keeps_safe_search_space_for_tp4_and_tp8(monkeypatch):
    def kernel(warps):
        result = _Heuristics()
        result.fn = SimpleNamespace(
            keys=["BT", "TRANSPOSE_STATE"],
            configs=[
                SimpleNamespace(kwargs={"BK": bk, "BV": bv}, num_warps=w, num_stages=s)
                for bk in (32, 64)
                for bv in (64, 128)
                for w in warps
                for s in (2, 3, 4)
            ],
            cache={},
        )
        return result

    module = SimpleNamespace(
        chunk_gla_fwd_kernel_o=kernel((2, 4, 8)),
        chunk_kda_bwd_kernel_wy_dqkg_fused=kernel((2, 4)),
    )
    monkeypatch.setattr(compat, "import_module", lambda _: module)
    q = torch.empty(1, dtype=torch.bfloat16)
    kw = dict(K=128, V=128, BT=64, TRANSPOSE_STATE=False, cu_seqlens=object(), q=q, v=q)
    with compat.use_kernels(compat._kda_updates()):
        for heads in (16, 8):
            fwd = module.chunk_gla_fwd_kernel_o[None](H=heads, **kw)
            bwd = module.chunk_kda_bwd_kernel_wy_dqkg_fused[None](H=heads, **kw)
            assert len(fwd.configs) == len(bwd.configs) == 6
            assert any(
                c.kwargs == {"BK": 32, "BV": 128} and c.num_warps == 2
                for c in fwd.configs
            )
            assert all(c.kwargs["BK"] != 32 or c.num_warps == 2 for c in bwd.configs)
            for tuner in (fwd, bwd):
                key = tuple((kw | dict(H=heads))[k] for k in tuner.keys)
                assert key not in tuner.cache
                tuner.cache[key] = heads
    assert len(module.chunk_gla_fwd_kernel_o.fn.configs) == 36
    assert len(module.chunk_kda_bwd_kernel_wy_dqkg_fused.fn.configs) == 24


@pytest.mark.parametrize(("tp", "cp"), [(8, 1), (4, 1), (4, 2), (2, 2)])
@pytest.mark.parametrize("replay", [False, True])
def test_kda_warmup_preserves_rng_and_uses_local_heads(tp, cp, replay):
    calls = []

    def op(**kw):
        calls.append((torch.is_grad_enabled(), kw.get("disable_recompute", False)))
        q, k, v, g, beta, a, bias = (
            kw[n] for n in ("q", "k", "v", "g", "beta", "A_log", "dt_bias")
        )
        h = 64 // (tp * cp)
        assert q.shape == k.shape == g.shape == v.shape == (1, 128, h, 16)
        assert (
            q.dtype == torch.bfloat16
            and beta.dtype == a.dtype == bias.dtype == torch.float32
        )
        assert kw["cu_seqlens"].dtype == torch.int32
        assert kw["cu_seqlens"].tolist() == [0, 48, 128]
        assert (
            kw["lower_bound"] == -5
            and kw["safe_gate"]
            and kw["use_qk_l2norm_in_kernel"]
        )
        return q + k + v + g + beta.unsqueeze(-1) + a.view(h, 1) + bias.view(
            h, 16
        ), None

    layer = SimpleNamespace(
        num_key_heads=64,
        tp_size=tp,
        cp_size=cp,
        key_head_dim=16,
        value_head_dim=16,
        use_qk_l2norm=True,
        safe_gate=True,
        lower_bound=-5,
        use_gate_in_kernel=True,
    )
    before = torch.random.get_rng_state()
    with torch.no_grad():
        tuning._warmup(op, layer, 128, torch.device("cpu"), torch.bfloat16, replay)
    assert torch.equal(before, torch.random.get_rng_state())
    assert calls == ([(False, False), (True, True)] if replay else [(True, False)])


@pytest.mark.parametrize("rank", range(4))
def test_stage_recompute_uses_actual_layer_counts_and_private_config(rank, monkeypatch):
    monkeypatch.delenv("AREAL_LING_KDA_REPLAY", raising=False)
    original = SimpleNamespace(
        recompute_method="uniform", recompute_num_layers=1, recompute_granularity="full"
    )
    n = [21, 17, 17, 17][rank]
    decoder = SimpleNamespace(config=original, layers=[None] * n)
    tuning.configure_stage_recompute(decoder, rank, 4, (0, 0, 1, 2))
    assert original.recompute_method == "uniform"
    if rank < 2:
        assert decoder.config is original
    else:
        assert decoder.config.recompute_method == "block"
        assert decoder.config.recompute_num_layers == [16, 15][rank - 2]


@pytest.mark.parametrize("keep", ["1,2", "0,-1,0,0", "0,0,0,17"])
def test_invalid_recompute_plan(keep):
    decoder = SimpleNamespace(
        config=SimpleNamespace(
            recompute_granularity="full",
            recompute_method="uniform",
            recompute_num_layers=1,
        ),
        layers=[None] * 17,
    )
    with pytest.raises(ValueError):
        tuning.configure_stage_recompute(decoder, 3, 4, keep)


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("video", [False, True])
def test_packed_layout_flag_is_opt_in(monkeypatch, fast, video):
    pytest.importorskip("megatron.core")
    from areal.engine.megatron_utils import packed_context_parallel as packing
    from areal.models.mcore.ling_sft import LingPackedSFT

    monkeypatch.setenv("AREAL_LING_PACKED_ROPE", str(int(fast)))
    ids = torch.arange(8)
    data = {
        "input_ids": ids,
        "cu_seqlens": torch.tensor([0, 2, 8], dtype=torch.int32),
        "max_seqlen": 6,
    }

    if video:
        data["video_grid_thw"] = torch.tensor([[1, 2, 2]])
    plan = LingPackedSFT().plan_forward(
        SimpleNamespace(padded_mb=data), training=False, gather_cp_output=True
    )

    def inspect_layout(**kwargs):
        incoming = kwargs["input_ids"]
        params = kwargs["packed_seq_params"]
        assert kwargs.get("flat_packed_positions", False) == fast
        assert params.max_seqlen_q == 6
        if fast and not video:
            torch.testing.assert_close(incoming, ids, rtol=0, atol=0)
        else:
            assert incoming.shape == (2, 6)
        return incoming

    inspect_layout.post_process = True
    packing.packed_context_parallel_forward(
        inspect_layout,
        data,
        forward_plan=plan,
        is_vision_model=True,
        use_model_packed_seq=True,
        return_hidden_states=True,
    )


def test_keep_last_layer_with_kda_replay(monkeypatch):
    """Exercise the MCore block schedule with CPU reentrant checkpoints."""
    recompute = pytest.importorskip("megatron.core.recompute")
    from torch.utils.checkpoint import checkpoint

    monkeypatch.setenv("AREAL_LING_KDA_REPLAY", "1")
    config = SimpleNamespace(
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
        fp8="e4m3",
        fp4=None,
        distribute_saved_activations=False,
    )
    events = []

    def make_layer(i):
        def layer(hidden_states, **kwargs):
            events.append((i, torch.is_grad_enabled()))
            return hidden_states * 2

        return layer

    def checkpoint_on_cpu(forward, distribute, tracker, group, *args):
        return checkpoint(forward, *args, use_reentrant=True)

    monkeypatch.setattr(recompute, "te_checkpoint", checkpoint_on_cpu)
    decoder = SimpleNamespace(
        config=config,
        layers=[make_layer(i) for i in range(3)],
        num_layers_per_pipeline_rank=3,
        pg_collection=SimpleNamespace(tp=None),
    )
    tuning.configure_stage_recompute(decoder, 3, 4, (0, 0, 0, 1))
    assert config.recompute_method == "uniform" and config.recompute_num_layers == 1
    x = torch.ones(1, requires_grad=True)
    out = recompute.checkpointed_forward(
        decoder,
        x,
        attention_mask=None,
        context=None,
        context_mask=None,
        rotary_pos_emb=None,
        attention_bias=None,
        packed_seq_params=None,
        use_inner_quantization_context=False,
    )
    out.sum().backward()
    assert events == [(0, False), (1, False), (2, True), (1, True), (0, True)]
    torch.testing.assert_close(x.grad, torch.full_like(x, 8), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires FLA on CUDA")
def test_fla_packed_replay_outputs_and_gradients():
    from importlib import import_module

    fla = pytest.importorskip("fla")
    if fla.__version__ != "0.4.2":
        pytest.skip("check the 0.4.2 adapter")
    from fla.ops.kda import chunk_kda

    target = import_module("fla.modules.l2norm")
    inputs = [
        torch.randn(
            (1, 2048, 8, 128), dtype=torch.bfloat16, device="cuda", requires_grad=True
        )
        for _ in range(4)
    ]
    inputs.extend(
        [
            torch.full(shape, 0.1, device="cuda", requires_grad=True)
            for shape in [(1, 2048, 8), (8,), (1024,)]
        ]
    )
    cu = torch.tensor([0, 1008, 2048], device="cuda", dtype=torch.int32)
    grad = torch.ones_like(inputs[0])

    def evaluate(reuse):
        q, k, v, g, beta, a, bias = inputs
        out, _ = chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=a,
            dt_bias=bias,
            cu_seqlens=cu,
            safe_gate=True,
            lower_bound=-5.0,
            use_gate_in_kernel=True,
            use_qk_l2norm_in_kernel=True,
            disable_recompute=reuse,
        )
        return (out.detach(), *torch.autograd.grad(out, inputs, grad))

    expected = evaluate(False)
    with compat.use_kernels(compat._l2norm_updates(target)):
        for reuse in (False, True):
            for actual, ref in zip(evaluate(reuse), expected, strict=True):
                torch.testing.assert_close(actual, ref, rtol=0.02, atol=0.002)


def test_worker_options_snapshot_and_warmup_lifecycle(monkeypatch):
    """A failed step restores FLA and a retry reuses this worker's tuner."""
    pytest.importorskip("megatron.core")
    from areal.models.mcore.ling_sft import LingPackedSFT

    monkeypatch.setenv("AREAL_LING_KDA_WARMUP_TOKENS", "32768")
    monkeypatch.setenv("AREAL_LING_KEEP_LAYERS", "0,0,0,1")
    monkeypatch.setenv("AREAL_LING_PACKED_ROPE", "1")
    runtime = LingPackedSFT()
    monkeypatch.setenv("AREAL_LING_PACKED_ROPE", "0")
    assert runtime.options.packed_rope and not LingPackedSFT().options.packed_rope
    assert runtime.options.keep_layers == (0, 0, 0, 1)
    target = SimpleNamespace(kernel="original")
    calls = []

    def prepare(models, device, dtype, options):
        calls.append(options.warmup_tokens)
        return [(target, "kernel", "adapter")]

    monkeypatch.setattr(tuning, "prepare_ling_kda", prepare)
    for _ in range(2):
        with runtime.training_context([], torch.device("cpu"), torch.float32):
            assert target.kernel == "adapter"
        assert target.kernel == "original"
    assert calls == [32768]
    monkeypatch.setenv("AREAL_LING_KDA_WARMUP_TOKENS", "127")
    with pytest.raises(ValueError, match="WARMUP_TOKENS"):
        LingPackedSFT()
