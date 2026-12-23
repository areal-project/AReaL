# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from examples.swe.rl.qwen4_35b_a3b.runtime import tp4_qsa as qsa


def test_expand_rebases_blocks_preserving_holes_and_partial_tails():
    blocks = torch.tensor([[3, -1, 4]] * 8, dtype=torch.int32)
    expanded = qsa._expand_blocks(blocks, start=12)
    assert expanded.dtype == torch.int32
    assert expanded[0].tolist() == [0] + [-1] * 11
    assert expanded[4].tolist() == [0, 1, 2, 3, -1, -1, -1, -1, 4, -1, -1, -1]
    assert expanded[-1].tolist() == [0, 1, 2, 3, -1, -1, -1, -1, 4, 5, 6, 7]


@pytest.mark.parametrize("rank", [0, 1])
def test_pair_layout_exchanges_whole_documents(monkeypatch, rank):
    monkeypatch.setattr(qsa.dist, "get_rank", lambda group: rank)
    bounds = [0, 4, 12, 28]
    layout = qsa.PairLayout(object(), torch.tensor(bounds), bounds)
    assert layout.sizes == [12, 16]
    assert layout.cu.tolist() == ([0, 4, 12] if rank == 0 else [0, 16])
    heads = torch.arange(28 * 8 * 256).reshape(28, 8, 256)
    local = heads[:, rank * 4 : rank * 4 + 4]
    paired = heads[layout.doc]
    # Emulate both sides of a variable-split all-to-all using unique head values.
    exchanged = paired.reshape(layout.n, 2, 4, 256).transpose(0, 1).reshape(-1, 4, 256)

    def exchange(out, send, receive_sizes, send_sizes, group):
        if receive_sizes == [layout.n, layout.n]:
            assert send_sizes == layout.sizes
            assert torch.equal(send, local)
            out.copy_(exchanged)
        else:
            assert receive_sizes == layout.sizes
            assert send_sizes == [layout.n, layout.n]
            assert torch.equal(send, exchanged)
            out.copy_(local)

    monkeypatch.setattr(qsa.dist, "all_to_all_single", exchange)
    assert torch.equal(layout.gather(local), paired)
    assert torch.equal(layout.scatter(paired), local)


def test_local_padding_zeroes_dummy_heads_and_their_gradients(monkeypatch):
    def forward(q, k, v, ids, scale):
        assert q.shape == (4, 8, 256)
        assert q[:, 4:].count_nonzero() == 0
        return dict(out=q.clone(), out_fp32=q.float(), lse=q.new_zeros((8, 4)))

    def backward(dout, q, k, v, fp, lse, ids, scale, **kwargs):
        assert kwargs["cu_seqlens"].dtype == torch.int32
        assert kwargs["deterministic"] and kwargs["selection_mode"] == "causal_topk"
        assert dout[:, 4:].count_nonzero() == 0
        return dict(
            dq=dout, dk=dout.sum(1, keepdim=True), dv=2 * dout.sum(1, keepdim=True)
        )

    api = SimpleNamespace(qsa_indexed_forward=forward, qsa_indexed_backward=backward)
    monkeypatch.setattr(qsa, "_frontend", lambda: api)
    q = torch.ones(4, 4, 256, requires_grad=True)
    k = torch.ones(4, 1, 256, requires_grad=True)
    v = torch.ones_like(k, requires_grad=True)
    layout = qsa.LocalLayout(torch.tensor([0, 4]), [0, 4])
    ids = torch.zeros((4, 1), dtype=torch.int32)
    out = qsa.IndexedPair.apply(q, k, v, ids, 1 / 16, layout)
    assert torch.equal(out, q)
    out.sum().backward()
    assert torch.equal(q.grad, torch.ones_like(q))
    assert torch.equal(k.grad, 4 * torch.ones_like(k))
    assert torch.equal(v.grad, 8 * torch.ones_like(v))


def test_recompute_requires_bitwise_identical_inputs(monkeypatch):
    indexer = torch.nn.Module()
    indexer.config = SimpleNamespace(recompute_granularity="full")
    monkeypatch.setattr(qsa, "_same_header", lambda *args: True)
    monkeypatch.setattr(qsa, "_same_bytes", lambda *args: True)
    monkeypatch.setattr(qsa, "_unanimous", lambda group, ok: bool(ok))
    monkeypatch.setattr(qsa.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(qsa.dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        torch.backends.cuda, "matmul", SimpleNamespace(allow_tf32=False)
    )
    q = torch.zeros((4, 4, 128), dtype=torch.bfloat16)
    k = torch.ones((1, 128), dtype=torch.bfloat16)
    cu = torch.tensor([0, 4], dtype=torch.int32)
    native = Mock(return_value=(torch.tensor([[0, 3]]), torch.tensor([[True, False]])))
    group = object()

    def run(recompute):
        return qsa.score(indexer, group, recompute, 4, native, 1024, q, k, cu, 4, 512)

    original = run(False)
    cached = run(True)
    assert all(torch.equal(a, b) for a, b in zip(original, cached))
    assert native.call_count == 1
    run(False)
    q[0, 0, 0] = -0.0
    run(True)
    assert native.call_count == 3
    assert native.call_args.kwargs == {}
    assert indexer not in qsa._scores
