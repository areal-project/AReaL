# SPDX-License-Identifier: Apache-2.0
"""Optional TP4 packed Qwen4 attention for the MCore Bridge recipe.

Each pair of TP ranks shares one KV head. Split complete documents across
that pair so each rank can run the eight-query-head indexed cuDNN kernel.
The original compact Triton path handles unsupported input layouts.
"""

from functools import lru_cache
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist

# Keep at most one forward selection per live indexer, outside model state.
_scores = WeakKeyDictionary()


@lru_cache(maxsize=1)
def _frontend():
    try:
        from cudnn import ops

        if not all(
            callable(getattr(ops, name, None))
            for name in ("qsa_indexed_forward", "qsa_indexed_backward")
        ):
            raise ImportError("Missing indexed QSA operators")
    except ImportError as exc:
        raise ImportError(
            "QWEN4_ACTOR_CUDNN_QSA requires the indexed cuDNN frontend. "
            "Install the recipe's pinned cudnn-frontend or disable this option."
        ) from exc
    return ops


def _same_header(group, device, fields):
    header = torch.tensor(fields, device=device, dtype=torch.int64)
    headers = header.new_empty(dist.get_world_size(group) * len(fields))
    dist.all_gather_into_tensor(headers, header, group=group)
    return bool((headers.view(-1, len(fields)) == header).all().item())


def _unanimous(group, ok):
    flag = ok.int()
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


def _same_bytes(group, *tensors):
    """Compare bit patterns, including signed zeros, before sharing any work."""
    root = dist.get_global_rank(group, 0)
    ok = torch.ones((), device=tensors[0].device, dtype=torch.bool)
    for x in tensors:
        data = x.contiguous().view(torch.uint8)
        peer = data.clone()
        dist.broadcast(peer, src=root, group=group)
        ok &= (data == peer).all()
    return _unanimous(group, ok)


def sparse_group(indexer, full_blocks):
    maximum = full_blocks.max()
    group = indexer.tp_group
    cfg = indexer.config
    if (
        not indexer.training
        or group is None
        or not dist.is_initialized()
        or dist.get_world_size(group) != 4
        or cfg.context_parallel_size != 1
        or not cfg.sequence_parallel
    ):
        return int(maximum.item()), None
    # Every TP rank must agree before a dense document can return early.
    local = torch.stack((maximum, maximum.new_tensor(indexer.block_topk)))
    gathered = local.new_empty(8)
    dist.all_gather_into_tensor(gathered, local, group=group)
    limits = gathered.view(4, 2).tolist()
    if any(limit <= budget for limit, budget in limits):
        _scores.pop(indexer, None)
        group = None
    return int(maximum.item()), group


def score(
    indexer, group, recompute, layer, original, chunk_bytes, q, keys, cu, ratio, budget
):
    args = q, keys, cu, ratio, budget
    # The Bridge calls the indexer under no_grad. Its caller supplies the
    # grad mode observed before that guard, distinguishing checkpoint replay.
    cached = _scores.pop(indexer, None)
    eligible = (
        q.dtype == keys.dtype == torch.bfloat16
        and cu.dtype == torch.int32
        and cu.ndim == 1
        and q.shape[1:] == (4, 128)
        and keys.shape[1:] == (128,)
        and q.is_contiguous()
        and keys.is_contiguous()
        and cu.is_contiguous()
        and q.device == keys.device == cu.device
        and len(q) <= 262144
        and len(keys) <= 65536
        and ratio == 4
        and budget == 512
        and not torch.backends.cuda.matmul.allow_tf32
    )
    reuse = indexer.config.recompute_granularity == "full"
    fields = [
        eligible,
        len(q),
        len(keys),
        len(cu),
        layer,
        recompute,
        reuse,
        chunk_bytes,
    ]
    if not _same_header(group, q.device, fields) or not eligible:
        return original(*args)
    if reuse and recompute:
        ok = torch.zeros((), dtype=torch.bool, device=q.device)
        if cached and all(x.shape == ref.shape for x, ref in zip(args[:3], cached[:3])):
            ok.fill_(True)
            for x, ref in zip(args[:3], cached[:3]):
                ok &= (x.view(torch.uint8) == ref.view(torch.uint8)).all()
        if not _unanimous(group, ok):
            return original(*args)
        encoded = cached[-1]
    else:
        if not _same_bytes(group, q, keys, cu):
            return original(*args)
        top, keep = original(*args, owner_rank=dist.get_rank(group))
        # Exactly one writer per whole query chunk. The other ranks contribute zero.
        encoded = (top.int() << 1) | keep.int()
        dist.all_reduce(encoded, group=group)
        if reuse:
            _scores[indexer] = (q.clone(), keys.clone(), cu.clone(), encoded)
    return (encoded >> 1).long(), (encoded & 1).bool()


@lru_cache(maxsize=1)
def _pair_group(tp):
    # Only the two ranks of the same KV head rendezvous. DP groups can progress independently.
    ranks = dist.get_process_group_ranks(tp)
    start = 2 * (dist.get_rank(tp) // 2)
    pair = ranks[start : start + 2]
    if pair != sorted(pair):
        return None
    return dist.new_group(ranks=pair, use_local_synchronization=True)


class PairLayout:
    """Exchange four-head shards, keeping each document on one device."""

    def __init__(self, group, cu, bounds):
        self.group = group
        self.total = bounds[-1]
        ix = min(
            range(1, len(bounds) - 1), key=lambda i: abs(2 * bounds[i] - self.total)
        )
        cut = bounds[ix]
        self.sizes = [cut, self.total - cut]
        slot = dist.get_rank(group)
        self.n = self.sizes[slot]
        self.start = cut * slot
        self.doc = slice(self.start, self.start + self.n)
        self.cu = (cu[: ix + 1] if not slot else cu[ix:] - cut).int().contiguous()
        self.maxlen = int(self.cu.diff().max())

    def gather(self, x):
        y = x.new_empty((2 * self.n, 4, 256))
        dist.all_to_all_single(
            y, x.contiguous(), [self.n, self.n], self.sizes, group=self.group
        )
        return (
            y.reshape(2, self.n, 4, 256)
            .transpose(0, 1)
            .reshape(self.n, 8, 256)
            .contiguous()
        )

    def scatter(self, x):
        send = (
            x.reshape(self.n, 2, 4, 256)
            .transpose(0, 1)
            .contiguous()
            .reshape(2 * self.n, 4, 256)
        )
        out = x.new_empty((self.total, 4, 256))
        dist.all_to_all_single(
            out, send, self.sizes, [self.n, self.n], group=self.group
        )
        return out


class LocalLayout:
    """Four real heads and four zero heads, including zero upstream gradients."""

    def __init__(self, cu, bounds):
        self.total = bounds[-1]
        self.cu = cu.int().contiguous()
        self.maxlen = int(cu.diff().max())
        self.doc = slice(0, self.total)
        self.start = 0

    def gather(self, x):
        return torch.cat((x, torch.zeros_like(x)), dim=1)

    def scatter(self, x):
        return x[:, :4].contiguous()


def _expand_blocks(blocks, start):
    """Translate packed block IDs to local causal indices, preserving holes."""
    local = torch.where(blocks >= 0, blocks - start // 4, -1)
    offsets = torch.arange(4, device=blocks.device, dtype=torch.int32)
    pos = torch.arange(len(local), device=blocks.device, dtype=torch.int32)
    indices = (local[:, :, None] * 4 + offsets).flatten(1)
    return indices.masked_fill_((indices < 0) | (indices > pos[:, None]), -1)


class IndexedPair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, ids, scale, layout):
        ctx.layout, ctx.scale = layout, scale
        q8 = layout.gather(q)
        ix = _expand_blocks(ids[layout.doc], layout.start)
        kl = k[layout.doc].contiguous()
        vl = v[layout.doc].contiguous()
        ans = _frontend().qsa_indexed_forward(q8, kl, vl, ix, scale)
        ctx.save_for_backward(q8, kl, vl, ix, ans["out_fp32"], ans["lse"])
        return layout.scatter(ans["out"])

    @staticmethod
    def backward(ctx, dout):
        layout = ctx.layout
        q8, k, v, ix, fp, lse = ctx.saved_tensors
        d8 = layout.gather(dout)
        ans = _frontend().qsa_indexed_backward(
            d8,
            q8,
            k,
            v,
            fp,
            lse,
            ix,
            ctx.scale,
            selection_mode="causal_topk",
            cu_seqlens=layout.cu,
            max_seq_len=layout.maxlen,
            deterministic=True,
        )
        dq = layout.scatter(ans["dq"])
        # The original QKV projection's last-dimension reduce-scatter sums both peers.
        # Paired documents have one writer. Local heads contribute both partials.
        dk = k.new_zeros((layout.total, 1, 256))
        dv = torch.zeros_like(dk)
        dk[layout.doc] = ans["dk"]
        dv[layout.doc] = ans["dv"]
        return dq, dk, dv, None, None, None


def attention(module, original, q, k, v, ids, cu, scale, block_size):
    args = q, k, v, ids, cu, scale, block_size
    cfg = module.config
    layer = module.cudnn_qsa_layer
    if (
        not module.training
        or not layer
        or cfg.tensor_model_parallel_size != 4
        or not cfg.sequence_parallel
        or cfg.context_parallel_size != 1
        or not dist.is_initialized()
        or module.qsa_tp_group is None
        or dist.get_world_size(module.qsa_tp_group) != 4
    ):
        return original(*args)
    group = _pair_group(module.qsa_tp_group)
    if group is None:
        return original(*args)
    bounds = cu.tolist()
    total = len(q)
    eligible = (
        block_size == 4
        and scale == 0.0625
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.shape == (total, 4, 256)
        and k.shape == v.shape == (total, 1, 256)
        and ids.shape == (total, 513)
        and ids.dtype == torch.int32
        and cu.dtype in (torch.int32, torch.int64)
        and q.device == k.device == v.device == ids.device == cu.device
        and 0 < total <= 262144
        and len(bounds) >= 2
        and bounds[0] == 0
        and bounds[-1] == total
        and all(a < b and b % 4 == 0 for a, b in zip(bounds, bounds[1:]))
    )
    header = [eligible, total, len(bounds), layer, torch.is_grad_enabled()]
    agreed = _same_header(group, q.device, header)
    if not eligible:
        return original(*args)
    # Bridge normalizes packed offsets to int64. The indexed API requires int32.
    cu = cu.int().contiguous()
    # Layer 32 can disagree on the selected blocks across TP peers. Single
    # documents have no legal cut. Run four zero-padded heads in either case.
    if agreed and layer != 32 and len(bounds) > 2 and _same_bytes(group, cu, k, v, ids):
        layout = PairLayout(group, cu, bounds)
    else:
        layout = LocalLayout(cu, bounds)
    return IndexedPair.apply(q, k, v, ids, scale, layout)
