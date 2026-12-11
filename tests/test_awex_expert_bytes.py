from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from areal.engine.awex.transport.expert_bytes import MixedDtypeExpertTransport


def operation(tensor, dtype, *, peer=1, expert=True, receive=False):
    plan = SimpleNamespace(
        param_class="expert" if expert else "dense",
        recv_shard_meta=SimpleNamespace(dtype=dtype, name="weight"),
        overlap_shape=tuple(tensor.shape),
    )
    p2p = SimpleNamespace(
        tensor=tensor, op=dist.irecv if receive else dist.isend, peer=peer, group=None
    )
    return plan, p2p


def test_alternating_experts_pack_in_fifo_order():
    from awex.transfer.nccl_bounded_stream import (
        BoundedMemoryNcclColocateStreamBatchTransport,
    )

    ops = [
        operation(torch.zeros(3), dtype)
        for _ in range(128)
        for dtype in (torch.float8_e4m3fn, torch.float32)
    ]
    batches = MixedDtypeExpertTransport._partition_expert_operations(ops, 64, 64 << 20)
    original = (
        BoundedMemoryNcclColocateStreamBatchTransport._partition_expert_operations(
            ops, 64, 64 << 20
        )
    )
    assert len(original) == 256
    assert [len(batch) for batch in batches] == [64] * 4
    assert [id(op[0]) for batch in batches for op in batch] == [id(op[0]) for op in ops]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mixed_roundtrip_preserves_dtype_values_and_noncontiguous_views(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    sources = [
        torch.arange(15, device=device).float().reshape(3, 5).t(),
        torch.arange(9, device=device).float().to(torch.float8_e4m3fn),
        torch.arange(10, device=device).float().reshape(2, 5).t(),
    ]
    dtypes = [torch.float8_e4m3fn, torch.float32, torch.bfloat16]
    send = [operation(t, d) for t, d in zip(sources, dtypes, strict=True)]
    destinations = [
        torch.empty_strided(t.shape, t.stride(), dtype=d, device=device)
        for t, d in zip(sources, dtypes, strict=True)
    ]
    receive = [
        operation(t, d, receive=True) for t, d in zip(destinations, dtypes, strict=True)
    ]
    for _ in range(2):
        wire = MixedDtypeExpertTransport._pack_send_batch(send)
        buffer = MixedDtypeExpertTransport._allocate_packed_recv_batch(
            receive, dtypes[0]
        )
        assert wire.dtype == buffer.dtype == torch.uint8
        assert wire.numel() == buffer.numel()
        buffer.copy_(wire)
        MixedDtypeExpertTransport._unpack_recv_batch(buffer, receive)
        for source, destination in zip(sources, destinations, strict=True):
            torch.testing.assert_close(
                destination.float(),
                source.to(destination.dtype).float(),
                rtol=0,
                atol=0,
            )


def test_singleton_receive_retains_typed_wire():
    target = torch.zeros(3, 5).t()
    batch = [operation(target, torch.float32, receive=True)]
    wire = MixedDtypeExpertTransport._allocate_packed_recv_batch(batch, torch.float32)
    assert wire.dtype == torch.float32
    wire.fill_(7)
    MixedDtypeExpertTransport._unpack_recv_batch(wire, batch)
    assert torch.all(target == 7)


def test_pack_boundaries_include_padding_and_keep_dense_ops_separate():
    def op(size=3, **kwargs):
        return operation(torch.zeros(size), torch.float8_e4m3fn, **kwargs)

    ops = [op(), op(), op(expert=False), op(), op(peer=2), op(33), op()]
    batches = MixedDtypeExpertTransport._partition_expert_operations(ops, 64, 16)
    assert [len(batch) for batch in batches] == [2, 1, 1, 1, 1, 1]
    assert MixedDtypeExpertTransport._byte_buffer(batches[0]).numel() == 16


def test_protocol_marker_restored_after_validation_failure(monkeypatch):
    from awex.transfer.nccl_bounded_stream import (
        BoundedMemoryNcclColocateStreamBatchTransport,
    )

    transport = object.__new__(MixedDtypeExpertTransport)
    transport._expert_pack_config = (64, 64 << 20)

    def reject(self, group):
        assert self._expert_pack_config == (64, -(64 << 20))
        raise ValueError("protocol mismatch")

    monkeypatch.setattr(
        BoundedMemoryNcclColocateStreamBatchTransport, "_validate_pack_config", reject
    )
    with pytest.raises(ValueError, match="protocol mismatch"):
        transport._validate_pack_config(None)
    assert transport._expert_pack_config == (64, 64 << 20)
