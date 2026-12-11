# SPDX-License-Identifier: Apache-2.0

"""Bounded FIFO packing for experts with interleaved weight and scale dtypes."""

import torch
from awex.transfer.nccl_bounded_stream import (
    BoundedMemoryNcclColocateStreamBatchTransport,
)

from areal.utils.logging import getLogger

logger = getLogger("AwexExpertTransport")


class MixedDtypeExpertTransport(BoundedMemoryNcclColocateStreamBatchTransport):
    """Preserve operation order while sending adjacent expert tensors as bytes."""

    def _validate_pack_config(self, process_group):
        # A negative byte limit identifies this wire protocol in the existing
        # two-element collective, so mixed old/new readers fail before P2P.
        original = self._expert_pack_config
        self._expert_pack_config = (original[0], -original[1])
        try:
            super()._validate_pack_config(process_group)
        finally:
            self._expert_pack_config = original
        logger.info("Verified mixed-dtype expert byte packing across all reader ranks")

    @classmethod
    def _wire_bytes(cls, plan_op, p2p_op):
        size = cls._operation_wire_numel(plan_op, p2p_op)
        size *= cls._operation_wire_dtype(plan_op, p2p_op).itemsize
        # Typed views require aligned storage offsets, including odd FP8 lengths.
        return (size + 7) // 8 * 8

    @classmethod
    def _partition_expert_operations(cls, operations, max_pack_ops, max_pack_bytes):
        batches = []
        current = []
        current_bytes = 0
        signature = None
        for plan_op, p2p_op in operations:
            size = cls._wire_bytes(plan_op, p2p_op)
            key = (p2p_op.op, p2p_op.peer, id(p2p_op.group))
            eligible = cls._is_expert_operation(plan_op) and size <= max_pack_bytes
            if current and (
                not eligible
                or key != signature
                or len(current) >= max_pack_ops
                or current_bytes + size > max_pack_bytes
            ):
                batches.append(current)
                current = []
                current_bytes = 0
            if not eligible:
                batches.append([(plan_op, p2p_op)])
                continue
            current.append((plan_op, p2p_op))
            current_bytes += size
            signature = key
        if current:
            batches.append(current)
        return batches

    @classmethod
    def _byte_buffer(cls, batch):
        return torch.empty(
            sum(cls._wire_bytes(*op) for op in batch),
            dtype=torch.uint8,
            device=batch[0][1].tensor.device,
        )

    @classmethod
    def _typed_views(cls, packed, batch):
        views = []
        offset = 0
        for plan_op, p2p_op in batch:
            dtype = cls._operation_wire_dtype(plan_op, p2p_op)
            size = cls._operation_wire_numel(plan_op, p2p_op) * dtype.itemsize
            views.append(
                packed[offset : offset + size].view(dtype).view_as(p2p_op.tensor)
            )
            offset += cls._wire_bytes(plan_op, p2p_op)
        return views

    @classmethod
    def _pack_send_batch(cls, batch):
        packed = cls._byte_buffer(batch)
        with torch.no_grad():
            torch._foreach_copy_(
                cls._typed_views(packed, batch), [op.tensor for _, op in batch]
            )
        return packed

    @classmethod
    def _allocate_packed_recv_batch(cls, batch, wire_dtype):
        if len(batch) == 1:
            return super()._allocate_packed_recv_batch(batch, wire_dtype)
        return cls._byte_buffer(batch)

    @classmethod
    def _unpack_recv_batch(cls, packed, batch):
        if len(batch) == 1:
            return super()._unpack_recv_batch(packed, batch)
        with torch.no_grad():
            torch._foreach_copy_(
                [op.tensor for _, op in batch], cls._typed_views(packed, batch)
            )
