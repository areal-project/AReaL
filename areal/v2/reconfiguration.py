# SPDX-License-Identifier: Apache-2.0

"""Device pool and layout placement utilities for elastic AReaL v2 roles."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from typing import Any

from areal.utils.network import gethostip


@dataclass(frozen=True)
class Device:
    """A GPU identified by its worker's advertised node IP and local index."""

    node: str
    gpu: int

    def __post_init__(self) -> None:
        if not isinstance(self.node, str) or not self.node.strip():
            raise ValueError("Device.node must be a nonempty worker node IP")
        if type(self.gpu) is not int or self.gpu < 0:
            raise ValueError("Device.gpu must be a nonnegative integer")


def sglang_gpus_per_node(tp_size: int, pp_size: int, nnodes: int) -> int:
    """Number of local ranks in SGLang's node partition of a TP/PP mesh."""
    if min(tp_size, pp_size, nnodes) < 1:
        raise ValueError("SGLang TP, PP and node count must be positive")
    # SGLang first groups complete PP stages on a node. If there are more
    # nodes than stages, it splits the TP ranks of each stage across nodes.
    if nnodes <= pp_size:
        valid = pp_size % nnodes == 0
    else:
        valid = nnodes % pp_size == 0 and tp_size % (nnodes // pp_size) == 0
    if not valid:
        raise ValueError("SGLang TP/PP ranks cannot be evenly partitioned across nodes")
    return tp_size * pp_size // nnodes


class RayDevicePool:
    """Ordered physical devices. A Ray pool slot is an index into this sequence."""

    def __init__(self, devices: tuple[Device, ...]):
        self.devices = tuple(devices)
        self.slots = {device: slot for slot, device in enumerate(self.devices)}
        if (
            not self.devices
            or len(self.slots) != len(self.devices)
            or not all(isinstance(device, Device) for device in self.devices)
        ):
            raise ValueError("Ray reconfiguration requires unique physical devices")

    @classmethod
    def for_scheduler(cls, scheduler: Any) -> RayDevicePool | None:
        pool = getattr(scheduler, "reconfiguration_pool", None)
        return pool if isinstance(pool, cls) else None

    def local_gpu_ids(self, node: str, slots: list[int]) -> list[int]:
        devices = [self.devices[slot] for slot in slots]
        if any(device.node != node for device in devices):
            raise ValueError("GPU slots assigned to a Guard must be on its node")
        return [device.gpu for device in devices]

    def rollout_groups(
        self, slots: list[int], tp_size: int, pp_size: int
    ) -> list[list[list[int]]]:
        """Return DP groups of ordered node-local GPU slots."""
        width = tp_size * pp_size
        if (
            min(tp_size, pp_size) < 1
            or not slots
            or len(slots) % width
            or len(set(slots)) != len(slots)
            or any(
                type(slot) is not int or not 0 <= slot < len(self.devices)
                for slot in slots
            )
        ):
            raise ValueError(
                "SGLang layouts require complete groups of unique pool slots"
            )
        replicas = []
        for start in range(0, len(slots), width):
            chunk = slots[start : start + width]
            node_chunks = [
                list(group)
                for _, group in groupby(chunk, key=lambda slot: self.devices[slot].node)
            ]
            nodes = {self.devices[group[0]].node for group in node_chunks}
            ranks = sglang_gpus_per_node(tp_size, pp_size, len(nodes))
            if len(nodes) != len(node_chunks) or any(
                len(group) != ranks for group in node_chunks
            ):
                raise ValueError(
                    "SGLang requires one ordered GPU block of equal size per node"
                )
            replicas.append(node_chunks)
        return replicas


@dataclass(frozen=True)
class ExecutionLayout:
    """One role's parallel backend and ordered rank-to-device placement."""

    backend: str
    devices: tuple[Device, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "devices", tuple(self.devices))
        if not self.devices or any(not isinstance(d, Device) for d in self.devices):
            raise ValueError("ExecutionLayout requires an ordered sequence of Devices")
        if len(set(self.devices)) != len(self.devices):
            raise ValueError("ExecutionLayout devices must be unique")

    @classmethod
    def local(
        cls,
        backend: str,
        gpu_devices: list[int],
    ) -> ExecutionLayout:
        node = gethostip()
        return cls(
            backend,
            tuple(Device(node, gpu) for gpu in gpu_devices),
        )

    def local_gpu_devices(self) -> list[int]:
        if {device.node for device in self.devices} != {gethostip()}:
            raise ValueError("LocalScheduler requires target GPUs on the Trainer node")
        return [device.gpu for device in self.devices]

    def gpu_slots(self, pool: RayDevicePool | None) -> list[int]:
        if pool is None:
            return self.local_gpu_devices()
        if not all(device in pool.slots for device in self.devices):
            raise ValueError("Target layout contains a device outside the Ray pool")
        return [pool.slots[device] for device in self.devices]

    @classmethod
    def from_gpu_slots(
        cls, backend: str, slots: list[int], pool: RayDevicePool | None
    ) -> ExecutionLayout:
        if pool is None:
            return cls.local(backend, slots)
        if any(
            type(slot) is not int or not 0 <= slot < len(pool.devices) for slot in slots
        ):
            raise ValueError("GPU slots must belong to the Ray reconfiguration pool")
        return cls(backend, tuple(pool.devices[slot] for slot in slots))
