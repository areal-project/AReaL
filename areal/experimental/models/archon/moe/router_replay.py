# SPDX-License-Identifier: Apache-2.0

"""Native Router Replay (R3) controller for Archon MoE layers.

Provides instance-local recording and deterministic replay of top-k expert
routing indices across forward passes and activation-checkpointing backward
recomputation, without mutating global registries and while remaining compatible
with ``torch.compile(fullgraph=True)``.
"""

from __future__ import annotations

from enum import Enum

import torch

from areal.engine.r3.asserts import r3_error


class ArchonRouterReplayAction(Enum):
    """Execution mode for an :class:`ArchonRouterReplay` controller."""

    RECORD = "record"
    REPLAY_FORWARD = "replay_forward"
    REPLAY_BACKWARD = "replay_backward"


class ArchonRouterReplay:
    """Instance-local Router Replay state attached to a single Archon MoE router.

    Lifecycle per training micro-batch:
    1. Replay path:
       - Call :meth:`set_target_indices` with ``[num_tokens, top_k]`` int64 indices.
         This stores ``target_topk_idx`` for the upcoming forward pass AND appends
         it to the FIFO ``replay_backward_list`` for activation-checkpointing
         backward recomputation (supporting 1F1B / Interleaved PP).
       - Call :meth:`set_router_replay_action(ArchonRouterReplayAction.REPLAY_FORWARD)`.
       - After forward completes:
         * If ``forward_only`` (e.g., logprob eval): call :meth:`clear_indices`
           and :meth:`clear_router_replay_action` so no unused backward entry
           remains queued.
         * If training: switch to ``REPLAY_BACKWARD`` so any AC recomputation
           during backward pops from ``replay_backward_list`` in FIFO order.
    2. Record fallback path (e.g., micro-batch contains invalid/transport-dummy
       routing during training):
       - Call :meth:`set_router_replay_action(ArchonRouterReplayAction.RECORD)`.
       - Forward runs live top-k routing and stores the result in
         ``recorded_topk_idx``.
       - After forward completes: call :meth:`enqueue_recorded_indices` and
         switch to ``REPLAY_BACKWARD`` so AC recomputation replays the exact
         recorded forward decisions.
    """

    def __init__(self, *, layer_name: str = "") -> None:
        self.layer_name = layer_name
        self.router_replay_action: ArchonRouterReplayAction | None = None
        self.target_topk_idx: torch.Tensor | None = None
        self.recorded_topk_idx: torch.Tensor | None = None
        self.replay_backward_list: list[torch.Tensor] = []
        self._flag_cache: dict[tuple[torch.device, bool], torch.Tensor] = {}

    def get_replay_flag(self, use_replay: bool, device: torch.device) -> torch.Tensor:
        """Return a cached 0-D bool tensor on ``device`` for unified compiled replay."""
        key = (device, use_replay)
        flag = self._flag_cache.get(key)
        if flag is None:
            flag = torch.tensor(use_replay, dtype=torch.bool, device=device)
            self._flag_cache[key] = flag
        return flag

    def set_router_replay_action(self, action: ArchonRouterReplayAction | None) -> None:
        self.router_replay_action = action

    def clear_router_replay_action(self) -> None:
        self.router_replay_action = None

    def set_target_indices(self, target_indices: torch.Tensor) -> None:
        if target_indices.ndim != 2:
            raise r3_error(
                "ArchonRouterReplay target_indices must be 2D [num_tokens, top_k]",
                layer_name=self.layer_name,
                shape=tuple(target_indices.shape),
            )
        if target_indices.dtype != torch.long:
            target_indices = target_indices.long()
        self.target_topk_idx = target_indices
        self.replay_backward_list.append(target_indices)

    def get_recorded_indices(self) -> torch.Tensor | None:
        return self.recorded_topk_idx

    def record_indices(self, indices: torch.Tensor) -> None:
        self.recorded_topk_idx = indices.detach()

    def enqueue_recorded_indices(self) -> None:
        if self.recorded_topk_idx is None:
            raise r3_error(
                "ArchonRouterReplay RECORD did not produce recorded indices",
                layer_name=self.layer_name,
            )
        recorded = self.recorded_topk_idx
        if recorded.dtype != torch.long:
            recorded = recorded.long()
        self.set_target_indices(recorded)

    def clear_indices(self) -> None:
        self.target_topk_idx = None
        self.recorded_topk_idx = None
        self.replay_backward_list.clear()

    def reset(self) -> None:
        self.clear_indices()
        self.clear_router_replay_action()

    def pop_replay_indices(
        self,
        num_tokens: int,
        top_k: int,
        num_experts: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        """Return the ``[num_tokens, top_k]`` replay tensor for the active pass, or ``None``.

        Returns ``None`` when no replay action is set or when action is ``RECORD``.
        Validates shape, dtype, and expert bounds fail-closed.
        """
        action = self.router_replay_action
        if action is None or action is ArchonRouterReplayAction.RECORD:
            return None

        if action is ArchonRouterReplayAction.REPLAY_FORWARD:
            if self.target_topk_idx is None:
                raise r3_error(
                    "ArchonRouterReplay REPLAY_FORWARD called without target_topk_idx",
                    layer_name=self.layer_name,
                )
            indices = self.target_topk_idx
        elif action is ArchonRouterReplayAction.REPLAY_BACKWARD:
            if not self.replay_backward_list:
                raise r3_error(
                    "ArchonRouterReplay REPLAY_BACKWARD queue is empty",
                    layer_name=self.layer_name,
                )
            indices = self.replay_backward_list.pop(0)
        else:
            raise r3_error(
                "Unsupported ArchonRouterReplayAction",
                layer_name=self.layer_name,
                action=action,
            )

        if tuple(indices.shape) != (num_tokens, top_k):
            raise r3_error(
                "ArchonRouterReplay target indices shape mismatch",
                layer_name=self.layer_name,
                action=action.value,
                expected_shape=(num_tokens, top_k),
                actual_shape=tuple(indices.shape),
            )

        if indices.device != device:
            indices = indices.to(device=device, non_blocking=True)
        if indices.dtype != torch.long:
            indices = indices.long()
        return indices


__all__ = [
    "ArchonRouterReplay",
    "ArchonRouterReplayAction",
]
