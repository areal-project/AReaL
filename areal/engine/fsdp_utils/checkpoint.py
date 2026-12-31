# SPDX-License-Identifier: Apache-2.0

"""FSDP checkpointing utilities for DCP (Distributed Checkpoint) integration."""

from typing import Any

import torch
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_state_dict,
)
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor


def _shard_per_layer_moments(
    model_state: dict[str, Any], optim_state: dict[str, Any]
) -> None:
    """Expose local CPU moments as shards so DCP doesn't deduplicate them."""
    cpu_meshes: dict[DeviceMesh, DeviceMesh] = {}
    for name, state in optim_state.items():
        if not state:
            continue
        # DCP may replace values (e.g. a numeric step) in the checkpoint view.
        # Keep the optimizer's original dict and its pinned buffers intact.
        sharded = state.copy()
        optim_state[name] = sharded
        param = model_state[name]
        if not isinstance(param, DTensor):
            continue

        # from_local would move the moments to the parameter device. Reuse the
        # same rank layout and process groups with CPU storage instead.
        mesh = param.device_mesh
        if mesh not in cpu_meshes:
            cpu_meshes[mesh] = DeviceMesh.from_group(
                mesh.get_group() if mesh.ndim == 1 else mesh.get_all_groups(),
                "cpu",
                mesh.mesh,
                mesh_dim_names=mesh.mesh_dim_names,
            )

        # Only the moments are sharded. The scalar step is replicated.
        for key in ("exp_avg", "exp_avg_sq"):
            sharded[key] = DTensor.from_local(
                state[key],
                device_mesh=cpu_meshes[mesh],
                placements=param.placements,
                shape=param.shape,
                stride=param.stride(),
            )


class DCPState(Stateful):
    """Wrapper for checkpointing the State using DCP.

    This class implements the Stateful protocol, so DCP will automatically call
    state_dict/load_state_dict as needed in the dcp.save/load APIs.

    It handles calling distributed state dict methods on the model and optimizer.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        *,
        per_layer_optim: bool = False,
    ):
        self.model = model
        self.optimizer = optimizer
        self.per_layer_optim = per_layer_optim

    def state_dict(self) -> dict[str, Any]:
        """Return sharded model and optimizer state keyed by parameter name."""
        if self.optimizer is None:
            return {"model": get_model_state_dict(self.model)}

        model_state, optim_state = get_state_dict(self.model, self.optimizer)
        if self.per_layer_optim:
            _shard_per_layer_moments(model_state, optim_state["state"])
        return {"model": model_state, "optim": optim_state}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Apply state after DCP has populated the tensors in place."""
        if self.optimizer is not None and not self.per_layer_optim:
            set_state_dict(
                self.model,
                self.optimizer,
                model_state_dict=state_dict["model"],
                optim_state_dict=state_dict["optim"],
            )
            return

        set_model_state_dict(self.model, model_state_dict=state_dict["model"])
        if self.optimizer is None:
            return

        # DCP fills tensor state in place. Loading the full optimizer through
        # set_state_dict would move all moments onto the GPU.
        optim = state_dict["optim"]
        for name, state in optim["state"].items():
            step = state.get("step")
            if isinstance(step, (int, float)):
                param = self.model.get_parameter(name)
                self.optimizer.state[param]["step"].fill_(step)

        groups = optim["param_groups"]
        for group, saved in zip(self.optimizer.param_groups, groups, strict=True):
            group.update({k: v for k, v in saved.items() if k != "params"})
