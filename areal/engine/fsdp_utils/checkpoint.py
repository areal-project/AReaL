# SPDX-License-Identifier: Apache-2.0

"""FSDP checkpointing utilities for DCP (Distributed Checkpoint) integration."""

from typing import Any

import torch
from torch import nn
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
from torch.distributed.checkpoint.metadata import Metadata
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_state_dict,
)
from torch.distributed.checkpoint.stateful import Stateful


class DCPState(Stateful):
    """Wrapper for checkpointing the State using DCP.

    This class implements the Stateful protocol, so DCP will automatically call
    state_dict/load_state_dict as needed in the dcp.save/load APIs.

    It handles calling distributed state dict methods on the model and optimizer.
    """

    def __init__(
        self, model: nn.Module, optimizer: torch.optim.Optimizer | None = None
    ):
        self.model = model
        self.optimizer = optimizer
        # Set by SavedOptimStatePlanner.
        self.params_without_state: list[str] = []

    def state_dict(self) -> dict[str, Any]:
        """
        Get state dict for model and optimizer using DCP utilities.
        This automatically manages FSDP FQN's and
        sets default state dict type to FSDP.SHARDED_STATE_DICT
        """
        if self.optimizer is not None:
            model_state_dict, optimizer_state_dict = get_state_dict(
                self.model, self.optimizer
            )
            state_dict = {"model": model_state_dict, "optim": optimizer_state_dict}
        else:
            state_dict = {"model": get_model_state_dict(self.model)}
        return state_dict

    def skip_params_without_state(
        self, optim_state: dict[str, Any], saved: set[str]
    ) -> None:
        """Drop the trainable parameters that are not in ``saved`` from the load."""
        self.params_without_state = [
            name
            for group, names in zip(
                self.optimizer.param_groups, optim_state["param_groups"], strict=True
            )
            for param, name in zip(group["params"], names["params"], strict=True)
            if param.requires_grad and name not in saved
        ]
        for name in self.params_without_state:
            optim_state["state"].pop(name, None)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """
        Load state dicts onto model and optimizer.
        """
        if self.optimizer is not None:
            # set_state_dict() wants an entry for every trainable parameter.
            for name in self.params_without_state:
                state_dict["optim"]["state"][name] = {}
            set_state_dict(
                self.model,
                self.optimizer,
                model_state_dict=state_dict["model"],
                optim_state_dict=state_dict["optim"],
            )
            for param in [p for p, state in self.optimizer.state.items() if not state]:
                del self.optimizer.state[param]
        else:
            set_model_state_dict(
                self.model,
                model_state_dict=state_dict["model"],
            )


class SavedOptimStatePlanner(DefaultLoadPlanner):
    """Load planner for ``{"dcp": DCPState}`` that only asks for saved optimizer state.

    Optimizers keep no state for a parameter that never got a gradient, e.g. the
    vision tower of a VLM trained on text, so the checkpoint has none either. But
    torch gives a new optimizer state for every trainable parameter. Those
    parameters stay without state here. Any other missing key is still an error.
    """

    def __init__(self, dcp_state: DCPState):
        super().__init__()
        self.dcp_state = dcp_state

    def set_up_planner(
        self,
        state_dict: dict[str, Any],
        metadata: Metadata | None = None,
        is_coordinator: bool = False,
    ) -> None:
        optim_state = state_dict["dcp"].get("optim")
        if optim_state is not None and metadata is not None:
            # DCP flattens nested keys with dots: dcp.optim.state.<param>.<state key>
            prefix = "dcp.optim.state."
            saved = {
                key.removeprefix(prefix).rpartition(".")[0]
                for key in metadata.state_dict_metadata
                if key.startswith(prefix)
            }
            # Nothing is saved for a stateless optimizer like SGD.
            if saved:
                self.dcp_state.skip_params_without_state(optim_state, saved)
        super().set_up_planner(state_dict, metadata, is_coordinator)
