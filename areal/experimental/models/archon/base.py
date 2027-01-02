# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import math
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from torch.distributed.checkpoint import HuggingFaceStorageReader

from areal.experimental.models.archon.rope_utils import normalize_rope_scaling
from areal.utils import logging

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from areal.models.tree_attn.module_archon import TreeAttentionMeta

logger = logging.getLogger("ArchonModelBase")


@dataclass
class BaseModelArgs(ABC):
    """Base class for model arguments."""

    # Attention backend type: "sdpa" or "varlen"
    attn_type: str = "varlen"
    rope_scaling: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.rope_scaling is not None:
            self.rope_scaling = normalize_rope_scaling(self.rope_scaling)

    @staticmethod
    def _get_rope_theta(hf_config: PretrainedConfig, default: float = 10000.0) -> float:
        """Extract rope_theta from HF config, compatible with transformers v4 and v5+.

        In transformers v5+, rope_theta was moved from a direct config attribute
        into the rope_parameters dict. This helper checks both locations.
        """
        # v5+: rope_theta lives inside rope_parameters dict
        rope_params = getattr(hf_config, "rope_parameters", None) or {}
        if "rope_theta" in rope_params:
            return rope_params["rope_theta"]
        # v4: rope_theta is a direct attribute
        return getattr(hf_config, "rope_theta", default)

    @staticmethod
    def _get_rope_scaling(hf_config: PretrainedConfig) -> dict[str, Any] | None:
        """Extract normalized rope_scaling from HF config (transformers v4 and v5+)."""
        orig_max_pos = getattr(hf_config, "original_max_position_embeddings", None)
        raw_params = getattr(hf_config, "rope_parameters", None)
        normalized = normalize_rope_scaling(
            raw_params,
            original_max_position_embeddings=orig_max_pos,
        )
        if normalized is not None:
            return normalized

        # Handle custom/v4-style configs where rope_parameters only carries
        # rope_theta/"default" while a separate rope_scaling dict specifies scaling.
        raw_scaling = getattr(hf_config, "rope_scaling", None)
        if raw_scaling is not None and raw_scaling is not raw_params:
            return normalize_rope_scaling(
                raw_scaling,
                original_max_position_embeddings=orig_max_pos,
            )
        return None

    @staticmethod
    def _get_max_seq_len(
        hf_config: PretrainedConfig,
        rope_scaling: dict[str, Any] | None,
        default: int,
    ) -> int:
        """Return the RoPE cache length, expanding for scaled configs when needed.

        Some checkpoints (e.g. Qwen2.5/Qwen3 YaRN model cards) set ``rope_scaling``
        with explicit ``original_max_position_embeddings`` and ``factor > 1`` without
        bumping ``max_position_embeddings``. Expanding ``max_seq_len`` to cover
        ``ceil(original_max_position_embeddings * factor)`` prevents static cache
        out-of-bounds indexing while leaving ``inv_freq`` and ``attention_scaling``
        identical (since both fields are already explicit).
        """
        max_seq_len = getattr(hf_config, "max_position_embeddings", None)
        if max_seq_len is None:
            max_seq_len = default
        if rope_scaling is not None and rope_scaling.get("rope_type") in (
            "yarn",
            "llama3",
        ):
            orig_max_pos = rope_scaling.get("original_max_position_embeddings")
            factor = rope_scaling.get("factor")
            if orig_max_pos is not None and factor is not None and factor > 1:
                max_seq_len = max(max_seq_len, math.ceil(orig_max_pos * factor))
        return max_seq_len

    @classmethod
    @abstractmethod
    def from_hf_config(
        cls,
        hf_config: PretrainedConfig,
        is_critic: bool = False,
        **kwargs,
    ) -> BaseModelArgs: ...


class BaseStateDictAdapter(ABC):
    """Base class for HF <-> Archon state dict conversion.

    Args:
        model_config: HuggingFace model configuration
        hf_assets_path: Path to HF assets folder containing tokenizer, model weights, etc.
            If provided and contains model.safetensors.index.json, the index will be
            parsed to build fqn_to_index_mapping for multi-file checkpoint support.
    """

    fqn_to_index_mapping: dict[str, int] | None

    def __init__(
        self, model_config: PretrainedConfig, hf_assets_path: str | None = None
    ):
        self.model_config = model_config
        self.from_hf_map: dict[str, str | None] = {}
        self.to_hf_map: dict[str, str] = {}
        self.hf_assets_path = hf_assets_path
        self.fqn_to_index_mapping = None

        if hf_assets_path:
            self._load_safetensors_index(hf_assets_path)

    def _load_safetensors_index(self, hf_assets_path: str) -> None:
        """Load model.safetensors.index.json to support multi-file checkpoint."""
        mapping_path = os.path.join(hf_assets_path, "model.safetensors.index.json")
        single_file_path = os.path.join(hf_assets_path, "model.safetensors")

        try:
            with open(mapping_path) as f:
                hf_safetensors_index = json.load(f)
        except FileNotFoundError:
            if not os.path.exists(single_file_path):
                logger.warning(
                    f"model.safetensors.index.json not found at hf_assets_path: {mapping_path}. "
                    "Defaulting to saving a single safetensors file if checkpoint is saved in HF format"
                )
            return

        if hf_safetensors_index:
            self.fqn_to_index_mapping = {}
            for hf_key, raw_index in hf_safetensors_index["weight_map"].items():
                match = re.search(r"\d+", raw_index)
                if match:
                    self.fqn_to_index_mapping[hf_key] = int(match.group(0))

    def get_hf_storage_reader(
        self, path: str, from_quantized: bool = False
    ) -> HuggingFaceStorageReader:
        """Return HuggingFaceStorageReader to read HF checkpoint.

        Args:
            path: The path to read HF checkpoint from.
            from_quantized: Whether loading from quantized checkpoint format.
                Note: Loading from quantized format is not supported by default.

        Returns:
            HuggingFaceStorageReader instance for reading HF checkpoint.
        """
        if from_quantized:
            logger.warning(
                "Loading from quantized checkpoint format is not supported for this model."
            )
        return HuggingFaceStorageReader(path)

    def _maybe_composite_hf_key(self, hf_key: str) -> str:
        """Return the checkpoint key to use for HF save/load operations.

        Most Archon adapters use the HuggingFace key as-is. Adapters that need to
        remap text weights into a composite namespace, such as Qwen3.5 multimodal
        checkpoints, can override this hook.
        """
        return hf_key

    @abstractmethod
    def from_hf(self, hf_state_dict: dict[str, Any]) -> dict[str, Any]: ...

    @abstractmethod
    def to_hf(self, archon_state_dict: dict[str, Any]) -> dict[str, Any]: ...

    @abstractmethod
    def convert_single_to_hf(
        self, name: str, tensor: torch.Tensor
    ) -> list[tuple[str, torch.Tensor]]: ...


class BaseArchonModel(nn.Module, ABC):
    """Base class for Archon models."""

    @abstractmethod
    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        tree_attn_meta: TreeAttentionMeta | None = None,
    ) -> torch.Tensor: ...

    @abstractmethod
    def init_weights(self) -> None:
        """Initialize model parameters."""
        ...

    @abstractmethod
    def init_buffers(self, buffer_device: torch.device | str) -> None:
        """Initialize model buffers (e.g., rope_cache)."""
        ...


__all__ = [
    "BaseModelArgs",
    "BaseStateDictAdapter",
    "BaseArchonModel",
]
