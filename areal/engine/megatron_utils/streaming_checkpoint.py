# SPDX-License-Identifier: Apache-2.0

"""Synchronous Megatron checkpoints with bounded CPU staging."""

from io import BytesIO
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.dist_checkpointing.strategies.torch import (
    MCoreSavePlanner,
    TorchDistSaveShardedStrategy,
    _replace_state_dict_keys_with_sharded_keys,
    mcore_to_pyt_state_dict,
)
from torch.distributed.checkpoint.planner import WriteItem


class _StreamingSavePlanner(MCoreSavePlanner):
    def resolve_data(self, write_item: WriteItem) -> torch.Tensor | BytesIO:
        data = super().resolve_data(write_item)
        # Match MCore's writer for Transformer Engine quantized CUDA tensors.
        if (
            isinstance(data, torch.Tensor)
            and data.is_cuda
            and "dequantize" in vars(type(data))
        ):
            return data.dequantize()
        return data


class StreamingSaveStrategy(TorchDistSaveShardedStrategy):
    """Keep MCore's sharding and on-disk keys, replacing only synchronous I/O."""

    def save(self, sharded_state_dict: ShardedStateDict, checkpoint_dir: Path) -> None:
        # FullyParallelSaveStrategyWrapper has already assigned replicas to ranks.
        grouped, _, _ = _replace_state_dict_keys_with_sharded_keys(
            sharded_state_dict, self.keep_only_main_replica
        )
        # Disable read-ahead so PyTorch's serial loader compacts CPU slab views
        # and transfers GPU tensors on demand instead of staging the whole rank.
        dcp.save(
            mcore_to_pyt_state_dict(grouped, is_loading=False),
            storage_writer=dcp.FileSystemWriter(
                checkpoint_dir, thread_count=1, per_thread_copy_ahead=0
            ),
            planner=_StreamingSavePlanner(
                flatten_state_dict=False, flatten_sharded_tensors=False
            ),
        )
