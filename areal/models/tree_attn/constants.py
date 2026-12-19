# SPDX-License-Identifier: Apache-2.0

"""Shared constants for tree attention functionality."""

from areal.utils.environ import envs
from areal.utils.logging import getLogger

logger = getLogger("TreeAttentionConstants")

BLOCK_SIZE = envs.AREAL_FLEX_ATTENTION_BLOCK_SIZE.get()
USE_TRITON_TREE_ATTN = envs.AREAL_USE_TRITON_TREE_ATTN.get() == 1

if USE_TRITON_TREE_ATTN:
    logger.warning(
        "Triton tree attention kernel is only an experimental feature "
        "that requires further practical RL experiment testing."
    )
