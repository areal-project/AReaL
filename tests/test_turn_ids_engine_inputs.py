# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from areal.api.cli_args import LossTermConfig, PPOActorConfig
from areal.engine.fsdp_engine import FSDPEngine
from areal.trainer.ppo.loss import ActorLoss
from areal.utils.data import MicroBatchItem


def _make_microbatch() -> MicroBatchItem:
    data = {
        "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
        "attention_mask": torch.ones(1, 3, dtype=torch.bool),
        "turn_ids": torch.tensor([[-1, 0, 0]], dtype=torch.int32),
        "is_truncated": torch.tensor([True]),
        "_pg_token_weights": torch.tensor([[0.0, 0.5, 0.5]]),
        "_pg_turn_starts": torch.tensor([[False, True, False]]),
        "_actor_loss_policy_support": torch.tensor([[False, True, True]]),
        "labels": torch.tensor([[False, True, True]]),
        "custom_advantages": torch.ones(1, 3),
    }
    return MicroBatchItem(
        orig_mb=data,
        padded_mb=data,
        padding_length=0,
        old_cu_seqlens=None,
    )


@pytest.mark.parametrize("backend", ["fsdp", "archon"])
def test_prepare_inputs_strips_loss_metadata_without_mutating_context(backend):
    """Colliding model kwargs stay visible to the loss callback only."""
    if backend == "archon":
        pytest.importorskip("triton", reason="Archon import requires Triton")
        from areal.experimental.engine.archon_engine import ArchonEngine

        engine = ArchonEngine.__new__(ArchonEngine)
        engine.enable_tree_training = False
        engine.parallel_dims = SimpleNamespace(cp_enabled=False)
    else:
        engine = FSDPEngine.__new__(FSDPEngine)
        engine.parallel_helper = SimpleNamespace(sp_size=1)

    config = PPOActorConfig(
        losses={
            "policy": LossTermConfig(
                mask_key="labels", kwargs={"advantages_key": "custom_advantages"}
            )
        }
    )
    engine._loss_input_keys = ActorLoss(config).loss_input_keys
    microbatch = _make_microbatch()
    inputs, context = engine._prepare_mb_inputs(microbatch)

    assert set(inputs) == {"input_ids", "attention_mask"}
    assert context.mb_input is microbatch.orig_mb
    assert set(context.mb_input) == {
        "input_ids",
        "attention_mask",
        "turn_ids",
        "is_truncated",
        "_pg_token_weights",
        "_pg_turn_starts",
        "_actor_loss_policy_support",
        "labels",
        "custom_advantages",
    }


def test_actor_loss_rejects_reserved_forward_field_as_custom_mask():
    config = PPOActorConfig(losses={"policy": LossTermConfig(mask_key="input_ids")})
    with pytest.raises(ValueError, match="reserved model keys.*input_ids"):
        ActorLoss(config)
