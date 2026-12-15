"""Tests for the ``reuse_train_logp`` proximal-logp method.

Decoupled PPO can reuse training logprobs as the proximal policy for a
single minibatch. Ordinary PPO keeps the logprobs prepared before the update.
"""

import math
from unittest.mock import patch

import pytest
import torch

from areal.api.cli_args import LossTermConfig, PPOActorConfig
from areal.trainer.ppo.actor import grpo_loss_fn
from areal.trainer.ppo.loss import ActorLoss
from areal.utils.constants import (
    PROX_LOGP_METHOD_REUSE_TRAIN_LOGP,
    PROX_LOGP_METHODS_ALL,
    ProxLogpMethod,
)


def test_enum_includes_reuse_train_logp():
    assert ProxLogpMethod.REUSE_TRAIN_LOGP.value == "reuse_train_logp"
    assert ProxLogpMethod("reuse_train_logp") is ProxLogpMethod.REUSE_TRAIN_LOGP
    assert "reuse_train_logp" in PROX_LOGP_METHODS_ALL
    assert PROX_LOGP_METHOD_REUSE_TRAIN_LOGP == "reuse_train_logp"


def test_reuse_train_logp_skips_forward_pass():
    # It must skip the extra proximal forward, like loglinear does.
    assert ProxLogpMethod.REUSE_TRAIN_LOGP.skips_forward_pass()


@pytest.mark.parametrize("decoupled", [False, True])
@pytest.mark.parametrize("recompute", [False, True])
def test_reuse_train_logp_only_restricts_decoupled_updates(
    decoupled: bool, recompute: bool
) -> None:
    """Named policy binding must accept the same minibatch count as the actor."""
    config = PPOActorConfig(
        backend="fsdp:d1",
        use_decoupled_loss=decoupled,
        recompute_logprob=recompute,
        prox_logp_method="reuse_train_logp",
        ppo_n_minibatches=4,
        losses={"policy": LossTermConfig(implementation="policy")},
    )
    ActorLoss(config)
    assert config.prox_logp_method == "reuse_train_logp"
    assert config.ppo_n_minibatches == (1 if decoupled else 4)
    assert config.should_compute_prox_logp() == (recompute and not decoupled)


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize(
    "decoupled,method,expected_loss,expected_grad",
    [
        (False, "recompute", -1.2, 0.0),
        (False, "reuse_train_logp", -1.2, 0.0),
        (True, "reuse_train_logp", -1.0, -1.0),
    ],
)
def test_policy_clipping_with_reuse_train_logp(
    named: bool,
    decoupled: bool,
    method: str,
    expected_loss: float,
    expected_grad: float,
) -> None:
    """A ratio of two clips in ordinary PPO. Decoupled reuse has unit ratio."""
    logprobs = torch.tensor([[-1.0]], requires_grad=True)
    old_logp = logprobs.detach() - math.log(2)
    data = {
        "input_ids": torch.tensor([[1]]),
        "loss_mask": torch.tensor([[True]]),
        "advantages": torch.ones_like(logprobs),
        "logprobs": old_logp,
        "prox_logp": None if decoupled else old_logp,
    }
    entropy = torch.zeros_like(logprobs)
    if named:
        config = PPOActorConfig(
            use_decoupled_loss=decoupled,
            prox_logp_method=method,
            ppo_n_minibatches=1,
            losses={"policy": LossTermConfig(implementation="policy")},
        )
        step = ActorLoss(config).prepare(data).for_steps([data])[0]
        with (
            patch("areal.trainer.ppo.loss.stats_tracker"),
            patch("areal.trainer.ppo.loss_functions.stats_tracker"),
        ):
            loss = (
                step(logprobs, entropy, data)["policy"]
                / step.loss_weight(data)["policy"]
            )
    else:
        with patch("areal.trainer.ppo.actor.stats_tracker"):
            loss = grpo_loss_fn(
                logprobs,
                entropy,
                data,
                eps_clip=0.2,
                eps_clip_higher=None,
                c_clip=None,
                use_decoupled_loss=decoupled,
                prox_logp_method=method,
            )
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(expected_loss), rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(
        logprobs.grad, torch.tensor([[expected_grad]]), rtol=1e-6, atol=1e-7
    )
