# SPDX-License-Identifier: Apache-2.0
"""Optional adaptive entropy regularization for Megatron PPO updates."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from areal.api.cli_args import PPOActorConfig
    from areal.utils.functional.loss_aggregation import PolicyGradientReduction


class AdaptiveEntropy:
    """Adjust the entropy bonus for the next successful PPO update.

    The target is the mean entropy in nats over accepted tokens. Below the
    target, increase the level by one increment up to the cap and apply it
    on the next update. At or above the target, decrease the level and
    temporarily disable the bonus. The level and active coefficient live
    on the actor and are reset to the initial value when it is recreated.
    """

    def __init__(self, target: float, increment: float, maximum: float, initial: float):
        if not all(math.isfinite(x) for x in (target, increment, maximum, initial)):
            raise ValueError("Entropy settings must be finite")
        if target <= 0 or not 0 < increment <= maximum or not 0 <= initial <= maximum:
            raise ValueError("Invalid entropy target, increment, cap or initial value")
        self.target = target
        self.increment = increment
        self.maximum = maximum
        self.initial = initial
        self.level: torch.Tensor | None = None
        self.coefficient: torch.Tensor | None = None
        self.totals: torch.Tensor | None = None

    @classmethod
    def from_env(cls, config: PPOActorConfig) -> AdaptiveEntropy | None:
        """Opt in on the actor workers by setting AREAL_PPO_ENTROPY_TARGET.

        The INCREMENT, MAX and INITIAL settings use the same prefix.
        The defaults are experimental and should be tuned for each task.
        """
        target = os.getenv("AREAL_PPO_ENTROPY_TARGET")
        if target is None:
            return None
        if config.losses or config.use_score_centering:
            raise ValueError(
                "Adaptive entropy cannot be combined with named losses or score centering"
            )
        if (
            not config.backend.startswith("megatron:")
            or not config.megatron.entropy_requires_grad
            or config.megatron.lm_head_loss_chunk_size
            or config.loss_aggregation != "token_mean"
            or config.ppo_n_minibatches != 1
            or config.enable_tree_training
        ):
            raise ValueError(
                "Entropy floor requires ordinary differentiable Megatron logits, token_mean and one PPO minibatch"
            )
        return cls(
            float(target),
            float(os.getenv("AREAL_PPO_ENTROPY_INCREMENT", "0.005")),
            float(os.getenv("AREAL_PPO_ENTROPY_MAX", "0.02")),
            float(os.getenv("AREAL_PPO_ENTROPY_INITIAL", "0")),
        )

    def begin(self, device: torch.device) -> None:
        self.totals = torch.zeros(3, device=device, dtype=torch.float32)
        if self.level is None:
            self.level = self.totals.new_tensor(self.initial)
            self.coefficient = self.level

    def penalty(
        self,
        entropy: torch.Tensor,
        mask: torch.Tensor,
        reduction: PolicyGradientReduction,
    ) -> torch.Tensor:
        if not entropy.requires_grad:
            raise RuntimeError("The entropy objective received detached entropy")
        assert self.totals is not None and self.coefficient is not None
        h = entropy.float()
        # The control signal uses accepted tokens, the gradient keeps the PPO denominator.
        self.totals.add_(
            torch.stack(
                (
                    torch.where(mask, h.detach(), 0.0).sum(),
                    mask.count_nonzero().float(),
                    reduction.normalizer().float(),
                )
            )
        )
        return -self.coefficient * reduction.aggregate(h, mask)

    @torch.no_grad()
    def finish_megatron(self, successful: bool) -> dict[str, torch.Tensor]:
        from megatron.core import parallel_state as mpu

        assert self.totals is not None
        # CP reconstruction and TP softmax already expose the complete sequence
        # and vocabulary. Only the last stage has accumulated the loss.
        dist.all_reduce(self.totals, group=mpu.get_data_parallel_group())
        dist.broadcast(
            self.totals,
            src=mpu.get_pipeline_model_parallel_last_rank(),
            group=mpu.get_pipeline_model_parallel_group(),
        )
        return self.advance(successful)

    @torch.no_grad()
    def advance(self, successful: bool) -> dict[str, torch.Tensor]:
        assert (
            self.totals is not None
            and self.level is not None
            and self.coefficient is not None
        )
        total, count, denominator = self.totals.unbind()
        mean = total / count.clamp_min(1)
        low = mean < self.target
        used = self.coefficient
        if successful:
            valid = (count > 0) & torch.isfinite(mean)
            level = (
                self.level + torch.where(low, self.increment, -self.increment)
            ).clamp(0, self.maximum)
            self.level = torch.where(valid, level, self.level)
            self.coefficient = torch.where(valid, torch.where(low, level, 0.0), used)
        self.totals = None
        return {
            "entropy_alpha": used,
            "entropy_alpha_next": self.coefficient,
            "entropy_level_next": self.level,
            "entropy_accepted": mean,
            "entropy_accepted_tokens": count,
            "entropy_loss": -used * total / denominator.clamp_min(1),
        }
