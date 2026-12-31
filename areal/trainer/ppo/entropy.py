# SPDX-License-Identifier: Apache-2.0
"""Optional adaptive entropy regularization for Megatron actors."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from areal.api.cli_args import AdaptiveEntropyConfig, PPOActorConfig
    from areal.utils.functional.loss_aggregation import PolicyGradientReduction


class AdaptiveEntropy:
    """Adjust the entropy bonus for the next policy update.

    The target is the mean entropy in nats over accepted tokens. Below the
    target, increase the level by one increment up to the cap and apply it
    on the next update. At or above the target, decrease the level and
    temporarily disable the bonus. The level and active coefficient live
    on the actor and are restored with its optimizer state.
    """

    def __init__(self, settings: AdaptiveEntropyConfig):
        self.target = settings.target
        self.increment = settings.increment
        self.maximum = settings.maximum
        self.initial = settings.initial
        self.sync_mask: Callable[[torch.Tensor], torch.Tensor] | None = None
        self.totals: torch.Tensor | None = None
        self.load_state_dict({})

    @classmethod
    def from_config(cls, config: PPOActorConfig) -> AdaptiveEntropy | None:
        if config.adaptive_entropy is None:
            return None
        return cls(config.adaptive_entropy)

    def state_dict(self) -> dict[str, float]:
        """Snapshot the two replicated scalars at an optimizer step boundary."""
        return {"level": float(self.level), "coefficient": float(self.coefficient)}

    def load_state_dict(self, state: dict[str, float]) -> None:
        """Older checkpoints start at the configured initial value."""
        level = state["level"] if state else self.initial
        coefficient = state["coefficient"] if state else self.initial
        self.level = torch.tensor(level, dtype=torch.float32, device="cpu")
        self.coefficient = torch.tensor(coefficient, dtype=torch.float32, device="cpu")
        if not 0 <= self.coefficient <= self.level <= self.maximum:
            raise ValueError(
                "Invalid adaptive entropy state for the configured maximum"
            )
        self._active = bool(self.coefficient)
        self.totals = None

    def begin(self, device: torch.device) -> None:
        self.totals = torch.zeros(3, device=device, dtype=torch.float32)
        self.level = self.level.to(device)
        self.coefficient = self.coefficient.to(device)

    def penalty(
        self,
        entropy: torch.Tensor,
        mask: torch.Tensor,
        reduction: PolicyGradientReduction,
    ) -> torch.Tensor:
        if not entropy.requires_grad:
            raise RuntimeError("The entropy objective received detached entropy")
        assert self.totals is not None
        if mask.shape != entropy.shape:
            raise ValueError("Entropy and accepted mask must have the same shape")
        # Inactive updates already select a single replica's feedback in advance().
        if self._active and self.sync_mask is not None:
            mask = self.sync_mask(mask)
        h = entropy if self._active else entropy.detach()
        entropy_sum = torch.where(mask, h.float(), 0.0).sum()
        # Feedback uses accepted tokens. The loss keeps the policy denominator.
        denominator = reduction.normalizer().float()
        self.totals.add_(
            torch.stack(
                (entropy_sum.detach(), mask.count_nonzero().float(), denominator)
            )
        )
        if not self._active:
            return entropy_sum.new_zeros(())
        return -self.coefficient * (entropy_sum / denominator.clamp_min(1))

    @torch.no_grad()
    def advance(
        self,
        successful: bool,
        *,
        reduce_totals: Callable[[torch.Tensor], None] | None = None,
    ) -> dict[str, torch.Tensor]:
        assert self.totals is not None
        if reduce_totals is not None:
            reduce_totals(self.totals)
        total, count, denominator = self.totals.unbind()
        mean = total / count.clamp_min(1)
        low = mean < self.target
        used = self.coefficient
        loss = (
            -used * (total / denominator.clamp_min(1))
            if self._active
            else total.new_zeros(())
        )
        if successful:
            valid = (count > 0) & torch.isfinite(mean)
            level = (
                self.level + torch.where(low, self.increment, -self.increment)
            ).clamp(0, self.maximum)
            self.level = torch.where(valid, level, self.level)
            self.coefficient = torch.where(valid, torch.where(low, level, 0.0), used)
            # Read the gate once at the update boundary, never per microbatch.
            self._active = bool(self.coefficient)
        self.totals = None
        return {
            "entropy_alpha": used,
            "entropy_alpha_next": self.coefficient,
            "entropy_level_next": self.level,
            "entropy_accepted": mean,
            "entropy_accepted_tokens": count,
            "entropy_loss": loss,
        }
