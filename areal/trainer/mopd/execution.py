# SPDX-License-Identifier: Apache-2.0

"""Static execution planning for optional MOPD objectives."""

from __future__ import annotations

from dataclasses import dataclass

from areal.api.cli_args import PPOConfig


@dataclass(frozen=True)
class MOPDExecutionPlan:
    """Infrastructure and objective phases required by configured coefficients."""

    requires_teacher_scoring: bool
    requires_rl: bool
    requires_critic: bool
    requires_ref: bool
    requires_prox_logp: bool

    @classmethod
    def from_config(cls, config: PPOConfig) -> MOPDExecutionPlan | None:
        """Derive one immutable plan before any engines are initialized."""
        if config.mopd is None:
            return None
        requires_rl = config.mopd.loss.rl_coefficient > 0
        distillation_enabled = config.mopd.loss.distillation_coefficient > 0
        if distillation_enabled and config.actor.losses:
            from areal.trainer.ppo.loss import ActorLoss
            from areal.trainer.ppo.loss_functions import mopd_loss

            requires_distillation_filter = any(
                term.function.func is mopd_loss
                and term.function.keywords["rejection_sampling"] is not None
                for term in ActorLoss(config.actor).terms
            )
        else:
            requires_distillation_filter = distillation_enabled and (
                config.actor.m2_threshold is not None
                or config.actor.rejection_sampling is not None
            )
        requires_ref = config.ref is not None and (
            (requires_rl and config.actor.kl_ctl > 0) or config.actor.use_kl_loss
        )
        if (
            distillation_enabled
            and requires_ref
            and config.ref is not None
            and config.ref._version != "v1"
        ):
            raise ValueError(
                "mopd with both teacher scoring and reference scoring currently "
                "requires ref._version='v1'"
            )
        return cls(
            requires_teacher_scoring=distillation_enabled,
            requires_rl=requires_rl,
            requires_critic=requires_rl and config.critic is not None,
            requires_ref=requires_ref,
            requires_prox_logp=(
                (requires_rl or requires_distillation_filter)
                and config.actor.should_compute_prox_logp()
            ),
        )
