# SPDX-License-Identifier: Apache-2.0

"""Static execution planning for optional MOPD objectives."""

from __future__ import annotations

from dataclasses import dataclass

from areal.api.cli_args import PPOConfig, RejectionSamplingConfig


def _requires_rejection_mask(
    rejection_sampling: RejectionSamplingConfig | None,
) -> bool:
    """Return True when rejection sampling mutates loss_mask rather than weights."""
    return rejection_sampling is not None and rejection_sampling.action == "mask"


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
            from areal.trainer.ppo.loss_functions import mopd_loss, reference_kl_loss

            actor_loss = ActorLoss(config.actor)
            if not requires_rl:
                actor_loss.bind_pure_mopd_rejection()
            requires_auxiliary_filter = any(
                term.function.func in (mopd_loss, reference_kl_loss)
                and _requires_rejection_mask(
                    term.function.keywords["rejection_sampling"]
                )
                for term in actor_loss.terms
            )
        else:
            requires_auxiliary_filter = distillation_enabled and (
                config.actor.m2_threshold is not None
                or _requires_rejection_mask(config.actor.rejection_sampling)
            )
        requires_ref = config.ref is not None and (
            (requires_rl and config.actor.kl_ctl > 0)
            or config.actor.uses_explicit_kl_loss()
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
                (requires_rl or requires_auxiliary_filter)
                and config.actor.should_compute_prox_logp()
            ),
        )
