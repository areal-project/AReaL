# SPDX-License-Identifier: Apache-2.0

import functools
import math
from contextlib import contextmanager
from typing import Any

import torch

from areal.api import TrainEngine
from areal.api.cli_args import MOPDLossConfig, PPOActorConfig, RejectionSamplingConfig
from areal.engine.core import stage_batch_for_engine
from areal.engine.r3.transport import (
    clear_engine_r3_side_channel,
    localize_r3_tensor,
    pop_r3_tensors,
    set_engine_r3_side_channel,
)
from areal.infra import TrainController
from areal.infra.rpc.serialization import serialize_value
from areal.trainer.mopd.loss import compose_mopd_loss
from areal.trainer.mopd.targets import aggregate_mopd_targets
from areal.trainer.ppo import policy_loss
from areal.trainer.ppo.advantage import (
    AdvantageInputs,
    _get_truncated_mask,
    resolve_advantage_fn,
    validate_advantage_result,
)
from areal.trainer.ppo.advantage_algorithms import (
    _shape_advantages_with_gvpo as _shape_advantages_with_gvpo,
)
from areal.trainer.ppo.advantage_algorithms import (
    _shape_advantages_with_process_weighting as _shape_advantages_with_process_weighting,
)
from areal.trainer.ppo.loss import ActorLoss
from areal.trainer.ppo.loss_functions import mopd_loss
from areal.trainer.ppo.loss_functions import policy_loss as policy_token_loss
from areal.trainer.ppo.loss_reduction import (
    PreparedLossStep,
    prepare_policy_gradient_batch,
)
from areal.trainer.ppo.policy_loss import (
    _apply_m2po_masking as _apply_m2po_masking,
)
from areal.trainer.ppo.policy_loss import (
    _get_m2po_loss_mask as _get_m2po_loss_mask,
)
from areal.trainer.ppo.policy_loss import (
    _resolve_proximal_logp as _resolve_proximal_logp,
)
from areal.trainer.ppo.policy_loss import (
    compute_policy_surrogate,
)
from areal.trainer.ppo.policy_loss import (
    compute_prox_logp_approximations as compute_prox_logp_approximations,
)
from areal.trainer.ppo.stats import (
    infer_token_denominator,
    log_arena_stream_training_counts,
)
from areal.trainer.ppo.turn_utils import align_turn_ids, turn_start_mask
from areal.utils import logging, stats_tracker
from areal.utils.constants import (
    PROX_APPROX_METHOD_LOGLINEAR,
    PROX_LOGP_METHOD_LOGLINEAR,
    PROX_LOGP_METHOD_METRICS,
    PROX_LOGP_METHOD_RECOMPUTE,
)
from areal.utils.data import (
    TrajBatchMeta,
    batched_call,
    concat_batch,
    is_multi_modal_key,
    split_training_batch_into_microbatches,
)
from areal.utils.functional import (
    apply_rejection_sampling,
)
from areal.utils.functional.loss_aggregation import (
    LossAggregationMode,
    PolicyGradientReduction,
    TokenMean,
)
from areal.utils.perf_tracer import trace_perf
from areal.utils.score_centering import resolve_score_centering_rejection
from areal.utils.stats_tracker import ReduceType
from areal.v2.training_service.controller.controller import (
    GatewayTrainController,
)

logger = logging.getLogger("PPOActor")


def _group_training_metrics(
    loss_mask: torch.Tensor,
    group_sizes: list[int],
    logical_group_sizes: list[int] | None = None,
    loss_aggregation: LossAggregationMode = "token_mean",
    *,
    turn_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = loss_mask.shape[0]
    if any(size < 1 for size in group_sizes) or sum(group_sizes) != batch_size:
        raise ValueError(
            f"group_sizes must be positive and sum to batch size {batch_size}, "
            f"got {group_sizes}"
        )

    group_starts = torch.zeros(batch_size, dtype=torch.bool, device=loss_mask.device)
    usable_group_sizes = torch.zeros(
        batch_size, dtype=torch.float32, device=loss_mask.device
    )
    group_loss_weights = torch.zeros_like(usable_group_sizes)
    sizes = torch.tensor(group_sizes, dtype=torch.long, device=loss_mask.device)
    ends = sizes.cumsum(0)
    starts = ends - sizes
    token_counts = loss_mask.reshape(batch_size, -1).sum(1, dtype=torch.float32)
    if loss_aggregation == "turn_mean":
        if turn_ids is None:
            raise ValueError("turn_mean requires token-aligned rollout turn_ids")
        unit_counts = turn_start_mask(loss_mask, align_turn_ids(turn_ids)).sum(
            1, dtype=torch.float32
        )
    else:
        unit_counts = (
            token_counts
            if loss_aggregation == "token_mean"
            else (token_counts > 0).float()
        )
    cumulative_units = torch.nn.functional.pad(unit_counts.cumsum(0), (1, 0))

    group_starts[starts] = True
    usable_group_sizes[starts] = torch.tensor(
        logical_group_sizes if logical_group_sizes is not None else group_sizes,
        dtype=usable_group_sizes.dtype,
        device=loss_mask.device,
    )
    weights = cumulative_units[ends] - cumulative_units[starts]
    if loss_aggregation == "prompt_mean":
        weights = (weights > 0).float()
    group_loss_weights[starts] = weights
    return group_starts, usable_group_sizes, group_loss_weights


def _infer_prompt_lens(
    attention_mask: torch.Tensor, loss_mask: torch.Tensor
) -> torch.Tensor:
    """Return the index of the first generated token for each trajectory.

    ``loss_mask`` arrives rolled left by one (see ``_compute_advantages``), so it
    marks the position that *predicts* each generated token. Undo the roll before
    locating the first one, otherwise every prompt length comes out one short.
    """
    loss_mask_long = torch.roll(loss_mask.long(), shifts=1, dims=-1)
    first_gen_idx = loss_mask_long.argmax(dim=-1)
    has_gen = loss_mask_long.any(dim=-1)
    return torch.where(has_gen, first_gen_idx, attention_mask.long().sum(-1))


class PPOActor:
    def __init__(self, config: PPOActorConfig, engine: TrainEngine):
        self.config = config
        self.engine = engine

        self.advantage_fn = resolve_advantage_fn(config)
        self.actor_loss = ActorLoss(config) if config.losses else None

        self.temperature = config.temperature

        self.m2_threshold = config.m2_threshold
        self._mopd_loss_config: MOPDLossConfig | None = None

        # Log critical GSPO/GRPO configuration for reproducibility
        self._log_configuration()

    def configure_mopd_loss(self, config: MOPDLossConfig) -> None:
        """Bind static MOPD loss settings once on each actor worker."""
        if self.config.use_score_centering:
            raise ValueError("Score centering with distillation is not supported.")
        if (
            not self.config.losses
            and config.distillation_coefficient != 0
            and self.config.loss_aggregation != "token_mean"
        ):
            raise ValueError(
                "MOPD distillation is only supported with "
                "loss_aggregation='token_mean'."
            )
        if self.config.losses:
            terms = self.actor_loss.terms
            has_mopd = any(term.function.func is mopd_loss for term in terms)
            has_policy = any(term.function.func is policy_token_loss for term in terms)
            if has_mopd != (config.distillation_coefficient != 0):
                raise ValueError(
                    "Named MOPD terms must agree with whether teacher targets are enabled"
                )
            if has_policy and config.rl_coefficient == 0:
                raise ValueError(
                    "A named policy loss requires MOPD RL advantage preparation"
                )
        if self._mopd_loss_config is not None and self._mopd_loss_config != config:
            raise RuntimeError("MOPD loss configuration is already bound")
        if self.config.losses:
            self.actor_loss.bind_mopd_importance_cap(config.importance_ratio_cap)
        self._mopd_loss_config = config

    def _log_configuration(self):
        """Log PPO configuration including how proximal policy is computed."""
        config = self.config

        logger.info("=" * 70)
        logger.info("PPOActor Configuration")
        logger.info("=" * 70)

        # Log PPO mode and proximal policy computation
        if config.use_score_centering:
            logger.info(
                "Mode: REINFORCE with score centering (sampler behavior probabilities)"
            )
            sc_options = resolve_score_centering_rejection(config.rejection_sampling)
            if "icepop_bounds" in sc_options:
                logger.info(
                    f"  IcePop weighted-score centering, bounds={sc_options['icepop_bounds']}"
                )
            elif "tis_cap" in sc_options:
                logger.info(
                    f"  TIS weighted-score centering, cap={sc_options['tis_cap']}"
                )
        elif not config.use_decoupled_loss:
            logger.info("Mode: Standard PPO (on-policy)")
            if config.recompute_logprob:
                logger.info("  old_logp (π_old): RECOMPUTED from current policy")
            else:
                logger.info(
                    "  old_logp (π_old): FROM INFERENCE (cached during rollout)"
                )
        else:
            logger.info("Mode: Decoupled PPO (off-policy)")
            logger.info("  log_p_behave (π_behave): FROM INFERENCE (behavior policy)")

            # Log proximal policy computation method
            method_descriptions = {
                PROX_LOGP_METHOD_RECOMPUTE: "RECOMPUTED via forward pass (standard decoupled PPO)",
                PROX_LOGP_METHOD_LOGLINEAR: "LOG-LINEAR APPROXIMATION (no forward pass)",
                PROX_LOGP_METHOD_METRICS: "RECOMPUTED + APPROXIMATION METRICS (for evaluation)",
            }
            desc = method_descriptions.get(
                config.prox_logp_method, f"UNKNOWN ({config.prox_logp_method})"
            )
            logger.info(f"  Proximal policy (π_prox): {desc}")

            logger.info("  log_p_theta (π_θ): TRAINING FORWARD PASS (current policy)")

            if config.rejection_sampling is not None:
                rs = config.rejection_sampling
                logger.info(
                    f"  Rejection sampling: level={rs.level}, metric={rs.metric}, "
                    f"action={rs.action}, upper={rs.upper}"
                    + (f", lower={rs.lower}" if rs.lower is not None else "")
                    + (f", agg={rs.agg}" if rs.level == "sequence" else "")
                )

        # Log other critical config
        logger.info("=" * 70)
        logger.info("Training Parameters:")
        logger.info(
            f"  importance_sampling_level: {getattr(config, 'importance_sampling_level', 'token')}"
        )
        logger.info(
            f"  adv_norm: {config.adv_norm if config.adv_norm else 'DISABLED (None)'}"
        )
        logger.info(
            f"  reward_norm: {config.reward_norm if config.reward_norm else 'DISABLED (None)'}"
        )
        logger.info(f"  gae_lambda: {config.gae_lambda}")
        logger.info(f"  gae_timestep_unit: {config.gae_timestep_unit}")
        logger.info(f"  eps_clip: {config.eps_clip}")
        logger.info("=" * 70)

    @trace_perf("ppo_actor.compute_logp", category="compute")
    @torch.no_grad()
    def compute_logp(self, data: list[dict[str, Any]]) -> list[torch.Tensor] | None:
        return batched_call(self._compute_logp, data)

    def _engine_r3_enabled(self) -> bool:
        return bool(getattr(self.engine, "_r3_enabled", False))

    @contextmanager
    def _r3_side_channel(
        self,
        routed_experts: Any | None,
        routing_valid: Any | None,
    ):
        has_r3_data = routed_experts is not None or routing_valid is not None
        if has_r3_data:
            if not self._engine_r3_enabled():
                raise ValueError(
                    "Received routed_experts but actor engine R3 replay is not enabled."
                )
            if routed_experts is None or routing_valid is None:
                raise ValueError(
                    "Both routed_experts and r3_routing_valid are required for R3."
                )
            set_engine_r3_side_channel(self.engine, routed_experts, routing_valid)
        try:
            yield
        finally:
            if has_r3_data:
                clear_engine_r3_side_channel(self.engine)

    def _compute_logp(self, data: dict[str, Any]) -> torch.Tensor | None:
        stage_batch_for_engine(data, self.engine)
        routed_experts, routing_valid = pop_r3_tensors(data)
        r3_enabled = routed_experts is not None and routing_valid is not None
        self.engine.eval()
        try:
            with self._r3_side_channel(routed_experts, routing_valid):
                logp = self.engine.forward(
                    input_=data,
                    aggregate_fn=lambda xs: torch.cat(xs, dim=-1),
                )
                self._log_r3_rollout_train_logp_stats(
                    train_logp=logp,
                    data=data,
                    r3_enabled=r3_enabled,
                )
                return logp
        finally:
            if routed_experts is not None:
                data["routed_experts"] = routed_experts
            if routing_valid is not None:
                data["r3_routing_valid"] = routing_valid

    def _log_r3_rollout_train_logp_stats(
        self,
        *,
        train_logp: torch.Tensor | None,
        data: dict[str, Any],
        r3_enabled: bool,
    ) -> None:
        if (
            train_logp is None
            or "logprobs" not in data
            or "loss_mask" not in data
            or not torch.is_tensor(data["logprobs"])
            or not torch.is_tensor(data["loss_mask"])
        ):
            return

        rollout_logp = torch.roll(data["logprobs"], shifts=-1, dims=-1).to(
            train_logp.device
        )
        loss_mask = torch.roll(data["loss_mask"].bool(), shifts=-1, dims=-1).to(
            train_logp.device
        )
        if loss_mask.shape[-1] > 0:
            loss_mask[..., -1] = False
        if (
            train_logp.shape != rollout_logp.shape
            or train_logp.shape != loss_mask.shape
        ):
            logger.warning(
                "Skipping R3 rollout/train logp metrics due to shape mismatch: "
                f"train_logp={tuple(train_logp.shape)}, "
                f"rollout_logp={tuple(rollout_logp.shape)}, "
                f"loss_mask={tuple(loss_mask.shape)}."
            )
            return

        delta = (train_logp.detach().float() - rollout_logp.detach().float()).detach()
        with stats_tracker.scope("compute_logp"):
            with stats_tracker.scope("r3"):
                stats_tracker.scalar(enabled=float(r3_enabled))
                stats_tracker.stat_compact(
                    loss_mask,
                    ReduceType.SUM,
                    n_valid_tokens=torch.ones_like(delta),
                )
                stats_tracker.stat_compact(
                    loss_mask,
                    ReduceType.AVG_MIN_MAX,
                    rollout_train_k3_kl=torch.expm1(delta) - delta,
                    rollout_train_extreme_frac_tau2=(
                        delta.abs() > math.log(2.0)
                    ).float(),
                    rollout_train_extreme_frac_tau5=(
                        delta.abs() > math.log(5.0)
                    ).float(),
                    rollout_train_logp_abs_diff=delta.abs(),
                    rollout_train_logp_sq_diff=delta.square(),
                )

    def aggregate_mopd_targets(
        self,
        data: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]] | None:
        """Fetch-localized teacher contributions and create actor-owned targets."""
        return aggregate_mopd_targets(data)

    def assert_mopd_runtime_topology(self) -> None:
        """Validate the live Megatron process groups used for MOPD scoring."""
        self.engine.assert_mopd_runtime_topology()

    @trace_perf("ppo_actor.compute_advantages", category="compute")
    def compute_advantages(
        self,
        data: list[dict[str, Any]],
        *,
        advantage_shaping_mode: str = "additive",
        gvpo_negative_scale: float = 0.2,
        gvpo_zero_penalty: float = 0.4,
        gvpo_zero_eps: float = 1e-6,
    ) -> list[dict[str, Any]]:
        compute_fn = functools.partial(
            self._compute_advantages,
            advantage_shaping_mode=advantage_shaping_mode,
            gvpo_negative_scale=gvpo_negative_scale,
            gvpo_zero_penalty=gvpo_zero_penalty,
            gvpo_zero_eps=gvpo_zero_eps,
        )
        return batched_call(compute_fn, data, pass_meta=True)

    @trace_perf("ppo_actor.prepare_mopd_batch", category="compute")
    def prepare_mopd_batch(self, data: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Align pure-distillation inputs without computing rewards or GAE."""
        return batched_call(self._prepare_mopd_batch, data)

    def _prepare_mopd_batch(self, data: dict[str, Any]) -> dict[str, Any]:
        if self._mopd_loss_config is None:
            raise RuntimeError("MOPD loss configuration is not bound")
        if self._mopd_loss_config.rl_coefficient != 0:
            raise RuntimeError("prepare_mopd_batch is only valid for pure distillation")
        if "mopd_teacher_logp_sum" not in data:
            raise RuntimeError("Pure MOPD distillation requires teacher targets")
        data["input_token_loss_mask"] = data["loss_mask"].bool()
        loss_mask = torch.roll(data["loss_mask"].float(), shifts=-1, dims=-1)
        behavior_logp = torch.roll(data["logprobs"], shifts=-1, dims=-1)
        data["mopd_behavior_logprobs"] = (behavior_logp * loss_mask).detach()
        data["logprobs"] = behavior_logp * loss_mask
        data["loss_mask"] = loss_mask
        return data

    def _compute_advantages(
        self,
        data: dict[str, Any],
        meta: TrajBatchMeta | None = None,
        *,
        advantage_shaping_mode: str = "additive",
        gvpo_negative_scale: float = 0.2,
        gvpo_zero_penalty: float = 0.4,
        gvpo_zero_eps: float = 1e-6,
    ) -> dict[str, Any]:
        task_rewards = data["rewards"]
        result = self.advantage_fn(
            AdvantageInputs(
                data=data,
                config=self.config,
                meta=meta,
                process_implementation=advantage_shaping_mode,
                process_kwargs={
                    "negative_scale": gvpo_negative_scale,
                    "zero_penalty": gvpo_zero_penalty,
                    "zero_eps": gvpo_zero_eps,
                },
            )
        )
        updates = validate_advantage_result(result, data)
        # Training diagnostics use task scores even when the loss uses shaped rewards.
        if result.rewards is not task_rewards and data.get("original_rewards") is None:
            updates["original_rewards"] = task_rewards
        data.update(updates)
        if self.config.use_score_centering:
            for key in ("sampler_head_ids", "sampler_head_logprobs"):
                if key not in data:
                    raise ValueError(
                        "Score centering requires SGLang sampler heads on every trajectory."
                    )
                if (
                    data[key].ndim != 3
                    or data[key].shape[:2] != data["input_ids"].shape
                ):
                    raise ValueError(
                        "Sampler heads must have shape [batch, sequence, head_width]."
                    )
                data[key] = torch.roll(data[key], shifts=-1, dims=1)
        return data

    @trace_perf("ppo_actor.ppo_update", category="compute")
    @stats_tracker.scope_func_wrapper("ppo_actor")
    def ppo_update(
        self,
        data: list[dict[str, Any]],
        *,
        max_head_offpolicyness: int | None = None,
    ) -> None:
        batched, meta = concat_batch(data)
        self._ppo_update(batched, meta, max_head_offpolicyness=max_head_offpolicyness)
        log_arena_stream_training_counts(meta, batched["loss_mask"])

    def _ppo_update(
        self,
        data: dict[str, Any],
        meta: TrajBatchMeta | None = None,
        *,
        max_head_offpolicyness: int | None = None,
    ) -> None:
        if (
            not self.config.losses
            and self.config.loss_aggregation != "token_mean"
            and (
                data.get("teacher_logp") is not None
                or data.get("mopd_teacher_logp_sum") is not None
                or (
                    self._mopd_loss_config is not None
                    and self._mopd_loss_config.distillation_coefficient != 0
                )
            )
        ):
            raise ValueError(
                "Distillation is only supported with loss_aggregation='token_mean'."
            )
        attn_mask = data["attention_mask"]
        loss_mask = data["loss_mask"]
        reward_score = data["rewards"]
        seqlens = attn_mask.sum(-1)

        ########## Logging code starts ##########
        task_reward = (
            data["original_rewards"].float()
            if "original_rewards" in data
            else reward_score.float()
        )
        result_denominators = {
            "correct_n_seqs": (task_reward > 0).bool(),
            "incorrect_n_seqs": (task_reward <= 0).bool(),
        }
        if self.config.log_agent_stats:
            if "begin_of_trajectory" not in data:
                raise RuntimeError(
                    "'begin_of_trajectory' is expected to log agent statistics"
                )
            if len(self.config.log_agent_stats_keys) == 0:
                raise RuntimeError(
                    "`log_agent_stats_keys` should not be empty when log_agent_stats=True"
                )
            agent_denominator = (data["begin_of_trajectory"] > 0).bool()
            result_denominators["agent"] = agent_denominator
        global_denominators = dict(
            n_seqs=torch.ones_like(reward_score, dtype=torch.bool),
            n_tokens=infer_token_denominator(data, loss_mask),
            n_valid_tokens=loss_mask.bool(),
            **result_denominators,
        )
        group_metrics = None
        if meta is not None:
            group_metrics = _group_training_metrics(
                loss_mask,
                meta.traj_group_sizes,
                meta.logical_group_sizes,
                "token_mean"
                if self.config.losses
                and self.config.loss_aggregation == "turn_mean"
                and "turn_ids" not in data
                else self.config.loss_aggregation,
                turn_ids=data.get("turn_ids"),
            )
            global_denominators["n_groups"] = group_metrics[0]
        stats_tracker.denominator(**global_denominators)
        stats_tracker.stat(
            correct_seq_len=seqlens.float(), denominator="correct_n_seqs"
        )
        stats_tracker.stat(
            incorrect_seq_len=seqlens.float(), denominator="incorrect_n_seqs"
        )

        pure_mopd_distillation = (
            self._mopd_loss_config is not None
            and self._mopd_loss_config.rl_coefficient == 0
        )
        if not pure_mopd_distillation:
            stats_tracker.stat(
                advantages=data["advantages"],
                kl_rewards=data["kl_rewards"],
                final_reward=data["tot_rewards"],
                denominator="n_valid_tokens",
            )
            stats_tracker.stat_compact(
                loss_mask.bool(),
                ReduceType.AVG,
                advantage_positive_fraction=(data["advantages"] > 0).float(),
                advantage_negative_fraction=(data["advantages"] < 0).float(),
                advantage_zero_fraction=(data["advantages"] == 0).float(),
            )

        prompt_lens = _infer_prompt_lens(data["attention_mask"], data["loss_mask"])
        seq_truncated_mask = _get_truncated_mask(data, seqlens)
        seq_stats = dict(
            no_eos_ratios=seq_truncated_mask.float(),
            task_reward=task_reward,
            prompt_len=prompt_lens.float(),
            seq_len=seqlens.float(),
        )
        stats_tracker.stat(**seq_stats, denominator="n_seqs")
        if "versions" in data:
            # Both regular advantage preprocessing and pure MOPD retain raw
            # token-position versions. Align only the diagnostic copy here;
            # changing proximal approximation requires separate validation.
            metric_versions = torch.roll(data["versions"], shifts=-1, dims=-1)
            metric_versions[..., -1] = -1
            with stats_tracker.scope("update"):
                _log_version_staleness_stats(
                    metric_versions, self.engine.get_version(), loss_mask.bool()
                )
                _log_policy_version_age_distribution(
                    metric_versions, self.engine.get_version(), loss_mask.bool()
                )
        if group_metrics is not None:
            group_starts, usable_group_sizes, group_loss_weights = group_metrics
            stats_tracker.stat(
                usable_group_size=usable_group_sizes,
                group_loss_weight=group_loss_weights,
                denominator="n_groups",
            )
            for group_size in sorted(set(meta.logical_group_sizes)):
                denominator = f"n_groups_size_{group_size}"
                stats_tracker.denominator(
                    **{denominator: group_starts & (usable_group_sizes == group_size)}
                )
                stats_tracker.stat(
                    denominator=denominator,
                    **{f"group_loss_weight_size_{group_size}": group_loss_weights},
                )
        scalars = dict(
            mask_no_eos_with_zero=self.config.mask_no_eos_with_zero,
            eps_clip=self.config.eps_clip,
        )
        if self.config.c_clip is not None:
            scalars["c_clip"] = self.config.c_clip
            scalars["use_dual_clip"] = 1
        else:
            scalars["use_dual_clip"] = 0
        if self.config.rejection_sampling is not None:
            rs = self.config.rejection_sampling
            scalars["rs_upper"] = rs.upper
            if rs.lower is not None:
                scalars["rs_lower"] = rs.lower
        stats_tracker.scalar(**scalars)

        if self.config.log_agent_stats:
            stats_tracker.stat(
                **{k: data[k].float() for k in self.config.log_agent_stats_keys},
                denominator="agent",
            )
        ########## Logging code ends ##########

        if max_head_offpolicyness is not None:
            version_mask, aligned_versions = _policy_version_loss_mask(
                data.get("versions"),
                loss_mask,
                self.engine.get_version(),
                max_head_offpolicyness,
            )
            # Keep original masks for reduction denominators and input-token
            # provenance. This extra numerator mask travels through packing/CP.
            data["policy_version_mask"] = version_mask
            # MCore derives MTP targets from input_ids and rolls once for the
            # first target, then once per prediction layer. Keep input-token
            # provenance here; the forward path applies those rolls itself.
            versions = data["versions"].to(torch.int64)
            data["mtp_version_mask"] = (versions >= 0) & (
                self.engine.get_version() - versions <= max_head_offpolicyness
            )
            with stats_tracker.scope("update"):
                stats_tracker.stat_compact(
                    loss_mask.bool(),
                    ReduceType.AVG,
                    version_filtered_fraction=(~version_mask).float(),
                )
                with stats_tracker.scope("version_filtered"):
                    _log_version_staleness_stats(
                        aligned_versions, self.engine.get_version(), version_mask
                    )

        # Pop keys that are no longer needed after advantage computation
        # Note: "versions" is kept if needed for approximation/metrics in loss function
        for key in [
            "rewards",
            "tot_rewards",
            "kl_rewards",
            "is_truncated",
            "token_rewards",
        ]:
            data.pop(key, None)
        # Megatron keeps the full batch on CPU and streams only the current
        # microbatch to the accelerator. Stage before the outer PPO split so
        # that split does not retain every optimizer minibatch on GPU.
        if self.config.losses:
            prepared_loss = self.actor_loss.prepare(
                data,
                group_sizes=meta.traj_group_sizes if meta is not None else None,
            )
        else:
            prepared_loss = prepare_policy_gradient_batch(
                data,
                mode=self.config.loss_aggregation,
                divisor=self.config.loss_aggregation_divisor,
                group_sizes=meta.traj_group_sizes if meta is not None else None,
            )
        stage_batch_for_engine(data, self.engine)
        # NOTE: calling engine.train() is critical to enabling gradient checkpointing
        self.engine.train()
        routed_experts, routing_valid = pop_r3_tensors(data)
        if routed_experts is not None:
            batch_size, seq_len = data["input_ids"].shape
            data["_r3_row_indices"] = (
                torch.arange(
                    batch_size,
                    device=data["input_ids"].device,
                    dtype=torch.long,
                )
                .unsqueeze(1)
                .expand(-1, seq_len)
            )
        mb_inputs = split_training_batch_into_microbatches(
            data,
            n_mbs=self.config.ppo_n_minibatches,
            group=self.engine.data_parallel_group,
        )
        data.pop("_r3_row_indices", None)
        r3_mb_inputs = self._split_r3_minibatches(
            routed_experts, routing_valid, mb_inputs
        )

        loss_steps = prepared_loss.for_steps(
            mb_inputs,
            dp_group=self.engine.data_parallel_group,
            device=self.engine.device,
        )

        with stats_tracker.scope("update"):
            # Get current version for proximal approximation metrics
            current_version = self.engine.get_version()
            for mb, r3_mb, loss_step in zip(
                mb_inputs, r3_mb_inputs, loss_steps, strict=True
            ):
                if self.config.losses:
                    loss_fn = functools.partial(
                        loss_step, current_version=current_version
                    )
                else:
                    loss_fn = functools.partial(
                        grpo_loss_fn,
                        use_score_centering=self.config.use_score_centering,
                        eps_clip=self.config.eps_clip,
                        eps_clip_higher=self.config.eps_clip_higher,
                        c_clip=self.config.c_clip,
                        rejection_sampling=self.config.rejection_sampling,
                        m2_threshold=self.m2_threshold,
                        importance_sampling_level=self.config.importance_sampling_level,
                        current_version=current_version,
                        prox_logp_method=self.config.prox_logp_method,
                        use_sapo_loss=self.config.use_sapo_loss,
                        sapo_tau_pos=self.config.sapo_tau_pos,
                        sapo_tau_neg=self.config.sapo_tau_neg,
                        use_cispo_loss=self.config.use_cispo_loss,
                        use_decoupled_loss=self.config.use_decoupled_loss,
                        use_kl_loss=self.config.use_kl_loss,
                        kl_loss_coef=self.config.kl_loss_coef,
                        kl_loss_type=self.config.kl_loss_type,
                        kl_loss_clip=self.config.kl_loss_clip,
                        loss_step=loss_step,
                        mopd_loss_config=self._mopd_loss_config,
                    )
                with self._r3_side_channel(*r3_mb):
                    train_stat = self.engine.train_batch(
                        mb,
                        loss_fn=loss_fn,
                        loss_weight_fn=loss_step.loss_weight,
                    )
                stats_tracker.scalar(**train_stat)

    def _split_r3_minibatches(
        self,
        routed_experts: Any | None,
        routing_valid: Any | None,
        mb_inputs: list[dict[str, Any]],
    ) -> list[tuple[Any | None, Any | None]]:
        if routed_experts is None and routing_valid is None:
            return [(None, None) for _ in mb_inputs]
        if routed_experts is None or routing_valid is None:
            raise ValueError(
                "Both routed_experts and r3_routing_valid are required for R3."
            )
        if not self._engine_r3_enabled():
            raise ValueError(
                "Received routed_experts but actor engine R3 replay is not enabled."
            )

        routed_experts = localize_r3_tensor(routed_experts)
        routing_valid = localize_r3_tensor(routing_valid)
        r3_mbs = []
        for mb in mb_inputs:
            row_indices = mb.pop("_r3_row_indices", None)
            if mb.get("_transport_dummy") is True:
                r3_mbs.append((None, None))
                continue
            if row_indices is None:
                raise RuntimeError("R3 minibatch is missing source row indices")
            indices = row_indices[:, 0]
            r3_mbs.append(
                (
                    routed_experts[indices.to(routed_experts.device)],
                    routing_valid[indices.to(routing_valid.device)],
                )
            )
        return r3_mbs


class PPOActorController(TrainController):
    def configure_mopd_loss(self, config: MOPDLossConfig) -> None:
        self._custom_function_call(
            "configure_mopd_loss", config, rpc_meta={"broadcast": True}
        )

    def compute_logp(self, *args, **kwargs):
        return self._custom_function_call(
            "compute_logp", *args, rpc_meta={"broadcast": True}, **kwargs
        )

    def compute_logp_padded(self, data: list[dict[str, Any]]):
        """Compute logp with DP/PP padding and retain dummy outputs for drain."""
        original_size = len(data)
        pp_size = self.parallel_strategy.pp_size
        min_microbatches = max(
            2 * pp_size if pp_size > 1 else 1,
            self.config.mb_spec.n_mbs,
        )
        min_items_per_dp = (
            ((min_microbatches + pp_size - 1) // pp_size)
            * pp_size
            * self.config.mb_spec.granularity
        )
        args, kwargs = self._pad_eval_dispatch_args(
            (data,),
            {},
            group_size=1,
            min_items_per_dp=min_items_per_dp,
            items_per_dp_divisor=pp_size * self.config.mb_spec.granularity,
            active_dummies=True,
        )
        results = self._custom_function_call(
            "compute_logp", *args, rpc_meta={"broadcast": True}, **kwargs
        )
        if results is None:
            return None, []
        return results[:original_size], results[original_size:]

    def compute_advantages(self, *args, **kwargs):
        if (
            self.train_alloc.backend != "megatron"
            or not args
            or not isinstance(args[0], list)
            or not all(isinstance(item, dict) for item in args[0])
        ):
            return self._custom_function_call(
                "compute_advantages", *args, rpc_meta={"broadcast": True}, **kwargs
            )

        data = args[0]
        multi_modal_payloads = [
            {key: value for key, value in item.items() if is_multi_modal_key(key)}
            for item in data
        ]
        if not any(multi_modal_payloads):
            return self._custom_function_call(
                "compute_advantages", *args, rpc_meta={"broadcast": True}, **kwargs
            )

        # Advantage computation never consumes vision inputs. Keep the original
        # RTensor references on the controller so the grouped image shards do
        # not make an unnecessary worker round trip before ppo_update.
        rpc_data = [
            {key: value for key, value in item.items() if not is_multi_modal_key(key)}
            for item in data
        ]
        results = self._custom_function_call(
            "compute_advantages",
            rpc_data,
            *args[1:],
            rpc_meta={"broadcast": True},
            **kwargs,
        )
        if not isinstance(results, list) or len(results) != len(multi_modal_payloads):
            raise RuntimeError(
                "Megatron compute_advantages returned an invalid trajectory batch: "
                f"expected {len(multi_modal_payloads)} items, got "
                f"{type(results).__name__} of length "
                f"{len(results) if isinstance(results, list) else 'unknown'}"
            )
        for result, payload in zip(results, multi_modal_payloads, strict=True):
            if not isinstance(result, dict):
                raise RuntimeError(
                    "Megatron compute_advantages returned a non-dict trajectory: "
                    f"{type(result).__name__}"
                )
            result.update(payload)
        return results

    def prepare_mopd_batch(self, *args, **kwargs):
        return self._custom_function_call(
            "prepare_mopd_batch", *args, rpc_meta={"broadcast": True}, **kwargs
        )

    def aggregate_mopd_targets(self, *args, **kwargs):
        return self._custom_function_call(
            "aggregate_mopd_targets",
            *args,
            rpc_meta={"broadcast": False},
            **kwargs,
        )

    def assert_mopd_runtime_topology(self) -> None:
        self._custom_function_call(
            "assert_mopd_runtime_topology", rpc_meta={"broadcast": False}
        )

    def ppo_update(self, *args, **kwargs) -> None:
        self._custom_function_call(
            "ppo_update", *args, rpc_meta={"broadcast": True}, **kwargs
        )


class PPOActorControllerV2(GatewayTrainController):
    def compute_logp(self, *args, **kwargs):
        payload = {
            "args": serialize_value(list(args)),
            "kwargs": serialize_value(kwargs),
        }
        return self._gateway_post_result("/ppo/actor/compute_logp", payload)

    def compute_advantages(self, *args, **kwargs):
        multi_modal_payloads = []
        if (
            self.train_alloc.backend == "megatron"
            and args
            and isinstance(args[0], list)
            and all(isinstance(item, dict) for item in args[0])
        ):
            data = args[0]
            multi_modal_payloads = [
                {key: value for key, value in item.items() if is_multi_modal_key(key)}
                for item in data
            ]
            if any(multi_modal_payloads):
                # Match v1: advantage computation never consumes vision data.
                # Keep the original references here, avoiding a worker round
                # trip and replication when the batched result is split.
                args = (
                    [
                        {
                            key: value
                            for key, value in item.items()
                            if not is_multi_modal_key(key)
                        }
                        for item in data
                    ],
                    *args[1:],
                )
        payload = {
            "args": serialize_value(list(args)),
            "kwargs": serialize_value(kwargs),
        }
        results = self._gateway_post_result("/ppo/actor/compute_advantages", payload)
        if any(multi_modal_payloads):
            if not isinstance(results, list) or len(results) != len(
                multi_modal_payloads
            ):
                raise RuntimeError(
                    "Megatron compute_advantages returned an invalid trajectory batch: "
                    f"expected {len(multi_modal_payloads)} items, got "
                    f"{type(results).__name__} of length "
                    f"{len(results) if isinstance(results, list) else 'unknown'}"
                )
            for result, mm_payload in zip(results, multi_modal_payloads, strict=True):
                if not isinstance(result, dict):
                    raise RuntimeError(
                        "Megatron compute_advantages returned a non-dict trajectory: "
                        f"{type(result).__name__}"
                    )
                result.update(mm_payload)
        return results

    def ppo_update(self, *args, **kwargs) -> None:
        payload = {
            "args": serialize_value(list(args)),
            "kwargs": serialize_value(kwargs),
        }
        self._gateway_post("/ppo/actor/update", payload)


_VALID_KL_LOSS_TYPES = ("low_var_kl", "k3", "k2", "mse")


def _compute_explicit_kl_loss(
    logprobs: torch.Tensor,
    ref_logp: torch.Tensor | None,
    kl_loss_type: str,
    loss_mask: torch.Tensor,
    pg_reduction: PolicyGradientReduction,
    kl_loss_clip: float | None = 10.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-token explicit reference-policy KL loss aggregated via pg_reduction."""
    if ref_logp is None:
        raise ValueError("use_kl_loss=True requires 'ref_logp' in the training batch")
    if ref_logp.shape != logprobs.shape:
        raise ValueError(
            f"ref_logp shape {tuple(ref_logp.shape)} must match "
            f"logprobs shape {tuple(logprobs.shape)}"
        )
    if kl_loss_type not in _VALID_KL_LOSS_TYPES:
        raise ValueError(
            f"Unsupported kl_loss_type: {kl_loss_type!r}. "
            f"Expected one of {_VALID_KL_LOSS_TYPES}."
        )
    if kl_loss_clip is not None and (
        isinstance(kl_loss_clip, bool)
        or not isinstance(kl_loss_clip, int | float)
        or not math.isfinite(kl_loss_clip)
        or kl_loss_clip <= 0
    ):
        raise ValueError(
            "kl_loss_clip must be None or a finite positive number, "
            f"got {kl_loss_clip!r}."
        )
    mask = loss_mask.bool()
    calc_dtype = torch.float64 if logprobs.dtype == torch.float64 else torch.float32
    zeros = torch.zeros_like(logprobs, dtype=calc_dtype)
    # Detach ref_logp and sanitize masked entries before nonlinear ops so
    # non-finite values at inactive positions cannot produce 0 * inf = NaN grads.
    safe_logprobs = torch.where(mask, logprobs.to(calc_dtype), zeros)
    safe_ref_logp = torch.where(mask, ref_logp.detach().to(calc_dtype), zeros)
    if kl_loss_type in ("low_var_kl", "k3"):
        log_ratio = torch.clamp(safe_ref_logp - safe_logprobs, min=-20.0, max=20.0)
        raw_token_kl = torch.exp(log_ratio) - log_ratio - 1.0
        if kl_loss_clip is not None:
            clipped_mask = (raw_token_kl.detach() > kl_loss_clip) & mask
            token_kl = torch.clamp(raw_token_kl, max=kl_loss_clip)
        else:
            clipped_mask = torch.zeros_like(mask)
            token_kl = raw_token_kl
    else:
        log_ratio = torch.clamp(safe_logprobs - safe_ref_logp, min=-20.0, max=20.0)
        token_kl = 0.5 * log_ratio.square()
        clipped_mask = torch.zeros_like(mask)
    kl_loss = pg_reduction.aggregate(token_kl, mask)
    return kl_loss, token_kl.detach(), clipped_mask


def grpo_loss_fn(
    logprobs: torch.Tensor,
    entropy: torch.Tensor,
    input_data: dict,
    eps_clip: float,
    eps_clip_higher: float | None,
    c_clip: float | None,
    rejection_sampling: RejectionSamplingConfig | None = None,
    m2_threshold: float | None = None,
    importance_sampling_level: str = "token",
    current_version: int | None = None,
    prox_logp_method: str = PROX_LOGP_METHOD_RECOMPUTE,
    use_sapo_loss: bool = False,
    sapo_tau_pos: float = 1.0,
    sapo_tau_neg: float = 1.05,
    use_cispo_loss: bool = False,
    use_decoupled_loss: bool = False,
    use_kl_loss: bool = False,
    kl_loss_coef: float = 0.0,
    kl_loss_type: str = "low_var_kl",
    kl_loss_clip: float | None = 10.0,
    loss_step: PreparedLossStep | None = None,
    mopd_loss_config: MOPDLossConfig | None = None,
    vocab_min_logits: torch.Tensor | None = None,
    vocab_max_logits: torch.Tensor | None = None,
    vocab_mean_logits: torch.Tensor | None = None,
    vocab_norm_logits: torch.Tensor | None = None,
    use_score_centering: bool = False,
    sc_correction: torch.Tensor | None = None,
):
    """Compute loss and logging stats using the actor's assembled reduction."""
    if use_score_centering and (
        mopd_loss_config is not None
        or input_data.get("mopd_teacher_logp_sum") is not None
        or input_data.get("teacher_logp") is not None
    ):
        raise ValueError("Score centering with distillation is not supported.")
    denominator_mask = input_data["loss_mask"].bool()
    pg_reduction = (
        TokenMean(denominator_mask) if loss_step is None else loss_step.bind(input_data)
    )
    loss_mask = denominator_mask
    if "policy_version_mask" in input_data:
        loss_mask = loss_mask & input_data["policy_version_mask"].bool()
    if mopd_loss_config is not None and mopd_loss_config.rl_coefficient == 0:
        teacher_logp_sum = input_data.get("mopd_teacher_logp_sum")
        teacher_weight_sum = input_data.get("mopd_teacher_weight_sum")
        behavior_logp = input_data.get("mopd_behavior_logprobs")
        if teacher_logp_sum is None or teacher_weight_sum is None:
            raise RuntimeError("Pure MOPD distillation requires teacher targets")
        if behavior_logp is None:
            raise RuntimeError(
                "MOPD targets require immutable rollout behavior log-probabilities"
            )
        normalization_mask = denominator_mask
        prox_logp_gt = input_data.get("prox_logp")
        if m2_threshold is not None or rejection_sampling is not None:
            prox_logp = _resolve_proximal_logp(
                prox_logp_gt=prox_logp_gt,
                prox_logp_method=prox_logp_method,
                old_logp=input_data["logprobs"],
                logprobs=logprobs.detach(),
                versions=input_data.get("versions"),
                current_version=current_version,
            )
            if m2_threshold is not None:
                loss_mask = policy_loss._apply_m2po_masking(
                    input_data["logprobs"], prox_logp, loss_mask, m2_threshold
                )
            if rejection_sampling is not None:
                loss_mask = apply_rejection_sampling(
                    proximal_logprobs=prox_logp,
                    old_logprobs=input_data["logprobs"],
                    loss_mask=loss_mask,
                    cu_seqlens=input_data.get("cu_seqlens"),
                    config=rejection_sampling,
                ).loss_mask
        loss, mopd_stats = compose_mopd_loss(
            logprobs.new_zeros(()),
            config=mopd_loss_config,
            logprobs=logprobs,
            old_logprobs=behavior_logp,
            teacher_logp_sum=teacher_logp_sum,
            teacher_weight_sum=teacher_weight_sum,
            loss_mask=loss_mask,
            normalization_mask=normalization_mask,
        )
        explicit_kl_stat = None
        explicit_kl_clipped = None
        if use_kl_loss:
            kl_loss, explicit_kl_stat, explicit_kl_clipped = _compute_explicit_kl_loss(
                logprobs=logprobs,
                ref_logp=input_data.get("ref_logp"),
                kl_loss_type=kl_loss_type,
                loss_mask=loss_mask,
                pg_reduction=pg_reduction,
                kl_loss_clip=kl_loss_clip,
            )
            loss = loss + kl_loss_coef * kl_loss
        stats_tracker.denominator(
            n_tokens=infer_token_denominator(input_data, loss_mask),
            n_valid_tokens=normalization_mask,
            n_mopd_tokens=normalization_mask,
        )
        stats_tracker.stat(
            mopd_loss=mopd_stats["loss_per_token"].float(),
            mopd_reward=mopd_stats["score_reward"].float(),
            mopd_importance_weight=mopd_stats["importance_weight"].float(),
            mopd_teacher_weight_sum=mopd_stats["teacher_weight_sum"].float(),
            new_logp=logprobs.detach(),
            old_logp=behavior_logp,
            entropy=entropy.detach().float(),
            denominator="n_mopd_tokens",
        )
        if explicit_kl_stat is not None:
            assert explicit_kl_clipped is not None
            stats_tracker.denominator(n_kl_tokens=loss_mask.bool())
            stats_tracker.stat(
                explicit_kl_loss=explicit_kl_stat.float(),
                explicit_kl_clip_ratio=explicit_kl_clipped.float(),
                denominator="n_kl_tokens",
            )
            stats_tracker.scalar(kl_loss_coef=kl_loss_coef)
        stats_tracker.weighted_mean(
            "actor_loss/avg",
            loss,
            pg_reduction.normalizer(),
        )
        return loss

    old_logp = input_data["logprobs"]
    entropy = entropy.detach()
    loss, stat, loss_mask, prox_logp_gt = compute_policy_surrogate(
        logprobs,
        input_data,
        loss_mask,
        pg_reduction,
        use_score_centering=use_score_centering,
        sc_correction=sc_correction,
        eps_clip=eps_clip,
        eps_clip_higher=eps_clip_higher,
        c_clip=c_clip,
        rejection_sampling=rejection_sampling,
        m2_threshold=m2_threshold,
        importance_sampling_level=importance_sampling_level,
        current_version=current_version,
        prox_logp_method=prox_logp_method,
        use_sapo_loss=use_sapo_loss,
        sapo_tau_pos=sapo_tau_pos,
        sapo_tau_neg=sapo_tau_neg,
        use_cispo_loss=use_cispo_loss,
        use_decoupled_loss=use_decoupled_loss,
    )

    # M2 and rejection narrow both numerators while the engine weight remains
    # the original valid-token count. Keep both objectives on that denominator.
    mopd_normalization_mask = denominator_mask
    mopd_loss_mask = stat.get("behave_mask", loss_mask).bool()

    teacher_logp = input_data.get("teacher_logp")
    rl_loss_weight = input_data.get("rl_loss_weight", 1.0)
    distill_loss_weight = input_data.get("distill_loss_weight", 0.005)
    pure_distill = teacher_logp is not None and rl_loss_weight == 0

    # Multi-teacher on-policy distillation. Legacy single-teacher numerators
    # retain their post-M2, pre-rejection mask; both use the original denominator.
    mopd_teacher_logp_sum = input_data.get("mopd_teacher_logp_sum")
    rkl_stat = None
    mopd_stats = {}
    if teacher_logp is not None and mopd_teacher_logp_sum is not None:
        raise ValueError(
            "teacher_logp and mopd_teacher_logp_sum cannot both be provided"
        )
    if mopd_teacher_logp_sum is not None:
        teacher_weight_sum = input_data.get("mopd_teacher_weight_sum")
        if mopd_loss_config is None:
            raise RuntimeError(
                "MOPD targets require actor-local MOPDLossConfig initialization"
            )
        behavior_logp = input_data.get("mopd_behavior_logprobs")
        if behavior_logp is None:
            raise RuntimeError(
                "MOPD targets require immutable rollout behavior log-probabilities"
            )
        loss, mopd_stats = compose_mopd_loss(
            loss,
            config=mopd_loss_config,
            logprobs=logprobs,
            old_logprobs=behavior_logp,
            teacher_logp_sum=mopd_teacher_logp_sum,
            teacher_weight_sum=teacher_weight_sum,
            loss_mask=mopd_loss_mask,
            normalization_mask=mopd_normalization_mask,
        )
        rkl_stat = mopd_stats["reverse_kl"].float()
    elif mopd_loss_config is not None:
        if mopd_loss_config.distillation_coefficient != 0:
            raise RuntimeError("MOPD distillation is enabled but targets are missing")
        loss = mopd_loss_config.rl_coefficient * loss
    elif pure_distill:
        loss = distill_loss_weight * loss
        rkl_stat = (logprobs.detach() - teacher_logp.detach()) * loss_mask
    elif teacher_logp is not None:
        # KDRL joint loss. The teacher term of log pi_theta - log pi_T is constant,
        # so backpropagating it drops the teacher. The k2 estimate
        # 0.5 * (log pi_theta - log pi_T)^2 has the reverse-KL gradient
        # (log pi_theta - log pi_T) * grad log pi_theta on student samples.
        log_ratio = logprobs - teacher_logp.detach()
        rkl_penalty = (0.5 * log_ratio.square() * loss_mask).sum()
        rkl_penalty = rkl_penalty / denominator_mask.sum().clamp(min=1)
        loss = rl_loss_weight * loss + distill_loss_weight * rkl_penalty
        rkl_stat = log_ratio.detach() * loss_mask

    # Explicit per-token reference KL loss, separate from reward-level kl_ctl.
    # Reuse the post-rejection mask (same as mopd_loss_mask) so rejected tokens
    # are excluded from both the KL numerator and explicit_kl_loss stats while
    # pg_reduction keeps the original valid-token denominator.
    explicit_kl_stat = None
    explicit_kl_clipped = None
    kl_loss_mask = None
    if use_kl_loss:
        kl_loss_mask = stat.get("behave_mask", loss_mask).bool()
        kl_loss, explicit_kl_stat, explicit_kl_clipped = _compute_explicit_kl_loss(
            logprobs=logprobs,
            ref_logp=input_data.get("ref_logp"),
            kl_loss_type=kl_loss_type,
            loss_mask=kl_loss_mask,
            pg_reduction=pg_reduction,
            kl_loss_clip=kl_loss_clip,
        )
        loss = loss + kl_loss_coef * kl_loss

    # Match the engine's aggregation across microbatches and data-parallel ranks.
    stats_tracker.weighted_mean(
        "actor_loss/avg",
        loss,
        pg_reduction.normalizer(),
    )

    # Log training statistics
    stats_tracker.denominator(
        n_tokens=infer_token_denominator(input_data, loss_mask),
        n_valid_tokens=loss_mask.bool(),
        clipped_tokens=stat["clip_mask"],
        dual_clipped_tokens=stat["dual_clip_mask"],
    )

    if explicit_kl_stat is not None:
        assert kl_loss_mask is not None
        assert explicit_kl_clipped is not None
        stats_tracker.denominator(n_kl_tokens=kl_loss_mask)
        stats_tracker.stat(
            explicit_kl_loss=explicit_kl_stat.float(),
            explicit_kl_clip_ratio=explicit_kl_clipped.float(),
            denominator="n_kl_tokens",
        )
        stats_tracker.scalar(kl_loss_coef=kl_loss_coef)

    if rkl_stat is not None:
        if mopd_stats:
            stats_tracker.denominator(n_mopd_tokens=mopd_normalization_mask.bool())
            stats_tracker.stat(
                mopd_loss=mopd_stats["loss_per_token"].float(),
                mopd_reward=mopd_stats["score_reward"].float(),
                mopd_importance_weight=mopd_stats["importance_weight"].float(),
                mopd_teacher_weight_sum=mopd_stats["teacher_weight_sum"].float(),
                denominator="n_mopd_tokens",
            )
        else:
            stats_tracker.stat(
                rkl_loss=rkl_stat,
                denominator="n_valid_tokens",
            )

    if use_score_centering:
        stats_tracker.stat(
            sc_correction=sc_correction.detach(), denominator="n_valid_tokens"
        )

    logp_diff = (old_logp - logprobs.detach()) * loss_mask
    logp_abs_diff = logp_diff.abs()
    stats_tracker.stat(
        importance_weight=stat["importance_weight"],
        approx_kl=stat["approx_kl"],
        new_logp=logprobs.detach(),
        old_logp=old_logp,
        entropy=entropy.float(),
        actor_loss_token_mean=stat["loss"].float(),
        clip_ratio=stat["clip_mask"].float(),
        dual_clip_ratio=stat["dual_clip_mask"].float(),
        logp_diff=logp_diff,
        logp_abs_diff=logp_abs_diff,
        denominator="n_valid_tokens",
    )

    if "behave_imp_weight" in stat:
        if rejection_sampling is not None and rejection_sampling.action == "mask":
            prox_logp = _resolve_proximal_logp(
                prox_logp_gt=prox_logp_gt,
                prox_logp_method=prox_logp_method,
                old_logp=old_logp,
                logprobs=logprobs.detach(),
                versions=input_data.get("versions"),
                current_version=current_version,
            )
            # Compare the same forward on the tokens entering and surviving rejection.
            prox_behave_diff = (stat["prox_logp"].float() - old_logp.float()).abs()
            stats_tracker.stat_compact(
                loss_mask,
                ReduceType.AVG_MIN_MAX,
                prox_behave_logp_abs_diff=prox_behave_diff,
            )
            stats_tracker.stat_compact(
                stat["behave_mask"],
                ReduceType.AVG_MIN_MAX,
                logp_abs_diff_masked=logp_abs_diff,
                prox_behave_logp_abs_diff_masked=prox_behave_diff,
            )
        stats_tracker.denominator(unclipped_behave_tokens=stat["behave_mask"])
        stats_tracker.stat(
            behave_imp_weight=stat["behave_imp_weight"],
            behave_approx_kl=stat["behave_approx_kl"],
            denominator="unclipped_behave_tokens",
        )
        behave_filtered_mask = loss_mask & ~stat["behave_mask"]
        stats_tracker.stat(
            behave_filtered_ratio=behave_filtered_mask.float(),
            denominator="n_valid_tokens",
        )

    if "n_valid_tokens" in stat:
        stats_tracker.scalar(
            n_total_tokens=stat["n_total_tokens"],
            n_valid_tokens_in_loss=stat["n_valid_tokens"],
            n_masked_tokens=stat["n_masked_tokens"],
            masked_token_ratio=stat["masked_token_ratio"],
        )
    if "filtered_fraction" in stat:
        stats_tracker.scalar(rs_filtered_fraction=stat["filtered_fraction"])

    if vocab_min_logits is not None and vocab_max_logits is not None:
        stats_tracker.stat(
            vocab_min_logits=vocab_min_logits,
            vocab_max_logits=vocab_max_logits,
            denominator="n_tokens",
        )

    # Log SAPO-specific statistics
    if use_sapo_loss:
        stats_tracker.stat(
            sapo_soft_gate=stat["sapo_soft_gate"],
            sapo_scaled_gate_pos=stat["sapo_scaled_gate_pos"],
            sapo_scaled_gate_neg=stat["sapo_scaled_gate_neg"],
            denominator="n_valid_tokens",
        )
    else:
        # Log clipping statistics (PPO only)
        clip_mask = stat["clip_mask"]
        clipped_new_logp = torch.where(clip_mask, logprobs.detach(), 0.0)
        clipped_old_logp = torch.where(clip_mask, old_logp, 0.0)
        stats_tracker.stat(
            clipped_new_logp=clipped_new_logp,
            clipped_old_logp=clipped_old_logp,
            denominator="clipped_tokens",
        )

    # Log proximal approximation metrics
    compute_logp_mask = stat.get("behave_mask", loss_mask)
    _log_proximal_approximation_stats(
        prox_logp_method=prox_logp_method,
        prox_logp_gt=prox_logp_gt,
        old_logp=old_logp,
        logprobs=logprobs.detach(),
        versions=input_data.get("versions"),
        current_version=current_version,
        compute_logp_mask=compute_logp_mask,
    )

    return loss


# =============================================================================
# Core Functions
# =============================================================================


# =============================================================================
# Logging Helper Functions
# =============================================================================

_EPSILON = 1e-8  # Small constant for numerical stability in relative error calculations


def _compute_importance_weight(
    logp_numerator: torch.Tensor,
    logp_denominator: torch.Tensor,
) -> torch.Tensor:
    """Compute importance weight as exp(logp_num - logp_denom)."""
    return torch.exp(logp_numerator - logp_denominator).float()


def _compute_approximation_errors(
    ground_truth: torch.Tensor,
    approximation: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """
    Compute error metrics between ground truth and approximation.

    Returns:
        Dictionary with abs_error, rel_error, and squared_error tensors.
    """
    diff = ground_truth - approximation
    abs_error = torch.abs(diff).float()
    rel_error = torch.abs(diff / (torch.abs(ground_truth) + _EPSILON)).float()
    squared_error = (diff * diff).float()
    return {
        "abs_error": abs_error,
        "rel_error": rel_error,
        "squared_error": squared_error,
    }


def _tensor_scalar_stats(tensor: torch.Tensor) -> dict[str, float]:
    """
    Compute scalar statistics (avg, max, min) for a tensor.

    Args:
        tensor: Input tensor to compute statistics on.

    Returns:
        Dictionary with avg, max, min as Python floats.
    """
    t = tensor.float()
    return {
        "avg": t.mean().item(),
        "max": t.max().item(),
        "min": t.min().item(),
    }


def _log_approximation_metrics_for_method(
    method_name: str,
    approx_logp: torch.Tensor,
    old_logp: torch.Tensor,
    logprobs: torch.Tensor,
    prox_logp_gt: torch.Tensor | None = None,
) -> None:
    """
    Log metrics for a single approximation method.

    Args:
        method_name: Name of the approximation method (e.g., "loglinear").
        approx_logp: Approximated proximal log-probabilities.
        old_logp: Behavior policy log-probabilities.
        logprobs: Current policy log-probabilities.
        prox_logp_gt: Ground truth proximal logp, or None if unavailable.
    """
    # Compute importance weights from approximation
    behave_imp_weight = _compute_importance_weight(approx_logp, old_logp)
    importance_weight = _compute_importance_weight(logprobs, approx_logp)

    metrics = {
        f"{method_name}/approx_logp": approx_logp.float(),
        f"{method_name}/behave_imp_weight": behave_imp_weight,
        f"{method_name}/importance_weight": importance_weight,
    }

    # Add error metrics if ground truth is available
    if prox_logp_gt is not None:
        # Log-probability errors
        logp_errors = _compute_approximation_errors(prox_logp_gt, approx_logp)
        metrics.update(
            {
                f"{method_name}/abs_error": logp_errors["abs_error"],
                f"{method_name}/rel_error": logp_errors["rel_error"],
                f"{method_name}/squared_error": logp_errors["squared_error"],
            }
        )

        # Ground truth importance weights for comparison
        behave_imp_weight_gt = _compute_importance_weight(prox_logp_gt, old_logp)
        importance_weight_gt = _compute_importance_weight(logprobs, prox_logp_gt)

        # Importance weight errors
        behave_errors = _compute_approximation_errors(
            behave_imp_weight_gt, behave_imp_weight
        )
        imp_errors = _compute_approximation_errors(
            importance_weight_gt, importance_weight
        )

        metrics.update(
            {
                f"{method_name}/behave_imp_weight_abs_error": behave_errors[
                    "abs_error"
                ],
                f"{method_name}/behave_imp_weight_rel_error": behave_errors[
                    "rel_error"
                ],
                f"{method_name}/importance_weight_abs_error": imp_errors["abs_error"],
                f"{method_name}/importance_weight_rel_error": imp_errors["rel_error"],
            }
        )

    stats_tracker.stat(**metrics, denominator="n_valid_tokens")


def _log_proximal_approximation_stats(
    prox_logp_method: str,
    prox_logp_gt: torch.Tensor | None,
    old_logp: torch.Tensor,
    logprobs: torch.Tensor,
    versions: torch.Tensor | None,
    current_version: int | None,
    compute_logp_mask: torch.Tensor,
) -> None:
    """
    Log proximal policy approximation metrics based on the method.

    Args:
        prox_logp_method: The proximal logp method being used.
        prox_logp_gt: Ground truth proximal logp, or None if skipped.
        old_logp: Behavior policy log-probabilities.
        logprobs: Current policy log-probabilities (detached).
        versions: Per-token policy versions, or None.
        current_version: Current training version, or None.
        compute_logp_mask: Mask for valid tokens.
    """
    with stats_tracker.scope("compute_logp"):
        stats_tracker.denominator(n_valid_tokens=compute_logp_mask.bool())

        # Log ground truth when available
        if prox_logp_gt is not None:
            stats_tracker.stat(
                prox_logp_gt=prox_logp_gt.float(),
                denominator="n_valid_tokens",
            )

        # Skip if versions not available
        if versions is None or current_version is None:
            return

        if prox_logp_method == PROX_LOGP_METHOD_LOGLINEAR:
            # Loglinear mode: log approximation without error metrics
            approximations = compute_prox_logp_approximations(
                old_logp=old_logp,
                logprobs=logprobs,
                versions=versions,
                current_version=current_version,
                method=PROX_APPROX_METHOD_LOGLINEAR,
            )
            for method_name, approx_logp in approximations.items():
                _log_approximation_metrics_for_method(
                    method_name=method_name,
                    approx_logp=approx_logp,
                    old_logp=old_logp,
                    logprobs=logprobs,
                    prox_logp_gt=None,  # No ground truth in loglinear mode
                )

        elif prox_logp_method == PROX_LOGP_METHOD_METRICS and prox_logp_gt is not None:
            # Metrics mode: compute all methods with error metrics
            approximations = compute_prox_logp_approximations(
                old_logp=old_logp,
                logprobs=logprobs,
                versions=versions,
                current_version=current_version,
                method=None,  # Compute all methods
            )
            for method_name, approx_logp in approximations.items():
                _log_approximation_metrics_for_method(
                    method_name=method_name,
                    approx_logp=approx_logp,
                    old_logp=old_logp,
                    logprobs=logprobs,
                    prox_logp_gt=prox_logp_gt,
                )

        if logprobs is not None:
            # Log KL divergence estimators to check for policy drift between the
            # training-time policy (logprobs) and the inference-time policy (old_logp).
            log_ratio = (logprobs.float() - old_logp.float()).detach()

            # Implementation of different estimators for KL divergence.
            # See: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/#true-on-policy-rl
            kl_div_estimator_direct = -log_ratio
            kl_div_estimator_taylor = log_ratio**2 / 2.0
            kl_div_estimator_dual = log_ratio.exp() - 1 - log_ratio

            # Register these to TensorBoard
            stats_tracker.stat(
                kl_div_direct=kl_div_estimator_direct,
                kl_div_taylor=kl_div_estimator_taylor,
                kl_div_dual=kl_div_estimator_dual,
                denominator="n_valid_tokens",
            )


def _policy_version_loss_mask(
    versions: torch.Tensor | None,
    loss_mask: torch.Tensor,
    current_version: int,
    max_head_offpolicyness: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask expired targets without removing tokens from the model context.

    Versions retain input-token positions; the advantage-preprocessed loss mask
    already addresses next-token predictions. Align before packing or CP splits.
    Negative versions on supervised positions are invalid and are masked too.
    """
    if max_head_offpolicyness < 0:
        raise ValueError("max_head_offpolicyness must be nonnegative")
    if versions is None or versions.shape != loss_mask.shape:
        raise ValueError("Training version masking requires shape-matched versions")
    if versions.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise ValueError("Training versions must have an integer dtype")
    aligned_versions = torch.roll(versions.to(torch.int64), shifts=-1, dims=-1)
    aligned_versions[..., -1] = -1
    keep = (
        loss_mask.bool()
        & (aligned_versions >= 0)
        & (current_version - aligned_versions <= max_head_offpolicyness)
    )
    return keep, aligned_versions


def _log_version_staleness_stats(
    versions: torch.Tensor,
    current_version: int,
    version_metrics_mask: torch.Tensor,
) -> None:
    """
    Log sample staleness metrics based on policy versions.

    Args:
        versions: Rollout versions aligned to next-token prediction positions.
        current_version: Last published policy version, before the PPO update.
        version_metrics_mask: Batch loss mask before M2/rejection filtering.
    """
    with stats_tracker.scope("version_stats"):
        valid_generated_mask = version_metrics_mask.bool() & (versions >= 0)

        # The trainer publishes actor and rollout versions together AFTER an
        # update. Before the next update, proximal uses that published version.
        # Retain theta/proximal keys as aliases for checkpoint age, not an
        # optimizer-minibatch counter.
        v_proximal = current_version
        v_theta = current_version
        v_behave = versions.float()

        # Retain full shapes and reduce by token count, not microbatch count.
        # In particular, extrema must not be averaged across workers.
        for suffix, reduction in (
            ("avg", ReduceType.AVG),
            ("min", ReduceType.MIN),
            ("max", ReduceType.MAX),
        ):
            stats_tracker.stat_compact(
                valid_generated_mask,
                reduction,
                **{
                    f"sample_staleness_proximal_{suffix}": v_proximal - v_behave,
                    f"sample_staleness_theta_{suffix}": v_theta - v_behave,
                },
            )
        stats_tracker.stat_compact(
            valid_generated_mask,
            ReduceType.SUM,
            n_valid_generated_tokens=torch.ones_like(v_behave),
        )
        stats_tracker.stat_compact(
            valid_generated_mask,
            ReduceType.AVG,
            stale_token_fraction=(v_behave < v_proximal).float(),
            future_token_fraction=(v_behave > v_theta).float(),
        )
        stats_tracker.scalar(
            v_theta=v_theta,
            v_proximal=v_proximal,
        )


_MAX_EXACT_POLICY_VERSION_AGE = 16


def _log_policy_version_age_distribution(
    versions: torch.Tensor,
    current_version: int,
    loss_mask: torch.Tensor,
) -> None:
    """Report pre-filter token fractions by checkpoint age across workers.

    The supervised-token count is the common denominator, including tokens
    with invalid or future versions. Fixed bins keep metric keys and the
    distributed reduction order identical on every worker.
    """
    max_age = _MAX_EXACT_POLICY_VERSION_AGE
    age = current_version - versions.to(torch.int64)
    bins = torch.where(
        versions < 0,
        max_age + 2,
        torch.where(
            versions > current_version, max_age + 3, age.clamp(max=max_age + 1)
        ),
    )
    counts = torch.zeros(max_age + 4, dtype=torch.int64, device=versions.device)
    counts.scatter_add_(0, bins.reshape(-1), loss_mask.reshape(-1).to(torch.int64))
    total = counts.sum().float()
    fractions = counts.float() / total.clamp_min(1)

    with stats_tracker.scope("version_stats"):
        for age_bin in range(max_age + 1):
            stats_tracker.weighted_mean(
                f"age_{age_bin}_fraction", fractions[age_bin], total
            )
        for name, bin_index in (
            (f"age_gt_{max_age}_fraction", max_age + 1),
            ("invalid_version_fraction", max_age + 2),
            ("future_version_fraction", max_age + 3),
        ):
            stats_tracker.weighted_mean(name, fractions[bin_index], total)
