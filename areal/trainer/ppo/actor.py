# SPDX-License-Identifier: Apache-2.0

import functools
from contextlib import nullcontext
from typing import Any

import torch

from areal.api import TrainEngine
from areal.api.cli_args import PPOActorConfig, RejectionSamplingConfig
from areal.experimental.training_service.controller.controller import (
    GatewayTrainController,
)
from areal.infra import TrainController
from areal.infra.rpc.serialization import serialize_value
from areal.trainer.ppo.loss_reduction import prepare_policy_gradient_batch
from areal.trainer.ppo.stats import infer_token_denominator, log_train_inference_stats
from areal.utils import logging, stats_tracker
from areal.utils.constants import (
    PROX_APPROX_METHOD_LINEAR,
    PROX_APPROX_METHOD_LOGLINEAR,
    PROX_APPROX_METHOD_ROLLOUT,
    PROX_APPROX_METHODS_ALL,
    PROX_LOGP_METHOD_LOGLINEAR,
    PROX_LOGP_METHOD_METRICS,
    PROX_LOGP_METHOD_RECOMPUTE,
    PROX_LOGP_METHOD_REUSE,
    ProxLogpMethod,
)
from areal.utils.data import (
    KLEstimator,
    Normalization,
    TrajBatchMeta,
    batched_call,
    concat_batch,
    is_multi_modal_key,
    normalize_rollout_rewards,
    split_batch,
    split_training_batch_into_microbatches,
)
from areal.utils.functional import (
    ppo_actor_loss_fn,
    reward_overlong_penalty,
    sapo_loss_fn,
)
from areal.utils.functional.loss_aggregation import PolicyGradientReduction
from areal.utils.perf_tracer import trace_perf
from areal.utils.score_centering import band_mask, build_weight_fn, sampled_weight
from areal.utils.stats_tracker import ReduceType

logger = logging.getLogger("PPOActor")


def _get_truncated_mask(data: dict[str, Any], seqlens: torch.Tensor) -> torch.Tensor:
    is_truncated = data.get("is_truncated")
    if is_truncated is None:
        # Preserve compatibility with custom tensor workflows that predate the
        # explicit per-trajectory termination metadata.
        return seqlens == data["attention_mask"].shape[-1]
    if not torch.is_tensor(is_truncated):
        raise TypeError("`is_truncated` must be a tensor")
    if is_truncated.shape != seqlens.shape:
        raise ValueError(
            "`is_truncated` must have one value per trajectory, got "
            f"shape {tuple(is_truncated.shape)} for batch shape {tuple(seqlens.shape)}"
        )
    return is_truncated.to(device=seqlens.device, dtype=torch.bool)


class PPOActor:
    def __init__(self, config: PPOActorConfig, engine: TrainEngine):
        self.config = config
        self.engine = engine

        self.reward_bias = config.reward_bias
        self.reward_scaling = config.reward_scaling
        self.reward_clip = config.reward_clip

        self.kl_ctl = config.kl_ctl
        self.kl_estimator = KLEstimator(config.kl_estimator)

        self.adv_norm = Normalization(config.adv_norm) if config.adv_norm else None
        self.reward_norm = (
            Normalization(config.reward_norm) if config.reward_norm else None
        )

        self.discount = config.discount
        self.gae_lambda = config.gae_lambda
        self.mask_no_eos_with_zero = config.mask_no_eos_with_zero

        self.temperature = config.temperature

        self.m2_threshold = config.m2_threshold

        # Log critical GSPO/GRPO configuration for reproducibility
        self._log_configuration()

    def _log_configuration(self):
        """Log PPO configuration including how proximal policy is computed."""
        config = self.config

        logger.info("=" * 70)
        logger.info("PPOActor Configuration")
        logger.info("=" * 70)

        # Log PPO mode and proximal policy computation
        if not config.use_decoupled_loss:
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
                PROX_LOGP_METHOD_REUSE: "REUSE TRAINING FORWARD PASS (detached, no extra forward)",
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
        logger.info(f"  eps_clip: {config.eps_clip}")
        logger.info("=" * 70)

    @trace_perf("ppo_actor.compute_logp", category="compute")
    @torch.no_grad()
    def compute_logp(
        self,
        data: list[dict[str, Any]],
        *,
        use_rollout_policy_snapshot: bool = False,
    ) -> list[torch.Tensor] | None:
        snapshot_context = (
            self.engine.parameter_snapshot_context()
            if use_rollout_policy_snapshot
            else nullcontext()
        )
        with snapshot_context:
            return batched_call(self._compute_logp, data)

    def _compute_logp(self, data: dict[str, Any]) -> torch.Tensor | None:
        self.engine.eval()
        return self.engine.forward(
            input_=data,
            aggregate_fn=lambda xs: torch.cat(xs, dim=-1),
        )

    @trace_perf("ppo_actor.compute_advantages", category="compute")
    def compute_advantages(self, data: list[dict[str, Any]]) -> list[dict[str, Any]]:
        batched, meta = concat_batch(data)
        return split_batch(self._compute_advantages(batched, meta), meta)

    def _compute_advantages(
        self, data: dict[str, Any], meta: TrajBatchMeta
    ) -> dict[str, Any]:
        bs = data["input_ids"].shape[0]
        max_seqlen = data["input_ids"].shape[1]
        batch_indices = torch.arange(
            bs, device=data["input_ids"].device, dtype=torch.long
        )

        unpenalized_rewards = None
        # Reward Penalty on length
        if self.config.overlong_reward_penalty:
            # The penalty mutates rewards in place. Keep the task grades for logging.
            task_rewards = data["rewards"]
            if data.get("original_rewards") is None:
                data["original_rewards"] = task_rewards
            data["rewards"] = task_rewards.clone()
            if self.reward_norm and data.get("begin_of_trajectory") is not None:
                unpenalized_rewards = task_rewards
            overlong_tokens = self.config.overlong_tokens
            overlong_penalty_factor = self.config.overlong_penalty_factor

            assert overlong_tokens is not None
            assert overlong_penalty_factor is not None
            data = reward_overlong_penalty(
                data,
                overlong_tokens=overlong_tokens,
                overlong_penalty_factor=overlong_penalty_factor,
                max_response_length=self.config.max_new_tokens,
            )

        reduce_group = getattr(self.engine, "data_parallel_group", None)

        # Reward Scaling
        reward_score = data["rewards"]
        reward_score = (reward_score + self.reward_bias) * self.reward_scaling
        reward_score = torch.clip(
            reward_score, max=self.reward_clip, min=-self.reward_clip
        )
        if self.reward_norm:
            if any(
                r is not None
                for group in meta.rollout_rewards
                if group is not None
                for r in group
            ):
                reward_score = normalize_rollout_rewards(
                    data["rewards"],
                    self.reward_norm,
                    meta,
                    reduce_group=reduce_group,
                    reward_bias=self.reward_bias,
                    reward_scaling=self.reward_scaling,
                    reward_clip=self.reward_clip,
                    unpenalized_rewards=unpenalized_rewards,
                    traj_starts=data.get("begin_of_trajectory"),
                )
            else:
                if unpenalized_rewards is not None:
                    unpenalized_rewards = (
                        (unpenalized_rewards + self.reward_bias) * self.reward_scaling
                    ).clamp(min=-self.reward_clip, max=self.reward_clip)
                # Compute one reference per trajectory, but apply the normalization
                # to each row so branch-local length penalties remain intact.
                reward_score = self.reward_norm(
                    reward_score,
                    reduce_group=reduce_group,
                    traj_starts=data.get("begin_of_trajectory"),
                    group_sizes=meta.traj_group_sizes,
                    unpenalized_rewards=unpenalized_rewards,
                )

        loss_mask = data["loss_mask"].float()
        loss_mask = torch.roll(loss_mask, shifts=-1, dims=-1)
        # Multiplication by zero would keep NaN/Inf padding in the KL and GAE.
        active_mask = loss_mask.bool()
        behavior_logp = torch.where(
            active_mask, torch.roll(data["logprobs"], shifts=-1, dims=-1), 0.0
        )
        if data.get("prox_logp") is not None:
            log_train_inference_stats(
                data["prox_logp"],
                behavior_logp,
                active_mask,
            )
            data["prox_logp"] = torch.where(active_mask, data["prox_logp"], 0.0)
        if not self.config.use_decoupled_loss and self.config.recompute_logprob:
            # Overwrite logprobs produced by the inference engine
            prox_logp_value = data["prox_logp"]
            if prox_logp_value is None:
                raise ValueError(
                    "prox_logp is None but recompute_logprob=True. "
                    "This indicates compute_logp() was skipped incorrectly."
                )
            # Preserve the inference-engine log probabilities before standard PPO
            # replaces them with the trainer-side recomputation.
            data["behavior_logp"] = behavior_logp
            old_logp = data["logprobs"] = prox_logp_value
        else:
            # recompute_logprob=False: old_logp is the sampler log-prob, shifted by -1 already.
            old_logp = behavior_logp
            if not self.config.use_decoupled_loss:
                # prox logp not available, use inferenced logp
                data["prox_logp"] = old_logp
        ref_logp = data.get("ref_logp")
        if ref_logp is None:
            ref_logp = torch.zeros_like(old_logp)
        else:
            ref_logp = data["ref_logp"] = torch.where(active_mask, ref_logp, 0.0)

        # Compute KL-regularized rewards.
        attn_mask = data["attention_mask"]
        seqlens = attn_mask.sum(-1).long()
        seq_no_eos_mask = _get_truncated_mask(data, seqlens)
        data["is_truncated"] = seq_no_eos_mask
        rewards = -self.kl_ctl * self.kl_estimator(old_logp, ref_logp)
        kl_rewards = rewards.clone()
        # KL rewards at the next token after eos is zero.
        rewards[batch_indices, seqlens - 1] = 0
        indices = torch.clip(seqlens - 2, min=0)
        if self.mask_no_eos_with_zero:
            rewards[batch_indices, indices] += torch.where(
                seq_no_eos_mask, 0, reward_score
            )
        else:
            rewards[batch_indices, indices] += reward_score

        # Compute GAE.
        # For GRPO/GSPO without a critic, gamma=lambda=1 reduces to a masked
        # reward-to-go and can be computed with a cumulative sum.
        has_critic = "values" in data
        if has_critic:
            values = data["values"]
        else:
            values = torch.zeros_like(rewards)

        if not has_critic and self.discount == 1.0 and self.gae_lambda == 1.0:
            active_rewards = rewards[:, :-1].float() * loss_mask[:, :-1].float()
            advantages_body = torch.flip(
                torch.cumsum(torch.flip(active_rewards, dims=[1]), dim=1),
                dims=[1],
            )
            advantages = torch.nn.functional.pad(
                advantages_body,
                (0, 1),
                value=0.0,
            )
        else:
            advantages_reversed = [
                torch.zeros(bs, dtype=torch.float32, device=values.device)
            ]
            lastgaelam = 0
            nextvalues = values[batch_indices, seqlens - 1] * seq_no_eos_mask
            for t in reversed(range(max_seqlen - 1)):
                delta = rewards[:, t] + self.discount * nextvalues - values[:, t]
                newgaelam = delta + self.discount * self.gae_lambda * lastgaelam

                # Skip tokens that do not contribute to the loss
                mask = loss_mask[:, t]
                nextvalues = nextvalues * (1 - mask) + values[:, t] * mask
                lastgaelam = lastgaelam * (1 - mask) + newgaelam * mask
                advantages_reversed.append(lastgaelam)

            advantages = torch.stack(advantages_reversed[::-1], dim=1)
        data["returns"] = advantages + values

        # Optionally perform advantage normalization.
        if self.adv_norm is not None:
            advantages = self.adv_norm(advantages, loss_mask, reduce_group=reduce_group)

        # Store data in the dict.
        data["advantages"] = advantages
        data["kl_rewards"] = kl_rewards
        data["tot_rewards"] = rewards
        data["loss_mask"] = loss_mask
        # because we have rolled old_logp by -1
        data["logprobs"] = old_logp

        # Shift sampler top-k left by one: topk[t] generated x_t, logits[t] predicts x_{t+1}.
        for key in (
            "sampler_head_logprobs",
            "sampler_head_ids",
        ):
            if key in data and data[key] is not None:
                data[key] = torch.roll(data[key], shifts=-1, dims=1)

        return data

    @trace_perf("ppo_actor.ppo_update", category="compute")
    @stats_tracker.scope_func_wrapper("ppo_actor")
    def ppo_update(
        self,
        data: list[dict[str, Any]],
        n_minibatches: int | None = None,
        *,
        accumulation_steps: int = 1,
        accumulation_index: int = 0,
    ) -> None:
        if n_minibatches is None:
            n_minibatches = self.config.ppo_n_minibatches
        if n_minibatches <= 0:
            raise ValueError(f"n_minibatches must be positive, got {n_minibatches}")
        if accumulation_steps < 1 or not 0 <= accumulation_index < accumulation_steps:
            raise ValueError("Invalid accumulation_steps or accumulation_index")
        if accumulation_steps > 1 and n_minibatches != 1:
            raise ValueError("Cross-chunk accumulation requires n_minibatches=1")
        batched, meta = concat_batch(data)
        self._ppo_update(
            batched,
            meta,
            n_minibatches=n_minibatches,
            accumulation_steps=accumulation_steps,
            accumulation_index=accumulation_index,
        )

    def _ppo_update(
        self,
        data: dict[str, Any],
        meta: TrajBatchMeta | None = None,
        *,
        n_minibatches: int | None = None,
        accumulation_steps: int = 1,
        accumulation_index: int = 0,
    ) -> None:
        if n_minibatches is None:
            n_minibatches = self.config.ppo_n_minibatches
        attn_mask = data["attention_mask"]
        loss_mask = data["loss_mask"]
        reward_score = data.pop("original_rewards", data["rewards"])
        seqlens = attn_mask.sum(-1)

        ########## Logging code starts ##########
        result_denominators = {
            "correct_n_seqs": (reward_score > 0).bool(),
            "incorrect_n_seqs": (reward_score <= 0).bool(),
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
        stats_tracker.denominator(**global_denominators)
        stats_tracker.stat(
            correct_seq_len=seqlens.float(), denominator="correct_n_seqs"
        )
        stats_tracker.stat(
            incorrect_seq_len=seqlens.float(), denominator="incorrect_n_seqs"
        )

        stats = dict(
            advantages=data["advantages"],
            kl_rewards=data["kl_rewards"],
            final_reward=data["tot_rewards"],
        )
        stats_tracker.stat(**stats, denominator="n_valid_tokens")
        stats_tracker.stat_compact(
            loss_mask.bool(),
            ReduceType.AVG,
            advantage_positive_fraction=(data["advantages"] > 0).float(),
            advantage_negative_fraction=(data["advantages"] < 0).float(),
            advantage_zero_fraction=(data["advantages"] == 0).float(),
        )

        prompt_lens = data["attention_mask"].sum(-1) - data["loss_mask"].sum(-1)
        seq_stats = dict(
            no_eos_ratios=_get_truncated_mask(data, seqlens).float(),
            task_reward=reward_score.float(),
            prompt_len=prompt_lens.float(),
            seq_len=seqlens.float(),
        )
        stats_tracker.stat(**seq_stats, denominator="n_seqs")
        if "versions" in data:
            # Regular advantage preprocessing retains raw
            # token-position versions. Align only the diagnostic copy here;
            # changing proximal approximation requires separate validation.
            metric_versions = torch.roll(data["versions"], shifts=-1, dims=-1)
            metric_versions[..., -1] = -1
            with stats_tracker.scope("update"):
                _log_version_staleness_stats(
                    metric_versions, self.engine.get_version(), loss_mask.bool()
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

        # Pop keys that are no longer needed after advantage computation
        # Note: "versions" is kept if needed for approximation/metrics in loss function
        group_sizes = None
        if self.config.loss_aggregation == "traj-mean":
            group_sizes = _trajectory_row_counts(
                data.get("begin_of_trajectory"), data["loss_mask"].shape[0]
            )
        elif self.config.loss_aggregation == "prompt-mean":
            group_sizes = meta.traj_group_sizes if meta is not None else None
        prepared_loss = prepare_policy_gradient_batch(
            data,
            mode=self.config.loss_aggregation,
            divisor=self.config.loss_aggregation_divisor,
            group_sizes=group_sizes,
        )
        for key in [
            "rewards",
            "tot_rewards",
            "kl_rewards",
            "begin_of_trajectory",
            "is_truncated",
        ]:
            data.pop(key, None)
        # NOTE: calling engine.train() is critical to enabling gradient checkpointing
        self.engine.train()
        mb_inputs = split_training_batch_into_microbatches(
            data,
            n_mbs=n_minibatches,
            group=self.engine.data_parallel_group,
        )
        # A chunk is a partial optimizer window. Keep full-unit token weights,
        # but let the engine normalize over all chunks instead of binding a
        # separate unit mean to each chunk.
        loss_steps = (
            [prepared_loss.reduction]
            if accumulation_steps > 1
            else prepared_loss.for_steps(
                mb_inputs,
                dp_group=self.engine.data_parallel_group,
                device=self.engine.device,
            )
        )
        accumulation_kwargs = (
            dict(
                accumulation_steps=accumulation_steps,
                accumulation_index=accumulation_index,
            )
            if accumulation_steps > 1
            else {}
        )

        with stats_tracker.scope("update"):
            # Get current version for proximal approximation metrics
            current_version = self.engine.get_version()
            sc_weight_fn = None
            if self.config.use_score_centering:
                sc_weight_fn = build_weight_fn(
                    self.config.sc_mode,
                    self.config.sc_clip_low,
                    self.config.sc_clip_high,
                )
            for mb, loss_step in zip(mb_inputs, loss_steps, strict=True):
                train_stat = self.engine.train_batch(
                    mb,
                    loss_fn=functools.partial(
                        grpo_loss_fn,
                        eps_clip=self.config.eps_clip,
                        eps_clip_higher=self.config.eps_clip_higher,
                        c_clip=self.config.c_clip,
                        rejection_sampling=self.config.rejection_sampling,
                        importance_sampling=self.config.importance_sampling,
                        m2_threshold=self.m2_threshold,
                        importance_sampling_level=self.config.importance_sampling_level,
                        current_version=current_version,
                        prox_logp_method=self.config.prox_logp_method,
                        use_sapo_loss=self.config.use_sapo_loss,
                        sapo_tau_pos=self.config.sapo_tau_pos,
                        sapo_tau_neg=self.config.sapo_tau_neg,
                        use_decoupled_loss=self.config.use_decoupled_loss,
                        pg_reduction=loss_step,
                        use_score_centering=self.config.use_score_centering,
                        sc_reinforce_baseline=self.config.sc_reinforce_baseline,
                        sc_loss_mode=self.config.sc_loss_mode,
                        sc_weight_fn=sc_weight_fn,
                        sc_band=(
                            (self.config.sc_clip_low, self.config.sc_clip_high)
                            if self.config.sc_mode != "none"
                            else None
                        ),
                    ),
                    loss_weight_fn=loss_step.normalizer_fn,
                    **accumulation_kwargs,
                )
                stats_tracker.scalar(**train_stat)


class PPOActorController(TrainController):
    def compute_logp(self, *args, **kwargs):
        return self._custom_function_call(
            "compute_logp", *args, rpc_meta={"broadcast": True}, **kwargs
        )

    def capture_rollout_policy_snapshot(self) -> None:
        self._custom_function_call(
            "capture_parameter_snapshot", rpc_meta={"broadcast": True}
        )

    def clear_rollout_policy_snapshot(self) -> None:
        self._custom_function_call(
            "clear_parameter_snapshot", rpc_meta={"broadcast": True}
        )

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

    def capture_rollout_policy_snapshot(self) -> None:
        self._gateway_post("/ppo/actor/capture_rollout_policy_snapshot", {})

    def clear_rollout_policy_snapshot(self) -> None:
        self._gateway_post("/ppo/actor/clear_rollout_policy_snapshot", {})

    def compute_advantages(self, *args, **kwargs):
        payload = {
            "args": serialize_value(list(args)),
            "kwargs": serialize_value(kwargs),
        }
        return self._gateway_post_result("/ppo/actor/compute_advantages", payload)

    def ppo_update(self, *args, **kwargs) -> None:
        payload = {
            "args": serialize_value(list(args)),
            "kwargs": serialize_value(kwargs),
        }
        self._gateway_post("/ppo/actor/update", payload)


def _trajectory_row_counts(
    begin_of_trajectory: torch.Tensor | None,
    n_rows: int,
) -> list[int]:
    """Return contiguous row counts for logical trajectory metadata."""
    if begin_of_trajectory is None:
        return [1] * n_rows

    starts = begin_of_trajectory.reshape(-1)
    boundaries = torch.nonzero(starts, as_tuple=False).reshape(-1)
    boundary_rows = boundaries.cpu().tolist()
    return [
        end - start for start, end in zip(boundary_rows, [*boundary_rows[1:], n_rows])
    ]


def trajectory_token_weights(
    loss_mask: torch.Tensor,
    begin_of_trajectory: torch.Tensor | None,
    trajectories_per_group: int = 1,
) -> torch.Tensor:
    """Return full-unit coefficients through the shared preparation kernel.

    This helper keeps the existing complete-group interface. Actor training
    uses actual prompt metadata so failed samples never shift group boundaries.
    """
    sizes = _trajectory_row_counts(begin_of_trajectory, loss_mask.shape[0])
    if trajectories_per_group > 1:
        if len(sizes) % trajectories_per_group:
            raise ValueError(
                f"{len(sizes)} trajectories do not divide into groups of "
                f"{trajectories_per_group}; a rollout group lost members."
            )
        sizes = [
            sum(sizes[i : i + trajectories_per_group])
            for i in range(0, len(sizes), trajectories_per_group)
        ]
    data = {"loss_mask": loss_mask}
    prepare_policy_gradient_batch(data, mode="traj-mean", group_sizes=sizes)
    return data["unit_weights"]


def grpo_loss_fn(
    logprobs: torch.Tensor,
    entropy: torch.Tensor,
    input_data: dict,
    eps_clip: float,
    eps_clip_higher: float | None,
    c_clip: float | None,
    rejection_sampling: RejectionSamplingConfig | None = None,
    importance_sampling: RejectionSamplingConfig | None = None,
    m2_threshold: float | None = None,
    importance_sampling_level: str = "token",
    current_version: int | None = None,
    prox_logp_method: str = PROX_LOGP_METHOD_RECOMPUTE,
    use_sapo_loss: bool = False,
    sapo_tau_pos: float = 1.0,
    sapo_tau_neg: float = 1.05,
    use_decoupled_loss: bool = False,
    pg_reduction: PolicyGradientReduction | None = None,
    vocab_min_logits: torch.Tensor | None = None,
    vocab_max_logits: torch.Tensor | None = None,
    vocab_mean_logits: torch.Tensor | None = None,
    vocab_norm_logits: torch.Tensor | None = None,
    use_score_centering: bool = False,
    sc_correction: torch.Tensor | None = None,
    sc_reinforce_baseline: bool = False,
    sc_loss_mode: str = "reinforce",
    sc_weight_fn=None,
    sc_band: tuple[float, float] | None = None,
    sc_metrics: dict | None = None,
):
    """Loss function for actor step, all inputs should be splitted into
    pipeline micro batches, returns loss and logging stats."""
    old_logp = input_data["logprobs"]
    advantages = input_data["advantages"]
    denominator_mask = input_data["loss_mask"].bool()
    loss_mask = denominator_mask
    prox_logp_gt = input_data.get("prox_logp")  # Could be None if skipped

    entropy = entropy.detach()

    # Resolve proximal log-probabilities based on method
    prox_logp = _resolve_proximal_logp(
        prox_logp_gt=prox_logp_gt,
        prox_logp_method=prox_logp_method,
        old_logp=old_logp,
        logprobs=logprobs.detach(),
        versions=input_data.get("versions"),
        current_version=current_version,
    )

    if prox_logp_method == PROX_LOGP_METHOD_REUSE:
        with stats_tracker.disable_scope():
            log_train_inference_stats(prox_logp, old_logp, denominator_mask)

    # Compare sampled-token probabilities from the rollout behavior policy and
    # the exact proximal policy before M2PO or rollout correction changes the
    # valid mask. Reuse obtains the proximal value from the detached training
    # forward rather than from prox_logp_gt.
    behavior_logp = input_data.get("behavior_logp")
    if behavior_logp is None and use_decoupled_loss:
        behavior_logp = old_logp
    metric_prox_logp = prox_logp_gt
    if prox_logp_method == PROX_LOGP_METHOD_REUSE:
        metric_prox_logp = prox_logp
    rollout_probs_diff = None
    if behavior_logp is not None and metric_prox_logp is not None:
        rollout_probs_diff = torch.abs(
            torch.exp(metric_prox_logp.detach().float())
            - torch.exp(behavior_logp.detach().float())
        )

    # Apply M2PO masking if threshold is set
    if m2_threshold is not None:
        loss_mask = _apply_m2po_masking(old_logp, prox_logp, loss_mask, m2_threshold)

    pg_reduction = PolicyGradientReduction() if pg_reduction is None else pg_reduction

    # Use SAPO or PPO loss
    if use_sapo_loss:
        if use_decoupled_loss:
            raise ValueError(
                "SAPO is not compatible with `use_decoupled_loss=True`. "
                "Please set `actor.use_decoupled_loss=false` in your configuration."
            )
        loss, stat = sapo_loss_fn(
            logprobs=logprobs,
            old_logprobs=old_logp,
            advantages=advantages,
            tau_pos=sapo_tau_pos,
            tau_neg=sapo_tau_neg,
            loss_mask=loss_mask,
            importance_sampling_level=importance_sampling_level,
            cu_seqlens=input_data.get("cu_seqlens"),
            pg_reduction=pg_reduction,
            denominator_mask=denominator_mask,
            unit_weights=input_data.get("unit_weights"),
        )
    else:
        loss, stat = ppo_actor_loss_fn(
            logprobs=logprobs,
            old_logprobs=old_logp,
            advantages=advantages,
            eps_clip=eps_clip,
            eps_clip_higher=eps_clip_higher,
            loss_mask=loss_mask,
            c_clip=c_clip,
            proximal_logprobs=prox_logp,
            rejection_sampling=rejection_sampling,
            importance_sampling=importance_sampling,
            importance_sampling_level=importance_sampling_level,
            cu_seqlens=input_data.get("cu_seqlens"),
            pg_reduction=pg_reduction,
            denominator_mask=denominator_mask,
            unit_weights=input_data.get("unit_weights"),
        )

    # SC: Plan A = REINFORCE + SC (default), Plan B = PPO surrogate + SC additive.
    sc_loss = None
    # True when Plan A replaced the PPO surrogate: the PPO statistics below are
    # then observational only.  loss_mode is the numeric tag the tracker records.
    sc_loss_overridden = False
    loss_mode = "ppo"
    sc_weight = None
    sc_raw_ratio = None
    if use_score_centering:
        if sc_correction is not None:
            # The behavior policy is the sampler for scored tokens; the mask-0
            # positions reuse the trainer value so their ratio stays exactly 1.
            behavior_logp = torch.where(loss_mask, old_logp, logprobs.detach())
            if sc_weight_fn is None:
                sc_weight = torch.ones_like(logprobs)
            else:
                sc_weight = sampled_weight(logprobs, behavior_logp, sc_weight_fn)
                # Only a weighted objective can clamp anything.
                sc_raw_ratio = (logprobs.detach() - behavior_logp).exp()
            # A masked token has no ratio to speak of: force the weight to 1.
            sc_weight = torch.where(loss_mask, sc_weight, torch.ones_like(sc_weight))

            sc_term = advantages.detach() * sc_correction
            if sc_loss_mode == "reinforce":
                # Plan A: REINFORCE + SC
                pg_term = (
                    -advantages.detach() * sc_weight * logprobs
                )  # -A · w · log p(a); w = 1 without TIS
                combined = torch.where(
                    loss_mask,
                    pg_term + sc_term,
                    torch.zeros_like(pg_term),
                )
                loss = pg_reduction.aggregate(
                    combined,
                    loss_mask,
                    denominator_mask=denominator_mask,
                    cu_seqlens=input_data.get("cu_seqlens"),
                    unit_weights=input_data.get("unit_weights"),
                )
                sc_loss_overridden = True
                loss_mode = "reinforce_sc"
            else:
                # Plan B: add the SC correction to the PPO clipped surrogate.
                sc_combined = torch.where(
                    loss_mask,
                    sc_term,
                    torch.zeros_like(sc_term),
                )
                sc_additive = pg_reduction.aggregate(
                    sc_combined,
                    loss_mask,
                    denominator_mask=denominator_mask,
                    cu_seqlens=input_data.get("cu_seqlens"),
                    unit_weights=input_data.get("unit_weights"),
                )
                loss = loss + sc_additive
                sc_loss_overridden = False  # PPO stats are still meaningful
                loss_mode = "ppo_sc"
            sc_loss = sc_term.detach()  # for logging
        else:
            raise ValueError(
                "use_score_centering=True but the engine supplied no sc_correction; "
                f"input_data keys={list(input_data.keys())[:18]}. "
                "This usually means the sampler returned no top-k log-probs. "
                "Check that score_centering_top_k is set and that vLLM is allowed "
                "to return that many log-probs, or disable use_score_centering."
            )
    elif sc_reinforce_baseline:
        # A1 baseline: pure REINFORCE (-A·log p(a)), no PPO ratio, no clipping.
        # Used for fair SC-on vs SC-off comparison under Plan A.
        pg_term = -advantages.detach() * logprobs  # -A·log p(a), grad through logprobs
        combined = torch.where(
            loss_mask,
            pg_term,
            torch.zeros_like(pg_term),
        )
        loss = pg_reduction.aggregate(
            combined,
            loss_mask,
            denominator_mask=denominator_mask,
            cu_seqlens=input_data.get("cu_seqlens"),
            unit_weights=input_data.get("unit_weights"),
        )
        sc_loss_overridden = True
        loss_mode = "reinforce_baseline"

    # Joint Distillation KL Loss
    teacher_logp = input_data.get("teacher_logp")
    if (use_score_centering or sc_reinforce_baseline) and teacher_logp is not None:
        raise ValueError(
            "Score centering with distillation is not supported: the "
            "distillation branch would replace the REINFORCE+SC objective."
        )
    rkl_stat = None
    if teacher_logp is not None:
        if pg_reduction.mode != "token-mean":
            raise ValueError(
                "teacher_logp distillation is only supported with "
                "loss_aggregation='token-mean'."
            )
        # Coefficients for RL and Knowledge Distillation
        rl_loss_weight = input_data.get("rl_loss_weight", 1.0)
        distill_loss_weight = input_data.get("distill_loss_weight", 0.005)
        distill_loss_type = input_data.get("distill_loss_type", "reverse_kl")
        mopd_adv_clip = input_data.get("mopd_adv_clip", 5.0)

        teacher_logp = torch.where(
            loss_mask.bool(), teacher_logp.detach(), logprobs.detach()
        )

        if distill_loss_type == "mopd_pg":
            behavior_importance_weight = stat.get("behave_imp_weight")
            mopd_loss, mopd_stat = mopd_pg_loss_fn(
                logprobs=logprobs,
                old_logprobs=old_logp,
                teacher_logprobs=teacher_logp,
                loss_mask=loss_mask,
                adv_clip=mopd_adv_clip,
                proximal_logprobs=(
                    prox_logp if behavior_importance_weight is not None else None
                ),
                behavior_importance_weight=behavior_importance_weight,
            )
            loss = rl_loss_weight * loss + distill_loss_weight * mopd_loss
            stat.update(
                mopd_loss=mopd_stat["loss"],
                mopd_advantage=mopd_stat["advantage"],
                mopd_raw_advantage=mopd_stat["raw_advantage"],
                mopd_adv_clip_mask=mopd_stat["adv_clip_mask"],
                mopd_importance_weight=mopd_stat["importance_weight"],
                mopd_approx_kl=mopd_stat["approx_kl"],
            )
        elif distill_loss_type == "reverse_kl" and rl_loss_weight == 0:
            # Pure KD using reverse KL (importance-sampling)
            rkl_reward = teacher_logp - logprobs.detach()
            importance_weight = torch.exp(logprobs - old_logp)

            rkl_weighted_term = importance_weight * rkl_reward * loss_mask

            kd_coef = -1 * distill_loss_weight
            loss = kd_coef * rkl_weighted_term.sum() / loss_mask.sum().clamp(min=1)

            rkl_stat = -1 * rkl_weighted_term
        elif distill_loss_type == "reverse_kl":
            # KDRL: Knowledge Distillation + Reinforcement Learning (joint loss)
            rkl_penalty_per_token = (logprobs - teacher_logp) * loss_mask
            rkl_penalty = rkl_penalty_per_token.sum() / loss_mask.sum().clamp(min=1)

            loss = rl_loss_weight * loss + distill_loss_weight * rkl_penalty

            rkl_stat = rkl_penalty_per_token
        else:
            raise ValueError(
                "distill_loss_type must be 'reverse_kl' or 'mopd_pg', "
                f"got {distill_loss_type!r}."
            )

    # Log training statistics
    stats_tracker.denominator(
        n_tokens=infer_token_denominator(input_data, loss_mask),
        n_valid_tokens=loss_mask.bool(),
        clipped_tokens=stat["clip_mask"],
        dual_clipped_tokens=stat["dual_clip_mask"],
    )

    if rollout_probs_diff is not None:
        stats_tracker.denominator(
            rollout_probs_diff_tokens=denominator_mask,
        )
        stats_tracker.stat(
            rollout_probs_diff=rollout_probs_diff,
            denominator="rollout_probs_diff_tokens",
        )

    if rkl_stat is not None:
        stats_tracker.stat(
            rkl_loss=rkl_stat,
            denominator="n_valid_tokens",
        )
    if "mopd_advantage" in stat:
        stats_tracker.denominator(
            mopd_adv_clipped_tokens=stat["mopd_adv_clip_mask"],
        )
        stats_tracker.stat(
            mopd_loss=stat["mopd_loss"],
            mopd_advantage=stat["mopd_advantage"],
            mopd_raw_advantage=stat["mopd_raw_advantage"],
            mopd_importance_weight=stat["mopd_importance_weight"],
            mopd_approx_kl=stat["mopd_approx_kl"],
            denominator="n_valid_tokens",
        )
        stats_tracker.stat(
            mopd_clipped_advantage=stat["mopd_advantage"],
            denominator="mopd_adv_clipped_tokens",
        )

    stats_tracker.stat(
        importance_weight=stat["importance_weight"],
        approx_kl=stat["approx_kl"],
        new_logp=logprobs.detach(),
        old_logp=old_logp,
        entropy=entropy.float(),
        actor_loss=stat["loss"] if not sc_loss_overridden else combined.detach(),
        clip_ratio=stat["clip_mask"].float(),
        dual_clip_ratio=stat["dual_clip_mask"].float(),
        denominator="n_valid_tokens",
    )
    # The scalar tracker accepts numbers only. Dashboard loss-mode codes:
    # 0 = PPO, 1 = REINFORCE + SC, 2 = REINFORCE baseline, 3 = PPO + SC.
    loss_mode_codes = {
        "ppo": 0,
        "reinforce_sc": 1,
        "reinforce_baseline": 2,
        "ppo_sc": 3,
    }
    if use_score_centering or sc_reinforce_baseline:
        # Only scored runs need these; plain PPO users would otherwise see two
        # permanently zero series.
        stats_tracker.scalar(loss_mode=loss_mode_codes[loss_mode])
        # 1 when the correction was applied this step, 0 when SC was skipped.
        stats_tracker.scalar(sc_active=1 if sc_correction is not None else 0)
    if "behave_imp_weight" in stat:
        stats_tracker.denominator(unclipped_behave_tokens=stat["behave_mask"])
        stats_tracker.stat(
            behave_imp_weight=stat["behave_imp_weight"],
            behave_approx_kl=stat["behave_approx_kl"],
            denominator="unclipped_behave_tokens",
        )
    if "filtered_fraction" in stat:
        stats_tracker.scalar(rs_filtered_fraction=stat["filtered_fraction"])
    if "is_filtered_fraction" in stat:
        stats_tracker.scalar(is_filtered_fraction=stat["is_filtered_fraction"])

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

    # Score centering reports the correction itself plus the weight/head-mass
    # diagnostics that explain it.
    if sc_correction is not None:
        stats_tracker.stat(
            sc_correction=sc_correction.detach(),
            denominator="n_valid_tokens",
        )
        if sc_loss is not None:
            stats_tracker.stat(
                sc_loss_term=sc_loss,
                denominator="n_valid_tokens",
            )
        if sc_weight is not None:
            stats_tracker.stat(
                sc_tis_weight=sc_weight.detach(),
                denominator="n_valid_tokens",
                reduce_type=ReduceType.AVG_MIN_MAX,
            )
        # Only a band-limited weight can clamp anything; with mode="none" the
        # ratio is untouched and the fraction is not reported.
        if sc_raw_ratio is not None and sc_band is not None:
            inside = band_mask(sc_raw_ratio, *sc_band)
            stats_tracker.stat(
                sc_tis_clamped_fraction=(~inside).float(),
                denominator="n_valid_tokens",
                reduce_type=ReduceType.AVG,
            )
        if sc_metrics:
            stats_tracker.stat(
                sc_rho=sc_metrics["rho"],
                sc_q_mass=sc_metrics["q_mass"],
                sc_p_mass=sc_metrics["p_mass"],
                denominator="n_valid_tokens",
                reduce_type=ReduceType.AVG,
            )

    return loss


def mopd_pg_loss_fn(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    loss_mask: torch.Tensor,
    adv_clip: float,
    proximal_logprobs: torch.Tensor | None = None,
    behavior_importance_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """MOPD policy-gradient loss adapted to off-policy rollouts.

    The stopped-gradient advantage measures the teacher's log-probability gap
    from the current student policy. The rollout policy is used only for the
    per-token importance correction. When PPO rejection sampling is active,
    ``behavior_importance_weight`` is its filtered or clamped
    ``pi_proximal / pi_behavior`` correction. Multiplying it by the differentiable
    ``pi_current / pi_proximal`` ratio applies the same rejection decision to MOPD
    while preserving gradients through the current policy.
    """
    old_logprobs = old_logprobs.detach()
    teacher_logprobs = teacher_logprobs.detach()
    if (proximal_logprobs is None) != (behavior_importance_weight is None):
        raise ValueError(
            "proximal_logprobs and behavior_importance_weight must be provided together"
        )

    raw_advantage = teacher_logprobs - logprobs.detach()
    advantage = raw_advantage.clamp(min=-adv_clip, max=adv_clip)
    log_ratio = logprobs - old_logprobs
    if behavior_importance_weight is None:
        importance_weight = torch.exp(log_ratio)
    else:
        current_to_proximal = torch.exp(logprobs - proximal_logprobs.detach())
        importance_weight = current_to_proximal * behavior_importance_weight.detach()
    pg_loss = -importance_weight * advantage

    mask = loss_mask.to(pg_loss.dtype)
    loss = (pg_loss * mask).sum() / mask.sum().clamp_min(1)
    effective_mask = loss_mask.bool().logical_and(importance_weight.detach() > 0)

    stat = dict(
        loss=pg_loss.detach(),
        advantage=advantage.detach(),
        raw_advantage=raw_advantage.detach(),
        importance_weight=importance_weight.detach(),
        approx_kl=log_ratio.detach(),
        adv_clip_mask=(raw_advantage.abs() > adv_clip).logical_and(effective_mask),
    )
    return loss, stat


# =============================================================================
# Core Functions
# =============================================================================


def compute_prox_logp_approximations(
    old_logp: torch.Tensor,
    logprobs: torch.Tensor,
    versions: torch.Tensor,
    current_version: int,
    method: str | None = None,
) -> dict[str, torch.Tensor]:
    """
    Compute approximation(s) for proximal policy log-probabilities.

    This function approximates the log-probabilities of the proximal policy (one training step
    behind the current policy) using version-aware interpolation between the behavior policy
    (old_logp) and current policy (logprobs). This avoids the need for an expensive forward pass
    to compute the proximal policy's log-probabilities explicitly.

    Args:
        old_logp: log_p_behave from the rollout (behavior policy)
        logprobs: log_p_theta from current training forward pass
        versions: per-token policy versions from rollout (v_behave for each token)
        current_version: current training step version (v_theta)
        method: If specified, only compute this method. If None, compute all methods.

    Returns:
        Dictionary with approximation results. Single key if method specified, all methods otherwise.
    """
    # Assume proximal version is current_version - 1 (last broadcast)
    # In AReaL, proximal policy is the last updated/broadcast policy version
    v_proximal = current_version - 1

    # Extract version information
    v_behave = versions.float()
    v_theta = float(current_version)

    # CRITICAL: Only approximate generated tokens (version >= 0)
    # Prompt tokens (version < 0) must NOT be approximated - they have no generation version
    generated_tokens_mask = versions >= 0

    # Compute interpolation factor alpha
    # When v_behave == v_proximal: alpha=0 (use old_logp)
    # When v_behave == v_theta: alpha=1 (use logprobs)
    # For prompt tokens (version < 0): alpha=0 (no interpolation)
    version_diff = v_theta - v_behave
    version_gap = v_proximal - v_behave
    # Avoid division by zero AND exclude prompt tokens
    alpha = torch.where(
        (version_diff > 0) & generated_tokens_mask,
        version_gap / version_diff,
        torch.zeros_like(v_behave),
    )
    alpha = torch.clamp(alpha, 0.0, 1.0)

    approximations = {}

    # If method is specified, only compute that one
    # Otherwise compute all methods (for metrics comparison)
    methods_to_compute = [method] if method else PROX_APPROX_METHODS_ALL

    for m in methods_to_compute:
        if m == PROX_APPROX_METHOD_LOGLINEAR:
            # Method 1: Log-linear interpolation in log-space (geometric mean in probability space)
            # log(p_prox) = (1-α)·log(p_behave) + α·log(p_theta)
            approximations[PROX_APPROX_METHOD_LOGLINEAR] = old_logp + alpha * (
                logprobs - old_logp
            )

        elif m == PROX_APPROX_METHOD_LINEAR:
            # Method 2: Linear interpolation in probability space (arithmetic mean)
            # p_prox = (1-α)·p_behave + α·p_theta
            # Then convert back to log space: log(p_prox)
            p_behave = torch.exp(old_logp)
            p_theta = torch.exp(logprobs)
            p_arithmetic = (1 - alpha) * p_behave + alpha * p_theta
            approximations[PROX_APPROX_METHOD_LINEAR] = torch.log(p_arithmetic + 1e-10)

        elif m == PROX_APPROX_METHOD_ROLLOUT:
            # Method 3: Use behavior policy from rollout as-is (no approximation)
            # p_prox = p_behave
            # Used for metrics comparison
            approximations[PROX_APPROX_METHOD_ROLLOUT] = old_logp.clone()

    return approximations


def _resolve_proximal_logp(
    prox_logp_gt: torch.Tensor | None,
    prox_logp_method: str,
    old_logp: torch.Tensor,
    logprobs: torch.Tensor,
    versions: torch.Tensor | None,
    current_version: int | None,
) -> torch.Tensor:
    """
    Resolve the proximal policy log-probabilities based on the method.

    This function determines the final proximal log-probabilities to use for PPO training,
    either from ground truth (forward pass) or approximation methods.

    Args:
        prox_logp_gt: Ground truth proximal logp (from forward pass), or None if skipped.
        prox_logp_method: Method to use (recompute, reuse, loglinear, metrics).
        old_logp: Behavior policy log-probabilities.
        logprobs: Current policy log-probabilities (should be detached).
        versions: Per-token policy versions, or None.
        current_version: Current training version, or None.

    Returns:
        Resolved proximal log-probabilities tensor.

    Raises:
        ValueError: If configuration is invalid (e.g., missing required data).
        RuntimeError: If computation fails (None result, NaN, Inf).
    """
    prox_logp_is_none = prox_logp_gt is None

    # Validate configuration when prox_logp is None
    if prox_logp_is_none:
        if not ProxLogpMethod(prox_logp_method).skips_forward_pass():
            raise ValueError(
                f"prox_logp is None but prox_logp_method='{prox_logp_method}'. "
                "This indicates compute_logp() was skipped incorrectly."
            )
        if prox_logp_method != PROX_LOGP_METHOD_REUSE and versions is None:
            raise ValueError(
                f"prox_logp is None with prox_logp_method='{prox_logp_method}' "
                "but versions not available. "
                "Cannot proceed without either ground truth or approximation."
            )

    # Determine prox_logp based on method
    prox_logp = prox_logp_gt  # Default to ground truth (could be None)

    if prox_logp_method == PROX_LOGP_METHOD_REUSE:
        # With one PPO minibatch, the training policy is also the proximal policy.
        prox_logp = logprobs.detach()
    elif prox_logp_method == PROX_LOGP_METHOD_LOGLINEAR:
        # Use loglinear approximation (must compute if prox_logp is None)
        if prox_logp_is_none and versions is not None and current_version is not None:
            approximations = compute_prox_logp_approximations(
                old_logp=old_logp,
                logprobs=logprobs,
                versions=versions,
                current_version=current_version,
                method=PROX_APPROX_METHOD_LOGLINEAR,
            )
            prox_logp = approximations[PROX_APPROX_METHOD_LOGLINEAR]
    elif prox_logp_method == PROX_LOGP_METHOD_METRICS:
        # Metrics mode: use recomputed prox_logp for training,
        # but will also compute approximation metrics later
        pass  # Use prox_logp_gt as-is (should be recomputed)
    # else: PROX_LOGP_METHOD_RECOMPUTE - use prox_logp_gt as-is

    # Safety check: ensure we have prox_logp
    if prox_logp is None:
        raise RuntimeError(
            f"prox_logp is None after handling prox_logp_method='{prox_logp_method}'. "
            "This indicates configuration or computation error."
        )

    # Verify the value is valid
    if torch.isnan(prox_logp).any() or torch.isinf(prox_logp).any():
        raise RuntimeError(
            f"prox_logp contains NaN or Inf with prox_logp_method='{prox_logp_method}'. "
            "This indicates computation failed."
        )

    return prox_logp


def _apply_m2po_masking(
    old_logp: torch.Tensor,
    prox_logp: torch.Tensor,
    loss_mask: torch.Tensor,
    m2_threshold: float,
) -> torch.Tensor:
    """
    Apply M2PO (Second-Momentum PPO) masking to filter high-variance tokens.

    M2PO filters out tokens with high second-momentum (squared difference between
    old and proximal log-probabilities) to reduce gradient variance.

    Args:
        old_logp: Behavior policy log-probabilities.
        prox_logp: Proximal policy log-probabilities.
        loss_mask: Original loss mask [batch, seq_len].
        m2_threshold: Threshold for second-momentum filtering.

    Returns:
        Updated loss mask with M2PO filtering applied.
    """
    delta = old_logp - prox_logp
    m2 = delta * delta
    mask_flat = loss_mask.view(-1)
    m2_selected = m2.view(-1)[mask_flat]

    if m2_selected.numel() == 0:
        return loss_mask

    sorted_m2, indices = torch.sort(m2_selected, descending=True)
    restored_indices = torch.argsort(indices)
    sorted_m2_loss_mask = _get_m2po_loss_mask(
        sorted_m2=sorted_m2, m2_threshold=m2_threshold
    )
    m2_selected_mask = sorted_m2_loss_mask[restored_indices]

    m2_full_flat = torch.zeros_like(
        mask_flat, dtype=torch.bool, device=loss_mask.device
    )
    m2_full_flat[mask_flat] = m2_selected_mask

    return m2_full_flat.view_as(loss_mask)


def _get_m2po_loss_mask(
    sorted_m2: torch.Tensor,
    m2_threshold: float,
) -> torch.Tensor:
    """
    Get the mask for M2PO loss based on the second-momentum threshold.
    Mask the tokens whose second-momentum is the largest, until the average second-momentum is below the threshold.
    """
    n = sorted_m2.numel()
    if n == 0:
        return torch.ones_like(sorted_m2, dtype=torch.bool)

    # Suffix sums: S[i] = sum(sorted_m2[i:])
    suffix_sums = sorted_m2.flip(0).cumsum(0).flip(0)

    # Number of elements in suffix: N[i] = n - i
    counts = torch.arange(n, 0, -1, device=sorted_m2.device, dtype=sorted_m2.dtype)

    # Average of suffix: A[i] = S[i] / N[i]
    avg_m2_suffix = suffix_sums / counts

    # Find the first index `k` where the average of the rest is below threshold.
    below_threshold_indices = torch.where(avg_m2_suffix < m2_threshold)[0]

    if len(below_threshold_indices) > 0:
        num_to_mask = below_threshold_indices[0].item()
    else:
        # All suffix averages are >= threshold. Mask all but one to satisfy assertion.
        num_to_mask = n - 1

    loss_mask = torch.ones_like(sorted_m2, dtype=torch.bool)
    if num_to_mask > 0:
        loss_mask[:num_to_mask] = False

    if loss_mask.sum() == 0:
        raise RuntimeError("All tokens are masked out when getting the m2po loss mask.")

    return loss_mask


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
