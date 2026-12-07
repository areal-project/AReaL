# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations  # noqa

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch
from openai.types.chat import ChatCompletion
from openai.types.responses.response import Response
from openai.types.responses.response_input_param import ResponseInputParam

from areal.api import ModelResponse
from areal.engine.r3.preprocess import preprocess_routed_experts_batch
from areal.utils.data import RolloutGroup, concat_padded_tensors, get_batch_size


class ApiType(str, Enum):
    """API type for interaction."""

    COMPLETION = "completion"
    RESPONSE = "response"
    NONE = "none"


class InputName(str, Enum):
    """Input name used for logging."""

    MESSAGES = "messages"
    INPUT_DATA = "input_data"
    NONE = "none"


@dataclass
class InteractionWithTokenLogpReward:
    """Internal structure to store completions/responses with their rewards."""

    # Common
    model_response: ModelResponse | None = None
    reward: float | None = None
    original_reward: float | None = None
    token_rewards: torch.Tensor | None = None
    parent: InteractionWithTokenLogpReward | None = None
    chat_template_type: str = "hf"
    r3_num_moe_layers: int | None = None
    r3_topk: int | None = None
    _cache: dict[str, Any] | None = None

    # Multimodal training data prepared from the complete prompt for this turn.
    prompt_token_ids: list[int] | None = None
    mm_token_type_ids: list[int] | None = None
    multi_modal_input: dict[str, torch.Tensor] | None = None

    # Fields used for parent-child relationship resolving
    messages: list[dict] = field(default_factory=list)
    output_message_list: list[dict] | None = None

    # Completion fields (optional for response)
    completion: ChatCompletion | None = None

    # Response fields (optional for completion)
    response: Response | None = None
    input_data: str | ResponseInputParam = field(default_factory=lambda: "")

    # One explicit normalization reference per logical rollout, when row scores differ.
    rollout_reward: float | None = None
    # Assigned by GroupedRolloutWorkflow before merging independently sampled slots.
    rollout_index: int | None = None

    # Interaction ID cache (used for deserialization)
    _interaction_id: str | None = None

    # Per-interaction dump metadata, kept separate from training tensors.
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def has_tensor_data(self) -> bool:
        return self.model_response is not None or self._cache is not None

    @property
    def is_completion(self) -> bool:
        return self.completion is not None

    @property
    def is_response(self) -> bool:
        return self.response is not None

    @property
    def api_type(self) -> ApiType:
        """API type (completion/response)."""
        if self.is_completion:
            return ApiType.COMPLETION
        elif self.is_response:
            return ApiType.RESPONSE
        else:
            return ApiType.NONE

    @property
    def input_name_for_logging(self) -> InputName:
        """Input name used for logging."""
        if self.is_completion:
            return InputName.MESSAGES
        elif self.is_response:
            return InputName.INPUT_DATA
        else:
            return InputName.NONE

    @property
    def current_data(self) -> list[dict] | str | ResponseInputParam | None:
        if self.is_completion:
            return self.messages
        elif self.is_response:
            return self.input_data
        else:
            return None

    @property
    def parent_data(self) -> list[dict] | str | ResponseInputParam | None:
        if self.parent is None:
            return None
        return self.parent.current_data

    @property
    def interaction_id(self) -> str | None:
        if self.is_completion:
            return self.completion.id
        elif self.is_response:
            return self.response.id
        elif self._interaction_id is not None:
            return self._interaction_id
        else:
            return None

    @interaction_id.setter
    def interaction_id(self, value):
        if self.is_completion or self.is_response:
            raise ValueError("Cannot set ID for completion or responses")
        self._interaction_id = value

    @property
    def created_at(self) -> float | None:
        if self.is_completion:
            return float(self.completion.created)
        elif self.is_response:
            return float(self.response.created_at)
        else:
            return None

    @property
    def remaining_messages(self) -> list[dict]:
        if self.parent is None:
            return self.messages
        assert self.parent.output_message_list is not None, (
            "Parent output message is not set."
        )
        parent_len = len(self.parent.messages + self.parent.output_message_list)
        return self.messages[parent_len:]

    def _concat_turn_data(
        self, seq_len: int
    ) -> (
        tuple[list[float], list[int], list[int], list[int], torch.Tensor | None] | None
    ):
        """Materialize an uncached concat chain once at its leaf."""
        chain = []
        node = self
        while True:
            response = node.model_response
            # Keep the existing path for cached tensor-only interactions and R3,
            # whose historical routes need to be stitched at each turn boundary.
            if (
                node._cache is not None
                or response is None
                or response.routed_experts is not None
                or node.r3_num_moe_layers is not None
                or node.r3_topk is not None
                or len(response.output_logprobs) != response.output_len
                or len(response.output_versions) != response.output_len
            ):
                return None
            chain.append((node, response))
            if node.chat_template_type != "concat" or node.parent is None:
                break
            node = node.parent

        logprobs = [0.0] * seq_len
        loss_mask = [0] * seq_len
        versions = [-1] * seq_len
        turn_ids = [-1] * seq_len
        token_rewards = None
        parent_response = None
        parent_end = 0
        turn_id = 0
        for node, response in reversed(chain):
            if (
                node.prompt_token_ids is not None
                and node.prompt_token_ids != response.input_tokens
            ):
                raise ValueError(
                    "The VLM processor prompt tokens do not match the rollout response "
                    "input tokens. The trajectory cannot be trained safely."
                )
            if parent_response is not None and (
                response.input_len < parent_end
                or response.input_tokens[: parent_response.input_len]
                != parent_response.input_tokens
                or response.input_tokens[parent_response.input_len : parent_end]
                != parent_response.output_tokens
            ):
                raise ValueError(
                    "Concat child prompt does not preserve the parent's sampled "
                    "token prefix. Inheriting its logprobs would train different "
                    "actions from those sampled during rollout."
                )
            if (
                node.mm_token_type_ids
                and len(node.mm_token_type_ids) != response.input_len
            ):
                raise ValueError(
                    "Multimodal token type IDs do not match the rollout prompt "
                    f"length: {len(node.mm_token_type_ids)} != {response.input_len}."
                )
            end = response.input_len + response.output_len
            span = slice(response.input_len, end)
            logprobs[span] = response.output_logprobs
            loss_mask[span] = [1] * response.output_len
            versions[span] = response.output_versions
            turn_ids[span] = [turn_id] * response.output_len
            if response.output_len:
                turn_id += 1
            if node.token_rewards is not None:
                if node.token_rewards.shape != torch.Size((response.output_len,)):
                    raise ValueError(
                        f"token_rewards must be shape ({response.output_len},), got "
                        f"{tuple(node.token_rewards.shape)}"
                    )
                if token_rewards is None:
                    token_rewards = torch.zeros(
                        seq_len, dtype=torch.float32, device="cpu"
                    )
                token_rewards[span] = node.token_rewards.detach()
            parent_response = response
            parent_end = end
        return logprobs, loss_mask, versions, turn_ids, token_rewards

    def to_tensor_dict(self) -> dict[str, Any]:
        if self._cache is not None:
            return self._cache
        resp = self.model_response
        assert resp is not None, "Model response is not set."
        if (
            self.prompt_token_ids is not None
            and self.prompt_token_ids != resp.input_tokens
        ):
            raise ValueError(
                "The VLM processor prompt tokens do not match the rollout response "
                "input tokens. The trajectory cannot be trained safely."
            )
        self.seq_tokens = seq = resp.input_tokens + resp.output_tokens
        if self.parent is not None and self.r3_num_moe_layers is not None:
            if self.parent.r3_num_moe_layers is None:
                self.parent.r3_num_moe_layers = self.r3_num_moe_layers
            if self.parent.r3_topk is None:
                self.parent.r3_topk = self.r3_topk
        routed_experts = None
        r3_routing_valid = None

        if self.token_rewards is not None:
            if self.token_rewards.shape != torch.Size((resp.output_len,)):
                raise ValueError(
                    f"token_rewards must be shape ({resp.output_len},), got "
                    f"{tuple(self.token_rewards.shape)}"
                )

        parent_token_rewards_tensor = None
        concat_turn_data = (
            self._concat_turn_data(len(seq))
            if self.chat_template_type == "concat" and self.parent is not None
            else None
        )
        concat_token_rewards = None
        if concat_turn_data is not None:
            logprobs, loss_mask, versions, turn_ids, concat_token_rewards = (
                concat_turn_data
            )
        elif self.chat_template_type == "concat" and self.parent is not None:
            parent_res = self.parent.to_tensor_dict()
            parent_logprobs = parent_res["logprobs"].squeeze(0).tolist()
            parent_loss_mask = parent_res["loss_mask"].squeeze(0).tolist()
            parent_versions = parent_res["versions"].squeeze(0).tolist()
            parent_turn_ids = parent_res["turn_ids"].squeeze(0).tolist()
            parent_len = len(parent_logprobs)
            parent_tokens = parent_res["input_ids"].squeeze(0).tolist()
            if resp.input_tokens[:parent_len] != parent_tokens:
                raise ValueError(
                    "Concat child prompt does not preserve the parent's sampled "
                    "token prefix. Inheriting its logprobs would train different "
                    "actions from those sampled during rollout."
                )
            assert (
                parent_len
                == len(parent_loss_mask)
                == len(parent_versions)
                == len(parent_turn_ids)
            )
            valid_parent_turn_ids = [tid for tid in parent_turn_ids if tid >= 0]
            own_turn_id = max(valid_parent_turn_ids) + 1 if valid_parent_turn_ids else 0
            parent_token_rewards_tensor = parent_res.get("token_rewards")
            current_r3 = self._r3_tensor_dict(seq_len=len(seq))
            if resp.input_len >= parent_len:
                logprobs = (
                    parent_logprobs
                    + [0.0] * (resp.input_len - parent_len)
                    + resp.output_logprobs
                )
                loss_mask = (
                    parent_loss_mask
                    + [0] * (resp.input_len - parent_len)
                    + [1] * resp.output_len
                )
                versions = (
                    parent_versions
                    + [-1] * (resp.input_len - parent_len)
                    + resp.output_versions
                )
                if current_r3 is not None:
                    parent_routed = parent_res.get("routed_experts")
                    parent_valid = parent_res.get("r3_routing_valid")
                    if parent_routed is not None and parent_valid is not None:
                        current_routed = current_r3["routed_experts"].squeeze(0)
                        routed_experts = torch.cat(
                            [
                                # The parent's final sampled token was not
                                # forwarded there. Use its captured child route
                                # while preserving earlier historical routes.
                                parent_routed.squeeze(0)[:-1],
                                current_routed[parent_len - 1 :],
                            ],
                            dim=0,
                        ).unsqueeze(0)
                        r3_routing_valid = (
                            parent_valid.bool() & current_r3["r3_routing_valid"].bool()
                        )
                    else:
                        routed_experts = current_r3["routed_experts"]
                        r3_routing_valid = torch.zeros(1, dtype=torch.bool)
                turn_ids = (
                    parent_turn_ids
                    + [-1] * (resp.input_len - parent_len)
                    + [own_turn_id] * resp.output_len
                )
        else:
            logprobs = [0.0] * resp.input_len + resp.output_logprobs
            loss_mask = [0] * resp.input_len + [1] * resp.output_len
            versions = [-1] * resp.input_len + resp.output_versions
            current_r3 = self._r3_tensor_dict(seq_len=len(seq))
            if current_r3 is not None:
                routed_experts = current_r3["routed_experts"]
                r3_routing_valid = current_r3["r3_routing_valid"]
            turn_ids = [-1] * resp.input_len + [0] * resp.output_len
        reward = self.reward if self.reward is not None else 0.0
        original_reward = (
            self.original_reward if self.original_reward is not None else reward
        )
        result = dict(
            # unsqueeze to add an additional batch dimension
            input_ids=torch.tensor(seq).unsqueeze(0),
            loss_mask=torch.tensor(loss_mask).unsqueeze(0),
            logprobs=torch.tensor(logprobs).unsqueeze(0),
            versions=torch.tensor(versions).unsqueeze(0),
            turn_ids=torch.tensor(turn_ids, dtype=torch.int32).unsqueeze(0),
            attention_mask=torch.ones(len(seq), dtype=torch.bool).unsqueeze(0),
            # reward
            rewards=torch.tensor([float(reward)]),
            original_rewards=torch.tensor([float(original_reward)]),
            is_truncated=torch.tensor([resp.stop_reason == "length"], dtype=torch.bool),
        )
        if routed_experts is not None and r3_routing_valid is not None:
            result["routed_experts"] = routed_experts
            result["r3_routing_valid"] = r3_routing_valid
        if self.mm_token_type_ids is not None or self.multi_modal_input is not None:
            mm_token_type_ids = self.mm_token_type_ids or [0] * resp.input_len
            if len(mm_token_type_ids) != resp.input_len:
                raise ValueError(
                    "Multimodal token type IDs do not match the rollout prompt "
                    f"length: {len(mm_token_type_ids)} != {resp.input_len}."
                )
            result["mm_token_type_ids"] = torch.tensor(
                mm_token_type_ids + [0] * resp.output_len,
                dtype=torch.long,
            ).unsqueeze(0)
            result["multi_modal_input"] = [self.multi_modal_input or {}]
        if concat_token_rewards is not None:
            result["token_rewards"] = concat_token_rewards.unsqueeze(0)
        elif self.token_rewards is not None or parent_token_rewards_tensor is not None:
            token_rewards = torch.zeros(len(seq), dtype=torch.float32, device="cpu")
            if parent_token_rewards_tensor is not None and resp.input_len >= parent_len:
                token_rewards[:parent_len] = parent_token_rewards_tensor.squeeze(0)
            if self.token_rewards is not None:
                token_rewards[resp.input_len :] = self.token_rewards.detach()
            result["token_rewards"] = token_rewards.unsqueeze(0)
        self._cache = result
        return result

    def _r3_tensor_dict(self, *, seq_len: int) -> dict[str, torch.Tensor] | None:
        resp = self.model_response
        if resp is None:
            return None
        if (
            resp.routed_experts is None
            and self.r3_num_moe_layers is None
            and self.r3_topk is None
        ):
            return None
        if self.r3_num_moe_layers is None or self.r3_topk is None:
            raise ValueError(
                "Interaction received routed_experts but R3 MoE shape is not "
                "configured. Set r3_num_moe_layers and r3_topk before tensor export."
            )
        return preprocess_routed_experts_batch(
            [resp.routed_experts],
            seq_lens=[seq_len],
            num_moe_layers=self.r3_num_moe_layers,
            topk=self.r3_topk,
        )


def configure_r3_interactions(
    interactions: dict[str, InteractionWithTokenLogpReward],
    *,
    num_moe_layers: int | None,
    topk: int | None,
) -> None:
    if num_moe_layers is None or topk is None:
        return

    seen: set[int] = set()

    def _configure(interaction: InteractionWithTokenLogpReward) -> None:
        ident = id(interaction)
        if ident in seen:
            return
        seen.add(ident)
        interaction.r3_num_moe_layers = num_moe_layers
        interaction.r3_topk = topk
        if (
            interaction.model_response is not None
            and interaction._cache is not None
            and "routed_experts" not in interaction._cache
        ):
            # A missing-route response may have been exported before R3 was
            # configured. Rebuild it with the invalid-routing side channel.
            interaction._cache = None
        if interaction.parent is not None:
            _configure(interaction.parent)

    for interaction in interactions.values():
        _configure(interaction)


def _interaction_rollout_reward(
    interactions: list[InteractionWithTokenLogpReward],
) -> float | None:
    references = {
        v.rollout_reward for v in interactions if v.rollout_reward is not None
    }
    if len(references) > 1:
        raise ValueError("Interactions in one rollout must share rollout_reward")
    reference = next(iter(references), None)
    RolloutGroup((len(interactions),), (reference,))
    return reference


def concat_tensor_interactions(
    interactions: dict[str, InteractionWithTokenLogpReward],
) -> dict[str, Any]:
    """Export tensor rows while retaining the wrapper's logical membership."""
    batches = []
    counts: list[int] = []
    rewards: list[float | None] = []
    members: dict[int, list[InteractionWithTokenLogpReward]] = {}
    for interaction in interactions.values():
        index = (
            interaction.rollout_index if interaction.rollout_index is not None else 0
        )
        members.setdefault(index, []).append(interaction)
    for member in members.values():
        tensors = [v.to_tensor_dict() for v in member]
        batches.extend(tensors)
        counts.append(sum(get_batch_size(t) for t in tensors))
        rewards.append(_interaction_rollout_reward(member))
    result = concat_padded_tensors(batches)
    result["rollout_group"] = RolloutGroup(tuple(counts), tuple(rewards))
    return result


def normalize_group_rewards(
    results: list[dict[str, InteractionWithTokenLogpReward] | None],
) -> bool:
    """Normalize one scalar reward per rollout while preserving raw rewards."""
    if not results:
        return False

    reward_per_result: list[float | None] = []
    for result in results:
        if not result:
            reward_per_result.append(None)
            continue
        last_id = next(reversed(result))
        reward_per_result.append(result[last_id].reward)

    if any(reward is None for reward in reward_per_result):
        return False

    rewards = torch.tensor(reward_per_result, dtype=torch.float32)
    mean = rewards.mean()
    std = rewards.std(unbiased=False) if rewards.numel() > 1 else torch.tensor(1.0)
    normalized_rewards = ((rewards - mean) / (std + 1e-8)).tolist()

    for result, normalized_reward in zip(results, normalized_rewards):
        assert result is not None
        for interaction in result.values():
            if interaction.reward is None:
                continue
            interaction.original_reward = interaction.reward
            interaction.reward = normalized_reward
            if interaction._cache is not None:
                interaction._cache["rewards"] = torch.tensor([float(normalized_reward)])
                interaction._cache["original_rewards"] = torch.tensor(
                    [float(interaction.original_reward)]
                )
    return True


def normalize_logical_rollout_rewards(
    results: list[dict[str, InteractionWithTokenLogpReward] | None],
    *,
    use_std: bool = True,
) -> bool:
    """Normalize row rewards against one explicit or equal-row rollout reference."""
    if not results or any(not result for result in results):
        return False
    references: list[float] = []
    for result in results:
        assert result is not None
        interactions = list(result.values())
        reference = _interaction_rollout_reward(interactions)
        if any(v.reward is None for v in interactions):
            return False
        if reference is None:
            row_rewards = {v.reward for v in interactions}
            if len(row_rewards) != 1:
                raise ValueError(
                    "Split rollout row rewards differ; supply an explicit "
                    "rollout_reward for reward normalization."
                )
            reference = interactions[0].reward
            for interaction in interactions:
                if interaction._cache is not None:
                    torch._assert_async(
                        torch.all(interaction._cache["rewards"] == reference),
                        "Split rollout row rewards differ; supply an explicit "
                        "rollout_reward for reward normalization.",
                    )
        references.append(reference)

    rewards = torch.tensor(references, dtype=torch.float32)
    mean = rewards.mean()
    std = (
        rewards.std(unbiased=False) if len(references) > 1 else rewards.new_tensor(1.0)
    )
    scale = torch.where(std <= 1e-8, 1.0, std + 1e-8) if use_std else 1.0
    row_rewards = torch.tensor(
        [v.reward for result in results for v in result.values()], dtype=torch.float32
    )
    normalized_rows = iter(((row_rewards - mean) / scale).tolist())
    normalized_references = ((rewards - mean) / scale).tolist()
    for result, reference in zip(results, normalized_references):
        assert result is not None
        for interaction in result.values():
            interaction.original_reward = interaction.reward
            interaction.reward = next(normalized_rows)
            interaction.rollout_reward = reference
            if interaction._cache is not None:
                # Cached exports can contain more than one physical row.
                cache = interaction._cache
                cache["original_rewards"] = cache["rewards"].clone()
                cache["rewards"] = (cache["rewards"].float() - mean) / scale
    return True


def concat_string_interactions(
    interactions: dict[str, InteractionWithTokenLogpReward],
) -> dict[str, list[dict]]:
    """Concat interactions that lack tensor data (e.g. external API mode).

    Returns a dict with an ``"interactions"`` key containing a list of
    ``{"request": ..., "response": ..., "reward": ...}`` dicts, one per
    interaction.  This is the counterpart of
    :func:`~areal.utils.data.concat_padded_tensors` for string-only
    trajectories.
    """
    return {
        "interactions": [
            {
                "request": v.messages,
                "response": (
                    v.output_message_list[0]["content"] if v.output_message_list else ""
                ),
                "reward": v.reward,
            }
            for v in interactions.values()
        ]
    }
