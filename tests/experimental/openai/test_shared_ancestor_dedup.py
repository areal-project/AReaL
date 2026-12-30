# SPDX-License-Identifier: Apache-2.0

"""Unit tests for shared-ancestor loss-mask deduplication in concat exports."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from areal.api import ModelResponse
from areal.experimental.openai.cache import InteractionCache
from areal.experimental.openai.finalization import (
    EpisodeRewardError,
    finalize_interactions,
)
from areal.experimental.openai.proxy.server import (
    ExportTrajectoriesRequest,
    SessionData,
    deserialize_interactions,
    serialize_interactions,
)
from areal.experimental.openai.types import (
    InteractionWithTokenLogpReward,
    concat_tensor_interactions,
    configure_r3_interactions,
    normalize_logical_rollout_rewards,
)
from areal.trainer.ppo.advantage_algorithms import TemporalInputs, turn_gae
from areal.trainer.ppo.lambda_fn import vapo_length_adaptive_gae
from areal.trainer.ppo.turn_utils import align_turn_ids


def _make_turn(
    cid: str,
    *,
    messages: list[dict],
    output_text: str,
    input_tokens: list[int],
    output_tokens: list[int],
    routed_start: int | None = None,
    r3_fill: int | None = None,
    response_parse: dict | None = None,
) -> InteractionWithTokenLogpReward:
    routed_experts = None
    if r3_fill is not None:
        start = routed_start if routed_start is not None else 0
        end = len(input_tokens) + len(output_tokens) - 1
        routed_experts = np.full((end - start, 40, 8), r3_fill, dtype=np.uint8)
    turn = InteractionWithTokenLogpReward(
        _interaction_id=cid,
        messages=messages,
        output_message_list=[{"role": "assistant", "content": output_text}],
        chat_template_type="concat",
        model_response=ModelResponse(
            input_tokens=list(input_tokens),
            output_tokens=list(output_tokens),
            output_logprobs=[-0.1 * (i + 1) for i in range(len(output_tokens))],
            output_versions=[1] * len(output_tokens),
            routed_experts=routed_experts,
            routed_experts_start_len=routed_start,
        ),
        metadata={"response_parse": response_parse} if response_parse else {},
    )
    return turn


def _build_reactive_compaction_cache(
    *, with_r3_compact: bool = False
) -> InteractionCache:
    """Build a reactive-compaction session with a Y-fork before compaction:

    t1 -> t2 -> t3      (pre-compact main chain, preserved turn t3)
             -> compact (summary request forked off t2)
    t4 -> t5            (post-compact disjoint chain, terminal reward)
    """
    cache = InteractionCache(session_id="reactive-compact")

    m1 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "u1"}]
    in1 = [1, 2, 3]
    out1 = [11, 12]
    t1 = _make_turn(
        "t1",
        messages=m1,
        output_text="a1",
        input_tokens=in1,
        output_tokens=out1,
        routed_start=0 if with_r3_compact else None,
        r3_fill=1 if with_r3_compact else None,
    )
    cache["t1"] = t1

    m2 = m1 + t1.output_message_list + [{"role": "user", "content": "u2"}]
    in2 = in1 + out1 + [4, 5]
    out2 = [21, 22, 23]
    t2 = _make_turn(
        "t2",
        messages=m2,
        output_text="a2",
        input_tokens=in2,
        output_tokens=out2,
        routed_start=(len(in1) + len(out1) - 1) if with_r3_compact else None,
        r3_fill=2 if with_r3_compact else None,
    )
    cache["t2"] = t2

    m3 = m2 + t2.output_message_list + [{"role": "user", "content": "u3"}]
    in3 = in2 + out2 + [6]
    out3 = [31, 32]
    t3 = _make_turn(
        "t3",
        messages=m3,
        output_text="a3",
        input_tokens=in3,
        output_tokens=out3,
        routed_start=(len(in2) + len(out2) - 1) if with_r3_compact else None,
        r3_fill=3 if with_r3_compact else None,
    )
    cache["t3"] = t3

    # Reactive compaction forks off t2 (omitting t3's output) to summarize t1..t2.
    m_c = m2 + t2.output_message_list + [{"role": "user", "content": "summarize"}]
    in_c = in2 + out2 + [7, 8, 9]
    out_c = [41, 42, 43, 44]
    compact = _make_turn(
        "compact",
        messages=m_c,
        output_text="<summary>s</summary>",
        input_tokens=in_c,
        output_tokens=out_c,
        routed_start=(len(in2) + len(out2) - 1) if with_r3_compact else None,
        r3_fill=4 if with_r3_compact else None,
    )
    cache["compact"] = compact

    # Post-compaction chain starts a brand-new root.
    m4 = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "summary + preserved t3"},
    ]
    in4 = [1, 50, 51, 52]
    out4 = [61, 62]
    t4 = _make_turn(
        "t4",
        messages=m4,
        output_text="a4",
        input_tokens=in4,
        output_tokens=out4,
        routed_start=0 if with_r3_compact else None,
        r3_fill=5 if with_r3_compact else None,
    )
    cache["t4"] = t4

    m5 = m4 + t4.output_message_list + [{"role": "user", "content": "u5"}]
    in5 = in4 + out4 + [53]
    out5 = [71, 72, 73]
    t5 = _make_turn(
        "t5",
        messages=m5,
        output_text="a5",
        input_tokens=in5,
        output_tokens=out5,
        routed_start=(len(in4) + len(out4) - 1) if with_r3_compact else None,
        r3_fill=6 if with_r3_compact else None,
    )
    cache["t5"] = t5

    assert t2.parent is t1
    assert t3.parent is t2
    assert compact.parent is t2
    assert t4.parent is None
    assert t5.parent is t4
    return cache


@pytest.mark.parametrize("materialize_first", [False, True])
@pytest.mark.parametrize("with_r3_compact", [False, True])
def test_reactive_compaction_deduplicates_shared_ancestors_and_preserves_r3(
    materialize_first, with_r3_compact
):
    cache = _build_reactive_compaction_cache(with_r3_compact=with_r3_compact)
    cache.set_last_reward(0.6, final_task_reward=True)

    if materialize_first:
        for leaf in cache.export_interactions(style="concat").values():
            if with_r3_compact:
                configure_r3_interactions({"l": leaf}, num_moe_layers=40, topk=8)
            leaf.to_tensor_dict()

    exported = finalize_interactions(
        cache,
        style="concat",
        episode_reward=0.6,
        drop_retry_orphans=True,
        deduplicate_shared_ancestors=True,
    )
    assert list(exported) == ["t3", "compact", "t5"]
    assert [leaf.reward for leaf in exported.values()] == [0.6, 0.6, 0.6]
    assert [leaf.rollout_reward for leaf in exported.values()] == [0.6, 0.6, 0.6]
    assert exported["t3"].masked_ancestor_ids == frozenset()
    assert exported["compact"].masked_ancestor_ids == frozenset({"t1", "t2"})
    assert exported["t5"].masked_ancestor_ids == frozenset()

    # Serialize/deserialize + R3 configuration must keep shared-prefix masks intact.
    serialized = serialize_interactions(
        exported,
        r3_num_moe_layers=40 if with_r3_compact else None,
        r3_topk=8 if with_r3_compact else None,
    )
    restored = deserialize_interactions(serialized)

    t3_td = restored["t3"].to_tensor_dict()
    c_td = restored["compact"].to_tensor_dict()
    t5_td = restored["t5"].to_tensor_dict()

    # t3 owns t1 (2) + t2 (3) + t3 (2) = 7 tokens across turns 0, 1, 2.
    assert t3_td["loss_mask"].sum().item() == 7
    assert sorted(torch.unique(t3_td["turn_ids"][t3_td["turn_ids"] >= 0]).tolist()) == [
        0,
        1,
        2,
    ]

    # compact masks t1 & t2 completely; only its own 4 summary tokens train (turn 0).
    assert c_td["loss_mask"].sum().item() == 4
    c_in_len = len(cache["compact"].model_response.input_tokens)
    assert c_td["loss_mask"][0, :c_in_len].sum().item() == 0
    assert c_td["loss_mask"][0, c_in_len:].tolist() == [1, 1, 1, 1]
    assert torch.all(c_td["logprobs"][0, :c_in_len] == 0.0)
    assert torch.all(c_td["versions"][0, :c_in_len] == -1)
    assert torch.all(c_td["turn_ids"][0, :c_in_len] == -1)
    assert c_td["turn_ids"][0, c_in_len:].tolist() == [0, 0, 0, 0]

    # t5 owns t4 (2) + t5 (3) = 5 tokens across turns 0, 1.
    assert t5_td["loss_mask"].sum().item() == 5
    assert sorted(torch.unique(t5_td["turn_ids"][t5_td["turn_ids"] >= 0]).tolist()) == [
        0,
        1,
    ]

    if with_r3_compact:
        # Full R3 route tensor is assembled across t1 -> t2 -> compact despite masking.
        assert c_td["routed_experts"].shape == (1, c_td["input_ids"].shape[1], 40, 8)
        assert bool(c_td["r3_routing_valid"].item()) is True
        assert int(c_td["routed_experts"][0, 0, 0, 0].item()) == 1
        assert int(c_td["routed_experts"][0, -2, 0, 0].item()) == 4

    # Total trainable tokens = exact 1x coverage of all 6 generated turns (2+3+2+4+2+3=16).
    batch = concat_tensor_interactions(restored)
    assert batch["loss_mask"].sum().item() == 16
    assert batch["rollout_group"].row_counts == (3,)
    assert batch["rollout_group"].rewards == (0.6,)

    # Logical GRPO mean counts this 3-row rollout once alongside a peer rollout.
    peer = {"peer": InteractionWithTokenLogpReward(reward=0.2)}
    assert normalize_logical_rollout_rewards([restored, peer], use_std=False)
    expected_norm = 0.6 - (0.6 + 0.2) / 2  # +0.2
    torch.testing.assert_close(
        concat_tensor_interactions(restored)["rewards"],
        torch.full((3,), expected_norm),
        rtol=1e-6,
        atol=1e-6,
    )

    # Verify turn_gae with VAPO adaptive lambda runs cleanly on the deduplicated batch.
    loss_mask = torch.roll(batch["loss_mask"].float(), shifts=-1, dims=-1)
    turn_ids = align_turn_ids(batch["turn_ids"])
    rewards = torch.zeros_like(loss_mask)
    token_loss_mask = batch["loss_mask"].bool()
    positions = torch.arange(token_loss_mask.size(1))
    last_tok = torch.where(token_loss_mask, positions, 0).amax(dim=-1)
    rewards[torch.arange(3), (last_tok - 1).clamp_min(0)] = expected_norm
    res = turn_gae(
        TemporalInputs(
            rewards=rewards,
            values=torch.zeros_like(loss_mask),
            loss_mask=loss_mask,
            turn_ids=turn_ids,
            seq_no_eos_mask=torch.zeros(3, dtype=torch.bool),
            bootstrap_values=torch.zeros(3),
            discount=1.0,
            gae_lambda=vapo_length_adaptive_gae,
            gae_lambda_kwargs={"alpha": 1.5},
        )
    )
    # Row 1 (compact) has 1 effective turn -> every active summary token gets +0.2.
    c_active = loss_mask[1].bool()
    assert c_active.sum().item() == 4
    torch.testing.assert_close(
        res.advantages[1, c_active],
        torch.full((4,), expected_norm),
        rtol=1e-5,
        atol=1e-5,
    )
    assert torch.all(res.advantages[1, ~c_active] == 0.0)


def test_deeper_main_branch_owns_shared_prefix_over_earlier_short_fork():
    """A deeper continuing branch owns shared ancestors over an earlier short fork."""
    cache = InteractionCache(session_id="deeper-wins")
    m1 = [{"role": "user", "content": "q1"}]
    t1 = _make_turn(
        "t1", messages=m1, output_text="a1", input_tokens=[1, 2], output_tokens=[10, 11]
    )
    cache["t1"] = t1

    m_side = m1 + t1.output_message_list + [{"role": "user", "content": "side"}]
    side = _make_turn(
        "side",
        messages=m_side,
        output_text="s",
        input_tokens=[1, 2, 10, 11, 3],
        output_tokens=[20],
    )
    cache["side"] = side

    m2 = m1 + t1.output_message_list + [{"role": "user", "content": "q2"}]
    t2 = _make_turn(
        "t2",
        messages=m2,
        output_text="a2",
        input_tokens=[1, 2, 10, 11, 4],
        output_tokens=[30, 31],
    )
    cache["t2"] = t2

    m3 = m2 + t2.output_message_list + [{"role": "user", "content": "q3"}]
    t3 = _make_turn(
        "t3",
        messages=m3,
        output_text="a3",
        input_tokens=[1, 2, 10, 11, 4, 30, 31, 5],
        output_tokens=[40, 41],
    )
    cache["t3"] = t3
    cache.set_last_reward(1.0, final_task_reward=True)

    exported = finalize_interactions(
        cache,
        style="concat",
        episode_reward=1.0,
        deduplicate_shared_ancestors=True,
    )
    assert list(exported) == ["side", "t3"]
    assert exported["t3"].masked_ancestor_ids == frozenset()
    assert exported["side"].masked_ancestor_ids == frozenset({"t1"})
    assert exported["t3"].to_tensor_dict()["loss_mask"].sum().item() == 6
    assert exported["side"].to_tensor_dict()["loss_mask"].sum().item() == 1


def test_dedup_still_rejects_other_graph_ambiguities_and_non_concat():
    """Enabling shared-ancestor dedup must not weaken conflict or style checks."""
    cache = _build_reactive_compaction_cache()
    cache.set_reward("t3", 0.2)
    cache.set_last_reward(0.8, final_task_reward=True)

    exported = finalize_interactions(
        cache,
        style="concat",
        episode_reward=0.8,
        deduplicate_shared_ancestors=True,
    )
    # Conflict on t3 (0.2 != 0.8) must still block episode assignment.
    assert exported["compact"].reward is None

    with pytest.raises(EpisodeRewardError, match="requires concat export"):
        finalize_interactions(
            InteractionCache(),
            style="individual",
            deduplicate_shared_ancestors=True,
        )


def test_session_data_export_combines_empty_pruning_and_shared_dedup():
    """End-to-end SessionData.export_interactions handles both r3 failure modes."""
    cache = _build_reactive_compaction_cache()
    # Inject a max_tokens empty reply + continuation fork under t1 alongside t2.
    m_empty = (
        cache["t1"].messages
        + cache["t1"].output_message_list
        + [{"role": "user", "content": "u2_before_trunc"}]
    )
    empty = _make_turn(
        "empty_trunc",
        messages=m_empty,
        output_text="",
        input_tokens=[1, 2, 3, 11, 12, 99],
        output_tokens=[88],
        response_parse={
            "tool_call_parse_failed": False,
            "has_content": False,
            "has_tool_calls": False,
        },
    )
    cache["empty_trunc"] = empty
    assert empty.parent is cache["t1"]
    # Ensure t5 remains the final turn of the episode before recording task reward.
    cache.move_to_end("t5")

    cache.set_last_reward(0.75, final_task_reward=True)
    session = SessionData(session_id="combined-r3")
    session._completions = cache
    session.finish()

    req = ExportTrajectoriesRequest(
        session_id="combined-r3",
        style="concat",
        drop_retry_orphans=True,
        episode_reward=0.75,
        response_validation_policy="artifact_reward",
        deduplicate_shared_ancestors=True,
    )
    exported = session.export_interactions(
        discount=req.discount,
        style=req.style,
        drop_retry_orphans=req.drop_retry_orphans,
        episode_reward=req.episode_reward,
        response_validation_policy=req.response_validation_policy,
        reset_task_reward=req.reset_task_reward,
        deduplicate_shared_ancestors=req.deduplicate_shared_ancestors,
    )
    # empty_trunc is pruned; reactive-compact fork is deduplicated and scored.
    assert list(exported) == ["t3", "compact", "t5"]
    assert [leaf.reward for leaf in exported.values()] == [0.75, 0.75, 0.75]
    assert concat_tensor_interactions(exported)["loss_mask"].sum().item() == 16
