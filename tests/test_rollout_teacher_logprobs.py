# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import pytest
import torch

from areal.api.cli_args import InferenceEngineConfig
from areal.engine.sglang_remote import SGLangBackend
from areal.engine.vllm_remote import VLLMBackend
from areal.infra.remote_inf_engine import RemoteInfEngine


@pytest.fixture(params=[VLLMBackend, SGLangBackend])
def teacher(request):
    engine = RemoteInfEngine(InferenceEngineConfig(), backend=request.param())
    engine.addresses = ["teacher"]
    return engine


def test_multi_turn_teacher_scores_only_actions_at_prediction_positions(teacher):
    """Keep tool observations in context but never use their scores as actions."""
    traj = {
        "input_ids": torch.tensor([[0, 5, 9, 7, 3, 0, 4, 0]]),
        "attention_mask": torch.tensor([[0, 1, 1, 1, 1, 1, 1, 0]]),
        "loss_mask": torch.tensor([[0, 0, 1, 0, 0, 1, 0, 0]]),
    }
    tokens = [5, 9, 7, 3, 0, 4]
    with patch("areal.infra.remote_inf_engine.requests.request") as post:
        if isinstance(teacher.backend, VLLMBackend):
            # A higher-probability alternative may precede the sampled token.
            choice = {
                "prompt_token_ids": tokens,
                "prompt_logprobs": [
                    None,
                    {"8": {"logprob": -0.5}, "9": {"logprob": -1.0}},
                    {"7": -2.0},
                    {"3": -3.0},
                    {"0": -4.0},
                    {"4": -5.0},
                ],
            }
            post.return_value.json.return_value = {"choices": [choice]}
        else:
            post.return_value.json.return_value = {
                "meta_info": {
                    "input_token_logprobs": [
                        [None if i == 0 else -float(i), token, None]
                        for i, token in enumerate(tokens)
                    ]
                }
            }

        (scores,) = teacher.compute_logp([traj])

    expected = torch.tensor([[0.0, -1.0, 0.0, 0.0, -4.0, 0.0, 0.0, 0.0]])
    torch.testing.assert_close(scores, expected, rtol=0, atol=0)
    payload = post.call_args.kwargs["json"]
    if isinstance(teacher.backend, VLLMBackend):
        assert payload["prompt"] == tokens
        assert payload["return_token_ids"]
    else:
        assert payload["input_ids"] == tokens
        assert payload["logprob_start_len"] == 0


def test_single_token_teacher_score_and_empty_row(teacher):
    """The only action must train its predecessor, and an empty row needs no RPC."""
    traj = {
        "input_ids": torch.tensor([[5, 9, 3], [6, 2, 8]]),
        "loss_mask": torch.tensor([[False, False, True], [False, False, False]]),
    }
    with patch("areal.infra.remote_inf_engine.requests.request") as post:
        post.return_value.json.return_value = {
            "choices": [
                {
                    "prompt_token_ids": [5, 9, 3],
                    "prompt_logprobs": [None, {"9": -1.0}, {"3": -2.0}],
                }
            ],
            "meta_info": {"input_token_logprobs": [[None, 9], [-2.0, 3]]},
        }
        (scores,) = teacher.compute_logp([traj])

    post.assert_called_once()
    expected = torch.tensor([[0.0, -2.0, 0.0], [0.0, 0.0, 0.0]])
    torch.testing.assert_close(scores, expected, rtol=0, atol=0)


@pytest.mark.parametrize("index", [0, 1, 3])
def test_invalid_teacher_target_rejected_before_request(teacher, index):
    """Padding and the first attended token have no valid prediction pair."""
    traj = {
        "input_ids": torch.tensor([[0, 5, 9, 0]]),
        "attention_mask": torch.tensor([[0, 1, 1, 0]]),
        "loss_mask": torch.zeros((1, 4), dtype=torch.bool),
    }
    traj["loss_mask"][0, index] = True
    with (
        patch("areal.infra.remote_inf_engine.requests.request") as post,
        pytest.raises(ValueError, match="prediction"),
    ):
        teacher.compute_logp([traj])
    post.assert_not_called()


def test_missing_sampled_token_rejects_top_alternative():
    """An alternative token's score is not a substitute for a missing action."""
    choice = {"prompt_token_ids": [5, 9], "prompt_logprobs": [None, {"8": -0.5}]}
    with pytest.raises(ValueError, match="token 9"):
        VLLMBackend().parse_score_response({"choices": [choice]}, target_len=1)
