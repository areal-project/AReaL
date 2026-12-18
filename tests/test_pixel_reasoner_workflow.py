"""Unit tests for PixelReasonerWorkflow fixes and manifest loading."""

import json

import pytest
import torch
from PIL import Image

from examples.vlm.pixel_reasoner import load_manifest
from examples.vlm.pixel_reasoner_workflow import (
    PixelReasonerWorkflow,
    crop_image,
    get_action,
    pixel_reward_fn,
    verify,
)

from areal.api.cli_args import GenerationHyperparameters
from areal.api.io_struct import ModelResponse
from areal.infra import workflow_context
from areal.infra.workflow_context import WorkflowContext


def test_verify_unwraps_python_list_gold_answers():
    assert (
        verify(r"The answer is \boxed{2014}.", [r"\boxed{['2014']}"])["status"]
        == "matched"
    )
    assert (
        verify(r"\boxed{British landlords}", [r"\boxed{['British landlords']}"])[
            "status"
        ]
        == "matched"
    )
    assert (
        verify(r"\boxed{704}", [r"\boxed{['704', '704 calories']}"])["status"]
        == "matched"
    )
    assert (
        verify(r"\boxed{704 calories}", [r"\boxed{['704', '704 calories']}"])["status"]
        == "matched"
    )
    assert verify(r"\boxed{13351}", [r"\boxed{['€13,351']}"])["status"] == "matched"
    assert verify(r"\boxed{€13,351}", [r"\boxed{['€13,351']}"])["status"] == "matched"


def test_verify_handles_latex_choices_numbers_and_equations():
    assert verify(r"\boxed{\text{B}}", [r"\boxed{B}"])["status"] == "matched"
    assert verify(r"\boxed{(B)}", [r"\boxed{B}"])["status"] == "matched"
    assert verify(r"\boxed{B: SPORTSWEAR}", [r"\boxed{B}"])["status"] == "matched"
    assert verify(r"\boxed{Option B}", [r"\boxed{B}"])["status"] == "matched"
    assert verify(r"\boxed{a cat}", [r"\boxed{A}"])["status"] == "needs_review"
    assert verify(r"\boxed{0.5}", [r"\boxed{1/2}"])["status"] == "matched"
    assert verify(r"\boxed{\frac{1}{2}}", [r"\boxed{0.5}"])["status"] == "matched"
    assert verify(r"\boxed{5484}", [r"\boxed{['5,484']}"])["status"] == "matched"
    assert verify(r"\boxed{15\%}", [r"\boxed{['15%']}"])["status"] == "matched"
    assert verify(r"\boxed{0.15}", [r"\boxed{['15%']}"])["status"] == "matched"
    assert verify(r"\boxed{1}", [r"\boxed{4 - 3 = 1}"])["status"] == "matched"
    assert pixel_reward_fn(r"\boxed{wrong}", [r"\boxed{B}"]) == 0.0
    assert pixel_reward_fn("No boxed answer B", [r"\boxed{B}"]) == 0.0


def test_get_action_parses_json_and_qwen35_xml():
    json_action = get_action(
        '<tool_call>{"name":"crop_image_normalized","arguments":{"bbox_2d":[0.1,0.2,0.5,0.6],"target_image":1}}</tool_call>'
    )
    assert json_action == {
        "name": "crop_image_normalized",
        "arguments": {"bbox_2d": [0.1, 0.2, 0.5, 0.6], "target_image": 1},
    }

    xml_action = get_action(
        "Let me zoom in.\n"
        "<tool_call>\n"
        "<function=crop_image_normalized>\n"
        "<parameter=bbox_2d>\n[100, 200, 500, 600]\n</parameter>\n"
        "<parameter=target_image>\n1\n</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
    )
    assert xml_action == {
        "name": "crop_image_normalized",
        "arguments": {"bbox_2d": [100, 200, 500, 600], "target_image": 1},
    }

    assert get_action(r"Final answer is \boxed{42}.") is None
    with pytest.raises(ValueError):
        get_action(
            '<tool_call>{"name":"crop_image_normalized","arguments":{"bbox_2d":[0,0,1,1],"target_image":1}}</tool_call> extra hallucinated answer'
        )


def test_crop_image_accepts_unit_and_qwen1000_coordinates():
    img = Image.new("RGB", (400, 400), color="white")
    crop_unit = crop_image(img, {"bbox_2d": [0.2, 0.2, 0.6, 0.6]})
    crop_qwen = crop_image(img, {"bbox_2d": [200, 200, 600, 600]})
    assert crop_unit.size == crop_qwen.size
    with pytest.raises(ValueError):
        crop_image(img, {"bbox_2d": [0, 0, 1200, 500]})


def test_load_manifest_accepts_null_is_video(tmp_path):
    img_path = tmp_path / "img.png"
    Image.new("RGB", (64, 64), color="blue").save(img_path)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "question": "What color?",
                "image": ["img.png"],
                "answer": [r"\boxed{['blue']}"],
                "is_video": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ds = load_manifest(str(manifest), str(tmp_path))
    assert len(ds) == 1
    assert ds[0]["is_video"] is False


@pytest.mark.asyncio
async def test_pixel_reasoner_workflow_tito_concat_multiturn(tmp_path, monkeypatch):
    """Verify 2-turn image crop preserves exact sampled prefix and exports 1 concat row."""
    img_path = tmp_path / "img.png"
    Image.new("RGB", (200, 200), color="red").save(img_path)

    EOS_ID = 99
    IMG_ID = 88

    class DummyTokenizer:
        eos_token_id = EOS_ID
        pad_token_id = 0

        def decode(self, tokens, skip_special_tokens=False):
            return self._decode_map[tuple(tokens)]

        def convert_tokens_to_ids(self, token):
            return {
                "<|image_pad|>": IMG_ID,
                "<|video_pad|>": 87,
                "<|vision_start|>": 86,
                "<|vision_end|>": 85,
            }.get(token, -1)

    class DummyProcessor:
        image_token_id = IMG_ID
        video_token_id = 87

        def __init__(self):
            self.tokenizer = DummyTokenizer()

        def apply_chat_template(self, messages, **kwargs):
            parts = []
            for m in messages:
                reasoning = m.get("reasoning_content", "")
                parts.append(f"{m['role']}:{reasoning}:{m['content']}")
            return "\n".join(parts)

    processor = DummyProcessor()
    # Turn 0 sampled tokens deliberately differ in length/content from what a re-render produces.
    turn0_output = [501, 502, 503, EOS_ID]
    turn1_output = [601, 602, EOS_ID]
    processor.tokenizer._decode_map = {
        (501, 502, 503): (
            "let me zoom in</think>\n"
            '<tool_call>{"name":"crop_image_normalized",'
            '"arguments":{"bbox_2d":[0.1,0.1,0.5,0.5],"target_image":1}}</tool_call>'
        ),
        (601, 602): r"looks clear</think>\nThe answer is \boxed{2014}.",
    }

    # Turn 0 full prompt has 2 EOS tokens (system + user) and 1 image span (2 tokens).
    # Turn 1 full re-rendered prompt has a DIFFERENT token sequence for assistant turn 0
    # ([777, 778, EOS_ID]), simulating template whitespace/re-tokenization drift, followed
    # by the tool response with image 2 ([88, 88]) and the next generation prompt.
    turn0_prompt_ids = [10, EOS_ID, 20, IMG_ID, IMG_ID, 21, EOS_ID, 30]
    turn0_token_types = [0, 0, 0, 1, 1, 0, 0, 0]
    turn1_tool_suffix_ids = [40, IMG_ID, IMG_ID, 41, EOS_ID, 30]
    turn1_tool_suffix_types = [0, 1, 1, 0, 0, 0]
    turn1_rerendered_ids = turn0_prompt_ids + [777, 778, EOS_ID] + turn1_tool_suffix_ids
    turn1_rerendered_types = turn0_token_types + [0, 0, 0] + turn1_tool_suffix_types

    workflow = PixelReasonerWorkflow(
        processor=processor,
        gconfig=GenerationHyperparameters(
            n_samples=1, max_new_tokens=64, max_tokens=512
        ),
        data_root=str(tmp_path),
        max_turns=4,
    )

    def fake_prepare(messages, images, video=None, *, image_pixel_bounds=None):
        if len(images) == 1:
            return (
                list(turn0_prompt_ids),
                ["img0_b64"],
                list(turn0_token_types),
                {
                    "pixel_values": torch.ones(2, 4),
                    "image_grid_thw": torch.tensor([[1, 1, 2]]),
                },
                None,
            )
        return (
            list(turn1_rerendered_ids),
            ["img0_b64", "img1_b64"],
            list(turn1_rerendered_types),
            {
                "pixel_values": torch.ones(4, 4),
                "image_grid_thw": torch.tensor([[1, 1, 2], [1, 1, 2]]),
            },
            None,
        )

    monkeypatch.setattr(workflow, "prepare", fake_prepare)

    seen_requests = []

    class DummyEngine:
        async def agenerate(self, req):
            seen_requests.append(req)
            if len(seen_requests) == 1:
                return ModelResponse(
                    input_tokens=list(req.input_ids),
                    output_tokens=list(turn0_output),
                    output_logprobs=[-0.1, -0.2, -0.3, -0.4],
                    output_versions=[1, 1, 1, 1],
                    stop_reason="stop",
                    tokenizer=processor.tokenizer,
                )
            return ModelResponse(
                input_tokens=list(req.input_ids),
                output_tokens=list(turn1_output),
                output_logprobs=[-0.5, -0.6, -0.7],
                output_versions=[2, 2, 2],
                stop_reason="stop",
                tokenizer=processor.tokenizer,
            )

    workflow_context.set(WorkflowContext())
    exported = await workflow.arun_episode(
        DummyEngine(),
        {
            "question": "What year?",
            "image": ["img.png"],
            "answer": [r"\boxed{['2014']}"],
            "is_video": False,
        },
    )

    assert exported is not None
    # TITO concat must export exactly ONE merged leaf row for the 2-turn episode.
    assert len(exported) == 1
    assert len(seen_requests) == 2

    # Turn 1 request must preserve Turn 0's exact sampled prefix (NOT [777, 778]).
    expected_turn0_seq = turn0_prompt_ids + turn0_output
    assert seen_requests[1].input_ids[: len(expected_turn0_seq)] == expected_turn0_seq
    assert seen_requests[1].input_ids == expected_turn0_seq + turn1_tool_suffix_ids

    leaf = next(iter(exported.values()))
    assert leaf.chat_template_type == "concat"
    assert leaf.parent is not None
    tensors = leaf.to_tensor_dict()

    expected_full_ids = expected_turn0_seq + turn1_tool_suffix_ids + turn1_output
    assert tensors["input_ids"][0].tolist() == expected_full_ids

    expected_mask = (
        [0] * len(turn0_prompt_ids)
        + [1] * len(turn0_output)
        + [0] * len(turn1_tool_suffix_ids)
        + [1] * len(turn1_output)
    )
    assert tensors["loss_mask"][0].tolist() == expected_mask

    expected_turn_ids = (
        [-1] * len(turn0_prompt_ids)
        + [0] * len(turn0_output)
        + [-1] * len(turn1_tool_suffix_ids)
        + [1] * len(turn1_output)
    )
    assert tensors["turn_ids"][0].tolist() == expected_turn_ids

    expected_versions = (
        [-1] * len(turn0_prompt_ids)
        + [1, 1, 1, 1]
        + [-1] * len(turn1_tool_suffix_ids)
        + [2, 2, 2]
    )
    assert tensors["versions"][0].tolist() == expected_versions

    expected_mm_types = (
        turn0_token_types
        + [0] * len(turn0_output)
        + turn1_tool_suffix_types
        + [0] * len(turn1_output)
    )
    assert tensors["mm_token_type_ids"][0].tolist() == expected_mm_types
    assert tensors["multi_modal_input"][0]["image_grid_thw"].shape == (2, 3)
    assert tensors["rewards"].tolist() == [1.0]
    assert tensors["is_truncated"].tolist() == [False]
