"""Unit tests for PixelReasonerWorkflow fixes and manifest loading."""

import json

import pytest
from PIL import Image

from examples.vlm.pixel_reasoner import load_manifest
from examples.vlm.pixel_reasoner_workflow import (
    crop_image,
    get_action,
    pixel_reward_fn,
    verify,
)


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
