# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from areal.dataset.geometry3k import _image_placeholder


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("BailingMM2ImageProcessor", "[img]"),
        ("Qwen2VLImageProcessor", "<|vision_start|><|image_pad|><|vision_end|>"),
        ("Gemma3ImageProcessor", "<boi>"),
        ("Other", "img"),
    ],
)
def test_geometry_image_placeholder(kind, expected):
    processor = SimpleNamespace(
        image_processor=SimpleNamespace(image_processor_type=kind),
        vision_start_token="[",
        image_token="img",
        vision_end_token="]",
        boi_token="<boi>",
    )
    assert _image_placeholder(processor) == expected
