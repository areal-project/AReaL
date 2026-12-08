# SPDX-License-Identifier: Apache-2.0

from io import BytesIO

import pytest
from PIL import Image

from areal.dataset.geometry3k import convert_image


@pytest.mark.parametrize("size", [448, 512])
def test_geometry3k_keeps_wide_diagram_edges(size):
    image = Image.new("RGB", (1080, 400), "white")
    image.paste("red", (0, 0, 40, 400))
    image.paste("blue", (1040, 0, 1080, 400))

    with Image.open(BytesIO(convert_image(image, size, size))) as output:
        assert output.size == (size, size)
        left = output.getpixel((4, size // 2))
        right = output.getpixel((size - 5, size // 2))
        assert left[0] > 200 and left[2] < 80
        assert right[2] > 200 and right[0] < 80

    assert image.size == (1080, 400)
