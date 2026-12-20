# SPDX-License-Identifier: Apache-2.0
"""Token alignment for the optional Ling SGLang processor."""

from types import SimpleNamespace

import pytest

pytest.importorskip("sglang.srt.multimodal.processors.bailing_mm")
from areal.engine.sglang_processors.ling32.processor import expand_image_slots


def test_compact_images_preserve_text_and_rebase_offsets():
    items = [SimpleNamespace(offsets=[(1, 3)]), SimpleNamespace(offsets=[(8, 9)])]
    ids = [5, 99, 13, 13, 7, 99, 8]
    result = expand_image_slots(ids, 99, items, 2)
    assert result == [5, 99, 99, 99, 13, 13, 7, 99, 99, 8]
    assert [item.offsets for item in items] == [[(1, 3)], [(7, 8)]]
    assert ids == [5, 99, 13, 13, 7, 99, 8]


def test_explicit_image_span_ignores_literal_visual_id():
    item = SimpleNamespace(offsets=[(1, 2)])
    ids = [99, 1, 99, 99, 4]
    assert expand_image_slots(ids, 99, [item], 1, [[2, 3]]) == ids
    assert item.offsets == [(2, 3)]


@pytest.mark.parametrize("spans", [None, [[2, 2]], [[1, 2]], [[2, 5]]])
def test_reject_ambiguous_or_misaligned_images(spans):
    item = SimpleNamespace(offsets=[(1, 2)])
    with pytest.raises(ValueError):
        expand_image_slots([99, 1, 99, 99], 99, [item], 1, spans)


def test_ling_package_registers_only_bailing(monkeypatch):
    from sglang.srt.managers import multimodal_processor as registry

    monkeypatch.setattr(registry, "PROCESSOR_MAPPING", {})
    registry.import_processors("areal.engine.sglang_processors.ling32", overwrite=True)
    assert {
        model.__name__: processor.__name__
        for model, processor in registry.PROCESSOR_MAPPING.items()
    } == {"BailingMoeV3VLForConditionalGeneration": "AReaLLingImageProcessor"}


def test_inline_image_preserves_native_size_before_hf_resize():
    import base64
    from io import BytesIO

    from PIL import Image

    from areal.engine.sglang_processors.ling32.processor import _decode_inline_image

    # Rounding height to 1632 before HF resize changes the visual token count.
    buf = BytesIO()
    Image.new("P", (2880, 1642)).save(buf, format="GIF")
    url = "data:image/gif;base64," + base64.b64encode(buf.getvalue()).decode()
    image = _decode_inline_image(url)
    assert image.size == (2880, 1642)
    assert image.mode == "RGB"
