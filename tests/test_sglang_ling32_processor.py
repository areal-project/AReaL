# SPDX-License-Identifier: Apache-2.0
"""Token alignment for the optional Ling SGLang processor."""

from types import SimpleNamespace

import pytest
import torch

from areal.engine.sglang_processors.ling32.images import (
    expand_image_slots,
    mrope_input_ids,
)


def test_compact_images_preserve_text_and_rebase_offsets():
    items = [SimpleNamespace(offsets=[(1, 3)]), SimpleNamespace(offsets=[(8, 9)])]
    ids = [5, 99, 13, 13, 7, 99, 8]
    result = expand_image_slots(ids, 99, items, 2)
    assert result == [5, 99, 99, 99, 13, 13, 7, 99, 99, 8]
    assert [item.offsets for item in items] == [[(1, 3)], [(7, 8)]]
    assert ids == [5, 99, 13, 13, 7, 99, 8]
    assert mrope_input_ids(result, 99, None).tolist() == result


def test_explicit_image_span_ignores_literal_visual_id():
    item = SimpleNamespace(offsets=[(1, 2), (4, 5)])
    ids = [99, 1, 99, 99, 4, 99, 1, 99, 99, 4]
    spans = [[2, 3], [7, 8]]
    result = expand_image_slots(ids, 99, [item], 2, spans)
    positions = mrope_input_ids(result, 99, spans)
    assert positions.eq(99).nonzero().flatten().tolist() == [2, 3, 7, 8]
    assert item.offsets == [(2, 3), (7, 8)]
    assert result == ids


def test_ling_mrope_matches_actor_after_sampled_image_token():
    rope = pytest.importorskip("sglang.srt.layers.rotary_embedding.bailing_mrope")
    from areal.models.mcore.ling_vl_rope import ling_mrope_positions

    config = rope.BailingMoeV3VLConfig(image_token_id=99, vision_start_token_id=98)
    ids = [5, 99, 12, 98, 99, 99, 99, 99, 7, 6]
    grid = torch.tensor([[1, 4, 4]])
    types = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 0, 0]])
    positions, delta = (
        rope.BailingMRotaryEmbedding.bailing_3drope_get_input_positions_tensor(
            mrope_input_ids(ids, 99, [[4, 7]]), config, grid, None
        )
    )
    expected = ling_mrope_positions(types, grid, None, 2)
    torch.testing.assert_close(positions, expected, rtol=0, atol=0)
    assert delta.item() == -3


@pytest.mark.parametrize("spans", [None, [[2, 2]], [[1, 2]], [[2, 5]]])
def test_reject_ambiguous_or_misaligned_images(spans):
    item = SimpleNamespace(offsets=[(1, 2)])
    with pytest.raises(ValueError):
        expand_image_slots([99, 1, 99, 99], 99, [item], 1, spans)


def test_ling_package_registers_only_bailing(monkeypatch):
    pytest.importorskip("sglang.srt.multimodal.processors.bailing_mm")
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

    from areal.engine.sglang_processors.ling32.images import _decode_inline_image

    # Rounding height to 1632 before HF resize changes the visual token count.
    buf = BytesIO()
    Image.new("P", (2880, 1642)).save(buf, format="GIF")
    url = "data:image/gif;base64," + base64.b64encode(buf.getvalue()).decode()
    image = _decode_inline_image(url)
    assert image.size == (2880, 1642)
    assert image.mode == "RGB"
