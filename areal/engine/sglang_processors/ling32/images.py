# SPDX-License-Identifier: Apache-2.0
"""Image decoding and token layout independent of the SGLang runtime."""

import base64
from io import BytesIO

import torch
from PIL import Image
from transformers.image_utils import load_image

from areal.utils.sglang_image import validate_image_spans


def expand_image_slots(ids, image_id, items, count, explicit=None):
    """Expand compact slots or verify expanded spans, retaining all other IDs."""
    offsets = [(int(a), int(b)) for item in items for a, b in item.offsets]
    if len(offsets) != count:
        raise ValueError("Ling image features do not match image count")
    if explicit is None:
        spans = [(i, i) for i, token in enumerate(ids) if token == image_id]
    else:
        spans = explicit
    validate_image_spans(ids, spans, image_id, count)
    out, new_offsets, cursor = [], [], 0
    for (a, b), (start, end) in zip(offsets, spans, strict=True):
        width = b - a + 1
        if width <= 0:
            raise ValueError("Invalid Ling image span")
        if explicit is not None and width != end - start + 1:
            raise ValueError("Actor and SGLang image sizes differ")
        out.extend(ids[cursor:start])
        new_offsets.append((len(out), len(out) + width - 1))
        out.extend([image_id] * width)
        cursor = end + 1
    out.extend(ids[cursor:])
    cursor = 0
    for item in items:
        size = len(item.offsets)
        item.offsets = new_offsets[cursor : cursor + size]
        cursor += size
    return out


def mrope_input_ids(
    ids: list[int], image_id: int, spans: list[list[int]] | None
) -> torch.Tensor:
    """Hide literal image tokens from Bailing's position scan only."""
    tokens = torch.tensor(ids, dtype=torch.long)
    if spans is not None:
        # expand_image_slots already validated these inclusive spans.
        tokens.masked_fill_(tokens == image_id, -1)
        for start, end in spans:
            tokens[start : end + 1] = image_id
    return tokens


def _decode_inline_image(url: str) -> Image.Image:
    # Match the actor's HF load_image(PIL) path. process_vision_info first
    # rounds to a patch grid, which can change the subsequent max-pixel resize.
    payload = url.split("base64,", 1)[-1]
    with Image.open(BytesIO(base64.b64decode(payload, validate=True))) as image:
        return load_image(image)
