# SPDX-License-Identifier: Apache-2.0
"""Keep AReaL's sampled tokens intact when SGLang expands Ling image slots."""

import base64
from io import BytesIO

import torch
from PIL import Image
from sglang.srt.multimodal.processors.bailing_mm import (
    BailingMMMultimodalProcessor,
    BailingMoeV3VLForConditionalGeneration,
    BailingMRotaryEmbedding,
    BaseMultiModalProcessorOutput,
    MultimodalProcessorOutput,
)
from transformers.image_utils import load_image

from areal.utils.sglang_image import IMAGE_SPANS_KEY, validate_image_spans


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


def _decode_inline_image(url: str) -> Image.Image:
    # Match the actor's HF load_image(PIL) path. process_vision_info first
    # rounds to a patch grid, which can change the subsequent max-pixel resize.
    payload = url.split("base64,", 1)[-1]
    with Image.open(BytesIO(base64.b64decode(payload, validate=True))) as image:
        return load_image(image)


class AReaLLingImageProcessor(BailingMMMultimodalProcessor):
    models = [BailingMoeV3VLForConditionalGeneration]

    async def process_mm_data_async(
        self, image_data, audio_data, input_text, request_obj, **kwargs
    ):
        if (
            not isinstance(input_text, list)
            or not image_data
            or audio_data
            or getattr(request_obj, "video_data", None)
            or getattr(request_obj, "audio_data", None)
        ):
            return await super().process_mm_data_async(
                image_data, audio_data, input_text, request_obj, **kwargs
            )
        # Process only media through HF. Decoding and re-tokenizing sampled text
        # would change BPE boundaries and insert a second newline after images.
        proc = self._processor
        placeholder = proc.vision_start_token + proc.image_token + proc.vision_end_token
        urls = [self._request_url(item) for item in image_data]
        if all(
            isinstance(url, str) and url.startswith("data:image/") and ";base64," in url
            for url in urls
        ):
            base = BaseMultiModalProcessorOutput(
                images=[_decode_inline_image(url) for url in urls],
                videos=[],
                audios=[],
                input_text=placeholder * len(urls),
            )
        else:
            base = self._processor_fetch_mm_input(
                placeholder * len(image_data), image_data, None
            )
        items, _, ret = await self.process_and_combine_mm_data_async(
            base, self.mm_tokens
        )
        explicit = (getattr(request_obj, "mm_sampling_kwargs", None) or {}).get(
            IMAGE_SPANS_KEY
        )
        ids = expand_image_slots(
            input_text, self.image_token_id, items, len(image_data), explicit
        )
        positions, delta = (
            BailingMRotaryEmbedding.bailing_3drope_get_input_positions_tensor(
                torch.tensor(ids, dtype=torch.long),
                self.hf_config,
                image_grid_thw=ret.get("image_grid_thw"),
                video_grid_thw=None,
            )
        )
        return MultimodalProcessorOutput(
            mm_items=items,
            input_ids=ids,
            im_token_id=self.image_token_id,
            video_token_id=self.video_token_id,
            mrope_positions=positions.squeeze(1),
            mrope_position_delta=delta,
        )
