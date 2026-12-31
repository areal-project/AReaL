# SPDX-License-Identifier: Apache-2.0
"""Dispatch keys for matching HF config.architectures and config.model_type.

Registration needs the expected identifiers before a checkpoint is selected.
Model dimensions and other checkpoint-specific values come from the HF config.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ARCH = "BailingMoeV3VLForConditionalGeneration"
MODEL_TYPE = "bailing_moe_v3_vl"

REMOTE_CODE_PREFIXES = ("bailingmm_utils",)


def patch_export_config(
    saved: dict, source: Mapping, directory: Path, weight_map: Mapping | None
) -> list[str]:
    """Prefer actual visual tensors to inherited Qwen DeepStack defaults."""
    vision = saved.get("vision_config")
    if not isinstance(vision, dict) or vision.get("deepstack_visual_indexes") == []:
        return []
    if weight_map is None:
        index = directory / "model.safetensors.index.json"
        if index.is_file():
            weight_map = json.loads(index.read_text())["weight_map"]
    if weight_map and any(
        k.startswith(("model.visual.", "visual.")) for k in weight_map
    ):
        if any(".deepstack_merger_list." in k for k in weight_map):
            return []
    else:
        original = source.get("vision_config")
        if not isinstance(original, Mapping) or original.get(
            "deepstack_visual_indexes"
        ):
            return []
    # Omitting the field would re-enable [8, 16, 24] on reload.
    vision["deepstack_visual_indexes"] = []
    return ["vision_config.deepstack_visual_indexes=[]"]


def is_vision_processor(processor: Any) -> bool:
    image_processor = getattr(processor, "image_processor", None)
    kind = getattr(image_processor, "image_processor_type", None)
    return (
        kind or type(image_processor).__name__
    ).lower() == "bailingmm2imageprocessor"
