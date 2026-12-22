# SPDX-License-Identifier: Apache-2.0
"""Create a separate Qwen3.5/3.8 FP8 or MXFP8 rollout checkpoint on a CUDA host.

Usage:
    python -m areal.tools.prepare_qwen35_fp8 BF16_CHECKPOINT FP8_CHECKPOINT
    python -m areal.tools.prepare_qwen35_fp8 BF16_CHECKPOINT MXFP8_CHECKPOINT --format mxfp8

The source checkpoint is retained for Megatron training and optimizer recovery.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from areal.engine.awex.qwen3_5_fp8 import Qwen35FP8Policy
from areal.utils import logging

logger = logging.getLogger("Qwen35FP8Checkpoint")


class Qwen35FP8Checkpoint:
    """Convert one source shard at a time, quantizing one projection at a time."""

    def __init__(
        self,
        source: Path,
        destination: Path,
        *,
        quant_method: str = "fp8",
        extra_ignore: list[str] | None = None,
    ):
        self.source = source
        self.destination = destination
        self.quant_method = quant_method
        self.extra_ignore = list(extra_ignore or [])
        self.policy = Qwen35FP8Policy(
            Qwen35FP8Policy.checkpoint_config(
                self.extra_ignore, quant_method=quant_method
            )
        )

    def convert(self) -> None:
        config = json.loads((self.source / "config.json").read_text())
        if config.get("model_type") not in (
            "qwen3_5",
            "qwen3_5_text",
        ):
            raise ValueError("Expected a Qwen3.5 Dense Hugging Face checkpoint")
        if config.get("quantization_config") or config.get("text_config", {}).get(
            "quantization_config"
        ):
            raise ValueError(
                "The source checkpoint must contain unquantized BF16 weights"
            )
        files = sorted(self.source.glob("*.safetensors"))
        if not files:
            raise ValueError(f"No safetensors weights found in {self.source}")
        if not torch.cuda.is_available():
            raise RuntimeError("Checkpoint conversion requires a CUDA GPU")
        self.destination.mkdir(parents=True, exist_ok=False)
        weight_map = {}
        total_size = 0
        ignored = []
        for source_file in files:
            output = {}
            with safe_open(source_file, framework="pt", device="cpu") as shard:
                for name in shard.keys():
                    tensor = shard.get_tensor(name)
                    if self.policy.quantizes(name):
                        converted = self.policy.quantize(name, tensor.to(device="cuda"))
                    else:
                        converted = [(name, tensor)]
                        if name.endswith(".weight"):
                            ignored.append(name.removesuffix(".weight"))
                    for key, value in converted:
                        if key in weight_map:
                            raise ValueError(f"Duplicate checkpoint parameter: {key}")
                        output[key] = value.to(device="cpu").contiguous()
                        weight_map[key] = source_file.name
                        total_size += value.numel() * value.element_size()
                    del converted
                    del tensor
            save_file(
                output, self.destination / source_file.name, metadata={"format": "pt"}
            )
            del output
            logger.info("Converted %s", source_file.name)

        for file in self.source.iterdir():
            if (
                file.is_file()
                and file.suffix in (".json", ".txt", ".model", ".jinja")
                and file.name not in ("config.json", "model.safetensors.index.json")
            ):
                shutil.copy2(file, self.destination / file.name)
        index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
        (self.destination / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2) + "\n"
        )
        config["quantization_config"] = self.policy.checkpoint_config(
            ignored + self.extra_ignore, quant_method=self.quant_method
        )
        # Publish config last: an interrupted conversion is not a loadable model.
        (self.destination / "config.json").write_text(
            json.dumps(config, indent=2) + "\n"
        )
        logger.info(
            "%s rollout checkpoint written to %s (%d tensors)",
            self.quant_method.upper(),
            self.destination,
            len(weight_map),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--format",
        choices=("fp8", "mxfp8"),
        default="fp8",
        help="Rollout quantization format: 'fp8' (128x128 FP32) or 'mxfp8' (1x32 UE8M0).",
    )
    parser.add_argument(
        "--extra-ignore",
        nargs="*",
        default=None,
        help="Additional module names/substrings to keep in BF16.",
    )
    args = parser.parse_args()
    Qwen35FP8Checkpoint(
        args.source,
        args.destination,
        quant_method=args.format,
        extra_ignore=args.extra_ignore,
    ).convert()
