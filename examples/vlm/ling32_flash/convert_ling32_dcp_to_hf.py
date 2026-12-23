#!/usr/bin/env python3
"""CPU Ling-3.2-flash AntLLM/AReaL DCP -> HF.
Adapted from the Bailing V3 DCP to HF converter.
Use trusted DCP files only: torch.distributed.checkpoint unpickles metadata.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import io
import json
import math
import multiprocessing as mp
import re
import shutil
import sys
import time
import types
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
from torch.distributed.checkpoint.filesystem import FileSystemReader
from torch.distributed.checkpoint.metadata import Metadata, TensorStorageMetadata
from torch.distributed.checkpoint.state_dict_loader import _load_state_dict

_DIRECT_MAPPING = {
    "embedding.word_embeddings.weight": "model.word_embeddings.weight",
    "decoder.final_layernorm.weight": "model.norm.weight",
    "output_layer.weight": "lm_head.weight",
}

_KDA_MAPPING = {
    "input_layernorm.weight": "input_layernorm.weight",
    "self_attention.in_proj.weight.query": "attention.q_proj.weight",
    "self_attention.in_proj.weight.key": "attention.k_proj.weight",
    "self_attention.in_proj.weight.value": "attention.v_proj.weight",
    "self_attention.in_proj.weight.g": "attention.f_proj.weight",
    "self_attention.in_proj.weight.gate": "attention.g_proj.weight",
    "self_attention.conv1d.weight.query": "attention.q_conv1d.weight",
    "self_attention.conv1d.weight.key": "attention.k_conv1d.weight",
    "self_attention.conv1d.weight.value": "attention.v_conv1d.weight",
    "self_attention.beta_proj.weight": "attention.b_proj.weight",
    "self_attention.out_norm.weight": "attention.o_norm.weight",
    "self_attention.out_proj.weight": "attention.o_proj.weight",
    "self_attention.dt_bias": "attention.dt_bias",
    "self_attention.A_log": "attention.A_log",
}

_MLA_COMMON_MAPPING = {
    "input_layernorm.weight": "input_layernorm.weight",
    "self_attention.linear_kv_down_proj.weight": (
        "attention.kv_a_proj_with_mqa.weight"
    ),
    "self_attention.linear_kv_up_proj.layer_norm_weight": (
        "attention.kv_a_layernorm.weight"
    ),
    "self_attention.linear_kv_up_proj.weight": "attention.kv_b_proj.weight",
    "self_attention.linear_proj.weight": "attention.dense.weight",
    "self_attention.linear_gate.weight": "attention.g_proj.weight",
}

_MLA_Q_DIRECT_MAPPING = {
    "self_attention.linear_q_proj.weight": "attention.q_proj.weight",
}

_MLA_Q_LORA_MAPPING = {
    "self_attention.linear_q_down_proj.weight": "attention.q_a_proj.weight",
    "self_attention.linear_q_up_proj.layer_norm_weight": (
        "attention.q_a_layernorm.weight"
    ),
    "self_attention.linear_q_up_proj.weight": "attention.q_b_proj.weight",
}

_MTP_EXTRA_MAPPING = {
    "eh_proj.weight": "eh_proj.weight",
    "enorm.weight": "enorm.weight",
    "final_layernorm.weight": "final_layernorm.weight",
    "hnorm.weight": "hnorm.weight",
}

_LAYER_RE = re.compile(r"^decoder\.layers\.(\d+)\.(.+)$")
_MTP_RE = re.compile(r"^mtp\.layers\.(\d+)\.(.+)$")


@dataclass(frozen=True)
class TensorSpec:
    """One HF tensor produced from a DCP tensor."""

    hf_key: str
    shape: tuple[int, ...]
    selector: tuple[Any, ...] | None = None


class CachedFileSystemReader(FileSystemReader):
    """FileSystemReader that unpickles the large DCP metadata only once."""

    def __init__(self, path: Path):
        super().__init__(str(path))
        started = time.monotonic()
        self.cached_metadata = super().read_metadata()
        print(
            f"[INFO] Cached DCP metadata in {time.monotonic() - started:.1f}s "
            f"({len(self.cached_metadata.state_dict_metadata):,} entries)",
            flush=True,
        )

    def read_metadata(self):
        return self.cached_metadata


def _ensure_mcore_save_plan(megatron_path: str | None) -> None:
    """Make antllm's MCoreSavePlan pickle path importable when needed."""

    if megatron_path:
        sys.path.insert(0, megatron_path)
    # Only the data fields are consumed by FileSystemReader.
    name = "megatron.core.dist_checkpointing.strategies.torch"
    try:
        import megatron.core.dist_checkpointing.strategies.torch as mcore_torch
    except ImportError:
        parts = name.split(".")
        for index in range(1, len(parts) + 1):
            prefix = ".".join(parts[:index])
            sys.modules.setdefault(prefix, types.ModuleType(prefix))
        mcore_torch = sys.modules[name]
    from torch.distributed.checkpoint.planner import SavePlan

    if not hasattr(mcore_torch, "MCoreSavePlan"):
        mcore_torch.MCoreSavePlan = SavePlan
    if not hasattr(mcore_torch, "MCoreMetadata"):
        mcore_torch.MCoreMetadata = Metadata


def _is_kda_layer(layer_idx: int, config: dict[str, Any]) -> bool:
    group_size = int(config.get("layer_group_size", 1))
    num_layers = int(config["num_hidden_layers"])
    if group_size <= 1:
        return False
    if layer_idx == num_layers - 1:
        return False
    return (layer_idx + 1) % group_size != 0


def _identity_spec(layer_idx: int, suffix: str, shape: tuple[int, ...]) -> TensorSpec:
    return TensorSpec(f"model.layers.{layer_idx}.{suffix}", shape)


def load_expert_order(reader, config):
    """Read just the optional MCore ShardedObject, without loading optimizer state."""
    # This file also runs standalone in CPU environments without AReaL.
    key = "ling_expert_placement/shard_0_1"
    keys = [
        k
        for k in reader.cached_metadata.state_dict_metadata
        if k.startswith("ling_expert_placement")
    ]
    if not keys:
        return None
    if keys != [key]:
        raise ValueError("Unknown Ling expert placement format")
    state = {key: io.BytesIO()}
    torch.distributed.checkpoint.load(state, storage_reader=reader, no_dist=True)
    value = state[key]
    if isinstance(value, io.BytesIO):
        value.seek(0)
        value = torch.load(value, weights_only=True)
    (placement,) = value
    if not isinstance(placement, dict):
        raise ValueError("Malformed Ling expert placement in checkpoint")
    order = placement["physical_to_logical"]
    identity = list(range(config["num_experts"]))
    first = config.get("first_k_dense_replace", 0)
    if (
        placement["version"] != 1
        or placement["first_moe"] != first
        or len(order) != config["num_hidden_layers"]
        or any(sorted(row) != identity for row in order)
        or any(list(row) != identity for row in order[:first])
    ):
        raise ValueError("Invalid Ling expert placement in checkpoint")
    return order


def _expert_ids(config, layer_idx, count):
    order = config.get("physical_to_logical")
    if order is None or layer_idx >= config["num_hidden_layers"]:
        return range(count)
    if len(order[layer_idx]) != count:
        raise ValueError(f"Unexpected expert count at layer {layer_idx}")
    return order[layer_idx]


def _map_layer_key(
    layer_idx: int,
    suffix: str,
    shape: tuple[int, ...],
    config: dict[str, Any],
    *,
    force_mla: bool = False,
) -> list[TensorSpec]:
    """Map one normalized transformer-layer DCP key to HF tensor specs."""

    is_attention = suffix == "input_layernorm.weight" or suffix.startswith(
        "self_attention."
    )
    if is_attention:
        if not force_mla and _is_kda_layer(layer_idx, config):
            mapping = _KDA_MAPPING
        else:
            q_mapping = (
                _MLA_Q_LORA_MAPPING
                if config.get("q_lora_rank") is not None
                else _MLA_Q_DIRECT_MAPPING
            )
            mapping = {**_MLA_COMMON_MAPPING, **q_mapping}
        try:
            return [_identity_spec(layer_idx, mapping[suffix], shape)]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported attention DCP key for layer {layer_idx}: {suffix}"
            ) from exc

    prefix = f"model.layers.{layer_idx}."
    if suffix == "mlp.linear_fc1.layer_norm_weight":
        return [TensorSpec(prefix + "post_attention_layernorm.weight", shape)]
    if suffix == "pre_mlp_layernorm.weight":
        return [TensorSpec(prefix + "post_attention_layernorm.weight", shape)]
    if suffix == "mlp.router.weight":
        return [TensorSpec(prefix + "mlp.gate.weight", shape)]
    if suffix == "mlp.router.expert_bias":
        return [TensorSpec(prefix + "mlp.gate.expert_bias", shape)]
    if suffix == "mlp.linear_fc2.weight":
        return [TensorSpec(prefix + "mlp.down_proj.weight", shape)]
    if suffix == "mlp.shared_experts.linear_fc2.weight":
        return [TensorSpec(prefix + "mlp.shared_experts.down_proj.weight", shape)]

    if suffix in {
        "mlp.linear_fc1.weight",
        "mlp.shared_experts.linear_fc1.weight",
    }:
        if shape[0] % 2:
            raise ValueError(f"FC1 dim 0 is not even: {suffix} {shape}")
        half = shape[0] // 2
        if suffix == "mlp.linear_fc1.weight":
            name_prefix = prefix + "mlp."
        else:
            name_prefix = prefix + "mlp.shared_experts."
        selectors = (
            (slice(0, half), *([slice(None)] * (len(shape) - 1))),
            (slice(half, shape[0]), *([slice(None)] * (len(shape) - 1))),
        )
        split_shape = (half, *shape[1:])
        return [
            TensorSpec(name_prefix + "gate_proj.weight", split_shape, selectors[0]),
            TensorSpec(name_prefix + "up_proj.weight", split_shape, selectors[1]),
        ]

    if suffix in {
        "mlp.experts.experts.linear_fc1.weight",
        "mlp.experts.linear_fc1.weight",
    }:
        if len(shape) != 3 or shape[1] % 2:
            raise ValueError(f"Unexpected expert FC1 shape: {shape}")
        num_experts, fused_intermediate, hidden = shape
        half = fused_intermediate // 2
        specs = []
        for expert_idx, logical in enumerate(
            _expert_ids(config, layer_idx, num_experts)
        ):
            expert_prefix = prefix + f"mlp.experts.{logical}."
            specs.extend(
                (
                    TensorSpec(
                        expert_prefix + "gate_proj.weight",
                        (half, hidden),
                        (expert_idx, slice(0, half), slice(None)),
                    ),
                    TensorSpec(
                        expert_prefix + "up_proj.weight",
                        (half, hidden),
                        (expert_idx, slice(half, fused_intermediate), slice(None)),
                    ),
                )
            )
        return specs

    if suffix in {
        "mlp.experts.experts.linear_fc2.weight",
        "mlp.experts.linear_fc2.weight",
    }:
        if len(shape) != 3:
            raise ValueError(f"Unexpected expert FC2 shape: {shape}")
        num_experts, hidden, intermediate = shape
        return [
            TensorSpec(
                prefix + f"mlp.experts.{logical}.down_proj.weight",
                (hidden, intermediate),
                (expert_idx, slice(None), slice(None)),
            )
            for expert_idx, logical in enumerate(
                _expert_ids(config, layer_idx, num_experts)
            )
        ]

    raise ValueError(f"Unsupported MLP DCP key for layer {layer_idx}: {suffix}")


def map_dcp_key(
    dcp_key: str,
    shape: tuple[int, ...],
    config: dict[str, Any],
    *,
    include_mtp: bool,
) -> list[TensorSpec]:
    """Return all HF tensors produced by one DCP tensor."""

    dcp_key = dcp_key.removeprefix("model.")
    if dcp_key.startswith(("vision.", "visual.")):
        return [TensorSpec("model.visual." + dcp_key.split(".", 1)[1], shape)]
    if dcp_key.startswith("linear_proj."):
        return [TensorSpec(dcp_key, shape)]
    if dcp_key in _DIRECT_MAPPING:
        return [TensorSpec(_DIRECT_MAPPING[dcp_key], shape)]

    match = _LAYER_RE.match(dcp_key)
    if match:
        layer_idx = int(match.group(1))
        if layer_idx >= int(config["num_hidden_layers"]):
            raise ValueError(f"DCP layer outside config range: {dcp_key}")
        return _map_layer_key(layer_idx, match.group(2), shape, config)

    match = _MTP_RE.match(dcp_key)
    if match:
        if not include_mtp:
            return []
        mtp_idx = int(match.group(1))
        num_mtp = int(config.get("num_nextn_predict_layers", 0))
        if mtp_idx >= num_mtp:
            raise ValueError(f"DCP MTP layer outside config range: {dcp_key}")
        layer_idx = int(config["num_hidden_layers"]) + mtp_idx
        suffix = match.group(2)
        if suffix in _MTP_EXTRA_MAPPING:
            return [_identity_spec(layer_idx, _MTP_EXTRA_MAPPING[suffix], shape)]
        transformer_prefix = "transformer_layer."
        if not suffix.startswith(transformer_prefix):
            raise ValueError(f"Unsupported MTP DCP key: {dcp_key}")
        return _map_layer_key(
            layer_idx,
            suffix[len(transformer_prefix) :],
            shape,
            config,
            force_mla=True,
        )

    raise ValueError(f"Unsupported model DCP key: {dcp_key}")


def discover_model_tensors(metadata, config, include_mtp):
    result = {}
    for key, item in metadata.state_dict_metadata.items():
        if not isinstance(item, TensorStorageMetadata):
            continue
        logical = key.removeprefix("model.")
        if logical.startswith("mtp.") and not include_mtp:
            continue
        if logical.startswith(
            (
                "embedding.",
                "decoder.",
                "output_layer.",
                "mtp.",
                "visual.",
                "vision.",
                "linear_proj.",
            )
        ):
            if item.properties.dtype not in (
                torch.bfloat16,
                torch.float32,
                torch.float16,
            ):
                raise ValueError(
                    f"Unsupported DCP dtype for {key}: {item.properties.dtype}"
                )
            result[key] = item
    if not result:
        raise ValueError("No supported Ling DCP model tensors found")
    return dict(sorted(result.items()))


def configure(hf, metadata, reference, skip_mtp, fp8, mtp_from_hf=False):
    if "BailingMoeV3VLForConditionalGeneration" not in hf.get("architectures", []):
        raise ValueError("Expected Ling 3.2 BailingMoeV3VLForConditionalGeneration")
    text = hf["text_config"]
    layers = int(text["num_hidden_layers"])
    # The public config can omit num_nextn_predict_layers even with layer 72.
    mtp = {
        int(m[1])
        for k, v in metadata.state_dict_metadata.items()
        if isinstance(v, TensorStorageMetadata)
        and (m := _MTP_RE.match(k.removeprefix("model.")))
    }
    if not skip_mtp and mtp and mtp != set(range(max(mtp) + 1)):
        raise ValueError(f"Non-contiguous MTP layers: {mtp}")
    n = 0 if skip_mtp else len(mtp)
    reference_mtp = {
        int(match[1])
        for key in reference
        if (match := re.fullmatch(r"model\.layers\.(\d+)\.eh_proj\.weight", key))
    }
    source = "dcp" if n else "none"
    if mtp_from_hf and not mtp:
        n = int(text.get("num_nextn_predict_layers", len(reference_mtp)))
        if not n or reference_mtp != set(range(layers, layers + n)):
            raise ValueError("Missing or inconsistent MTP layers in HF reference")
        source = "hf"
    text["num_nextn_predict_layers"] = n
    if not n:
        text["mtp_loss_scaling_factor"] = 0
    keep = {}
    for key, filename in reference.items():
        match = re.match(r"model\.layers\.(\d+)\.", key)
        if match and int(match[1]) >= layers + n:
            if int(match[1]) not in reference_mtp:
                raise ValueError(f"Unexpected reference layer: {key}")
            continue
        if fp8 or not key.endswith(".weight_scale_inv"):
            keep[key] = filename
    if not any(k.startswith("model.visual.") for k in keep) or not any(
        k.startswith("linear_proj.") for k in keep
    ):
        raise ValueError("Reference must include ViT and projector weights")
    cfg = dict(text)
    cfg["mtp_source"] = source
    if fp8 or (source == "hf" and "quantization_config" in hf):
        q = hf.get("quantization_config", {})
        if (
            q.get("quant_method") != "fp8"
            or q.get("fmt") != "e4m3"
            or q.get("weight_block_size") != [128, 128]
        ):
            raise ValueError("Expected an E4M3 128x128 blockwise reference")
    if fp8:
        cfg["fp8_keys"] = {
            k.removesuffix("_scale_inv")
            for k in keep
            if k.endswith(".weight_scale_inv")
        }
        if not cfg["fp8_keys"]:
            raise ValueError("Missing FP8 scales in HF reference index")
    else:
        hf.pop("quantization_config", None)
        text.pop("quantization_config", None)
    return cfg, keep


def import_hf_mtp(hf_dir, index, config, outputs, writer=None):
    """Plan or stream only the draft layers. Never fill a partial DCP layer."""
    start = int(config["num_hidden_layers"])
    prefixes = tuple(
        f"model.layers.{i}."
        for i in range(start, start + config["num_nextn_predict_layers"])
    )
    keys = {k for k in index if k.startswith(prefixes)}
    fp8 = "fp8_keys" in config
    for prefix in prefixes:
        required = {prefix + name for name in _MTP_EXTRA_MAPPING.values()}
        required.update(
            prefix + k.split(".", 3)[3]
            for k in index
            if k.startswith(f"model.layers.{start - 1}.")
            and not k.endswith("_scale_inv")
        )
        if missing := required - keys:
            raise ValueError(f"Incomplete HF MTP layer: {sorted(missing)[:5]}")
    dtypes = {
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F8_E4M3": torch.float8_e4m3fn,
    }
    with ExitStack() as stack:
        handles = {
            name: stack.enter_context(
                safe_open(hf_dir / name, framework="pt", device="cpu")
            )
            for name in {index[k] for k in keys}
        }

        def meta(key):
            view = handles[index[key]].get_slice(key)
            return tuple(view.get_shape()), dtypes[view.get_dtype()]

        def emit(key, shape, dtype, tensor=None):
            if writer is None:
                if key in outputs:
                    raise ValueError(f"Duplicate MTP key: {key}")
                outputs[key] = (shape, dtype)
            else:
                if (tuple(tensor.shape), tensor.dtype) != outputs[key]:
                    raise ValueError(f"MTP output mismatch for {key}")
                writer.add(key, tensor)

        for key in sorted(keys, key=lambda k: (index[k], k)):
            if key.endswith("_scale_inv"):
                if key.removesuffix("_scale_inv") not in keys:
                    raise ValueError(f"Orphan MTP scale: {key}")
                continue
            shape, dtype = meta(key)
            scale_key = key + "_scale_inv"
            weight = handles[index[key]].get_tensor(key) if writer else None
            if dtype == torch.float8_e4m3fn:
                if len(shape) != 2 or scale_key not in keys:
                    raise ValueError(f"Missing FP8 block scales for {key}")
                h, w = shape
                grid = (math.ceil(h / 128), math.ceil(w / 128))
                if meta(scale_key) != (grid, torch.float32):
                    raise ValueError(f"Invalid FP8 scale grid for {key}")
                scale = (
                    handles[index[scale_key]].get_tensor(scale_key) if writer else None
                )
                if fp8:
                    emit(scale_key, grid, torch.float32, scale)
                else:
                    dtype = torch.bfloat16
                    if writer:
                        blocks = torch.nn.functional.pad(
                            weight.float(), (0, -w % 128, 0, -h % 128)
                        )
                        blocks.view(grid[0], 128, grid[1], 128).mul_(
                            scale[:, None, :, None]
                        )
                        weight = blocks[:h, :w].to(dtype)
            elif scale_key in keys:
                raise ValueError(f"Unexpected FP8 scale for {key}")
            emit(key, shape, dtype, weight)


def quantize(weight):
    """Match AReaL's 128x128 E4M3 per-block amax rule on CPU."""
    h, w = weight.shape
    padded = torch.nn.functional.pad(weight.float(), (0, -w % 128, 0, -h % 128))
    blocks = padded.view(math.ceil(h / 128), 128, math.ceil(w / 128), 128)
    limit = torch.finfo(torch.float8_e4m3fn).max
    scale = blocks.abs().amax(dim=(1, 3)).clamp_min_(1e-10).div_(limit)
    if not torch.isfinite(scale).all():
        raise ValueError("Non-finite FP8 block scale")
    blocks.div_(scale[:, None, :, None]).clamp_(-limit, limit)
    return padded[:h, :w].to(torch.float8_e4m3fn).contiguous(), scale


def build_output_manifest(
    model_tensors: dict[str, TensorStorageMetadata],
    config: dict[str, Any],
    include_mtp: bool,
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    outputs: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
    for dcp_key, metadata in model_tensors.items():
        shape = tuple(metadata.size)
        for spec in map_dcp_key(dcp_key, shape, config, include_mtp=include_mtp):
            if spec.hf_key in outputs:
                raise ValueError(f"Duplicate HF output key: {spec.hf_key}")
            if spec.hf_key in config.get("fp8_keys", ()):
                h, w = spec.shape
                outputs[spec.hf_key] = (spec.shape, torch.float8_e4m3fn)
                outputs[spec.hf_key + "_scale_inv"] = (
                    (math.ceil(h / 128), math.ceil(w / 128)),
                    torch.float32,
                )
            else:
                outputs[spec.hf_key] = (spec.shape, metadata.properties.dtype)
    return outputs


def validate_against_reference(outputs, hf_config_path, reference_map):
    output_keys = set(outputs)
    reference_keys = set(reference_map)
    missing = sorted(reference_keys - output_keys)
    extra = sorted(output_keys - reference_keys)
    if missing or extra:
        raise ValueError(
            "Mapped HF keys differ from reference index: "
            f"missing={len(missing)} {missing[:10]}, "
            f"extra={len(extra)} {extra[:10]}"
        )

    by_shard: dict[str, list[str]] = {}
    for key, filename in reference_map.items():
        by_shard.setdefault(filename, []).append(key)
    shape_errors = []
    for filename, keys in sorted(by_shard.items()):
        shard_path = hf_config_path / filename
        with safe_open(shard_path, framework="pt", device="cpu") as handle:
            for key in keys:
                reference_shape = tuple(handle.get_slice(key).get_shape())
                if outputs[key][0] != reference_shape:
                    shape_errors.append((key, outputs[key][0], reference_shape))

    print()
    if shape_errors:
        raise ValueError(f"Reference shape mismatches: {shape_errors[:10]}")
    print(f"[OK] Mapping exactly matches reference: {len(outputs):,} keys and shapes")


def load_one_tensor(reader, key):
    # Flat, dotted MCore FQNs; planner_data may be None. Never create optimizer tensors.
    item = reader.cached_metadata.state_dict_metadata[key]
    state = {
        key: torch.empty(tuple(item.size), dtype=item.properties.dtype, device="cpu")
    }
    _load_state_dict(
        state,
        reader,
        no_dist=True,
        planner=DefaultLoadPlanner(flatten_state_dict=False),
    )
    return state[key]


def _parse_size(size_str: str) -> int:
    normalized = size_str.strip().upper()
    units = {
        "TB": 1_000_000_000_000,
        "GB": 1_000_000_000,
        "MB": 1_000_000,
        "KB": 1_000,
    }
    for suffix, multiplier in units.items():
        if normalized.endswith(suffix):
            return int(float(normalized[: -len(suffix)]) * multiplier)
    return int(normalized)


class ShardWriter:
    def __init__(
        self,
        output_path: Path,
        max_shard_bytes: int,
        log_prefix: str = "",
    ):
        self.output_path = output_path
        self.max_shard_bytes = max_shard_bytes
        self.log_prefix = log_prefix
        self.current: dict[str, torch.Tensor] = {}
        self.current_size = 0
        self.total_tensor_size = 0
        self.weight_map: dict[str, str] = {}
        self.temporary_files: list[str] = []

    def add(self, key: str, tensor: torch.Tensor) -> None:
        if key in self.weight_map or key in self.current:
            raise ValueError(f"Duplicate output tensor: {key}")
        tensor = tensor.contiguous()
        tensor_size = tensor.numel() * tensor.element_size()
        if self.current and self.current_size + tensor_size > self.max_shard_bytes:
            self.flush()
        self.current[key] = tensor
        self.current_size += tensor_size
        self.total_tensor_size += tensor_size

    def flush(self) -> None:
        if not self.current:
            return
        shard_idx = len(self.temporary_files) + 1
        filename = f"model-{shard_idx:05d}.safetensors"
        print(
            f"{self.log_prefix}[SAVE] {filename}: {len(self.current):,} tensors, "
            f"{self.current_size / 1e9:.2f} GB",
            flush=True,
        )
        save_file(
            self.current,
            self.output_path / filename,
            metadata={"format": "pt"},
        )
        for key in self.current:
            self.weight_map[key] = filename
        self.temporary_files.append(filename)
        self.current = {}
        self.current_size = 0
        gc.collect()

    def finalize(self) -> tuple[dict[str, str], int]:
        self.flush()
        shard_count = len(self.temporary_files)
        rename_map = {}
        for shard_idx, old_name in enumerate(self.temporary_files, 1):
            new_name = f"model-{shard_idx:05d}-of-{shard_count:05d}.safetensors"
            (self.output_path / old_name).rename(self.output_path / new_name)
            rename_map[old_name] = new_name
        self.weight_map = {
            key: rename_map[filename] for key, filename in self.weight_map.items()
        }
        return self.weight_map, self.total_tensor_size


def auxiliary_files(hf_dir, code_dir, hf):
    # Never inherit stale weight indices, FP8 manifests or an old config.
    names = {
        "generation_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "preprocessor_config.json",
        "processor_config.json",
        "video_preprocessor_config.json",
        "multi_modal_data.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.model",
    }
    files = {}
    for directory in (hf_dir, code_dir):
        if directory:
            for path in directory.iterdir():
                if path.is_file() and (
                    path.suffix == ".py"
                    or (
                        directory == hf_dir
                        and (path.name in names or path.suffix == ".tiktoken")
                    )
                ):
                    files.setdefault(path.name, path)
    required = {"tokenizer_config.json", "preprocessor_config.json", "tokenizer.json"}
    for target in hf.get("auto_map", {}).values():
        if isinstance(target, str):
            required.add(target.split(".")[0] + ".py")
    if missing := required - files.keys():
        raise FileNotFoundError(
            f"Missing HF assets {sorted(missing)}; use --code_path for missing Python modules"
        )
    return files


def convert(
    reader: CachedFileSystemReader,
    model_tensors: dict[str, TensorStorageMetadata],
    config: dict[str, Any],
    output_path: Path,
    max_shard_bytes: int,
    include_mtp: bool,
    log_prefix: str = "",
) -> tuple[dict[str, str], int]:
    writer = ShardWriter(output_path, max_shard_bytes, log_prefix)
    total = len(model_tensors)
    started = time.monotonic()
    for key_idx, (dcp_key, metadata) in enumerate(model_tensors.items(), 1):
        shape = tuple(metadata.size)
        specs = map_dcp_key(dcp_key, shape, config, include_mtp=include_mtp)
        print(
            f"{log_prefix}[LOAD {key_idx:03d}/{total:03d}] {dcp_key} {shape} "
            f"{metadata.properties.dtype} -> {len(specs):,}",
            flush=True,
        )
        source_tensor = load_one_tensor(reader, dcp_key)
        if tuple(source_tensor.shape) != shape:
            raise ValueError(
                f"Loaded shape mismatch for {dcp_key}: "
                f"{tuple(source_tensor.shape)} != {shape}"
            )
        if source_tensor.dtype != metadata.properties.dtype:
            raise ValueError(
                f"Loaded dtype mismatch for {dcp_key}: "
                f"{source_tensor.dtype} != {metadata.properties.dtype}"
            )
        for spec in specs:
            if spec.selector is None:
                output_tensor = source_tensor
            else:
                # Clone sliced tensors so safetensors sees independent storages.
                output_tensor = source_tensor[spec.selector].clone()
            if tuple(output_tensor.shape) != spec.shape:
                raise ValueError(
                    f"Converted shape mismatch for {spec.hf_key}: "
                    f"{tuple(output_tensor.shape)} != {spec.shape}"
                )
            if spec.hf_key in config.get("fp8_keys", ()):
                output_tensor, scale = quantize(output_tensor)
                writer.add(spec.hf_key + "_scale_inv", scale)
            writer.add(spec.hf_key, output_tensor)
            del output_tensor
        del source_tensor
        gc.collect()
    elapsed = time.monotonic() - started
    print(
        f"{log_prefix}[INFO] Loaded and converted all DCP tensors in "
        f"{elapsed / 60:.1f} min"
    )
    return writer.finalize()


def _partition_keys_by_size(
    model_tensors: dict[str, TensorStorageMetadata],
    num_workers: int,
) -> list[list[str]]:
    """Greedily balance DCP tensors by byte size across worker processes."""

    partitions: list[list[str]] = [[] for _ in range(num_workers)]
    partition_sizes = [0] * num_workers
    weighted_keys = []
    for key, metadata in model_tensors.items():
        tensor_bytes = (
            math.prod(metadata.size)
            * torch.empty((), dtype=metadata.properties.dtype).element_size()
        )
        weighted_keys.append((tensor_bytes, key))
    for tensor_bytes, key in sorted(weighted_keys, reverse=True):
        worker_idx = min(range(num_workers), key=partition_sizes.__getitem__)
        partitions[worker_idx].append(key)
        partition_sizes[worker_idx] += tensor_bytes
    for keys in partitions:
        keys.sort()
    print(
        "[INFO] Worker input balance: "
        + ", ".join(f"{size / 1e9:.2f} GB" for size in partition_sizes)
    )
    return partitions


def _convert_worker(job: dict[str, Any]) -> tuple[int, dict[str, str], int]:
    """ProcessPool entry point; each worker owns its reader and shard directory."""

    worker_idx = job["worker_idx"]
    torch.set_num_threads(job["torch_threads"])
    _ensure_mcore_save_plan(job.get("megatron_path"))
    reader = CachedFileSystemReader(Path(job["dcp_path"]))
    subset = {
        key: reader.cached_metadata.state_dict_metadata[key] for key in job["keys"]
    }
    weight_map, total_size = convert(
        reader,
        subset,
        job["config"],
        Path(job["worker_path"]),
        job["max_shard_bytes"],
        job["include_mtp"],
        log_prefix=f"[W{worker_idx}] ",
    )
    return worker_idx, weight_map, total_size


def convert_parallel(
    dcp_path: Path,
    model_tensors: dict[str, TensorStorageMetadata],
    config: dict[str, Any],
    output_path: Path,
    max_shard_bytes: int,
    include_mtp: bool,
    num_workers: int,
    torch_threads: int,
    megatron_path: str | None,
) -> tuple[dict[str, str], int]:
    partitions = _partition_keys_by_size(model_tensors, num_workers)
    jobs = []
    for worker_idx, keys in enumerate(partitions):
        worker_path = output_path / f"worker-{worker_idx:03d}"
        worker_path.mkdir()
        jobs.append(
            {
                "worker_idx": worker_idx,
                "dcp_path": str(dcp_path),
                "worker_path": str(worker_path),
                "keys": keys,
                "config": config,
                "max_shard_bytes": max_shard_bytes,
                "include_mtp": include_mtp,
                "torch_threads": torch_threads,
                "megatron_path": megatron_path,
            }
        )

    context = mp.get_context("spawn")
    results = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=context,
    ) as executor:
        futures = [executor.submit(_convert_worker, job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            worker_idx, weight_map, total_size = future.result()
            print(
                f"[INFO] Worker {worker_idx} completed: "
                f"{len(weight_map):,} tensors, {total_size / 1e9:.2f} GB"
            )
            results.append((worker_idx, weight_map, total_size))

    # Move each worker's independent shards into the root and give them one global
    # HuggingFace shard sequence.
    results.sort()
    temporary_weight_map: dict[str, str] = {}
    temporary_files = []
    total_tensor_size = 0
    for worker_idx, weight_map, worker_size in results:
        worker_path = output_path / f"worker-{worker_idx:03d}"
        local_to_global = {}
        for local_name in sorted(set(weight_map.values())):
            global_idx = len(temporary_files) + 1
            temporary_name = f"model-{global_idx:05d}.safetensors"
            (worker_path / local_name).rename(output_path / temporary_name)
            local_to_global[local_name] = temporary_name
            temporary_files.append(temporary_name)
        for key, local_name in weight_map.items():
            if key in temporary_weight_map:
                raise ValueError(f"Duplicate parallel output key: {key}")
            temporary_weight_map[key] = local_to_global[local_name]
        total_tensor_size += worker_size
        worker_path.rmdir()

    shard_count = len(temporary_files)
    rename_map = {}
    for shard_idx, temporary_name in enumerate(temporary_files, 1):
        final_name = f"model-{shard_idx:05d}-of-{shard_count:05d}.safetensors"
        (output_path / temporary_name).rename(output_path / final_name)
        rename_map[temporary_name] = final_name
    weight_map = {
        key: rename_map[filename] for key, filename in temporary_weight_map.items()
    }
    return weight_map, total_tensor_size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Ling 3.2 VL DCP weights to HuggingFace safetensors"
    )
    parser.add_argument("--dcp_path", type=Path, required=True)
    parser.add_argument("--hf_config_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument(
        "--code_path", type=Path, help="Fallback folder for missing HF Python modules"
    )
    parser.add_argument(
        "--fp8",
        action="store_true",
        help="Quantize the same matrices as the HF FP8 index",
    )
    parser.add_argument("--max_shard_size", default="5GB")
    parser.add_argument("--megatron_path", default=None)
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Independent processes. Budget for the largest input tensor, buffered shard and temporary copies per worker.",
    )
    parser.add_argument(
        "--torch_threads_per_worker",
        type=int,
        default=8,
        help="CPU threads used by each conversion worker",
    )
    mtp_group = parser.add_mutually_exclusive_group()
    mtp_group.add_argument(
        "--mtp_from_hf",
        action="store_true",
        help="Use the HF template's MTP weights only when the DCP has no MTP layers",
    )
    mtp_group.add_argument(
        "--skip_mtp",
        action="store_true",
        help="Drop DCP MTP weights and clear the HF MTP layer count",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Validate metadata mapping/reference keys and shapes without loading weights",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dcp_path = args.dcp_path.resolve()
    hf_config_path = args.hf_config_path.resolve()
    output_path = args.output_path.absolute()
    if args.num_workers < 1:
        raise ValueError("--num_workers must be >= 1")
    if args.torch_threads_per_worker < 1:
        raise ValueError("--torch_threads_per_worker must be >= 1")
    max_shard_bytes = _parse_size(args.max_shard_size)
    if max_shard_bytes < 1:
        raise ValueError("--max_shard_size must be positive")

    if not dcp_path.is_dir():
        raise FileNotFoundError(f"DCP directory not found: {dcp_path}")
    config_path = hf_config_path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"HF config not found: {config_path}")
    hf = json.loads(config_path.read_text())
    reference = json.loads(
        (hf_config_path / "model.safetensors.index.json").read_text()
    )["weight_map"]
    files = auxiliary_files(hf_config_path, args.code_path, hf)
    _ensure_mcore_save_plan(args.megatron_path)
    torch.set_num_threads(args.torch_threads_per_worker)
    reader = CachedFileSystemReader(dcp_path)
    raw_index = reference
    config, reference = configure(
        hf, reader.cached_metadata, reference, args.skip_mtp, args.fp8, args.mtp_from_hf
    )
    config["physical_to_logical"] = load_expert_order(reader, config)
    include_mtp = bool(config["num_nextn_predict_layers"])
    if not include_mtp:
        print(
            "[INFO] MTP disabled (absent from DCP or skipped); no base weights injected"
        )
    model_tensors = discover_model_tensors(reader.cached_metadata, config, include_mtp)
    outputs = build_output_manifest(model_tensors, config, include_mtp)
    print(f"[INFO] MTP source: {config['mtp_source']}")
    if config["mtp_source"] == "hf":
        import_hf_mtp(hf_config_path, raw_index, config, outputs)
    largest = max(
        item.size.numel() * item.properties.dtype.itemsize
        for item in model_tensors.values()
    )
    print(
        f"[INFO] Largest single DCP tensor: {largest / 2**30:.2f} GiB before shard buffers and temporary copies"
    )
    fp32_count = sum(dtype == torch.float32 for _, dtype in outputs.values())
    print(
        f"[INFO] Model: {hf['architectures'][0]}, layers={config['num_hidden_layers']}, "
        f"experts={config.get('num_experts')}, include_mtp={include_mtp}"
    )
    print(
        f"[INFO] DCP tensors={len(model_tensors):,}; "
        f"HF tensors={len(outputs):,}; FP32 tensors={fp32_count:,}"
    )
    validate_against_reference(outputs, hf_config_path, reference)
    expected_size = sum(
        math.prod(shape) * dtype.itemsize for shape, dtype in outputs.values()
    )
    print(
        f"[INFO] Expected weight bytes: {expected_size:,} ({expected_size / 2**30:.2f} GiB)"
    )
    if args.dry_run:
        print("[OK] Dry run completed; no output files were created")
        return

    if output_path.exists():
        raise FileExistsError(f"Output path already exists: {output_path}")
    staging_path = output_path.with_name(output_path.name + ".incomplete")
    if staging_path.exists():
        raise FileExistsError(f"Staging path already exists: {staging_path}")
    staging_path.mkdir(parents=True)

    if args.num_workers == 1:
        weight_map, total_tensor_size = convert(
            reader,
            model_tensors,
            config,
            staging_path,
            max_shard_bytes,
            include_mtp,
        )
    else:
        weight_map, total_tensor_size = convert_parallel(
            dcp_path,
            model_tensors,
            config,
            staging_path,
            max_shard_bytes,
            include_mtp,
            args.num_workers,
            args.torch_threads_per_worker,
            args.megatron_path,
        )
    if config["mtp_source"] == "hf":
        mtp_dir = staging_path / "mtp"
        mtp_dir.mkdir()
        writer = ShardWriter(mtp_dir, max_shard_bytes, "[MTP] ")
        import_hf_mtp(hf_config_path, raw_index, config, outputs, writer)
        mtp_map, mtp_size = writer.finalize()
        weight_map.update({key: "mtp/" + name for key, name in mtp_map.items()})
        shards = sorted(set(weight_map.values()))
        rename = {}
        for i, name in enumerate(shards, 1):
            final = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
            (staging_path / name).rename(staging_path / final)
            rename[name] = final
        weight_map = {key: rename[name] for key, name in weight_map.items()}
        mtp_dir.rmdir()
        total_tensor_size += mtp_size
    if set(weight_map) != set(outputs):
        raise ValueError("Written weight map differs from preflight output manifest")
    index = {
        "metadata": {"total_size": total_tensor_size},
        "weight_map": dict(sorted(weight_map.items())),
    }
    with (staging_path / "model.safetensors.index.json").open("w") as handle:
        json.dump(index, handle, indent=2)
        handle.write("\n")
    if total_tensor_size != expected_size:
        raise ValueError(
            f"Written tensor bytes {total_tensor_size} != planned {expected_size}"
        )
    for name, source in files.items():
        shutil.copy2(source, staging_path / name)
    (staging_path / "config.json").write_text(
        json.dumps(hf, indent=2, ensure_ascii=False) + "\n"
    )
    manifest = {
        "source_dcp": str(dcp_path),
        "source_hf_config": str(hf_config_path),
        "mtp_source": config["mtp_source"],
        "include_mtp": include_mtp,
        "dcp_tensor_count": len(model_tensors),
        "hf_tensor_count": len(weight_map),
        "total_tensor_size": total_tensor_size,
        "shard_count": len(set(weight_map.values())),
        "num_workers": args.num_workers,
        "torch_threads_per_worker": args.torch_threads_per_worker,
        "auxiliary_files": sorted([*files, "config.json"]),
        "fp8": args.fp8,
        "num_nextn_predict_layers": config["num_nextn_predict_layers"],
    }
    with (staging_path / "conversion_manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    staging_path.rename(output_path)
    print(
        f"[DONE] Saved {len(weight_map):,} tensors in "
        f"{len(set(weight_map.values()))} shards to {output_path}"
    )


if __name__ == "__main__":
    main()
