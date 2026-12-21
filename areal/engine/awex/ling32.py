# SPDX-License-Identifier: Apache-2.0

"""AWEX layouts for the native Ling-3.2-flash TP rollout and Megatron actor."""

import re

import torch

from areal.engine.ling32_precision import fp8_expert

ARCH = "BailingMoeV3VLForConditionalGeneration"


def rebuild_mla_weights(model: torch.nn.Module) -> None:
    """Give Ling post_load_weights the block scales of the updated FP8 weights."""
    # Unlike initial loading, AWEX has already requantized for DeepGEMM.
    # Decode the actual runtime scales, since requantization rounds wire scales.
    packed = []
    try:
        for name, proj in model.named_modules():
            if name.rsplit(".", 1)[-1] != "kv_b_proj":
                continue
            scale = getattr(proj, "weight_scale_inv", None)
            if scale is None or scale.dtype != torch.int32:
                continue
            from sglang.srt.layers.quantization.fp8_utils import (
                _unpack_ue8m0_scale_for_triton,
            )

            # A packed [N, 1] view can be contiguous with stride(-1) == N.
            # The unpacker reinterprets bytes and needs a unit last stride.
            source = (
                scale
                if scale.stride(-1) == 1
                else scale.clone(memory_format=torch.contiguous_format)
            )
            grid = _unpack_ue8m0_scale_for_triton(
                source, proj.weight.shape, model.quant_config.weight_block_size
            )
            packed.append((proj, scale))
            proj.weight_scale_inv = torch.nn.Parameter(grid, requires_grad=False)
        # SGLang copies into existing w_kc/w_vc buffers used by CUDA graphs.
        model.post_load_weights()
    finally:
        for proj, scale in packed:
            proj.weight_scale_inv = scale


def _expert_weight(name):
    return ".experts." in name or ".shared_experts." in name


def _tensor_axis(name):
    if name.startswith("model.visual."):
        if (
            any(f".attn.{p}_vision." in name for p in "qkv")
            or ".mlp.linear_fc1." in name
            or ".pos_embed." in name
        ):
            return 0
        if name.endswith((".attn.proj.weight", ".mlp.linear_fc2.weight")):
            return 1
        return None
    if name.startswith("linear_proj."):
        return None
    if name in ("lm_head.weight", "model.word_embeddings.weight"):
        return 0
    projection = name.rsplit(".", 2)[-2] if "." in name else ""
    if projection in ("down_proj", "o_proj", "dense"):
        return 1
    if projection in (
        "gate_up_proj",
        "gate_proj",
        "up_proj",
        "q_proj",
        "k_proj",
        "v_proj",
        "b_proj",
        "f_proj",
        "g_proj",
        "q_b_proj",
        "kv_b_proj",
        "q_conv1d",
        "k_conv1d",
        "v_conv1d",
    ):
        return 0
    if name.endswith((".A_log", ".dt_bias")):
        return 0
    return None


_VOCAB = ("model.word_embeddings.weight", "lm_head.weight")


def _expert_shards(name: str, tp: int, etp: int, infer_tp: int) -> int:
    """Number of published shards per expert, after any required gather."""
    routed = ".experts." in name
    size = etp if routed else tp
    # AWEX groups EP_TP shards by expert rank but computes offsets in TP
    # rank order. Different TP and ETP groups need a common full view.
    if routed and etp != tp:
        return 1
    # A destination block must never be quantized from two partial sources.
    return size if infer_tp % size == 0 else 1


def _gather_components(
    tensors: list[torch.Tensor], size: int, *, routed: bool, axis: int
) -> list[torch.Tensor]:
    """Gather a single projection within its TP group, never across experts."""
    import torch.distributed as dist
    from megatron.core import parallel_state as mpu

    group = (
        mpu.get_expert_tensor_parallel_group()
        if routed
        else mpu.get_tensor_model_parallel_group()
    )
    if group is None or dist.get_world_size(group) != size:
        raise RuntimeError("Ling AWEX tensor-parallel group size mismatch")
    result = []
    for tensor in tensors:
        local = tensor.detach().contiguous()
        parts = [torch.empty_like(local) for _ in range(size)]
        dist.all_gather(parts, local, group=group)
        result.append(torch.cat(parts, dim=axis))
    return result


def register(*, engine=None, infer_tp: int = 1):
    from awex.models.registry import ModelRegistry
    from awex.sharding.param_sharding import ShardingStrategy, ShardingType

    class Sharding(ShardingStrategy):
        def get_sharding_strategy(self, parameter_name, **kwargs):
            axis = _tensor_axis(parameter_name)
            size = self.tp_size
            kind = ShardingType.TP_SHARDING
            if self.engine_name == "mcore":
                # The HF vision encoder is replicated, unlike SGLang's ViT.
                if parameter_name.startswith("model.visual.") or (
                    parameter_name in _VOCAB and padded_vocab
                ):
                    axis = None
                elif _expert_weight(parameter_name):
                    size = _expert_shards(
                        parameter_name, self.tp_size, self.ep_tp_size, infer_tp
                    )
                    if ".experts." in parameter_name:
                        kind = ShardingType.EP_TP_SHARDING
            if axis is None or size == 1:
                return ShardingType.NO_SHARDING, 0, 1
            return kind, axis, size

    entry = dict(
        model_name=ARCH, sharding_strategy=Sharding, sglang_converter=RolloutConverter
    )
    padded_vocab = False
    if engine is not None:
        bridge = engine.bridge
        padded_vocab = bridge.padded_vocab_size != bridge.vocab_size
        models = (
            engine.model if isinstance(engine.model, list | tuple) else [engine.model]
        )
        maps = [bridge._weight_name_mapping_mcore_local_to_global(m) for m in models]

        class BoundActorConverter(ActorConverter):
            def __init__(self, hf_config, rank_info, infer_conf, tf_config=None):
                if infer_conf["infer_atten_tp_size"] != infer_tp:
                    raise ValueError(
                        "Ling AWEX inference TP changed after registration"
                    )
                self.train_tp = rank_info.tp_size
                self.expert_tp = rank_info.ep_tp_size
                self.bridge = bridge
                self.fp8_names = None
                end = infer_conf.get("ling_fp8_end")
                if end is not None:
                    self.fp8_names = {
                        n for n in bridge._fp8_weight_names if fp8_expert(n, end)
                    }
                self.maps = maps
                self.tp = infer_conf["infer_atten_tp_size"]

        entry["mcore_converter"] = BoundActorConverter
    ModelRegistry.models[ARCH] = entry


class ActorConverter:
    fp8_names = None
    tp = 1
    train_tp = 1
    expert_tp = 1

    def convert_param(self, name, parameter, vp_stage=None):
        while name.startswith("module."):
            name = name.removeprefix("module.")
        global_name = self.maps[vp_stage or 0][name]
        if self.train_tp > 1 and global_name in (
            "embedding.word_embeddings.weight",
            "output_layer.weight",
        ):
            # mbridge trims padding on the global vocabulary, not per TP rank.
            if self.bridge.padded_vocab_size == self.bridge.vocab_size:
                (key,) = self.bridge._weight_name_mapping_mcore_to_hf(global_name)
                return [(key, parameter)]
            (parameter,) = _gather_components(
                [parameter], self.train_tp, routed=False, axis=0
            )
        names, tensors = self.bridge._weight_to_hf_format(global_name, parameter)
        key = names[0]
        if _expert_weight(key):
            routed = ".experts." in key
            size = self.expert_tp if routed else self.train_tp
            published = _expert_shards(key, self.train_tp, self.expert_tp, self.tp)
            if published != size:
                # Gather gate and up independently, preserving their order.
                tensors = _gather_components(
                    tensors, size, routed=routed, axis=_tensor_axis(key)
                )
            if key in (
                self.bridge._fp8_weight_names
                if self.fp8_names is None
                else self.fp8_names
            ):
                return self._pack_expert(names, tensors, published)
        if self.fp8_names is None:
            names, tensors = self.bridge.quantize_hf_weights(names, tensors)
        else:
            names, tensors = self.bridge.quantize_hf_weights(
                names, tensors, fp8_names=self.fp8_names
            )
        result = []
        for key, tensor in zip(names, tensors, strict=True):
            if key.endswith(
                ("_conv1d.weight", ".gate.expert_bias", ".mlp.gate.weight")
            ):
                tensor = tensor.float()
            if key.startswith("model.visual.") and ".attn.qkv." in key:
                # Split the full ViT projection so AWEX shards each of Q,K,V independently.
                result.extend(
                    (key.replace(".qkv.", f".{part}_vision."), t)
                    for part, t in zip("qkv", tensor.chunk(3), strict=True)
                )
            else:
                result.append((key, tensor))
            if key.endswith(".attention.kv_b_proj.weight"):
                # The released checkpoint provides no KV-cache scales. Native
                # SGLang initializes both MLA attention modules to unit scales.
                prefix = key.removesuffix("kv_b_proj.weight")
                for attention in ("attn_mqa", "attn_mha"):
                    for scale in ("k_scale", "v_scale"):
                        result.append(
                            (
                                f"{prefix}{attention}.{scale}",
                                tensor.new_ones((1,), dtype=torch.float32),
                            )
                        )
        return result

    def _pack_expert(self, names, tensors, published: int = 1):
        from areal.engine.megatron_utils.fp8.kernels import blockwise_cast_to_fp8_triton

        # TP8 cuts the 1280-wide intermediate dimension at 160 entries, inside
        # a 128-wide FP8 block. Compute scales on each destination's actual grid.
        gate_up = names[0].endswith(".gate_proj.weight")
        axis = 0 if gate_up else 1
        key = names[0].replace(".gate_proj.", ".gate_up_proj.")
        destinations = self.tp // published
        if any(t.shape[axis] % destinations for t in tensors):
            raise ValueError(f"Uneven Ling expert shards for {key} at TP{self.tp}")
        pieces = [tensor.chunk(destinations, dim=axis) for tensor in tensors]
        weights, scales = [], []
        for local in zip(*pieces, strict=True):
            shard = torch.cat(local, dim=0) if gate_up else local[0]
            weight, scale = blockwise_cast_to_fp8_triton(shard.contiguous())
            weights.append(weight)
            scales.append(scale)
        return [
            (key, torch.cat(weights, dim=axis)),
            (key + "_scale_inv", torch.cat(scales, dim=axis)),
        ]


class RolloutConverter:
    def __init__(self, hf_config, infer_engine_config, rank_info):
        self.cfg = hf_config.text_config
        self.tp = rank_info.tp_size
        if rank_info.ep_size != 1:
            raise ValueError("Ling AWEX requires pure TP on SGLang experts")

    def convert_param(self, name, parameter, **kwargs):
        if name.startswith("visual."):
            name = "model." + name
            if ".attn.qkv_proj." in name:
                return [
                    (name.replace(".qkv_proj.", f".{part}_vision."), t)
                    for part, t in zip("qkv", parameter.chunk(3), strict=True)
                ]
            return [(name, parameter)]
        name = (
            name.removeprefix("model.")
            if name.startswith(("model.model.", "model.lm_head."))
            else name
        )
        if ".experts.w13_weight" in name or ".experts.w2_weight" in name:
            prefix, raw = name.split(".experts.")
            proj = "gate_up_proj" if raw.startswith("w13") else "down_proj"
            suffix = "weight_scale_inv" if raw.endswith("_scale_inv") else "weight"
            if raw == "w13_weight" and parameter.dtype == torch.bfloat16:
                return [
                    (f"{prefix}.experts.{i}.{part}_proj.weight", value)
                    for i, row in enumerate(parameter.unbind())
                    for part, value in zip(
                        ("gate", "up"), row.chunk(2, dim=0), strict=True
                    )
                ]
            return [
                (
                    f"{prefix}.experts.{i}.{proj}.{suffix}"
                    if i < self.cfg.num_experts
                    else f"{prefix}.shared_experts.{proj}.{suffix}",
                    row,
                )
                for i, row in enumerate(parameter.unbind())
            ]
        if ".fused_qkvbfg_proj." in name:
            return self._split(
                name,
                parameter,
                "fused_qkvbfg_proj",
                ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"],
            )
        if ".qkv_conv1d." in name:
            return self._split(
                name, parameter, "qkv_conv1d", ["q_conv1d", "k_conv1d", "v_conv1d"]
            )
        if ".fused_qkv_a_proj_with_mqa." in name:
            sizes = [
                self.cfg.q_lora_rank,
                self.cfg.kv_lora_rank + self.cfg.qk_rope_head_dim,
            ]
            if name.endswith("_scale_inv"):
                sizes = [(v + 127) // 128 for v in sizes]
            return self._split(
                name,
                parameter,
                "fused_qkv_a_proj_with_mqa",
                ["q_a_proj", "kv_a_proj_with_mqa"],
                sizes,
            )
        if ".gate_up_proj." in name and (
            not _expert_weight(name)
            or (".shared_experts." in name and parameter.dtype == torch.bfloat16)
        ):
            return self._split(
                name, parameter, "gate_up_proj", ["gate_proj", "up_proj"]
            )
        if ".o_proj." in name and ".attention." in name:
            layer = int(re.search(r"\.layers\.(\d+)\.", name)[1])
            if (
                (layer + 1) % self.cfg.layer_group_size == 0
                or layer + 1 == self.cfg.num_hidden_layers
            ):
                name = name.replace(".o_proj.", ".dense.")
        if name.endswith((".A_log", ".k_scale", ".v_scale")):
            # AWEX needs a shard offset; preserve scalar storage via a 1-D view.
            parameter = parameter.view(-1)
        return [(name, parameter)]

    @staticmethod
    def _split(name, tensor, fused, components, sizes=None):
        parts = (
            tensor.split(sizes, dim=0)
            if sizes
            else tensor.chunk(len(components), dim=0)
        )
        return [
            (name.replace(f".{fused}.", f".{k}."), v)
            for k, v in zip(components, parts, strict=True)
        ]


def packed_fp8_receiver(model):
    """Expose FP32 block scales to AWEX while preserving DeepGEMM graph buffers."""
    from areal.engine.awex.qwen3_5_fp8 import Qwen35FP8Receiver

    params = dict(model.named_parameters())
    names = set()
    for key, scale in params.items():
        if not key.endswith("_scale_inv") or scale.dtype != torch.int32:
            continue
        name = key.removesuffix("_scale_inv")
        weight = params.get(name)
        if (
            weight is None
            or weight.ndim != 2
            or weight.dtype != torch.float8_e4m3fn
            or scale.ndim != 2
            or scale.shape[0] != weight.shape[0]
        ):
            raise ValueError(f"Unsupported Ling packed FP8 layout for {key}")
        names.add(name)
    return Qwen35FP8Receiver(model, names) if names else None


def validate_rollout_precision(parameters, model_path, *, fp8_end=None):
    """Check actual TP-local storage against a routed-only FP8 checkpoint."""
    import json
    from pathlib import Path

    index = Path(model_path) / "model.safetensors.index.json"
    weights = json.loads(index.read_text())["weight_map"]
    scales = [name for name in weights if name.endswith(".weight_scale_inv")]
    if fp8_end is None and (
        not scales or any(".experts." not in name for name in scales)
    ):
        return
    for param in parameters:
        name = param["name"]
        should_be_fp8 = ".experts." in name and name.endswith(".weight")
        dtype = str(param["dtype"]).removeprefix("torch.")
        if fp8_end is not None:
            should_be_fp8 = should_be_fp8 and fp8_expert(name, fp8_end)
        if (should_be_fp8 and dtype != "float8_e4m3fn") or (
            not should_be_fp8 and dtype.startswith("float8")
        ):
            raise ValueError(
                f"Ling routed-only FP8 checkpoint disagrees with rollout storage: "
                f"{name} has dtype {param['dtype']}, expected FP8={should_be_fp8}"
            )


def validate_metadata(actor, rollout):
    """Require exact coverage, precision and shape before the first publication."""

    def inventory(parameters):
        out = {
            p.name: (tuple(p.global_shape), str(p.dtype).removeprefix("torch."))
            for p in parameters
        }
        if len(out) != len(parameters):
            raise ValueError("Duplicate Ling AWEX transfer names")
        return out

    # The global shape alone does not detect overlapping slices or a wrong
    # scale offset. AWEX uses contiguous one-axis shards for each TP replica.
    for parameter in actor:
        for replica in parameter.replicas:
            if len(replica.shards) < 2:
                continue
            axis = replica.shards[0].sharding_dim
            cursor = 0
            for shard in replica.shards:
                if shard.sharding_dim != axis or shard.global_offset[axis] != cursor:
                    raise ValueError(
                        f"Non-contiguous Ling TP shards for {parameter.name}"
                    )
                cursor += shard.shape[axis]
            if cursor != parameter.global_shape[axis]:
                raise ValueError(f"Incomplete Ling TP shards for {parameter.name}")

    src, dst = inventory(actor), inventory(rollout)
    missing = dst.keys() - src.keys()
    extra = src.keys() - dst.keys()
    mismatch = sorted(k for k in src.keys() & dst.keys() if src[k] != dst[k])
    if missing or extra or mismatch:
        raise ValueError(
            f"Ling AWEX layout mismatch: {len(missing)} missing {sorted(missing)[:12]}, "
            f"{len(extra)} extra {sorted(extra)[:12]}, {len(mismatch)} incompatible "
            f"{[(k, src[k], dst[k]) for k in mismatch[:12]]}"
        )
