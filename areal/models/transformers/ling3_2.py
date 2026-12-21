# SPDX-License-Identifier: Apache-2.0

"""Load the Ling training model on the Transformers 5 AIS runtime."""

import importlib
import sys
from types import MethodType

import torch
from transformers.dynamic_module_utils import (
    get_cached_module_file,
    get_class_from_dynamic_module,
)

from areal.utils.hf_utils import hf_module_lock


def load_model_class(path, config):
    class_ref = config.auto_map["AutoModelForCausalLM"]
    with hf_module_lock():
        # Another rank may create the module after Python cached a missing directory.
        get_cached_module_file(str(path), class_ref.rsplit(".", 1)[0] + ".py")
        importlib.invalidate_caches()
        model_class = get_class_from_dynamic_module(class_ref, str(path))

    # Match AutoModel.from_pretrained: Transformers uses this registration to
    # protect loaded tensors from the remote model's in-place initializer.
    model_class.register_for_auto_class("AutoModelForCausalLM")
    module = sys.modules[model_class.__module__]
    if "default" not in module.ROPE_INIT_FUNCTIONS:

        def default_rope(rope_config, device=None):
            dim = rope_config.qk_rope_head_dim
            indices = torch.arange(0, dim, 2, device=device, dtype=torch.float32)
            return 1 / (rope_config.rope_theta ** (indices / dim)), 1.0

        module.ROPE_INIT_FUNCTIONS = {
            **module.ROPE_INIT_FUNCTIONS,
            "default": default_rope,
        }
    # The release has independent embeddings and output head. Transformers 5
    # expects a mapping for the declarative weight-tying interface.
    if not config.tie_word_embeddings and isinstance(
        model_class._tied_weights_keys, list
    ):
        model_class._tied_weights_keys = {}
    model_class._keep_in_fp32_modules_strict = ["A_log", "dt_bias", "expert_bias"]
    # The HF policy consumes the 72 target layers. Shard 54 also stores a
    # separate draft head for SGLang NEXTN. It has no actor parameters.
    if config.text_config.num_nextn_predict_layers == 0:
        last = config.text_config.num_hidden_layers
        model_class._keys_to_ignore_on_load_unexpected = [rf"^model\.layers\.{last}\."]
    return model_class


def clipped_swiglu(self, x):
    gate = self.act_fn(self.gate_proj(x)).clamp(max=self.swiglu_limit)
    up = self.up_proj(x).clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
    return self.down_proj(gate * up)


def prepare_ling_model(model):
    """Restore derived RoPE buffers and apply the release's per-layer SwiGLU limits."""
    # The released MLA always invokes eager_attention_forward. Its nested text
    # config can still select SDPA, whose mask builder elides the causal mask.
    model.model.config._attn_implementation = "eager"
    model.model._use_sdpa = False
    model.model._use_flash_attention_2 = False

    # Transformers materializes nonpersistent meta buffers with empty_like.
    # The published initializer covers Linear and Embedding, but not RoPE.
    rotary = model.model.rotary_emb
    device = rotary.inv_freq.device
    frequencies, rotary.attention_scaling = rotary.rope_init_fn(rotary.config, device)
    rotary.inv_freq = frequencies
    rotary.original_inv_freq = frequencies.clone()
    vision = model.model.visual.rotary_pos_emb
    head_dim = vision.inv_freq.numel() * 2
    with torch.device(vision.inv_freq.device):
        vision.inv_freq = type(vision)(head_dim).inv_freq

    config = model.config.text_config
    for index, layer in enumerate(model.model.layers[: config.num_hidden_layers]):
        if index < config.first_k_dense_replace:
            continue
        routed_limit = config.expert_swiglu_limit_list[index]
        shared_limit = config.share_expert_swiglu_limit_list[index]
        for experts, limit in (
            (layer.mlp.experts, routed_limit),
            ([layer.mlp.shared_experts], shared_limit),
        ):
            if limit:
                for expert in experts:
                    expert.swiglu_limit = limit
                    expert.forward = MethodType(clipped_swiglu, expert)


@torch.no_grad()
def load_local_fsdp_shards(model, path):
    """Read each rank's rows from the BF16 checkpoint into CPU optimizer storage."""
    import json
    from collections import defaultdict
    from pathlib import Path

    from safetensors import safe_open
    from torch.distributed.tensor import DTensor, Shard

    path = Path(path)
    index = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    model.to_empty(device="cpu")
    tensors = dict(model.named_parameters())
    for prefix, module in model.named_modules():
        for key, buf in module.named_buffers(recurse=False):
            if key not in module._non_persistent_buffers_set:
                tensors[f"{prefix}.{key}".lstrip(".")] = buf

    draft_prefix = f"model.layers.{model.config.text_config.num_hidden_layers}."
    unexpected = set(index) - tensors.keys()
    if any(not name.startswith(draft_prefix) for name in unexpected):
        raise ValueError("Unexpected non-draft tensors in Ling training checkpoint")
    by_file = defaultdict(list)
    for name, tensor in tensors.items():
        by_file[index[name]].append((name, tensor))
    for filename, entries in sorted(by_file.items()):
        with safe_open(path / filename, framework="pt") as reader:
            for name, tensor in entries:
                view = reader.get_slice(name)
                if tuple(view.get_shape()) != tuple(tensor.shape):
                    raise ValueError(f"Checkpoint shape mismatch for {name}")
                if isinstance(tensor, DTensor):
                    (placement,) = tensor.placements
                    if not isinstance(placement, Shard) or placement.dim != 0:
                        raise ValueError(
                            f"Expected a row-sharded FSDP tensor for {name}"
                        )
                    local = tensor.to_local()
                    if local.numel():
                        mesh = tensor.device_mesh
                        rows = (tensor.shape[0] + mesh.size() - 1) // mesh.size()
                        start = mesh.get_local_rank() * rows
                        local.copy_(view[start : start + local.shape[0]])
                else:
                    tensor.copy_(reader.get_tensor(name))
    # FSDP offloads parameters only. Buffers participate in the GPU forward.
    for buf in model.buffers():
        buf.data = buf.data.to(torch.cuda.current_device())
    prepare_ling_model(model)
