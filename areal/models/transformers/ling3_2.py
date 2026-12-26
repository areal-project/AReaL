# SPDX-License-Identifier: Apache-2.0

"""Load the Ling training model on the Transformers 5 runtime."""

import importlib
import sys

import torch
from transformers.dynamic_module_utils import (
    get_cached_module_file,
    get_class_from_dynamic_module,
)

from areal.utils.hf_utils import hf_module_lock


def _load_remote_class(path, config):
    class_ref = config.auto_map["AutoModelForCausalLM"]
    with hf_module_lock():
        # Another rank may create the module after Python cached a missing directory.
        get_cached_module_file(str(path), class_ref.rsplit(".", 1)[0] + ".py")
        importlib.invalidate_caches()
        return get_class_from_dynamic_module(class_ref, str(path))


def load_vision_class(config):
    """Resolve just the tower without registering or modifying the language model."""
    cls = _load_remote_class(config.name_or_path, config)
    return sys.modules[cls.__module__].BailingMoeV3VLVisionModel


def load_model_class(path, config):
    model_class = _load_remote_class(path, config)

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
