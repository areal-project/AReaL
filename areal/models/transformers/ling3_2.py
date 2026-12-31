# SPDX-License-Identifier: Apache-2.0

"""Load the Ling training model on the Transformers 5 runtime."""

import importlib
import sys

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
