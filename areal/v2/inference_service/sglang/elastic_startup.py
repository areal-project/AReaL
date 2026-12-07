# SPDX-License-Identifier: Apache-2.0
"""SGLang 0.5.20 startup optimizations for elastic CUDA workers."""

from __future__ import annotations

import fcntl
import functools
import os
import sys
from contextlib import nullcontext
from importlib import metadata
from importlib.machinery import PathFinder
from pathlib import Path

CACHE_DIRS = {
    "FLASHINFER_WORKSPACE_BASE": "flashinfer",
    "SGLANG_JIT_CACHE_DIR": "sglang",
    "SGLANG_CACHE_DIR": "sglang-runtime",
    "CUDA_CACHE_PATH": "cuda",
    "TVM_FFI_CACHE_DIR": "tvm-ffi",
}
FACTORIES = {
    "flashinfer.norm.kernels.rmsnorm": ("_get_compiled_rmsnorm_kernel", True),
    "flashinfer.norm.kernels.fused_add_rmsnorm": (
        "_get_compiled_fused_add_rmsnorm_kernel",
        True,
    ),
    "sglang.kernels.ops.gemm.cutedsl_bf16_gemm": (
        "_get_compiled_cute_ext_kernel",
        False,
    ),
}
_armed = False


def arm_graphs():
    global _armed
    _armed = True


def configure_cache(event_dir):
    root = Path(event_dir) / "sglang-kernels"
    root.mkdir(mode=0o700, exist_ok=True)
    if (
        root.is_symlink()
        or root.stat().st_uid != os.getuid()
        or root.stat().st_mode & 0o022
    ):
        raise ValueError(f"Expected a private job-owned cache at {root}")
    paths = {name: str(root / path) for name, path in CACHE_DIRS.items()}
    for path in set(paths.values()):
        Path(path).mkdir(mode=0o700, exist_ok=True)
    if "TRITON_CACHE_MANAGER" not in os.environ:
        paths.update(
            AREAL_TRITON_ARTIFACTS=str(root / "triton-artifacts"),
            TRITON_CACHE_MANAGER="areal.v2.inference_service.sglang.triton_cache:ReplicaCacheManager",
        )
    return paths


def _patch_factory(module):
    name, ffi = FACTORIES[module.__name__]
    original = getattr(module, name, None)
    if original is None:
        return
    store = None

    @functools.lru_cache(None)
    @functools.wraps(original)
    def compiled(*args, **kwargs):
        nonlocal store
        import torch
        from sglang.kernels.jit.cute_aot_cache import get_jit_cache

        major, minor = torch.cuda.get_device_capability()
        root = Path(os.environ["SGLANG_JIT_CACHE_DIR"]) / f"cute-sm{major}{minor}"
        root.mkdir(mode=0o700, exist_ok=True)
        key = (args, tuple(sorted(kwargs.items())))
        # Both ranks can reach the same first warmup at once.
        with (root / f"{name}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if store is None:
                store = get_jit_cache(
                    name,
                    cache_dir=root,
                    source_paths=[module.__file__],
                    enable_tvm_ffi=ffi,
                )
            if key in store:
                return store[key]
            result = original(*args, **kwargs)
            store[key] = result
            return result

    setattr(module, name, compiled)


def defer_graphs(cls, phase):
    capture, eligible = cls.capture, cls.can_run_graph
    field = "capture_num_tokens" if phase == "prefill" else "capture_bs"

    def warmup(self):
        self._areal_buckets = set()
        self.warmup()

    def can_run(self, batch):
        if not _armed or not eligible(self, batch):
            return False
        grid = getattr(self, field)
        count = len(batch.input_ids) if phase == "prefill" else batch.batch_size
        size = self._pad_to_bucket(count, grid)
        if size not in self._areal_buckets:
            from sglang.srt.model_executor.runner_utils.capture_mode import (
                model_capture_mode,
            )

            self.device_module.synchronize()
            self.buffers.reset_index_buffers()
            self.buffers.input_ids.zero_()
            setattr(self, field, [size])
            try:
                with model_capture_mode() if phase == "decode" else nullcontext():
                    capture(self)
                self.device_module.synchronize()
            finally:
                setattr(self, field, grid)
            self._areal_buckets.add(size)
        return True

    cls.capture, cls.can_run_graph = warmup, can_run


def install_worker_hooks(server_args):
    if not os.environ.get("AREAL_ELASTIC_EVENT_DIR") or server_args.device != "cuda":
        return
    if metadata.version("sglang") != "0.5.20":
        return
    hooks = dict.fromkeys(FACTORIES, _patch_factory)
    if (
        os.environ.get("AREAL_PEER_LOADER_DIR")
        and not server_args.speculative_algorithm
    ):
        from areal.v2.inference_service.sglang.peer_copy import install_loader

        hooks["sglang.srt.model_executor.model_runner"] = install_loader
    if (
        os.environ.get("AREAL_ELASTIC_LAZY_GRAPHS") == "1"
        and server_args.dp_size == 1
        and not server_args.speculative_algorithm
        and not server_args.enable_lora
        and not getattr(server_args, "disable_cuda_graph_padding", False)
        and not server_args.enable_dp_attention
    ):
        prefix = "sglang.srt.model_executor.runner."
        hooks[prefix + "decode_cuda_graph_runner"] = lambda m: defer_graphs(
            m.DecodeCudaGraphRunner, "decode"
        )
        hooks[prefix + "prefill_cuda_graph_runner"] = lambda m: defer_graphs(
            m.PrefillCudaGraphRunner, "prefill"
        )

    _install_import_hooks(hooks)


_installed = set()


def prepare_rank_imports():
    """Install compiler hooks before an elastic TP rank imports the scheduler."""
    _install_import_hooks(dict.fromkeys(FACTORIES, _patch_factory))


def _install_import_hooks(hooks):
    hooks = {name: hook for name, hook in hooks.items() if name not in _installed}
    if not hooks:
        return
    _installed.update(hooks)

    class Finder:
        def find_spec(self, fullname, path, target=None):
            if fullname not in hooks:
                return None
            spec = PathFinder.find_spec(fullname, path)
            if spec is not None and spec.loader is not None:
                load = spec.loader.exec_module

                def patched(module):
                    load(module)
                    hooks[fullname](module)

                spec.loader.exec_module = patched
            return spec

    for name, hook in hooks.items():
        if name in sys.modules:
            hook(sys.modules[name])
    sys.meta_path.insert(0, Finder())
