# SPDX-License-Identifier: Apache-2.0

"""Guard torch-npu's native MSTX range-end calls on Ascend."""

import importlib

import areal.utils.logging as logging
from areal.infra.platforms import is_npu_available

logger = logging.getLogger("AscendLogPatches")


def _silence_mstx_range_end_error() -> None:
    try:
        mod = importlib.import_module("torch_npu.npu.mstx")
    except Exception:
        return
    cls = getattr(mod, "mstx", None)
    if cls is None or getattr(cls, "_areal_range_end_guarded", False):
        return
    _orig_range_end = cls.range_end

    def _guarded_range_end(range_id=None, domain="default"):
        # The native MSTX emitter closes ranges via range_end() with no id.
        # torch_npu's own non-int guard cannot catch that: the call fails at
        # argument binding (range_id is positional-required) before the guard
        # runs, and its @_no_exception_func wrapper logs the TypeError per
        # op-range. The default here absorbs the no-arg call instead.
        if not isinstance(range_id, int):
            return
        return _orig_range_end(range_id, domain)

    cls.range_end = staticmethod(_guarded_range_end)
    cls._areal_range_end_guarded = True
    logger.info("Guarded torch_npu mstx.range_end against no-id native calls.")


if is_npu_available:
    _silence_mstx_range_end_error()
