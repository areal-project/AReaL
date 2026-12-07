# SPDX-License-Identifier: Apache-2.0

"""Parallel-state lookup for the SGLang AWEX integration."""

from typing import Any


def resolve_scheduler_parallel_attr(scheduler: Any, name: str) -> int | None:
    """Read parallel state across supported SGLang attribute layouts."""
    worker = getattr(scheduler, "tp_worker", None)
    runner = getattr(worker, "model_runner", None)
    for owner in (
        scheduler,
        getattr(scheduler, "ps", None),
        worker,
        getattr(worker, "ps", None),
        runner,
        getattr(runner, "ps", None),
    ):
        value = getattr(owner, name, None)
        if value is not None:
            return int(value)
    try:
        from sglang.srt import runtime_context

        for getter_name in ("get_parallel", "get_device"):
            getter = getattr(runtime_context, getter_name, None)
            if not callable(getter):
                continue
            try:
                ctx = getter()
            except Exception:
                continue
            value = getattr(ctx, name, None)
            if value is not None:
                return int(value)
    except Exception:
        return None
    return None
