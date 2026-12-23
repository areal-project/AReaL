# SPDX-License-Identifier: Apache-2.0

import inspect


def patch_te_flash_attention_3() -> bool:
    """Adapt TE's CP calls to FA3 packages exposing the older tuple-window API.

    Only TE's low-level aliases change; the public FA3 API and CUDA kernels are
    untouched. Newer FA3 interfaces and repeated calls need no adaptation.
    """
    from transformer_engine.pytorch.attention.dot_product_attention import backends

    forward = getattr(backends, "_flash_attn_fwd_v3", None)
    backward = getattr(backends, "_flash_attn_bwd_v3", None)
    if not callable(forward) or not callable(backward):
        return False
    try:
        fwd = inspect.signature(forward).parameters
        bwd = inspect.signature(backward).parameters
    except (TypeError, ValueError):
        return False
    if (
        any(
            "window_size" not in params
            or "window_size_left" in params
            or "window_size_right" in params
            for params in (fwd, bwd)
        )
        or "causal" not in bwd
        or "is_causal" in bwd
    ):
        return False

    def positional(params):
        return tuple(
            p.name
            for p in params.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        )

    fwd_args, bwd_args = positional(fwd), positional(bwd)

    def adapt_window(names, args, kwargs, left, right):
        if "window_size" not in names[: len(args)]:
            kwargs.setdefault("window_size", (left, right))
            return args
        index = names.index("window_size")
        if isinstance(args[index], tuple):
            return args
        # TE may supply the two sides positionally in place of the old tuple.
        sides = (args[index], args[index + 1] if len(args) > index + 1 else right)
        return (*args[:index], sides, *args[index + 2 :])

    def forward_with_window_sides(
        *args, window_size_left=-1, window_size_right=-1, **kwargs
    ):
        args = adapt_window(fwd_args, args, kwargs, window_size_left, window_size_right)
        return forward(*args, **kwargs)

    def backward_with_window_sides(
        *args, is_causal=False, window_size_left=-1, window_size_right=-1, **kwargs
    ):
        args = adapt_window(bwd_args, args, kwargs, window_size_left, window_size_right)
        if "causal" not in bwd_args[: len(args)]:
            kwargs.setdefault("causal", is_causal)
        result = backward(*args, **kwargs)
        if not isinstance(result, tuple) or len(result) < 4:
            raise RuntimeError(
                "Legacy FA3 backward must return at least four tuple entries"
            )
        return result[3]

    backends._flash_attn_fwd_v3 = forward_with_window_sides
    backends._flash_attn_bwd_v3 = backward_with_window_sides
    return True
