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
        params = inspect.signature(forward).parameters
    except (TypeError, ValueError):
        return False
    if "window_size_left" in params or "window_size" not in params:
        return False

    def forward_with_window_sides(
        *args, window_size_left=-1, window_size_right=-1, **kwargs
    ):
        kwargs.setdefault("window_size", (window_size_left, window_size_right))
        return forward(*args, **kwargs)

    def backward_with_window_sides(
        *args, is_causal=False, window_size_left=-1, window_size_right=-1, **kwargs
    ):
        kwargs.setdefault("causal", is_causal)
        kwargs.setdefault("window_size", (window_size_left, window_size_right))
        result = backward(*args, **kwargs)
        if not isinstance(result, tuple) or len(result) < 4:
            raise RuntimeError(
                "Legacy FA3 backward must return at least four tuple entries"
            )
        return result[3]

    backends._flash_attn_fwd_v3 = forward_with_window_sides
    backends._flash_attn_bwd_v3 = backward_with_window_sides
    return True
