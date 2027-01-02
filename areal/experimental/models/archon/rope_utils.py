# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from typing import Any

import torch

SUPPORTED_ROPE_TYPES = frozenset({"default", "linear", "yarn", "llama3"})

# Keys dropped during normalization: legacy v4 "type" (replaced by "rope_type")
# and fields already stored as first-class attributes on Archon *ModelArgs.
_STRIPPED_ROPE_KEYS = frozenset({"type", "rope_theta", "partial_rotary_factor"})

_DEFAULT_YARN_BETA_FAST = 32
_DEFAULT_YARN_BETA_SLOW = 1


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _is_positive_number(value: Any) -> bool:
    return _is_finite_number(value) and value > 0


def _is_non_negative_number(value: Any) -> bool:
    return _is_finite_number(value) and value >= 0


def _check_dict_structure(rope_scaling: Any) -> None:
    if not isinstance(rope_scaling, dict):
        raise TypeError(
            f"rope_scaling must be a dict or None, got {type(rope_scaling).__name__}."
        )
    if any(isinstance(v, dict) for v in rope_scaling.values()):
        raise ValueError(
            "Per-layer rope_parameters are not supported by Archon models."
        )


def _resolve_rope_type(rope_scaling: dict[str, Any]) -> str:
    rope_type = rope_scaling.get("rope_type")
    if rope_type is None:
        rope_type = rope_scaling.get("type")
    if rope_type is None:
        return "default"
    if not isinstance(rope_type, str):
        raise ValueError(
            f"rope_scaling 'rope_type' must be a string, got {rope_type!r}."
        )
    return rope_type


def _require_positive(rope_scaling: dict[str, Any], rope_type: str, key: str) -> float:
    val = rope_scaling.get(key)
    if not _is_positive_number(val):
        raise ValueError(
            f"rope_scaling type '{rope_type}' requires a positive '{key}', got {val!r}."
        )
    return float(val)


def _optional_positive(
    rope_scaling: dict[str, Any], rope_type: str, key: str
) -> float | None:
    val = rope_scaling.get(key)
    if val is None:
        return None
    if not _is_positive_number(val):
        raise ValueError(
            f"rope_scaling type '{rope_type}' requires a positive '{key}' when set, "
            f"got {val!r}."
        )
    return float(val)


def _validate_yarn_scaling(rope_scaling: dict[str, Any]) -> None:
    factor = _optional_positive(rope_scaling, "yarn", "factor")
    orig_max_pos = _optional_positive(
        rope_scaling, "yarn", "original_max_position_embeddings"
    )
    if factor is None and orig_max_pos is None:
        raise ValueError(
            "rope_scaling type 'yarn' requires 'factor' or "
            "'original_max_position_embeddings'."
        )
    _optional_positive(rope_scaling, "yarn", "attention_factor")
    beta_fast = _optional_positive(rope_scaling, "yarn", "beta_fast")
    beta_slow = _optional_positive(rope_scaling, "yarn", "beta_slow")
    eff_beta_fast = _DEFAULT_YARN_BETA_FAST if beta_fast is None else beta_fast
    eff_beta_slow = _DEFAULT_YARN_BETA_SLOW if beta_slow is None else beta_slow
    if eff_beta_fast < eff_beta_slow:
        raise ValueError(
            "rope_scaling type 'yarn' requires beta_fast >= beta_slow, "
            f"got beta_fast={eff_beta_fast!r} and beta_slow={eff_beta_slow!r}."
        )
    for key in ("mscale", "mscale_all_dim"):
        val = rope_scaling.get(key)
        if val is not None and not _is_non_negative_number(val):
            raise ValueError(
                f"rope_scaling type 'yarn' requires a non-negative '{key}' "
                f"when set, got {val!r}."
            )
    truncate = rope_scaling.get("truncate")
    if truncate is not None and not isinstance(truncate, bool):
        raise ValueError(
            "rope_scaling type 'yarn' requires 'truncate' to be a bool or None, "
            f"got {truncate!r}."
        )


def _validate_llama3_scaling(rope_scaling: dict[str, Any]) -> None:
    _require_positive(rope_scaling, "llama3", "factor")
    low_freq = _require_positive(rope_scaling, "llama3", "low_freq_factor")
    high_freq = _require_positive(rope_scaling, "llama3", "high_freq_factor")
    if high_freq <= low_freq:
        raise ValueError(
            "rope_scaling type 'llama3' requires high_freq_factor > low_freq_factor, "
            f"got high_freq_factor={high_freq!r} and low_freq_factor={low_freq!r}."
        )
    _optional_positive(rope_scaling, "llama3", "original_max_position_embeddings")


def validate_rope_scaling(rope_scaling: dict[str, Any] | None) -> str:
    """Validate a HuggingFace RoPE scaling dict and return its resolved type.

    Args:
        rope_scaling: RoPE scaling dictionary (transformers v4 ``rope_scaling`` or
            v5 ``rope_parameters``), or ``None`` for unscaled RoPE.

    Returns:
        Resolved ``rope_type`` string (one of ``SUPPORTED_ROPE_TYPES``).

    Raises:
        TypeError: If ``rope_scaling`` is neither ``None`` nor a ``dict``.
        ValueError: If per-layer nested configs are passed, the scaling type is
            unsupported, or scaling parameters are missing or out of domain.
    """
    if rope_scaling is None:
        return "default"
    _check_dict_structure(rope_scaling)
    if not rope_scaling:
        return "default"

    rope_type = _resolve_rope_type(rope_scaling)
    if rope_type not in SUPPORTED_ROPE_TYPES:
        supported = ", ".join(sorted(SUPPORTED_ROPE_TYPES))
        raise ValueError(
            f"Unsupported rope_scaling type '{rope_type}' for Archon models. "
            f"Supported types: {supported}."
        )

    if rope_type == "linear":
        _require_positive(rope_scaling, "linear", "factor")
    elif rope_type == "yarn":
        _validate_yarn_scaling(rope_scaling)
    elif rope_type == "llama3":
        _validate_llama3_scaling(rope_scaling)

    return rope_type


def normalize_rope_scaling(
    raw_rope_params: dict[str, Any] | None,
    *,
    original_max_position_embeddings: int | None = None,
) -> dict[str, Any] | None:
    """Normalize and validate a HuggingFace ``rope_parameters`` / ``rope_scaling`` dict.

    Args:
        raw_rope_params: Raw dictionary from a HuggingFace config or user input.
        original_max_position_embeddings: Optional top-level config attribute;
            when set, takes precedence for ``yarn`` and ``llama3`` to match
            ``transformers.modeling_rope_utils.RotaryEmbeddingConfigMixin``.

    Returns:
        ``None`` when no non-default scaling is configured, or a validated shallow
        copy with legacy ``"type"`` normalized to ``"rope_type"``.

    Raises:
        TypeError: If ``raw_rope_params`` is neither ``None`` nor a ``dict``.
        ValueError: If the scaling configuration is unsupported or invalid.
    """
    if raw_rope_params is None:
        return None
    _check_dict_structure(raw_rope_params)
    if not raw_rope_params:
        return None

    rope_type = _resolve_rope_type(raw_rope_params)
    if rope_type == "default":
        return None

    normalized = {
        k: v for k, v in raw_rope_params.items() if k not in _STRIPPED_ROPE_KEYS
    }
    normalized["rope_type"] = rope_type

    # Match HuggingFace standardize_rope_params(): a top-level
    # original_max_position_embeddings attribute takes precedence for scaled types.
    if rope_type in ("yarn", "llama3") and original_max_position_embeddings is not None:
        normalized["original_max_position_embeddings"] = (
            original_max_position_embeddings
        )

    validate_rope_scaling(normalized)
    return normalized


def _yarn_get_mscale(scale: float, mscale: float = 1.0) -> float:
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _yarn_find_correction_dim(
    num_rotations: float,
    dim: int,
    base: float,
    max_position_embeddings: int | float,
) -> float:
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (
        2 * math.log(base)
    )


def _yarn_find_correction_range(
    low_rot: float,
    high_rot: float,
    dim: int,
    base: float,
    max_position_embeddings: int | float,
    truncate: bool,
) -> tuple[float, float]:
    low = _yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings)
    high = _yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings)
    if truncate:
        low = math.floor(low)
        high = math.ceil(high)
    return max(low, 0), min(high, dim - 1)


def _yarn_linear_ramp_factor(
    low: float, high: float, dim: int, device: torch.device
) -> torch.Tensor:
    if low == high:
        # Prevent division by zero when low == high (matches HF modeling_rope_utils).
        high += 0.001
    linear_func = (torch.arange(dim, dtype=torch.float32, device=device) - low) / (
        high - low
    )
    return torch.clamp(linear_func, 0.0, 1.0)


def _compute_yarn_inv_freq(
    pos_freqs: torch.Tensor,
    inv_freq: torch.Tensor,
    rotary_dim: int,
    max_seq_len: int,
    base: float,
    rope_scaling: dict[str, Any],
) -> tuple[torch.Tensor, float]:
    if base == 1.0:
        raise ValueError("rope_scaling type 'yarn' requires rope_theta != 1.0.")

    orig_max_pos = rope_scaling.get("original_max_position_embeddings")
    if orig_max_pos is None:
        orig_max_pos = max_seq_len
    factor = rope_scaling.get("factor")
    factor = max_seq_len / orig_max_pos if factor is None else float(factor)

    attention_factor = rope_scaling.get("attention_factor")
    mscale = rope_scaling.get("mscale")
    mscale_all_dim = rope_scaling.get("mscale_all_dim")
    if attention_factor is None:
        if mscale and mscale_all_dim:
            attention_scaling = _yarn_get_mscale(factor, mscale) / _yarn_get_mscale(
                factor, mscale_all_dim
            )
        else:
            attention_scaling = _yarn_get_mscale(factor)
    else:
        attention_scaling = float(attention_factor)

    beta_fast = rope_scaling.get("beta_fast")
    if beta_fast is None:
        beta_fast = _DEFAULT_YARN_BETA_FAST
    beta_slow = rope_scaling.get("beta_slow")
    if beta_slow is None:
        beta_slow = _DEFAULT_YARN_BETA_SLOW
    # Match HF modeling_rope_utils: omitted defaults to True; explicit None is falsy.
    truncate = bool(rope_scaling.get("truncate", True))

    inv_freq_extrapolation = inv_freq
    inv_freq_interpolation = 1.0 / (factor * pos_freqs)
    low, high = _yarn_find_correction_range(
        beta_fast, beta_slow, rotary_dim, base, orig_max_pos, truncate
    )
    extrapolation_factor = 1.0 - _yarn_linear_ramp_factor(
        low, high, rotary_dim // 2, device=pos_freqs.device
    )
    scaled_inv_freq = (
        inv_freq_interpolation * (1.0 - extrapolation_factor)
        + inv_freq_extrapolation * extrapolation_factor
    )
    return scaled_inv_freq, attention_scaling


def _compute_llama3_inv_freq(
    inv_freq: torch.Tensor,
    max_seq_len: int,
    rope_scaling: dict[str, Any],
) -> tuple[torch.Tensor, float]:
    factor = float(rope_scaling["factor"])
    low_freq_factor = float(rope_scaling["low_freq_factor"])
    high_freq_factor = float(rope_scaling["high_freq_factor"])
    orig_max_pos = rope_scaling.get("original_max_position_embeddings")
    if orig_max_pos is None:
        orig_max_pos = max_seq_len

    low_freq_wavelen = orig_max_pos / low_freq_factor
    high_freq_wavelen = orig_max_pos / high_freq_factor
    wavelen = 2 * math.pi / inv_freq

    inv_freq_llama = torch.where(
        wavelen > low_freq_wavelen, inv_freq / factor, inv_freq
    )
    smooth_factor = (orig_max_pos / wavelen - low_freq_factor) / (
        high_freq_factor - low_freq_factor
    )
    smoothed_inv_freq = (
        1.0 - smooth_factor
    ) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
    is_medium_freq = ~(wavelen < high_freq_wavelen) & ~(wavelen > low_freq_wavelen)
    return torch.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama), 1.0


def compute_rope_inv_freq(
    rotary_dim: int,
    max_seq_len: int,
    base: float,
    rope_scaling: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, float]:
    """Compute RoPE inverse frequencies and cos/sin attention scaling factor.

    Matches ``transformers.modeling_rope_utils`` for ``default``, ``linear``,
    ``yarn``, and ``llama3`` while respecting the active ``torch.device`` context
    (including ``meta`` device initialization).

    Args:
        rotary_dim: Positive even rotary dimension.
        max_seq_len: Positive maximum sequence length for cache construction.
        base: Positive RoPE base frequency (``rope_theta``).
        rope_scaling: Optional HuggingFace RoPE scaling config dict.

    Returns:
        Tuple of ``(inv_freq, attention_scaling)`` where ``inv_freq`` has shape
        ``[rotary_dim // 2]`` in float32 and ``attention_scaling`` multiplies cos/sin.

    Raises:
        TypeError: If ``rope_scaling`` is neither ``None`` nor a ``dict``.
        ValueError: If ``rotary_dim``, ``max_seq_len``, ``base``, or ``rope_scaling``
            is invalid or uses an unsupported scaling type.
    """
    if (
        isinstance(rotary_dim, bool)
        or not isinstance(rotary_dim, int)
        or rotary_dim <= 0
        or rotary_dim % 2 != 0
    ):
        raise ValueError(
            f"Rotary dim must be a positive even integer, got {rotary_dim!r}."
        )
    if (
        isinstance(max_seq_len, bool)
        or not isinstance(max_seq_len, int)
        or max_seq_len <= 0
    ):
        raise ValueError(
            f"max_seq_len must be a positive integer, got {max_seq_len!r}."
        )
    if not _is_positive_number(base):
        raise ValueError(f"RoPE base must be a positive finite number, got {base!r}.")

    rope_type = validate_rope_scaling(rope_scaling)

    pos_freqs = base ** (
        torch.arange(0, rotary_dim, 2, dtype=torch.int64).float() / rotary_dim
    )
    inv_freq = 1.0 / pos_freqs

    if rope_scaling is None or rope_type == "default":
        return inv_freq, 1.0
    if rope_type == "linear":
        return inv_freq / float(rope_scaling["factor"]), 1.0
    if rope_type == "yarn":
        return _compute_yarn_inv_freq(
            pos_freqs, inv_freq, rotary_dim, max_seq_len, base, rope_scaling
        )
    return _compute_llama3_inv_freq(inv_freq, max_seq_len, rope_scaling)


def build_rope_cache(
    rotary_dim: int,
    max_seq_len: int,
    base: float,
    rope_scaling: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Precompute a ``[max_seq_len, rotary_dim * 2]`` cos/sin RoPE cache.

    Args:
        rotary_dim: Positive even rotary dimension.
        max_seq_len: Positive maximum sequence length.
        base: Positive RoPE base frequency (``rope_theta``).
        rope_scaling: Optional HuggingFace RoPE scaling config dict.

    Returns:
        Float32 tensor of shape ``[max_seq_len, rotary_dim * 2]`` with scaled
        ``cos`` in the first half and scaled ``sin`` in the second half.
    """
    inv_freq, attention_scaling = compute_rope_inv_freq(
        rotary_dim, max_seq_len, base, rope_scaling=rope_scaling
    )
    t = torch.arange(max_seq_len, dtype=inv_freq.dtype, device=inv_freq.device)
    idx_theta = torch.outer(t, inv_freq).float()
    freqs = torch.cat([idx_theta, idx_theta], dim=-1)
    cos = freqs.cos()
    sin = freqs.sin()
    if attention_scaling != 1.0:
        cos = cos * attention_scaling
        sin = sin * attention_scaling
    return torch.cat([cos, sin], dim=-1)


__all__ = [
    "SUPPORTED_ROPE_TYPES",
    "build_rope_cache",
    "compute_rope_inv_freq",
    "normalize_rope_scaling",
    "validate_rope_scaling",
]
