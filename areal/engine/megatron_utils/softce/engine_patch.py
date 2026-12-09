# SPDX-License-Identifier: Apache-2.0

"""Full-vocab streaming-LSE TV / Soft-CE distillation and two-step chained MTP BPTT.

Implements the four-stage MTP draft-head training stack on top of AReaL's
Megatron-Core integration:

1. Teacher source isolation: captures compressed-domain (``loss_mask > 0``)
   post-norm trunk hidden states (detached) without materializing ``[S, V]``
   teacher logits across the full sequence.
2. Chunked streaming FP32 LSE + TP-aware top-K extraction: processes 512-row
   projection chunks and 16384-column vocab tiles so full-vocab probability
   denominators never materialize ``[S, V]`` probability or gradient tables.
3. Exact analytical gradients for TV (hard or tau-smoothed) and Soft-CE with
   two-pass column streaming, local-shard scatter masks, and detached LM-head
   weights (zero gradient to ``output_layer.weight`` / shared embeddings).
4. Two-step chained MTP replay (``T41_MTP_POS2=1``):
   - Pass 1 consumes ``ids[i+1]`` (MCore internal roll) and ``trunk_hidden.detach()``.
   - Pass 2 consumes manually left-shifted ``ids[i+2]`` (fail-closed on
     ``packed_seq_params.cu_seqlens_q``) and non-detached ``h1`` so a single
     BPTT backward propagates pos-2 gradients through Pass 2 back into Pass 1.
   - Compressed-domain alignment enforces both segment gate (``_ok2``) and
     no-hole gate (``_no_hole2``) to prevent mid-sequence ``mask=0`` misalignment.
   - Straight-through surrogate stays outside ``no_grad``, accumulates per-chunk
     normalized gradients without dividing again by global ``N1``.
"""

from __future__ import annotations

import contextvars
import inspect
import os
from dataclasses import dataclass
from functools import wraps
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

from areal.utils import logging

logger = logging.getLogger("MTPSoftCE")

_MTP_PASS2_HIDDEN: contextvars.ContextVar[list[torch.Tensor] | None] = (
    contextvars.ContextVar("areal_mtp_pass2_hidden", default=None)
)
_MTP_LAST_DIAG: contextvars.ContextVar[dict[str, float] | None] = (
    contextvars.ContextVar("areal_mtp_last_diag", default=None)
)
_MTP_CHUNKED_BWD_ACTIVE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "areal_mtp_chunked_bwd_active", default=False
)
_MTP_CHUNKED_BWD_QUEUE: contextvars.ContextVar[
    list[tuple[torch.Tensor, torch.Tensor]] | None
] = contextvars.ContextVar("areal_mtp_chunked_bwd_queue", default=None)


def enter_mtp_chunked_bwd() -> contextvars.Token[bool]:
    """Mark that the current forward uses chunked LM-head dual-root P3 backward."""
    return _MTP_CHUNKED_BWD_ACTIVE.set(True)


def exit_mtp_chunked_bwd(token: contextvars.Token[bool]) -> None:
    _MTP_CHUNKED_BWD_ACTIVE.reset(token)


def push_mtp_chunked_bwd(
    mtp_root: torch.Tensor, mtp_grads: torch.Tensor
) -> None:
    q = _MTP_CHUNKED_BWD_QUEUE.get()
    if q is None:
        q = []
        _MTP_CHUNKED_BWD_QUEUE.set(q)
    q.append((mtp_root, mtp_grads))


def pop_mtp_chunked_bwd() -> tuple[torch.Tensor, torch.Tensor] | None:
    q = _MTP_CHUNKED_BWD_QUEUE.get()
    if not q:
        return None
    return q.pop(0)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return float(raw.strip())


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower()


@dataclass(frozen=True)
class MtpSoftceConfig:
    """Runtime configuration parsed from ``AREAL_MTP_*`` and ``T41_*`` env vars."""

    wiring: bool = False
    skip_softce: bool = False
    native: bool = True
    need_graph: bool = True
    drain: bool = False
    weight: float = 0.1
    proj_chunk: int = 512
    col_chunk: int = 16384
    topk: int = 64
    fullvocab_teacher: bool = True
    use_teacher_cache: bool = True
    tvdiag: bool = False
    loss_type: str = "tv"
    pos2: bool = False
    tau: float = 0.0
    global_denom: bool = True
    pos1_strict_mask: bool = True
    temperature: float = 1.0
    mutate_shift: bool = False
    mutate_reverse: bool = False

    @classmethod
    def from_env(cls) -> MtpSoftceConfig:
        loss_type = _env_str("T41_MTP_LOSS_TYPE", "tv")
        if loss_type not in ("tv", "softce", "hardce"):
            raise ValueError(
                f"Unsupported T41_MTP_LOSS_TYPE={loss_type!r}; "
                "expected one of 'tv', 'softce', 'hardce'."
            )
        return cls(
            wiring=_env_bool("AREAL_MTP_WIRING", False),
            skip_softce=_env_bool("AREAL_MTP_SKIP_SOFTCE", False),
            native=_env_bool("AREAL_MTP_SOFTCE_NATIVE", True),
            need_graph=_env_bool("AREAL_MTP_SOFTCE_NEED_GRAPH", True),
            drain=_env_bool("AREAL_MTP_DRAIN", False),
            weight=_env_float("AREAL_MTP_WEIGHT", 0.1),
            proj_chunk=max(1, _env_int("AREAL_MTP_PROJ_CHUNK", 512)),
            col_chunk=max(64, _env_int("AREAL_MTP_COL_CHUNK", 16384)),
            topk=max(1, _env_int("AREAL_MTP_TOPK", 64)),
            fullvocab_teacher=_env_bool("T41_FULLVOCAB_TEACHER", True),
            use_teacher_cache=_env_bool("T41_USE_TEACHER_CACHE", True),
            tvdiag=_env_bool("T41_TVDIAG", False),
            loss_type=loss_type,
            pos2=_env_bool("T41_MTP_POS2", False),
            tau=max(0.0, _env_float("T41_MTP_TAU", 0.0)),
            global_denom=_env_bool("T41_B1_GLOBAL_DENOM", True),
            pos1_strict_mask=_env_bool("T41_MTP_POS1_STRICT_MASK", True),
            temperature=_env_float("T41_MTP_TEMP", 1.0),
            mutate_shift=_env_bool("T41_MUTATE_SHIFT", False),
            mutate_reverse=_env_bool("T41_MUTATE_REVERSE", False),
        )


def is_softce_active(cfg: MtpSoftceConfig | None = None) -> bool:
    """Return True when the native Soft-CE / TV MTP distillation path should run."""
    cfg = cfg or MtpSoftceConfig.from_env()
    return (
        cfg.wiring
        and not cfg.skip_softce
        and cfg.native
        and cfg.loss_type in ("tv", "softce")
    )


def get_last_mtp_diagnostics() -> dict[str, float]:
    """Return a copy of the latest MTP TV/Soft-CE diagnostics collected in this context."""
    diag = _MTP_LAST_DIAG.get()
    return dict(diag) if diag else {}


def _extract_cu_seqlens(packed_seq_params: Any) -> torch.Tensor | None:
    """Read segment boundaries from ``packed_seq_params`` (B2 fail-closed helper).

    Checks ``cu_seqlens_q_padded`` and ``cu_seqlens_q``. When ``packed_seq_params``
    is present, refuses to silently return ``None`` (Pitfall 1 / B2 guard).
    """
    if packed_seq_params is None:
        return None
    cu = getattr(packed_seq_params, "cu_seqlens_q_padded", None)
    if cu is None:
        cu = getattr(packed_seq_params, "cu_seqlens_q", None)
    if cu is None:
        raise RuntimeError(
            "[T41-POS2-SHIFT-GUARD] ids/cus None -- refusing un-shifted pass "
            "(packed_seq_params lacks cu_seqlens_q_padded/cu_seqlens_q)."
        )
    return cu


def shift_input_ids_left_by_one(
    input_ids: torch.Tensor | None,
    packed_seq_params: Any = None,
    *,
    cu_seqlens: torch.Tensor | None = None,
    require_packed_bounds: bool = False,
) -> torch.Tensor:
    """Shift ``input_ids`` left by 1 within each sequence with B2 domain guard.

    Combined with MCore's internal ``roll_tensor(shifts=-1)`` inside
    ``MultiTokenPredictionLayer``, this feeds ``ids[i+2]`` into Pass 2 of the
    chained draft head while clamp-repeating the last token of each segment
    (boundary rows are masked out by ``_ok2`` and ``_no_hole2``).

    B2 fail-closed guards (``[T41-POS2-SHIFT-GUARD]``):
    - Raises if ``input_ids is None``.
    - When packed (or ``require_packed_bounds=True``): raises if ``cu_seqlens``
      is missing, degenerate (``len < 2``), or domain-misaligned
      (``cu_seqlens[-1] != input_ids.shape[-1]``).
    """
    if input_ids is None:
        raise RuntimeError(
            "[T41-POS2-SHIFT-GUARD] ids/cus None -- refusing un-shifted pass"
        )

    use_packed = (
        cu_seqlens is not None
        or packed_seq_params is not None
        or require_packed_bounds
    )
    if use_packed:
        cus = (
            cu_seqlens
            if cu_seqlens is not None
            else _extract_cu_seqlens(packed_seq_params)
        )
        if cus is None:
            raise RuntimeError(
                "[T41-POS2-SHIFT-GUARD] ids/cus None -- refusing un-shifted pass"
            )
        if cus.numel() < 2:
            raise RuntimeError(
                f"[T41-POS2-SHIFT-GUARD] cus_len={cus.numel()} -- degenerate"
            )
        ids_len = int(input_ids.shape[-1])
        cus_last = int(cus[-1].item())
        if ids_len != cus_last:
            raise RuntimeError(
                f"[T41-POS2-SHIFT-GUARD] misaligned: cu_seqlens[-1]={cus_last} "
                f"!= input_ids.shape[-1]={ids_len} -- wrong domain, refusing shift"
            )
        cu_cpu = cus.to(device="cpu", dtype=torch.long).tolist()
        shifted = input_ids.clone()
        for seg_idx in range(len(cu_cpu) - 1):
            a = int(cu_cpu[seg_idx])
            b = int(cu_cpu[seg_idx + 1])
            if b - a > 1:
                shifted[..., a : b - 1] = input_ids[..., a + 1 : b]
                shifted[..., b - 1] = input_ids[..., b - 1]
        return shifted

    # Dense [B, S] or [S] layout (non-packed, only when caller allows dense shift).
    if input_ids.ndim == 0 or input_ids.shape[-1] == 0:
        raise RuntimeError(
            f"[T41-POS2-SHIFT-GUARD] empty input_ids shape={input_ids.shape}"
        )
    shifted = input_ids.clone()
    if input_ids.shape[-1] >= 2:
        shifted[..., :-1] = input_ids[..., 1:]
    shifted[..., -1] = input_ids[..., -1]
    return shifted


def shift_pos2_ids(kw: dict[str, Any]) -> torch.Tensor:
    """Strict B2-guarded packed pos-2 token shift from forward kwargs dict.

    Refuses any un-shifted pass when ``input_ids`` or segment boundaries
    (``cu_seqlens`` / ``cu_seqlens_q`` / ``packed_seq_params.cu_seqlens_q*``)
    are missing, degenerate, or domain-misaligned.
    """
    ids = kw.get("input_ids")
    cus = kw.get("cu_seqlens")
    if cus is None:
        cus = kw.get("cu_seqlens_q")
    psp = kw.get("packed_seq_params")
    return shift_input_ids_left_by_one(
        ids,
        packed_seq_params=psp,
        cu_seqlens=cus,
        require_packed_bounds=True,
    )


def _resolve_mtp_depth_and_offset(
    config: Any, vp_stage: int | None = None
) -> tuple[int, int]:
    """Return ``(n_layers, vp_offset)`` for config-driven multi-depth MTP extraction."""
    n_layers = int(getattr(config, "mtp_num_layers", None) or 1)
    offset = 0
    try:
        from megatron.core.transformer.multi_token_prediction import (
            get_mtp_layer_offset,
        )

        offset = int(get_mtp_layer_offset(config, vp_stage=vp_stage))
    except Exception:
        offset = 0
    return n_layers, offset


def extract_mtp_layer_chunks(
    captured: torch.Tensor,
    *,
    n_layers: int = 1,
    offset: int = 0,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Split concatenated MTP block output into ``(main_hidden, mtp_layer_hiddens)``.

    Uses config-driven ``total_chunks = 1 + offset + n_layers`` instead of
    hardcoding ``chunk(2)``, returning ``(chunks[0], chunks[-n_layers:])``.
    For single-layer MTP with ``offset=0``, ``total_chunks == 2`` (exact parity).
    """
    if n_layers < 1:
        raise ValueError(f"mtp_num_layers must be >= 1, got {n_layers}")
    if offset < 0:
        raise ValueError(f"mtp layer offset must be >= 0, got {offset}")
    total_chunks = 1 + offset + n_layers
    chunks = list(torch.chunk(captured, total_chunks, dim=0))
    if len(chunks) != total_chunks:
        raise RuntimeError(
            f"Expected {total_chunks} MTP chunks (1 + offset={offset} + "
            f"n_layers={n_layers}), got {len(chunks)} from shape {tuple(captured.shape)}."
        )
    return chunks[0], chunks[-n_layers:]


def _build_segment_ids(
    total_tokens: int,
    *,
    mask_shape: tuple[int, ...],
    packed_seq_params: Any = None,
    cu_seqlens: torch.Tensor | None = None,
    device: torch.device,
) -> torch.Tensor:
    """Return a 1-D ``[total_tokens]`` int64 tensor mapping each token to its segment id."""
    cu = cu_seqlens
    if cu is None and packed_seq_params is not None:
        cu = _extract_cu_seqlens(packed_seq_params)
    if cu is not None:
        cu_cpu = cu.to(device="cpu", dtype=torch.long).tolist()
        seg_id = torch.full((total_tokens,), -1, dtype=torch.long, device=device)
        for s in range(len(cu_cpu) - 1):
            start = int(cu_cpu[s])
            end = min(int(cu_cpu[s + 1]), total_tokens)
            if end > start:
                seg_id[start:end] = s
        return seg_id

    if len(mask_shape) == 2:
        # Layout matches flattened [B, S] or [S, B]; caller passes [B, S] mask shape.
        batch_size, seq_len = mask_shape
        return (
            torch.arange(batch_size, dtype=torch.long, device=device)
            .unsqueeze(1)
            .expand(batch_size, seq_len)
            .reshape(-1)
        )
    return torch.zeros(total_tokens, dtype=torch.long, device=device)


@dataclass(frozen=True)
class PosAlignment:
    """Compressed-domain indices and valid masks for Pos 1 and Pos 2 targets."""

    pos: torch.Tensor  # [N] uncompressed token indices where loss_mask > 0
    target1_idx: torch.Tensor  # [N] indices into compressed domain for pos 1 (k+1)
    target2_idx: torch.Tensor  # [N] indices into compressed domain for pos 2 (k+2)
    m1: torch.Tensor  # [N] float32 mask for pos 1
    m2: torch.Tensor  # [N] float32 mask for pos 2 (segment gate * no-hole gate)


def build_pos1_pos2_alignment(
    loss_mask_1d: torch.Tensor,
    seg_id_1d: torch.Tensor,
    *,
    pos1_strict_mask: bool = True,
    depth_shift: int = 1,
) -> PosAlignment:
    """Build compressed-domain target index maps and segment/hole-safe masks.

    In the compressed domain (rows where ``loss_mask_1d > 0``):
    - Depth ``d`` (``depth_shift = d + 1``, default 1) at row ``k`` predicts
      compressed row ``k + depth_shift`` (pos 1 for ``depth_shift=1``).
    - Chained next position predicts compressed row ``k + depth_shift + 1``
      (pos 2 for ``depth_shift=1``), gated by BOTH:
      1. ``_ok2``: ``seg_pad[s2:s2+n] == seg_pad[:n]`` (same sequence segment), and
      2. ``_no_hole2``: ``pos_pad[s2:s2+n] - pos_pad[:n] == s2`` (no mid-sequence
         ``mask == 0`` holes between uncompressed index ``pos[k]`` and ``pos[k+s2]``).
    """
    device = loss_mask_1d.device
    pos = torch.nonzero(loss_mask_1d > 0, as_tuple=False).squeeze(-1).to(torch.long)
    n = int(pos.numel())
    if n == 0:
        empty_i = torch.empty(0, dtype=torch.long, device=device)
        empty_f = torch.empty(0, dtype=torch.float32, device=device)
        return PosAlignment(
            pos=empty_i,
            target1_idx=empty_i,
            target2_idx=empty_i,
            m1=empty_f,
            m2=empty_f,
        )

    seg_c = seg_id_1d.index_select(0, pos)
    if int(seg_c.min().item()) < 0:
        raise RuntimeError(
            f"[T41-POS2-SEG-SENTINEL] negative segment id ({int(seg_c.min().item())}) "
            "detected in compressed response domain."
        )

    s1 = int(depth_shift)
    s2 = s1 + 1
    sentinel_pos = torch.full((s2,), -10 * s2, dtype=torch.long, device=device)
    sentinel_seg = torch.full((s2,), -1, dtype=torch.long, device=device)
    pos_pad = torch.cat([pos, sentinel_pos], dim=0)
    seg_pad = torch.cat([seg_c, sentinel_seg], dim=0)

    ar = torch.arange(n, dtype=torch.long, device=device)
    target1_idx = (ar + s1).clamp_max(n - 1)
    target2_idx = (ar + s2).clamp_max(n - 1)

    # Pos 1 (depth shift s1) valid mask.
    in_bounds1 = (ar + s1) < n
    if pos1_strict_mask:
        ok1 = (seg_pad[s1 : s1 + n] == seg_pad[:n]) & (seg_pad[s1 : s1 + n] >= 0)
        no_hole1 = (pos_pad[s1 : s1 + n] - pos_pad[:n]) == s1
        m1 = (in_bounds1 & ok1 & no_hole1).float()
    else:
        m1 = in_bounds1.float()

    # Pos 2 (chained shift s2) valid mask (Pitfall 2): segment gate * no-hole gate.
    in_bounds2 = (ar + s2) < n
    ok2 = (seg_pad[s2 : s2 + n] == seg_pad[:n]) & (seg_pad[s2 : s2 + n] >= 0)
    no_hole2 = (pos_pad[s2 : s2 + n] - pos_pad[:n]) == s2
    m2 = (in_bounds2 & ok2 & no_hole2).float()

    return PosAlignment(
        pos=pos,
        target1_idx=target1_idx,
        target2_idx=target2_idx,
        m1=m1,
        m2=m2,
    )


def _tp_rank_world(tp_group: dist.ProcessGroup | None) -> tuple[int, int]:
    if tp_group is None or not dist.is_available() or not dist.is_initialized():
        return 0, 1
    world = dist.get_world_size(tp_group)
    if world <= 1:
        return 0, 1
    return dist.get_rank(tp_group), world


def _merge_topk(
    cur_vals: torch.Tensor | None,
    cur_idx: torch.Tensor | None,
    new_vals: torch.Tensor,
    new_idx: torch.Tensor,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cur_vals is None or cur_idx is None:
        if new_vals.size(-1) <= k:
            return new_vals, new_idx
        vals, pos = torch.topk(new_vals, k=k, dim=-1)
        return vals, torch.gather(new_idx, -1, pos)
    cat_vals = torch.cat([cur_vals, new_vals], dim=-1)
    cat_idx = torch.cat([cur_idx, new_idx], dim=-1)
    k_eff = min(k, cat_vals.size(-1))
    vals, pos = torch.topk(cat_vals, k=k_eff, dim=-1)
    return vals, torch.gather(cat_idx, -1, pos)


def _streaming_lse_and_optional_topk(
    hidden: torch.Tensor,
    weight_local: torch.Tensor,
    bias_local: torch.Tensor | None,
    *,
    col_chunk: int,
    temperature: float = 1.0,
    topk: int = 0,
    fullvocab_gather: bool = True,
    tp_group: dist.ProcessGroup | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Compute exact full-vocab FP32 LSE (and optional global top-K) via column tiling.

    Never materializes ``[C, V]`` logits or probabilities.
    ``weight_local`` is ``[V_loc, H]`` (already detached).
    """
    rows = hidden.size(0)
    v_loc = weight_local.size(0)
    device = hidden.device
    tp_rank, tp_world = _tp_rank_world(tp_group)
    vocab_offset = tp_rank * v_loc
    inv_temp = 1.0 / temperature

    m_loc = torch.full((rows,), float("-inf"), dtype=torch.float32, device=device)
    s_loc = torch.zeros((rows,), dtype=torch.float32, device=device)
    top_vals: torch.Tensor | None = None
    top_idx: torch.Tensor | None = None

    for c0 in range(0, v_loc, col_chunk):
        c1 = min(c0 + col_chunk, v_loc)
        w_blk = weight_local[c0:c1]
        b_blk = bias_local[c0:c1] if bias_local is not None else None
        z_blk = F.linear(hidden, w_blk, b_blk).float()
        if temperature != 1.0:
            z_blk.mul_(inv_temp)

        blk_max = z_blk.max(dim=-1).values
        new_m = torch.maximum(m_loc, blk_max)
        s_loc = s_loc * torch.exp(m_loc - new_m) + torch.exp(
            z_blk - new_m.unsqueeze(-1)
        ).sum(dim=-1)
        m_loc = new_m

        if topk > 0:
            k_blk = min(topk, c1 - c0)
            b_vals, b_pos = torch.topk(z_blk, k=k_blk, dim=-1)
            b_global_idx = b_pos.to(torch.long) + (vocab_offset + c0)
            top_vals, top_idx = _merge_topk(top_vals, top_idx, b_vals, b_global_idx, topk)

    # TP reduction for global full-vocab LSE.
    if tp_world > 1:
        m_glob = m_loc.clone()
        dist.all_reduce(m_glob, op=dist.ReduceOp.MAX, group=tp_group)
        s_glob = s_loc * torch.exp(m_loc - m_glob)
        dist.all_reduce(s_glob, op=dist.ReduceOp.SUM, group=tp_group)
        lse = m_glob + torch.log(s_glob.clamp_min(1e-38))
    else:
        lse = m_loc + torch.log(s_loc.clamp_min(1e-38))

    if topk > 0 and tp_world > 1 and fullvocab_gather:
        assert top_vals is not None and top_idx is not None
        vals_list = [torch.empty_like(top_vals) for _ in range(tp_world)]
        idx_list = [torch.empty_like(top_idx) for _ in range(tp_world)]
        dist.all_gather(vals_list, top_vals.contiguous(), group=tp_group)
        dist.all_gather(idx_list, top_idx.contiguous(), group=tp_group)
        all_vals = torch.cat(vals_list, dim=-1)
        all_idx = torch.cat(idx_list, dim=-1)
        k_eff = min(topk, all_vals.size(-1))
        top_vals, best_pos = torch.topk(all_vals, k=k_eff, dim=-1)
        top_idx = torch.gather(all_idx, -1, best_pos)

    return lse, top_vals, top_idx


@torch.no_grad()
def compute_chunk_teacher_distribution(
    teacher_hidden: torch.Tensor,
    weight_local: torch.Tensor,
    bias_local: torch.Tensor | None = None,
    *,
    topk: int = 64,
    col_chunk: int = 16384,
    temperature: float = 1.0,
    global_denom: bool = True,
    fullvocab_teacher: bool = True,
    tp_group: dist.ProcessGroup | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute teacher ``(p_topk, topk_global_idx, lse_global)`` for a row chunk.

    - When ``global_denom=True`` (``T41_B1_GLOBAL_DENOM=1``), ``p_topk`` uses the
      exact full-vocab LSE denominator ``exp(z_k - lse_global)``.
    - When ``global_denom=False``, ``p_topk`` renormalizes via softmax over top-K.
    """
    lse_t, top_vals, top_idx = _streaming_lse_and_optional_topk(
        teacher_hidden.detach(),
        weight_local.detach(),
        bias_local.detach() if bias_local is not None else None,
        col_chunk=col_chunk,
        temperature=temperature,
        topk=topk,
        fullvocab_gather=fullvocab_teacher,
        tp_group=tp_group,
    )
    assert top_vals is not None and top_idx is not None
    if global_denom:
        p_topk = torch.exp(top_vals - lse_t.unsqueeze(-1))
    else:
        p_topk = torch.softmax(top_vals, dim=-1)
    return p_topk, top_idx, lse_t


def compute_chunk_tv_or_softce_grad_h(
    student_hidden: torch.Tensor,
    p_topk: torch.Tensor,
    topk_global_idx: torch.Tensor,
    row_mask: torch.Tensor,
    weight_local: torch.Tensor,
    bias_local: torch.Tensor | None = None,
    *,
    loss_type: str = "tv",
    tau: float = 0.0,
    col_chunk: int = 16384,
    temperature: float = 1.0,
    tp_group: dist.ProcessGroup | None = None,
    tvdiag: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Two-pass streaming analytical gradient ``dL/dh`` for TV or Soft-CE.

    Pass 1 (inside ``no_grad``):
      Streams over column blocks of ``weight_local`` to compute exact full-vocab
      student FP32 LSE ``lse_s`` and gathers student logits ``z_s_topk`` at
      ``topk_global_idx``, yielding ``q_topk``, ``loss_row``, ``scale`` (``S_K``
      for TV, ``P_K`` for Soft-CE), and ``sub`` (``q_hit`` for TV, ``p_topk``
      for Soft-CE).

    Pass 2 (outside/detached matmul):
      Recomputes ``q_j`` per column block, forms ``g_j = q_j * scale - sub_j``
      using local shard indices ``(topk_global_idx - rank * V_loc)`` with
      in-block masks, divides by chunk valid row count ``nv_chunk``, projects
      ``dh = g @ W_local.detach()`` in FP32, and all-reduces SUM across TP.

    Returns ``(loss_row [C] detached fp32, dh [C, H] in student_hidden.dtype, diag)``.
    """
    rows, hidden_dim = student_hidden.shape
    v_loc = weight_local.size(0)
    device = student_hidden.device
    tp_rank, tp_world = _tp_rank_world(tp_group)
    vocab_offset = tp_rank * v_loc
    inv_temp = 1.0 / temperature

    w_det = weight_local.detach()
    b_det = bias_local.detach() if bias_local is not None else None
    s_h = student_hidden.detach()
    local_idx = topk_global_idx - vocab_offset  # [C, K]

    # --- Pass 1: student global LSE + gather z_s at teacher top-K indices ---
    with torch.no_grad():
        m_loc = torch.full((rows,), float("-inf"), dtype=torch.float32, device=device)
        s_loc = torch.zeros((rows,), dtype=torch.float32, device=device)
        z_s_topk_loc = torch.zeros_like(p_topk, dtype=torch.float32)

        for c0 in range(0, v_loc, col_chunk):
            c1 = min(c0 + col_chunk, v_loc)
            z_blk = F.linear(
                s_h, w_det[c0:c1], b_det[c0:c1] if b_det is not None else None
            ).float()
            if temperature != 1.0:
                z_blk.mul_(inv_temp)

            blk_max = z_blk.max(dim=-1).values
            new_m = torch.maximum(m_loc, blk_max)
            s_loc = s_loc * torch.exp(m_loc - new_m) + torch.exp(
                z_blk - new_m.unsqueeze(-1)
            ).sum(dim=-1)
            m_loc = new_m

            in_blk = (local_idx >= c0) & (local_idx < c1)
            if in_blk.any():
                blk_idx = (local_idx - c0).clamp(0, c1 - c0 - 1)
                gathered = torch.gather(z_blk, -1, blk_idx)
                z_s_topk_loc = z_s_topk_loc + gathered * in_blk.float()

        if tp_world > 1:
            m_glob = m_loc.clone()
            dist.all_reduce(m_glob, op=dist.ReduceOp.MAX, group=tp_group)
            s_glob = s_loc * torch.exp(m_loc - m_glob)
            dist.all_reduce(s_glob, op=dist.ReduceOp.SUM, group=tp_group)
            lse_s = m_glob + torch.log(s_glob.clamp_min(1e-38))
            z_s_topk = z_s_topk_loc.clone()
            dist.all_reduce(z_s_topk, op=dist.ReduceOp.SUM, group=tp_group)
        else:
            lse_s = m_loc + torch.log(s_loc.clamp_min(1e-38))
            z_s_topk = z_s_topk_loc

        log_q_topk = z_s_topk - lse_s.unsqueeze(-1)
        q_topk = torch.exp(log_q_topk)

        if loss_type == "tv":
            loss_row = 1.0 - torch.minimum(p_topk, q_topk).sum(dim=-1)
            if tau > 0.0:
                hit = torch.sigmoid((p_topk - q_topk) / tau)
            else:
                hit = (q_topk <= p_topk).float()
            sub = q_topk * hit
            scale = sub.sum(dim=-1)  # S_K
        elif loss_type == "softce":
            loss_row = -(p_topk * log_q_topk).sum(dim=-1)
            sub = p_topk
            scale = p_topk.sum(dim=-1)  # P_K
        else:
            raise ValueError(f"Unsupported loss_type={loss_type!r}")

        diag: dict[str, float] = {}
        if tvdiag:
            p_tail = (1.0 - p_topk.sum(dim=-1)).clamp_min(0.0)
            q_tail = (1.0 - q_topk.sum(dim=-1)).clamp_min(0.0)
            valid = row_mask > 0
            if valid.any():
                diag["tv_ub"] = float(
                    (1.0 - torch.minimum(p_topk, q_topk).sum(dim=-1))[valid]
                    .mean()
                    .item()
                )
                diag["trunc_bound"] = float(
                    torch.minimum(p_tail, q_tail)[valid].mean().item()
                )

    # --- Pass 2: analytical dL/dz -> dL/dh (W_head detached, zero wgrad) ---
    row_mask_f = row_mask.float()
    nv_chunk = row_mask_f.sum().clamp_min(1.0)
    row_factor = (row_mask_f / nv_chunk) * inv_temp

    dh_fp32 = torch.zeros((rows, hidden_dim), dtype=torch.float32, device=device)
    grad_row_sum = (
        torch.zeros((rows,), dtype=torch.float32, device=device) if tvdiag else None
    )

    for c0 in range(0, v_loc, col_chunk):
        c1 = min(c0 + col_chunk, v_loc)
        with torch.no_grad():
            z_blk = F.linear(
                s_h, w_det[c0:c1], b_det[c0:c1] if b_det is not None else None
            ).float()
            if temperature != 1.0:
                z_blk.mul_(inv_temp)
            q_blk = torch.exp(z_blk - lse_s.unsqueeze(-1))

        g_blk = q_blk * scale.unsqueeze(-1)
        in_blk = (local_idx >= c0) & (local_idx < c1)
        if in_blk.any():
            blk_idx = (local_idx - c0).clamp(0, c1 - c0 - 1)
            g_blk.scatter_add_(dim=-1, index=blk_idx, src=-(sub * in_blk.float()))

        if grad_row_sum is not None:
            grad_row_sum.add_(g_blk.sum(dim=-1))

        g_blk.mul_(row_factor.unsqueeze(-1))
        dh_fp32.addmm_(g_blk, w_det[c0:c1].float())

    if tp_world > 1:
        dist.all_reduce(dh_fp32, op=dist.ReduceOp.SUM, group=tp_group)
        if grad_row_sum is not None:
            dist.all_reduce(grad_row_sum, op=dist.ReduceOp.SUM, group=tp_group)

    if grad_row_sum is not None and (row_mask > 0).any():
        diag["max_abs_grad_row_sum"] = float(
            grad_row_sum[row_mask > 0].abs().max().item()
        )

    return loss_row.detach(), dh_fp32.to(dtype=student_hidden.dtype), diag


def _compute_surrogate_loss_on_compressed(
    trunk_c: torch.Tensor,
    h1_c: torch.Tensor,
    h2_c: torch.Tensor | None,
    alignment: PosAlignment,
    weight_local: torch.Tensor,
    bias_local: torch.Tensor | None,
    *,
    cfg: MtpSoftceConfig,
    tp_group: dist.ProcessGroup | None = None,
    loss_scale: torch.Tensor | float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute straight-through surrogate loss over compressed rows in 512-row chunks.

    Crucial invariants (Pitfall 3 & Section 9.7):
    - ``prow1`` / ``prow2`` are computed OUTSIDE ``no_grad`` so ``comb`` carries
      ``grad_fn`` back to ``h1_c`` and ``h2_c``.
    - Each chunk's analytical gradient ``dh`` is divided by its own chunk valid
      count ``nv_chunk``; ``comb`` is summed directly across chunks WITHOUT
      dividing again by global ``N1``.
    - ``real_scalar`` is divided by global ``N1`` and combined via
      ``real_scalar + (comb - comb.detach())`` so forward == ``real_scalar`` and
      backward injects exact analytical ``dh`` (with single BPTT through ``h2 -> h1``).
    """
    n = int(alignment.pos.numel())
    device = h1_c.device
    if n == 0:
        zero = (h1_c.sum() * 0.0).float()
        return zero, {
            "mtp_pos1_loss": 0.0,
            "mtp_pos2_loss": 0.0,
            "mtp_valid_tokens_p1": 0.0,
            "mtp_valid_tokens_p2": 0.0,
        }

    use_pos2 = cfg.pos2 and h2_c is not None
    if use_pos2 and h2_c is not None and (
        h2_c.shape[0] != h1_c.shape[0] or h2_c.shape[0] != trunk_c.shape[0]
    ):
        raise RuntimeError(
            f"[T41-POS2-ALIGN] row count mismatch: trunk={trunk_c.shape[0]}, "
            f"h1={h1_c.shape[0]}, h2={h2_c.shape[0]}"
        )

    # Mutation probes (Section 6 / default off): intentionally corrupt teacher
    # alignment so smoke/acceptance tests can prove monitors catch misalignment.
    eff_trunk_c = trunk_c.flip(0) if cfg.mutate_reverse else trunk_c
    eff_t1_idx = (
        (alignment.target1_idx + 1).clamp_max(n - 1)
        if cfg.mutate_shift
        else alignment.target1_idx
    )
    eff_t2_idx = (
        (alignment.target2_idx + 1).clamp_max(n - 1)
        if cfg.mutate_shift
        else alignment.target2_idx
    )

    teacher_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    chunk_size = cfg.proj_chunk

    def _get_teacher_chunk(target_indices: torch.Tensor, cache_key: int):
        if cfg.use_teacher_cache and cache_key in teacher_cache:
            return teacher_cache[cache_key]
        t_h = eff_trunk_c.index_select(0, target_indices)
        res = compute_chunk_teacher_distribution(
            t_h,
            weight_local,
            bias_local,
            topk=cfg.topk,
            col_chunk=cfg.col_chunk,
            temperature=cfg.temperature,
            global_denom=cfg.global_denom,
            fullvocab_teacher=cfg.fullvocab_teacher,
            tp_group=tp_group,
        )
        if cfg.use_teacher_cache:
            teacher_cache[cache_key] = res
        return res

    prows: list[torch.Tensor] = []
    real_sum = torch.zeros((), dtype=torch.float32, device=device)
    p1_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
    p2_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
    p1_count = torch.zeros((), dtype=torch.float32, device=device)
    p2_count = torch.zeros((), dtype=torch.float32, device=device)
    diag_agg: dict[str, float] = {}

    num_chunks = (n + chunk_size - 1) // chunk_size
    for chunk_idx in range(num_chunks):
        s0 = chunk_idx * chunk_size
        s1 = min(s0 + chunk_size, n)
        is_last = chunk_idx == num_chunks - 1

        m1_chunk = alignment.m1[s0:s1]
        t1_idx = eff_t1_idx[s0:s1]
        h1_chunk = h1_c[s0:s1]

        p_t1, idx_t1, _ = _get_teacher_chunk(t1_idx, cache_key=chunk_idx * 2)
        loss_row1, dh1, d1 = compute_chunk_tv_or_softce_grad_h(
            h1_chunk,
            p_t1,
            idx_t1,
            m1_chunk,
            weight_local,
            bias_local,
            loss_type=cfg.loss_type,
            tau=cfg.tau,
            col_chunk=cfg.col_chunk,
            temperature=cfg.temperature,
            tp_group=tp_group,
            tvdiag=cfg.tvdiag,
        )
        p1_loss_sum.add_((loss_row1 * m1_chunk).sum())
        p1_count.add_(m1_chunk.sum())
        for k_diag, v_diag in d1.items():
            diag_agg[f"pos1_{k_diag}"] = v_diag

        if use_pos2:
            assert h2_c is not None
            m2_chunk = alignment.m2[s0:s1]
            t2_idx = eff_t2_idx[s0:s1]
            h2_chunk = h2_c[s0:s1]

            p_t2, idx_t2, _ = _get_teacher_chunk(t2_idx, cache_key=chunk_idx * 2 + 1)
            loss_row2, dh2, d2 = compute_chunk_tv_or_softce_grad_h(
                h2_chunk,
                p_t2,
                idx_t2,
                m2_chunk,
                weight_local,
                bias_local,
                loss_type=cfg.loss_type,
                tau=cfg.tau,
                col_chunk=cfg.col_chunk,
                temperature=cfg.temperature,
                tp_group=tp_group,
                tvdiag=cfg.tvdiag,
            )
            p2_loss_sum.add_((loss_row2 * m2_chunk).sum())
            p2_count.add_(m2_chunk.sum())
            for k_diag, v_diag in d2.items():
                diag_agg[f"pos2_{k_diag}"] = v_diag

            # Per-token detached acceptance estimates (Section 9.3).
            a1 = (1.0 - loss_row1.detach()).clamp(0.0, 1.0)
            a2 = (1.0 - loss_row2.detach()).clamp(0.0, 1.0)
            w1 = 0.5 * (1.0 + a2 * m2_chunk)
            w2 = 0.5 * a1 * m2_chunk

            # Surrogates MUST stay outside no_grad; h1_chunk and h2_chunk carry grad_fn.
            prow1 = (h1_chunk * (w1.to(h1_chunk.dtype).unsqueeze(-1) * dh1)).sum(dim=-1)
            prow2 = (h2_chunk * (w2.to(h2_chunk.dtype).unsqueeze(-1) * dh2)).sum(dim=-1)
            chunk_proxy = (prow1 + prow2).sum()
            real_sum.add_((w1 * loss_row1 * m1_chunk + w2 * loss_row2 * m2_chunk).sum())
        else:
            prow1 = (h1_chunk * dh1).sum(dim=-1)
            chunk_proxy = prow1.sum()
            real_sum.add_((loss_row1 * m1_chunk).sum())

        if cfg.drain and cfg.need_graph and chunk_proxy.requires_grad:
            scaled_proxy = chunk_proxy * cfg.weight * loss_scale
            torch.autograd.backward(
                scaled_proxy,
                retain_graph=not is_last,
            )
        else:
            prows.append(chunk_proxy)

    n1_denom = p1_count.clamp_min(1.0)
    real_scalar = real_sum / n1_denom

    if cfg.drain or not cfg.need_graph:
        total_loss = real_scalar * cfg.weight * loss_scale
    else:
        comb = torch.stack(prows).sum()
        # Straight-through: forward == real_scalar, backward == d(comb)/d(h1, h2).
        total_loss = (real_scalar + (comb - comb.detach())) * cfg.weight * loss_scale

    diag = {
        "mtp_pos1_loss": float((p1_loss_sum / n1_denom).item()),
        "mtp_pos2_loss": float((p2_loss_sum / p2_count.clamp_min(1.0)).item())
        if use_pos2
        else 0.0,
        "mtp_valid_tokens_p1": float(p1_count.item()),
        "mtp_valid_tokens_p2": float(p2_count.item()) if use_pos2 else 0.0,
        "mtp_real_loss": float(real_scalar.item()),
        **diag_agg,
    }
    return total_loss, diag


_SP_LOGGED = False


def _gather_sp_hidden_if_needed(
    hidden: torch.Tensor,
    mask: torch.Tensor,
    *,
    tp_group: dist.ProcessGroup | None,
    detach: bool = False,
) -> torch.Tensor:
    """Gather sequence-parallel sharded MTP hidden states ``[S/TP, B, H] -> [S, B, H]``.

    Megatron automatically enables sequence parallelism when ``TP > 1``, so
    ``main_hidden``, ``h1``, and ``h2`` enter ``process_mtp_loss`` with leading
    length ``S / TP`` while ``loss_mask`` has full length ``S``.

    Important gradient semantics for student tensors (``detach=False``):
    ``compute_chunk_tv_or_softce_grad_h`` already all-reduces ``dL/dh`` across
    TP vocab shards so every TP rank receives the identical full ``dh``. We
    therefore pass ``tensor_parallel_output_grad=False`` to
    ``gather_from_sequence_parallel_region`` so backward performs a pure
    ``split_along_first_dim`` (exact 1x gradient per rank, no TP-world-size
    double-counting).
    """
    global _SP_LOGGED
    hidden_tokens = hidden.numel() // hidden.shape[-1]
    mask_tokens = mask.numel()
    if hidden_tokens == mask_tokens:
        return hidden

    _, tp_world = _tp_rank_world(tp_group)
    if tp_world <= 1 or hidden_tokens * tp_world != mask_tokens:
        return hidden

    if not _SP_LOGGED:
        logger.info(
            "[T41-SP-SLICE] match=gathered sp_tokens=%d full_tokens=%d tp=%d",
            hidden_tokens,
            mask_tokens,
            tp_world,
        )
        _SP_LOGGED = True

    if detach:
        src = hidden.detach().contiguous()
        gathered_list = [torch.empty_like(src) for _ in range(tp_world)]
        dist.all_gather(gathered_list, src, group=tp_group)
        return torch.cat(gathered_list, dim=0)

    from megatron.core import tensor_parallel

    src = hidden.contiguous()
    try:
        return tensor_parallel.gather_from_sequence_parallel_region(
            src, tensor_parallel_output_grad=False, group=tp_group
        )
    except TypeError:
        return tensor_parallel.gather_from_sequence_parallel_region(
            src, tensor_parallel_output_grad=False
        )


def _align_hidden_and_mask(
    hidden: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Flatten ``hidden`` and ``mask`` into matching ``[T, H]`` and ``[T]`` views.

    Handles both SBHD ``[S, B, H]`` (with ``mask`` of ``[B, S]``) and THD / packed
    ``[S, 1, H]`` (with ``mask`` of ``[1, S]`` or ``[S]``).
    """
    if hidden.ndim == 3:
        s_dim, b_dim, h_dim = hidden.shape
        if mask.ndim == 2 and mask.shape == (b_dim, s_dim):
            # Transpose hidden from [S, B, H] to [B, S, H] to match [B, S] mask.
            h_aligned = hidden.transpose(0, 1).contiguous().reshape(b_dim * s_dim, h_dim)
            return h_aligned, mask.reshape(-1), (b_dim, s_dim)
        if mask.ndim == 2 and mask.shape == (s_dim, b_dim):
            return hidden.reshape(s_dim * b_dim, h_dim), mask.reshape(-1), (s_dim, b_dim)
        if mask.numel() == s_dim * b_dim:
            return hidden.reshape(s_dim * b_dim, h_dim), mask.reshape(-1), (b_dim, s_dim)
    elif hidden.ndim == 2:
        t_dim, h_dim = hidden.shape
        if mask.numel() == t_dim:
            return hidden, mask.reshape(-1), tuple(mask.shape)
    raise ValueError(
        f"Cannot align MTP hidden shape {tuple(hidden.shape)} with mask shape {tuple(mask.shape)}."
    )


def compute_mtp_softce_or_tv_loss(
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    loss_mask: torch.Tensor | None,
    output_layer: Any,
    output_weight: torch.Tensor | None,
    runtime_gather_output: bool | None,
    is_training: bool,
    compute_language_model_loss: Any,
    config: Any,
    cp_group: dist.ProcessGroup | None = None,
    packed_seq_params: Any = None,
    scale_logits_fn: Any = None,
) -> torch.Tensor:
    """Drop-in replacement for ``_mtp_loss`` running streaming-LSE TV / Soft-CE."""
    del labels, loss_mask, runtime_gather_output, compute_language_model_loss, scale_logits_fn
    from megatron.core import parallel_state as mpu
    from megatron.core.transformer.multi_token_prediction import MTPLossAutoScaler

    from areal.engine.megatron_utils.mtp import (
        _MTP_BATCH,
        _MTP_TRAIN_LOSS_MASK,
        _detach_mtp_output_weight,
    )

    cfg = MtpSoftceConfig.from_env()
    n_layers, vp_offset = _resolve_mtp_depth_and_offset(config)
    main_hidden, mtp_h1_list = extract_mtp_layer_chunks(
        hidden_states, n_layers=n_layers, offset=vp_offset
    )
    mtp_h2_list = _MTP_PASS2_HIDDEN.get() if cfg.pos2 else None

    mask = _MTP_TRAIN_LOSS_MASK.get()
    if mask is None:
        raise ValueError("MTP Soft-CE/TV training requires a loss mask in _MTP_TRAIN_LOSS_MASK.")
    batch = _MTP_BATCH.get()
    if batch is None:
        raise ValueError("MTP Soft-CE/TV training requires _MTP_BATCH normalization metadata.")

    tp_group = getattr(output_layer, "tp_group", None)
    if tp_group is None and mpu.model_parallel_is_initialized():
        tp_group = mpu.get_tensor_model_parallel_group()

    # Gather sequence-parallel sharded hidden states [S/TP, B, H] -> [S, B, H]
    # for loss alignment while keeping original SP-sharded `main_hidden` intact
    # as the return value for downstream `GPTModel.forward -> output_layer`.
    main_hidden_full = _gather_sp_hidden_if_needed(
        main_hidden, mask, tp_group=tp_group, detach=True
    )
    main_flat, mask_1d, mask_shape = _align_hidden_and_mask(main_hidden_full, mask)
    seg_id = _build_segment_ids(
        mask_1d.numel(),
        mask_shape=mask_shape,
        packed_seq_params=packed_seq_params,
        device=mask_1d.device,
    )

    weight_det = _detach_mtp_output_weight(output_layer, output_weight)
    bias = getattr(output_layer, "bias", None)
    if getattr(output_layer, "skip_bias_add", False):
        bias = None
    bias_det = bias.detach() if bias is not None else None

    # Keep consistent global batch scaling with Megatron's microbatch / DDP schedule.
    mtp_weight = cfg.weight if "AREAL_MTP_WEIGHT" in os.environ else float(
        getattr(config, "mtp_loss_scaling_factor", cfg.weight)
    )
    effective_cfg = MtpSoftceConfig(
        **{**cfg.__dict__, "weight": mtp_weight / max(n_layers, 1)},
    )

    depth_losses: list[torch.Tensor] = []
    agg_diag: dict[str, float] = {}
    for depth_idx, mtp_h1 in enumerate(mtp_h1_list):
        alignment = build_pos1_pos2_alignment(
            mask_1d,
            seg_id,
            pos1_strict_mask=cfg.pos1_strict_mask,
            depth_shift=depth_idx + 1,
        )
        mtp_h1_full = _gather_sp_hidden_if_needed(
            mtp_h1, mask, tp_group=tp_group, detach=False
        )
        h1_flat, _, _ = _align_hidden_and_mask(mtp_h1_full, mask)
        h2_flat: torch.Tensor | None = None
        if mtp_h2_list is not None and depth_idx < len(mtp_h2_list):
            mtp_h2_full = _gather_sp_hidden_if_needed(
                mtp_h2_list[depth_idx], mask, tp_group=tp_group, detach=False
            )
            h2_flat, _, _ = _align_hidden_and_mask(mtp_h2_full, mask)

        trunk_c = main_flat.detach().index_select(0, alignment.pos)
        h1_c = h1_flat.index_select(0, alignment.pos)
        h2_c = h2_flat.index_select(0, alignment.pos) if h2_flat is not None else None

        # Do NOT multiply by batch["scale"] (= dp_cp_size * num_mb / mtp_tokens):
        # batch["scale"] is for Megatron's un-normalized sum hard-CE loss, while
        # compute_chunk_tv_or_softce_grad_h already normalizes each chunk by
        # nv_chunk. Multiplying by batch["scale"] double-divides by mtp_tokens
        # (~1.3e4x under-scaling, Pitfall 3).
        d_loss, d_diag = _compute_surrogate_loss_on_compressed(
            trunk_c,
            h1_c,
            h2_c,
            alignment,
            weight_det,
            bias_det,
            cfg=effective_cfg,
            tp_group=tp_group,
            loss_scale=1.0,
        )
        depth_losses.append(d_loss)
        if depth_idx == 0:
            agg_diag.update(d_diag)
        else:
            for k_d, v_d in d_diag.items():
                agg_diag[f"d{depth_idx + 1}_{k_d}"] = v_d

    loss_scalar = torch.stack(depth_losses).sum()

    _MTP_LAST_DIAG.set(agg_diag)
    if is_training:
        p1_toks = max(agg_diag.get("mtp_valid_tokens_p1", 0.0), 0.0)
        batch["metrics"].add_(
            torch.tensor(
                [agg_diag.get("mtp_real_loss", 0.0) * p1_toks, p1_toks],
                dtype=torch.float32,
                device=batch["metrics"].device,
            )
        )
        batch.setdefault("softce_diag", {})
        batch["softce_diag"].update(agg_diag)

    if cfg.drain:
        return main_hidden
    if _MTP_CHUNKED_BWD_ACTIVE.get():
        # Stash MTP root for chunked LM-head P3 dual-root backward
        # (torch.autograd.backward([hidden_unpad, mtp_root], [hidden_grad, mtp_grads])).
        push_mtp_chunked_bwd(loss_scalar, torch.ones_like(loss_scalar))
        return main_hidden
    return MTPLossAutoScaler.apply(main_hidden, loss_scalar)


def _patch_mtp_block_for_two_step_chain() -> None:
    """Wrap MCore ``MultiTokenPredictionBlock.forward`` for two-step chained replay.

    When ``T41_MTP_POS2=1`` and MTP training is active:
    1. Executes the original Pass 1 MTP block (producing ``[main_hidden, h1]``).
    2. Extracts non-detached ``h1`` (post-norm output of Pass 1).
    3. Left-shifts ``input_ids`` by 1 within each segment (fail-closed on
       ``packed_seq_params.cu_seqlens_q``) and replays the shared MTP layer a
       second time with ``hidden_states=h1`` (with ``_MTP_IN_CHAIN_PASS2=True``
       so ``get_embeddings`` does NOT detach ``h1``!).
    4. Stores ``h2`` in ``_MTP_PASS2_HIDDEN`` for ``compute_mtp_softce_or_tv_loss``.
    """
    from megatron.core.transformer.multi_token_prediction import (
        MultiTokenPredictionBlock,
    )

    from areal.engine.megatron_utils.mtp import (
        _MTP_IN_CHAIN_PASS2,
        _MTP_TRAIN_LABELS,
    )

    if getattr(MultiTokenPredictionBlock, "_areal_softce_chain_patched", False):
        return

    orig_forward = MultiTokenPredictionBlock.forward

    @wraps(orig_forward)
    def _chained_block_forward(self, *args, **kwargs):
        _MTP_PASS2_HIDDEN.set(None)
        out = orig_forward(self, *args, **kwargs)
        cfg = MtpSoftceConfig.from_env()
        if not (is_softce_active(cfg) and cfg.pos2 and _MTP_TRAIN_LABELS.get() is not None):
            return out

        # Config-driven multi-depth extraction (total_chunks = 1 + offset + n_layers).
        n_layers, vp_offset = _resolve_mtp_depth_and_offset(
            getattr(self, "config", None), getattr(self, "vp_stage", None)
        )
        _, h1_list = extract_mtp_layer_chunks(
            out, n_layers=n_layers, offset=vp_offset
        )

        # Build Pass 2 inputs via signature binding so positional/keyword order
        # stays safe across Megatron-Core versions. Reuse position_ids,
        # rotary_pos_emb, packed_seq_params, attention_mask; override only
        # hidden_states=h1 (non-detached!) and B2-guarded shifted input_ids.
        sig = inspect.signature(orig_forward)
        bound = sig.bind(self, *args, **kwargs)
        packed_seq_params = bound.arguments.get("packed_seq_params", None)
        cu_seqlens = bound.arguments.get("cu_seqlens", None) or bound.arguments.get(
            "cu_seqlens_q", None
        )

        raw_ids = bound.arguments.get("input_ids", None)
        if not isinstance(raw_ids, torch.Tensor):
            raise RuntimeError(
                "[T41-POS2-SHIFT-GUARD] ids/cus None -- refusing un-shifted pass"
            )
        bound.arguments["input_ids"] = shift_input_ids_left_by_one(
            raw_ids,
            packed_seq_params=packed_seq_params,
            cu_seqlens=cu_seqlens,
            require_packed_bounds=(packed_seq_params is not None or cu_seqlens is not None),
        )
        if "hidden_states" not in bound.arguments:
            raise RuntimeError(
                "Two-step chained MTP Pass 2 could not locate hidden_states in "
                "MultiTokenPredictionBlock.forward arguments."
            )

        h2_list: list[torch.Tensor] = []
        token = _MTP_IN_CHAIN_PASS2.set(True)
        try:
            for d_idx, h1_d in enumerate(h1_list):
                bound.arguments["hidden_states"] = h1_d
                out2 = orig_forward(*bound.args, **bound.kwargs)
                _, out2_layers = extract_mtp_layer_chunks(
                    out2, n_layers=n_layers, offset=vp_offset
                )
                h2_list.append(out2_layers[d_idx])
        finally:
            _MTP_IN_CHAIN_PASS2.reset(token)

        _MTP_PASS2_HIDDEN.set(h2_list)
        return out

    MultiTokenPredictionBlock.forward = _chained_block_forward
    MultiTokenPredictionBlock._areal_softce_chain_patched = True


def install_asserts(engine: Any) -> None:
    """Hard fail-closed environment/config preconditions for Soft-CE / TV MTP.

    Verifies:
    - CP == 1 (reads ``mpu._CONTEXT_PARALLEL_GROUP`` to avoid TP fallback misreads)
    - PP == 1
    - ``fused_linear_cross_entropy`` disabled
    - ``hidden_dropout == 0`` and ``attention_dropout == 0``
    - When ``AREAL_MTP_SOFTCE_NATIVE=1``: positive ``AREAL_MTP_WEIGHT`` and
      explicitly zeroes ``mtp_loss_scaling_factor`` on every model chunk so
      native hard-CE MTP cannot stack silently.
    """
    cfg = MtpSoftceConfig.from_env()
    if not is_softce_active(cfg):
        return

    try:
        from megatron.core import parallel_state as mpu

        cp_group = getattr(mpu, "_CONTEXT_PARALLEL_GROUP", None)
        cp_world = cp_group.size() if cp_group is not None else 1
        pp_world = (
            mpu.get_pipeline_model_parallel_world_size()
            if mpu.model_parallel_is_initialized()
            else 1
        )
    except ImportError:
        cp_world = 1
        pp_world = 1

    if cp_world != 1:
        raise RuntimeError(
            f"[T41-SOFTCE-ASSERT] soft-CE/TV MTP does not support CP>1 (got cp_world={cp_world}): "
            "teacher/label roll is CP-unaware."
        )
    if pp_world != 1:
        raise RuntimeError(
            f"[T41-SOFTCE-ASSERT] soft-CE/TV MTP does not support PP>1 (got pp_world={pp_world}): "
            "MTP lives on last stage while re-embed ids layout is stage-0 local."
        )

    mcore_cfg = getattr(engine, "mcore_config", None)
    if mcore_cfg is not None and getattr(mcore_cfg, "fused_linear_cross_entropy", False):
        raise RuntimeError(
            "[T41-SOFTCE-ASSERT] fused_linear_cross_entropy=True is incompatible with "
            "Soft-CE/TV MTP distillation."
        )

    models = getattr(engine, "model", None) or []
    model_chunks = list(models)
    for chunk in model_chunks:
        inner = getattr(chunk, "module", chunk)
        lm = getattr(inner, "language_model", inner)
        tcfg = getattr(lm, "config", None) or getattr(inner, "config", None)
        if tcfg is not None:
            h_drop = getattr(tcfg, "hidden_dropout", 0.0) or 0.0
            a_drop = getattr(tcfg, "attention_dropout", 0.0) or 0.0
            if h_drop != 0.0 or a_drop != 0.0:
                raise RuntimeError(
                    f"[T41-SOFTCE-ASSERT] MTP replay requires dropout=0, got "
                    f"hidden_dropout={h_drop}, attention_dropout={a_drop}."
                )

    if cfg.native:
        if cfg.weight <= 0.0:
            raise RuntimeError(
                f"[T41-SOFTCE-ASSERT] AREAL_MTP_WEIGHT must be > 0, got {cfg.weight}."
            )
        zeroed_chunks = 0
        for chunk in model_chunks:
            inner = getattr(chunk, "module", chunk)
            lm = getattr(inner, "language_model", inner)
            tcfg = getattr(lm, "config", None) or getattr(inner, "config", None)
            if tcfg is not None and hasattr(tcfg, "mtp_loss_scaling_factor"):
                tcfg.mtp_loss_scaling_factor = 0.0
                if tcfg.mtp_loss_scaling_factor != 0.0:
                    raise RuntimeError(
                        "[T41-SOFTCE-ASSERT] Failed to zero mtp_loss_scaling_factor."
                    )
                zeroed_chunks += 1
        logger.info(
            "[T41-SOFTCE-INSTALL] native_hard_scale=0 chunks=%d", zeroed_chunks
        )


def install_lazy_asserts(engine: Any) -> bool:
    """Attach ``install_asserts`` to run once on the first ``engine.train_batch``."""
    cfg = MtpSoftceConfig.from_env()
    if not is_softce_active(cfg):
        return False
    if getattr(engine, "_areal_softce_lazy_asserts_installed", False):
        return True

    orig_train_batch = engine.train_batch
    done = {"ran": False}

    @wraps(orig_train_batch)
    def _guarded_train_batch(*args, **kwargs):
        if not done["ran"]:
            install_asserts(engine)
            done["ran"] = True
            logger.info("hard asserts passed (first train_batch)")
        return orig_train_batch(*args, **kwargs)

    engine.train_batch = _guarded_train_batch
    engine._areal_softce_lazy_asserts_installed = True
    return True


def install_softce_mtp_wiring(models: list[Any] | None = None) -> bool:
    """Install Soft-CE / TV + two-step chained MTP patches when ``AREAL_MTP_WIRING=1``."""
    del models
    cfg = MtpSoftceConfig.from_env()
    if not is_softce_active(cfg):
        return False
    _patch_mtp_block_for_two_step_chain()
    logger.info(
        "Installed MTP Soft-CE/TV wiring: loss_type=%s, pos2=%s, tau=%s, "
        "proj_chunk=%d, col_chunk=%d, topk=%d, global_denom=%s, fullvocab=%s, "
        "drain=%s, weight=%s, mutate_shift=%s, mutate_reverse=%s",
        cfg.loss_type,
        cfg.pos2,
        cfg.tau,
        cfg.proj_chunk,
        cfg.col_chunk,
        cfg.topk,
        cfg.global_denom,
        cfg.fullvocab_teacher,
        cfg.drain,
        cfg.weight,
        cfg.mutate_shift,
        cfg.mutate_reverse,
    )
    return True
