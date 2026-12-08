# SPDX-License-Identifier: Apache-2.0

"""Soft-CE / TV distillation and two-step chained MTP training patches."""

from areal.engine.megatron_utils.softce.engine_patch import (
    MtpSoftceConfig,
    build_pos1_pos2_alignment,
    compute_chunk_teacher_distribution,
    compute_chunk_tv_or_softce_grad_h,
    compute_mtp_softce_or_tv_loss,
    enter_mtp_chunked_bwd,
    exit_mtp_chunked_bwd,
    extract_mtp_layer_chunks,
    get_last_mtp_diagnostics,
    install_asserts,
    install_lazy_asserts,
    install_softce_mtp_wiring,
    is_softce_active,
    pop_mtp_chunked_bwd,
    push_mtp_chunked_bwd,
    shift_input_ids_left_by_one,
    shift_pos2_ids,
)

__all__ = [
    "MtpSoftceConfig",
    "build_pos1_pos2_alignment",
    "compute_chunk_teacher_distribution",
    "compute_chunk_tv_or_softce_grad_h",
    "compute_mtp_softce_or_tv_loss",
    "enter_mtp_chunked_bwd",
    "exit_mtp_chunked_bwd",
    "extract_mtp_layer_chunks",
    "get_last_mtp_diagnostics",
    "install_asserts",
    "install_lazy_asserts",
    "install_softce_mtp_wiring",
    "is_softce_active",
    "pop_mtp_chunked_bwd",
    "push_mtp_chunked_bwd",
    "shift_input_ids_left_by_one",
    "shift_pos2_ids",
]
