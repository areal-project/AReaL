# SPDX-License-Identifier: Apache-2.0

"""Distributed torchrun tests for Archon Async Tensor Parallelism.

Run manually:
    torchrun --nproc_per_node=2 tests/experimental/archon/torchrun/run_async_tp.py --mode=dense_2gpu
    torchrun --nproc_per_node=4 tests/experimental/archon/torchrun/run_async_tp.py --mode=moe_and_pp_4gpu
"""

from __future__ import annotations

import argparse

import torch
import torch._inductor.fx_passes.micro_pipeline_tp as mptp
import torch.distributed as dist

from areal.api.cli_args import ArchonEngineConfig
from areal.experimental.models.archon.activation_checkpoint import (
    ActivationCheckpointConfig,
)
from areal.experimental.models.archon.async_tp import disable_async_tp
from areal.experimental.models.archon.moe.args import MoEArgs
from areal.experimental.models.archon.parallel_dims import ArchonParallelDims
from areal.experimental.models.archon.pipeline_parallel import (
    build_pipeline_schedule,
    pipeline_llm,
)
from areal.experimental.models.archon.qwen2.infra.parallelize import parallelize_qwen2
from areal.experimental.models.archon.qwen2.model.args import Qwen2ModelArgs
from areal.experimental.models.archon.qwen2.model.model import Qwen2Model
from areal.experimental.models.archon.qwen3.infra.parallelize import parallelize_qwen3
from areal.experimental.models.archon.qwen3.model.args import Qwen3ModelArgs
from areal.experimental.models.archon.qwen3.model.model import Qwen3Model


def _setup_dist() -> tuple[int, int, torch.device]:
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(rank)
    return rank, world_size, torch.device(f"cuda:{rank}")


def _collect_local_grads(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    grads: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if p.grad is not None:
            g = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
            grads[name] = g.detach().float().clone()
    return grads


def _run_model_parity(
    model_kind: str,
    tp_size: int,
    ep_size: int,
    ac_mode: str,
    seq_lens: tuple[int, ...] = (512,),
) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"cuda:{rank}")

    results = {}
    for enable_async_tp in (False, True):
        torch.manual_seed(1234)
        torch._dynamo.reset()
        disable_async_tp()

        fusions = {"ag_mm": 0, "mm_rs": 0}
        orig_ag = mptp._insert_fused_all_gather_matmul
        orig_rs = mptp._insert_fused_matmul_reduce_scatter

        def _wrap_ag(*args, **kwargs):
            fusions["ag_mm"] += 1
            return orig_ag(*args, **kwargs)

        def _wrap_rs(*args, **kwargs):
            fusions["mm_rs"] += 1
            return orig_rs(*args, **kwargs)

        mptp._insert_fused_all_gather_matmul = _wrap_ag
        mptp._insert_fused_matmul_reduce_scatter = _wrap_rs

        try:
            pdims = ArchonParallelDims(
                dp_shard=-1,
                tp=tp_size,
                cp=1,
                pp=1,
                ep=ep_size,
                etp=1,
                world_size=world_size,
                device_type="cuda",
            )
            ac_cfg = (
                ActivationCheckpointConfig(mode=ac_mode) if ac_mode != "none" else None
            )

            if model_kind == "qwen2":
                args = Qwen2ModelArgs(
                    dim=512,
                    n_layers=2,
                    n_heads=8,
                    n_kv_heads=4,
                    hidden_dim=1024,
                    vocab_size=1024,
                    max_seq_len=2048,
                    head_dim=64,
                    attn_type="varlen",
                )
                model = Qwen2Model(args).to(device=device, dtype=torch.bfloat16)
                with torch.no_grad():
                    model.init_weights()
                parallelize_qwen2(
                    model,
                    pdims,
                    ac_config=ac_cfg,
                    enable_compile=True,
                    enable_async_tp=enable_async_tp,
                )
            elif model_kind == "qwen3_dense":
                args = Qwen3ModelArgs(
                    dim=512,
                    n_layers=2,
                    n_heads=8,
                    n_kv_heads=4,
                    hidden_dim=1024,
                    vocab_size=1024,
                    max_seq_len=2048,
                    head_dim=64,
                    attn_type="varlen",
                )
                model = Qwen3Model(args).to(device=device, dtype=torch.bfloat16)
                with torch.no_grad():
                    model.init_weights()
                parallelize_qwen3(
                    model,
                    pdims,
                    ac_config=ac_cfg,
                    enable_compile=True,
                    enable_async_tp=enable_async_tp,
                )
            elif model_kind == "qwen3_moe":
                args = Qwen3ModelArgs(
                    dim=512,
                    n_layers=2,
                    n_heads=8,
                    n_kv_heads=4,
                    hidden_dim=1024,
                    vocab_size=1024,
                    max_seq_len=2048,
                    head_dim=64,
                    attn_type="varlen",
                    moe_enabled=True,
                    moe_inter_dim=256,
                    moe_args=MoEArgs(
                        num_experts=8,
                        top_k=2,
                        score_func="softmax",
                        route_norm=True,
                    ),
                )
                model = Qwen3Model(args).to(device=device, dtype=torch.bfloat16)
                with torch.no_grad():
                    model.init_weights()
                model.init_buffers(device)
                parallelize_qwen3(
                    model,
                    pdims,
                    ac_config=ac_cfg,
                    enable_compile=True,
                    enable_async_tp=enable_async_tp,
                )
            else:
                raise ValueError(f"Unknown model_kind: {model_kind}")

            losses = []
            for idx, seq_len in enumerate(seq_lens):
                torch.manual_seed(100 + idx)
                tokens = torch.randint(0, 1024, (1, seq_len), device=device)
                positions = torch.arange(seq_len, device=device).unsqueeze(0)
                cu = torch.tensor(
                    [0, seq_len // 2, seq_len], dtype=torch.int32, device=device
                )
                model.zero_grad(set_to_none=True)
                out = model(tokens, positions, cu_seqlens=cu, max_seqlen=seq_len // 2)
                loss = out.float().pow(2).mean()
                loss.backward()
                losses.append(loss.detach().clone())

            torch.cuda.synchronize()
            dist.barrier()
            results[enable_async_tp] = (
                losses,
                _collect_local_grads(model),
                dict(fusions),
            )
        finally:
            mptp._insert_fused_all_gather_matmul = orig_ag
            mptp._insert_fused_matmul_reduce_scatter = orig_rs
            disable_async_tp()

    losses_sync, grads_sync, fusions_sync = results[False]
    losses_async, grads_async, fusions_async = results[True]

    assert fusions_sync == {"ag_mm": 0, "mm_rs": 0}, (
        f"Sync TP unexpectedly triggered fusions: {fusions_sync}"
    )
    assert fusions_async["ag_mm"] > 0, (
        f"Async TP did not trigger any fused_all_gather_matmul for {model_kind} "
        f"(ac={ac_mode}, ep={ep_size}): {fusions_async}"
    )
    assert fusions_async["mm_rs"] > 0, (
        f"Async TP did not trigger any fused_matmul_reduce_scatter for {model_kind} "
        f"(ac={ac_mode}, ep={ep_size}): {fusions_async}"
    )

    for i, (ls, la) in enumerate(zip(losses_sync, losses_async)):
        torch.testing.assert_close(la, ls, rtol=2e-2, atol=2e-3)

    assert set(grads_sync.keys()) == set(grads_async.keys())
    for name in grads_sync:
        torch.testing.assert_close(
            grads_async[name],
            grads_sync[name],
            rtol=5e-2,
            atol=5e-3,
            msg=lambda m,
            n=name: f"Gradient mismatch on {n} for {model_kind} (ac={ac_mode}):\n{m}",
        )

    if rank == 0:
        print(
            f"[PASS] {model_kind} tp={tp_size} ep={ep_size} ac={ac_mode} "
            f"seq_lens={seq_lens} fusions={fusions_async}"
        )


def _run_pp_tp_parity() -> None:
    """Verify PP=2 + TP=2 with 1F1B schedule matches Sync TP numerically."""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    assert world_size == 4
    device = torch.device(f"cuda:{rank}")

    results = {}
    for enable_async_tp in (False, True):
        torch.manual_seed(777)
        torch._dynamo.reset()
        disable_async_tp()

        fusions = {"ag_mm": 0, "mm_rs": 0}
        orig_ag = mptp._insert_fused_all_gather_matmul
        orig_rs = mptp._insert_fused_matmul_reduce_scatter
        mptp._insert_fused_all_gather_matmul = lambda *a, **kw: (
            fusions.__setitem__("ag_mm", fusions["ag_mm"] + 1),
            orig_ag(*a, **kw),
        )[1]
        mptp._insert_fused_matmul_reduce_scatter = lambda *a, **kw: (
            fusions.__setitem__("mm_rs", fusions["mm_rs"] + 1),
            orig_rs(*a, **kw),
        )[1]

        try:
            pdims = ArchonParallelDims(
                dp_shard=-1,
                tp=2,
                cp=1,
                pp=2,
                ep=1,
                etp=1,
                world_size=world_size,
                device_type="cuda",
            )
            args = Qwen3ModelArgs(
                dim=512,
                n_layers=4,
                n_heads=8,
                n_kv_heads=4,
                hidden_dim=1024,
                vocab_size=1024,
                max_seq_len=2048,
                head_dim=64,
                attn_type="varlen",
                enable_weight_tying=False,
            )
            with torch.device("meta"):
                model = Qwen3Model(args).to(dtype=torch.bfloat16)
            archon_cfg = ArchonEngineConfig(
                enable_compile=True,
                enable_async_tp=enable_async_tp,
                pp_schedule="1F1B",
                pp_first_stage_less_layers=0,
                pp_last_stage_less_layers=0,
            )
            pp_stages, model_parts, has_first, has_last = pipeline_llm(
                model=model,
                device=device,
                parallel_dims=pdims,
                archon_config=archon_cfg,
                parallelize_fn=parallelize_qwen3,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                loss_parallel=True,
                enable_compile=True,
                enable_async_tp=enable_async_tp,
            )
            torch.manual_seed(777 + pdims.get_mesh("pp").get_local_rank())
            for part in model_parts:
                part.to_empty(device=device)
                with torch.no_grad():
                    part.init_weights()
                part.init_buffers(buffer_device=device)

            def loss_fn(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                return output.float().pow(2).mean()

            schedule = build_pipeline_schedule(
                stages=pp_stages,
                pp_schedule="1F1B",
                n_microbatches=2,
                pp_degree=2,
                loss_fn=loss_fn,
            )

            torch.manual_seed(2026)
            seq_len = 512
            tokens = torch.randint(0, 1024, (2, seq_len), device=device)
            positions = (
                torch.arange(seq_len, device=device)
                .unsqueeze(0)
                .expand(2, seq_len)
                .contiguous()
            )
            cu = torch.tensor(
                [[0, 256, 512], [0, 256, 512]], dtype=torch.int32, device=device
            )
            max_seqlen = torch.tensor([256, 256], dtype=torch.int32, device=device)
            target = torch.zeros((2, 1), device=device) if has_last else None

            for part in model_parts:
                part.zero_grad(set_to_none=True)

            losses_recorded: list[torch.Tensor] = []
            args_step = (tokens,) if has_first else ()
            schedule.step(
                *args_step,
                target=target,
                losses=losses_recorded,
                positions=positions,
                cu_seqlens=cu,
                max_seqlen=max_seqlen,
            )

            torch.cuda.synchronize()
            dist.barrier()
            all_grads = {}
            for idx, part in enumerate(model_parts):
                for k, v in _collect_local_grads(part).items():
                    all_grads[f"part{idx}.{k}"] = v
            results[enable_async_tp] = (losses_recorded, all_grads, dict(fusions))
        finally:
            mptp._insert_fused_all_gather_matmul = orig_ag
            mptp._insert_fused_matmul_reduce_scatter = orig_rs
            disable_async_tp()

    losses_sync, grads_sync, fusions_sync = results[False]
    losses_async, grads_async, fusions_async = results[True]

    assert fusions_sync == {"ag_mm": 0, "mm_rs": 0}
    assert fusions_async["ag_mm"] > 0 and fusions_async["mm_rs"] > 0, (
        f"PP+TP Async TP did not fuse on rank {rank}: {fusions_async}"
    )
    assert len(losses_sync) == len(losses_async)
    if has_last:
        assert len(losses_sync) == 2, (
            f"Expected 2 microbatch losses, got {len(losses_sync)}"
        )
    for ls, la in zip(losses_sync, losses_async):
        torch.testing.assert_close(la, ls, rtol=2e-2, atol=2e-3)
    for k in grads_sync:
        torch.testing.assert_close(grads_async[k], grads_sync[k], rtol=5e-2, atol=5e-3)
    if rank == 0:
        print(f"[PASS] qwen3_dense PP=2 TP=2 1F1B fusions={fusions_async}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["dense_2gpu", "moe_4gpu", "pp_4gpu"], required=True
    )
    args = parser.parse_args()

    _setup_dist()
    try:
        if args.mode == "dense_2gpu":
            _run_model_parity(
                "qwen2", tp_size=2, ep_size=1, ac_mode="none", seq_lens=(512, 768)
            )
            _run_model_parity(
                "qwen3_dense", tp_size=2, ep_size=1, ac_mode="none", seq_lens=(512, 768)
            )
            _run_model_parity(
                "qwen3_dense",
                tp_size=2,
                ep_size=1,
                ac_mode="selective",
                seq_lens=(512,),
            )
            _run_model_parity(
                "qwen3_dense", tp_size=2, ep_size=1, ac_mode="full", seq_lens=(512,)
            )
        elif args.mode == "moe_4gpu":
            _run_model_parity(
                "qwen3_dense",
                tp_size=2,
                ep_size=1,
                ac_mode="selective",
                seq_lens=(512,),
            )
            _run_model_parity(
                "qwen3_moe", tp_size=4, ep_size=4, ac_mode="none", seq_lens=(512,)
            )
            _run_model_parity(
                "qwen3_moe", tp_size=2, ep_size=2, ac_mode="none", seq_lens=(512,)
            )
        elif args.mode == "pp_4gpu":
            _run_pp_tp_parity()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
