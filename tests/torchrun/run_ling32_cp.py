"""Compare Ling multimodal CP outputs and gradients with real GPU kernels.

Use torchrun with two GPUs and --model pointing to the released model assets.
The model dimensions are reduced while retaining ViT, KDA, MLA and MoE layers.
"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from megatron.core import parallel_state as mpu
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from transformers import AutoConfig

from areal.engine.megatron_utils.packed_context_parallel import (
    split_packed_seqs_for_context_parallel,
)
from areal.models.mcore.ling_vl_bridge import LingVLBridge


def _collect_gradients(model, group):
    # CP shards may see different modalities. Agree on the collective order first.
    params = list(model.named_parameters())
    present = torch.tensor(
        [p.grad is not None for _, p in params],
        device=params[0][1].device,
        dtype=torch.int32,
    )
    if group is not None:
        dist.all_reduce(present, group=group)
    grads = {}
    for (name, p), active in zip(params, present.tolist(), strict=True):
        if active:
            grad = (
                p.grad.detach().to(torch.float32, copy=True)
                if p.grad is not None
                else torch.zeros_like(p, dtype=torch.float32)
            )
            if group is not None:
                dist.all_reduce(grad, group=group)
            grads[name] = grad.cpu()
    return grads


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--text-only", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    text = config.text_config
    for key, value in dict(
        num_hidden_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        num_key_value_heads=4,
        intermediate_size=256,
        moe_intermediate_size=128,
        moe_shared_expert_intermediate_size=128,
        num_experts=4,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        first_k_dense_replace=0,
        q_lora_rank=64,
        kv_lora_rank=64,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        head_dim=128,
        layer_group_size=2,
        vocab_size=128,
        expert_swiglu_limit_list=[10, 10],
        share_expert_swiglu_limit_list=[10, 10],
    ).items():
        setattr(text, key, value)
    for key, value in dict(
        depth=2,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        out_hidden_size=64,
        num_position_embeddings=64,
    ).items():
        setattr(config.vision_config, key, value)
    for key, value in dict(
        image_token_id=3,
        video_token_id=4,
        vision_start_token_id=5,
        vision_end_token_id=6,
    ).items():
        setattr(config, key, value)
    if hasattr(config, "quantization_config"):
        del config.quantization_config
    ids = torch.full((2, 192), 7, dtype=torch.long, device="cuda")
    ids[0, 30] = 5
    ids[0, 31:35] = 3
    ids[0, 35] = 6
    ids[1, 46] = 5
    ids[1, 47:51] = 3
    ids[1, 51] = 6
    cu = torch.tensor([0, 128, 320], dtype=torch.int32, device="cuda")
    params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        cu_seqlens_q_padded=cu,
        cu_seqlens_kv_padded=cu,
        max_seqlen_q=192,
        max_seqlen_kv=192,
    )
    grid = torch.tensor([[1, 4, 4], [1, 4, 4]], device="cuda")
    torch.manual_seed(17)
    pixels = torch.randn(32, 3 * 2 * 16 * 16, device="cuda", dtype=torch.bfloat16)
    if args.text_only:
        ids.fill_(7)
        grid = None
        pixels = None
    reference = None
    report = {}
    for cp in (1, 2):
        mpu.initialize_model_parallel(context_parallel_size=cp)
        model_parallel_cuda_manual_seed(42)
        bridge = LingVLBridge(config)
        bridge.dtype = torch.bfloat16
        bridge.set_extra_args(
            context_parallel_size=cp,
            params_dtype=torch.bfloat16,
            bf16=True,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            recompute_granularity="full",
            recompute_method="uniform",
            recompute_num_layers=1,
        )
        model = bridge._model_provider([])(True, True).cuda().bfloat16()
        for name, p in model.named_parameters():
            if name.endswith(("A_log", "dt_bias")):
                p.data = p.data.float()
        if reference is None:
            state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if isinstance(v, torch.Tensor)
            }
        else:
            model.load_state_dict(state, strict=False)
        output = model(
            ids,
            None,
            None,
            pixel_values=pixels,
            image_grid_thw=grid,
            packed_seq_params=params,
        )
        if cp == 1:
            with torch.no_grad():
                padded = model(
                    ids, None, None, pixel_values=pixels, image_grid_thw=grid
                )
                expected_packed = torch.cat(
                    (padded[0, :128], padded[1]), dim=0
                ).unsqueeze(0)
                expected_packed = expected_packed.cpu()
                del padded
        coefficients = torch.linspace(0.5, 1.5, 320, device="cuda")
        coefficients = split_packed_seqs_for_context_parallel(coefficients, cu)
        loss = (output.float().square().mean(-1).squeeze(0) * coefficients).sum() / 320
        loss.backward()
        grads = _collect_gradients(
            model, mpu.get_context_parallel_group() if cp > 1 else None
        )
        if cp == 1:
            reference = output.detach().cpu()
            ref_grads = grads
            ref_loss = loss.detach().clone()
        else:
            index = split_packed_seqs_for_context_parallel(
                torch.arange(320, device="cuda"), cu
            ).cpu()
            # Finish every collective before a rank-local parity assertion can fail.
            dist.all_reduce(loss.detach(), group=mpu.get_context_parallel_group())
            torch.testing.assert_close(
                reference, expected_packed, rtol=0.02, atol=0.005
            )
            torch.testing.assert_close(
                output.detach().cpu(), reference[:, index], rtol=0.02, atol=0.005
            )
            torch.testing.assert_close(loss, ref_loss, rtol=0.01, atol=0.001)
            assert grads.keys() == ref_grads.keys(), grads.keys() ^ ref_grads.keys()
            errors = {}
            for name, grad in grads.items():
                relative = (grad - ref_grads[name]).norm() / ref_grads[
                    name
                ].norm().clamp_min(1e-8)
                errors[name] = relative.item()
                assert relative < 0.03, (name, relative.item())
            report = {
                "loss_cp1": ref_loss.item(),
                "loss_cp2": loss.item(),
                "max_logit_abs_diff": (output.detach().cpu() - reference[:, index])
                .abs()
                .max()
                .item(),
                "max_gradient_relative_l2": max(errors.values()),
                "gradients_compared": len(errors),
                "gradient_relative_l2": errors,
            }
            if rank == 0:
                Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
        del model, bridge, output, loss, grads
        torch.cuda.empty_cache()
        mpu.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
