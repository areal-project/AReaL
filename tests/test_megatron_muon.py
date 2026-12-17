# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from megatron.core.optimizer import (
    _get_param_groups,
    check_config_overrides_consistency,
)
from megatron.core.optimizer.emerging_optimizers import (
    _EMERGING_OPTIMIZERS,
    TensorParallelMuon,
)

from areal.api.cli_args import MuonOptimizerConfig
from areal.engine.megatron_utils.muon import (
    _layout,
    _tp_update,
    bind_muon,
    muon_param_overrides,
)

CFG = SimpleNamespace(
    num_attention_heads=2,
    qk_nope_head_dim=4,
    qk_rope_head_dim=2,
    kv_lora_rank=8,
    v_head_dim=4,
    no_kda_lora=True,
)


OPTIONS = MuonOptimizerConfig(
    split_head=True,
    split_linear_fc1=True,
    weight_decay_norm_params=True,
    use_nesterov=True,
    lr_scale=0.1,
    lr_scale_patterns=["*visual.*", "*linear_proj.0.*", "*linear_proj.2.*"],
)


def test_muon_validation():
    with pytest.raises(ValueError, match="RMS"):
        MuonOptimizerConfig(matched_adamw_rms=-1)


def _reference(x, lr):
    # Scalar (one logical matrix at a time) reference for the batched update.
    m, n = x.shape
    y = x.T if m > n else x
    y = y / (y.norm() + 1e-7)
    for _ in range(5):
        a = y @ y.T
        y = 3.4445 * y + (-4.775 * a + 2.0315 * a @ a) @ y
    return (y.T if m > n else y) * (-lr * (max(m, n) ** 0.5 * 0.2))


@pytest.mark.parametrize(
    ("name", "parts"),
    [
        ("self_attention.linear_q_up_proj.weight", [4, 2] * 2),
        ("self_attention.linear_kv_up_proj.weight", [4, 4] * 2),
        ("self_attention.linear_kv_down_proj.weight", [8, 2]),
        ("self_attention.in_proj.weight", [4] * 10),
        ("mlp.experts.linear_fc1.weight3", [8, 8]),
        ("mlp.shared_experts.linear_fc1.weight", [8, 8]),
        ("mlp.linear_fc1.weight", [8, 8]),
        ("mlp.linear_fc2.weight", [12]),
        ("visual.mlp.linear_fc1.weight", [12]),
    ],
)
def test_ling_master_updates(name, parts):
    gen = torch.Generator().manual_seed(1743)
    param = torch.nn.Parameter(torch.zeros(sum(parts), 6, dtype=torch.bfloat16))
    master = param.detach().float().requires_grad_()
    base = TensorParallelMuon([master], lr=0.03, weight_decay=0.1, momentum=0.95)
    wrapper = SimpleNamespace(
        optimizer=base, float16_groups=[[param]], fp32_from_float16_groups=[[master]]
    )
    adam = torch.optim.AdamW([torch.nn.Parameter(torch.ones(6))])
    optimizer = SimpleNamespace(
        chained_optimizers=[wrapper, SimpleNamespace(optimizer=adam)]
    )
    model = SimpleNamespace(named_parameters=lambda: [(name, param)])
    bind_muon(optimizer, [model], CFG, OPTIONS)
    assert "step" not in adam.__dict__
    ref = torch.zeros_like(master)
    buf = torch.zeros_like(master)
    for lr in [0.03, 0.02, 0.01]:
        base.param_groups[0]["lr"] = lr
        master.grad = torch.randn(master.shape, generator=gen)
        buf.mul_(0.95).add_(master.grad)
        x = master.grad.add(buf, alpha=0.95).bfloat16()
        ref.mul_(1 - lr * 0.1).add_(
            torch.cat([_reference(v, lr) for v in x.split(parts)])
        )
        base.step()
        torch.testing.assert_close(master, ref, atol=0, rtol=0)
        torch.testing.assert_close(base.state[master]["momentum_buffer"], buf)


def test_ling_groups(monkeypatch):
    cfg = SimpleNamespace(
        lr=1e-5,
        min_lr=1e-6,
        optimizer="muon",
        optimizer_cpu_offload=False,
        overlap_param_gather_with_optimizer_step=False,
    )
    params = {
        name: torch.nn.Parameter(torch.zeros(shape))
        for name, shape in {
            "module.embedding.word_embeddings.weight": (4, 4),
            "module.output_layer.weight": (4, 4),
            "module.visual.attn.weight": (4, 4),
            "module.linear_proj.2.bias": (4,),
            "module.norm.weight": (4,),
            "module.self_attention.A_log": (4,),
            "module.mlp.experts.linear_fc1.weight1": (4, 4),
            "module.self_attention.linear_proj.weight": (4, 4),
            "module.frozen": (4, 4),
        }.items()
    }
    params["module.frozen"].requires_grad_(False)
    params["module.self_attention.A_log"]._no_weight_decay = True
    model = [SimpleNamespace(named_parameters=params.items)]
    overrides = muon_param_overrides(cfg, model, OPTIONS)
    check_config_overrides_consistency(cfg, overrides)
    overrides.update(_EMERGING_OPTIMIZERS["muon"].default_param_overrides)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(
        torch.distributed, "all_gather_object", lambda dst, obj: dst.__setitem__(0, obj)
    )
    groups = _get_param_groups(model, cfg, overrides)
    by_param = {p: g for g in groups for p in g["params"]}
    for name, p in params.items():
        if not p.requires_grad:
            assert p not in by_param
            continue
        group = by_param[p]
        adam = p.ndim == 1 or "embedding" in name or "output_layer" in name
        assert group.get("optimizer", "muon") == ("adam" if adam else "muon")
        assert group["wd_mult"] == (0 if name.endswith(("bias", "A_log")) else 1)
        factor = 0.1 if "visual" in name or "linear_proj.2" in name else 1
        assert group["max_lr"] == cfg.lr * factor
        assert group["min_lr"] == cfg.min_lr * factor


def test_bad_head_layout():
    with pytest.raises(ValueError, match="head layout"):
        _layout("self_attention.in_proj.weight", 39, CFG, OPTIONS)


@pytest.mark.parametrize("axis", [0, 1])
def test_tp_reconstruction(monkeypatch, axis):
    x = torch.arange(16 * 6).view(16, 6).bfloat16()
    name = "mlp.linear_fc1.weight" if axis == 0 else "mlp.linear_fc2.weight"
    if axis == 0:
        shards = [s.reshape(-1, 6) for s in x.view(2, 8, 6).chunk(2, 1)]
        expected = (
            torch.cat([_reference(p, 0.02) for p in x.chunk(2)])
            .view(2, 8, 6)
            .chunk(2, 1)
        )
    else:
        shards = x.chunk(2, 1)
        expected = _reference(x, 0.02).chunk(2, 1)

    def gather(dst, local, group):
        dst[:] = shards

    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    for rank, shard in enumerate(shards):
        group = SimpleNamespace(size=lambda: 2, rank=lambda rank=rank: rank)
        got = _tp_update(shard, name, CFG, OPTIONS, 0.02, group, axis)
        torch.testing.assert_close(got, expected[rank].reshape_as(got), rtol=0, atol=0)


def test_generic_qkv_and_unsplit_layouts():
    cfg = SimpleNamespace(num_attention_heads=8, num_key_value_heads=2, head_dim=4)
    assert _layout("self_attention.linear_qkv.weight", 48, cfg, OPTIONS) == (4,)
    default = MuonOptimizerConfig()
    assert not _layout("self_attention.linear_qkv.weight", 48, cfg, default)
    assert not _layout("mlp.linear_fc1.weight", 24, cfg, default)


def test_muon_without_nesterov_or_lr_scaling():
    param = torch.nn.Parameter(torch.zeros(4, 6))
    model = SimpleNamespace(named_parameters=lambda: [("mlp.linear_fc2.weight", param)])
    base = TensorParallelMuon([param], lr=0.01, nesterov=False, weight_decay=0)
    wrapper = SimpleNamespace(
        optimizer=base, float16_groups=[], fp32_from_float16_groups=[]
    )
    options = MuonOptimizerConfig(matched_adamw_rms=0)
    bind_muon(SimpleNamespace(chained_optimizers=[wrapper]), [model], CFG, options)
    momentum = torch.zeros_like(param)
    expected = torch.zeros_like(param)
    for i in range(2):
        param.grad = torch.arange(24, dtype=torch.float32).reshape(4, 6).roll(i, 0)
        momentum.mul_(0.95).add_(param.grad)
        expected.add_(_reference(momentum.bfloat16(), 0.01 / (6**0.5 * 0.2)))
        base.step()
        torch.testing.assert_close(param, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA is required"
            ),
        ),
    ],
)
@torch.no_grad()
def test_staged_bf16_matrix_updates_reuse_slots(device):
    from megatron.core.distributed.param_and_grad_buffer import group_params_for_buffers

    from areal.engine.megatron_utils.gpu_staged_muon import (
        GPUStagedMuon,
        GPUStagedMuonConfig,
        MuonOwnedUnit,
    )
    from areal.engine.megatron_utils.muon import MuonMatrixUpdate

    named = {
        "self_attention.in_proj.weight": 40,
        "self_attention.linear_q_up_proj.weight": 12,
        "mlp.experts.linear_fc1.weight0": 16,
    }
    params = [
        torch.nn.Parameter(torch.randn(rows, 6, device=device, dtype=torch.bfloat16))
        for rows in named.values()
    ]
    model = SimpleNamespace(named_parameters=lambda: zip(named, params, strict=True))
    buffers = group_params_for_buffers(params, grad_reduce_in_fp32=False)
    assert all(key.grad_dtype == torch.bfloat16 for key in buffers)
    update = MuonMatrixUpdate([model], CFG, OPTIONS)
    assert update.checkpoint_settings()["split_head"]
    native = TensorParallelMuon(params, nesterov=True)
    group = {"params": params, "lr": 0.02, "momentum": 0.95, "weight_decay": 0.1}
    staged = GPUStagedMuon(
        [group],
        staged_config=GPUStagedMuonConfig(
            buffer_count=2, slot_size_mb=240 * 4 / 1024**2
        ),
        weight_decay_method="decoupled",
        native_optimizer=native,
        matrix_update=update,
    )
    ref = [p.detach().float().clone() for p in params]
    moments = [torch.zeros_like(m) for m in ref]
    if device == "cuda":
        staged.bind_owned_params(staged.param_groups)
    else:
        # Execute the slot computation independently of the CUDA transfer streams.
        states = [(m.clone(), v.clone()) for m, v in zip(ref, moments, strict=True)]
        slot = SimpleNamespace(
            master=torch.empty(240), momentum=torch.empty(240), grad=torch.empty(240)
        )
    for lr in [0.02, 0.01, 0.003]:
        group["lr"] = lr
        for i, p in enumerate(params):
            p.decoupled_grad = torch.randn_like(p)
            grad = p.decoupled_grad.float()
            moments[i].mul_(0.95).add_(grad)
            x = grad.add(moments[i], alpha=0.95).bfloat16()
            widths = ([4] * 10, [4, 2] * 2, [8, 8])[i]
            delta = torch.cat([_reference(v, lr) for v in x.split(widths)])
            ref[i].mul_(1 - lr * 0.1).add_(delta)
            if device == "cpu":
                master, momentum = states[i]
                n = p.numel()
                slot.master[:n].copy_(master.flatten())
                slot.momentum[:n].copy_(momentum.flatten())
                staged._update_matrix(
                    MuonOwnedUnit(p, 0, 0, n), slot, p.decoupled_grad, group
                )
                master.copy_(slot.master[:n].view_as(p))
                momentum.copy_(slot.momentum[:n].view_as(p))
                torch.testing.assert_close(slot.grad[:n].view_as(p), grad)
        if device == "cuda":
            staged.step()
            staged.drain()
        for i, p in enumerate(params):
            if device == "cuda":
                master = staged.state[p]["master_param"]
                momentum = staged.state[p]["momentum_buffer"]
                assert master.is_pinned() and momentum.is_pinned()
            else:
                master, momentum = states[i]
            torch.testing.assert_close(master, ref[i].cpu(), rtol=0, atol=0)
            torch.testing.assert_close(momentum, moments[i].cpu(), rtol=0, atol=0)
            torch.testing.assert_close(p, ref[i].bfloat16(), rtol=0, atol=0)
            assert p.decoupled_grad.dtype == torch.bfloat16
