# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from areal.engine.megatron_utils.weight_residency import MegatronWeightResidency


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_unbuffered_offload_preserves_shared_storage_and_optimizer(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    module = torch.nn.Module()
    backing = torch.randn(48, dtype=torch.bfloat16, device=device)
    module.a = torch.nn.Parameter(backing[3:19].view(4, 4))
    module.b = torch.nn.Parameter(backing[24:40].view(4, 4))
    module.tied = module.a
    module.flat = torch.nn.Parameter(torch.ones(4, device=device))
    flat_key = module.flat.untyped_storage()._cdata
    storage = backing.untyped_storage()
    key = storage._cdata
    residency = MegatronWeightResidency(SimpleNamespace(model=[module]))
    optimizer = torch.optim.SGD([module.a, module.b], lr=0.1)
    for _ in range(2):
        optimizer.zero_grad()
        (module.a.float().square().sum() + module.b.float().square().sum()).backward()
        optimizer.step()
        expected = backing.clone()
        versions = (module.a._version, module.b._version)
        residency._offload_unbuffered_weights([module], {flat_key})
        assert storage.nbytes() == 0
        assert len(residency._unbuffered_weights) == 1
        assert module.flat.untyped_storage().nbytes() > 0
        residency._reload_unbuffered_weights()
        assert module.a.untyped_storage()._cdata == key
        assert module.b.untyped_storage()._cdata == key
        assert module.tied is module.a
        assert versions == (module.a._version, module.b._version)
        torch.testing.assert_close(backing, expected, rtol=0, atol=0)
        assert not residency._unbuffered_weights


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("master_change", ["inplace", "data", "replace"])
def test_expert_direct_release_restores_master_and_preserves_storage(
    device, master_change, monkeypatch
):
    """Release without master copies; restore exact bytes and reject stale sources."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    module = torch.nn.Module()
    # Signed zero, BF16 subnormals, normal values and rounding boundaries.
    master = torch.tensor(
        [0.0, -0.0, 2.0**-133, -(2.0**-133), 1.00390625, 1.01171875, 2.0, -3.0]
    )
    module.expert = torch.nn.Parameter(master.to(device).bfloat16().view(2, 4))
    module.expert.allreduce = False
    module.other_expert = torch.nn.Parameter(
        torch.ones(2, 4, dtype=torch.bfloat16, device=device)
    )
    module.other_expert.allreduce = False
    module.tied = torch.nn.Parameter(
        torch.ones(2, 4, dtype=torch.bfloat16, device=device)
    )
    module.alias = module.tied
    module.tied.allreduce = False
    module.buffer_alias = torch.nn.Parameter(
        torch.ones(2, 4, dtype=torch.bfloat16, device=device)
    )
    module.buffer_alias.allreduce = False
    module.register_buffer("shared", module.buffer_alias.detach())
    owner = SimpleNamespace(
        state={
            p: {"master_param": p.detach().float().cpu()} for p in module.parameters()
        },
    )
    owner.state[module.expert]["master_param"] = master
    drains = []
    owner.drain = lambda: drains.append(True)
    owner.get_full_parameter_master = lambda p: owner.state.get(p, {}).get(
        "master_param"
    )
    optimizer = SimpleNamespace(
        chained_optimizers=[
            SimpleNamespace(optimizer=owner),
            SimpleNamespace(optimizer=SimpleNamespace()),
        ],
    )
    residency = MegatronWeightResidency(
        SimpleNamespace(model=[module], optimizer=optimizer)
    )

    def forbid_master_copy(*args, **kwargs):
        raise AssertionError("offload must not copy or convert FP32 masters")

    for cycle in range(2):
        # The master is authoritative even if a disposable BF16 copy differs.
        module.other_expert.data.fill_(2)
        saved = [
            (
                owner.state[p]["master_param"].to(device).bfloat16()
                if p is module.other_expert
                else p.detach()
            )
            .view(torch.int16)
            .cpu()
            .clone()
            for p in module.parameters()
        ]
        identities = [
            (p.untyped_storage()._cdata, p._version) for p in module.parameters()
        ]
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "to", forbid_master_copy)
            residency._offload_unbuffered_weights([module], set())
        assert len(drains) == cycle + 1
        assert len(residency._master_backed_weights) == 2
        assert len(residency._unbuffered_weights) == 2
        assert all(p.untyped_storage().nbytes() == 0 for p in module.parameters())
        residency._reload_unbuffered_weights()
        assert identities == [
            (p.untyped_storage()._cdata, p._version) for p in module.parameters()
        ]
        for expected, param in zip(saved, module.parameters(), strict=True):
            torch.testing.assert_close(
                param.detach().view(torch.int16).cpu(), expected, rtol=0, atol=0
            )
    residency._offload_unbuffered_weights([module], set())
    if master_change == "data":
        master.data.copy_(master + 1)
    elif master_change == "inplace":
        master.add_(1)
    else:
        owner.state[module.expert]["master_param"] = master.clone()
    with pytest.raises(RuntimeError, match="master changed"):
        residency._reload_unbuffered_weights()
    assert all(p.untyped_storage().nbytes() == 0 for p in module.parameters())


def test_shared_master_slab_sibling_writes_and_nested_optimizer():
    module = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    module.weight.allreduce = False
    slab = torch.arange(8, dtype=torch.float32)
    master = slab[:4]
    owner = SimpleNamespace(get_full_parameter_master=lambda param: master)
    optimizer = SimpleNamespace(
        optimizers=[SimpleNamespace(chained_optimizers=[owner])]
    )
    residency = MegatronWeightResidency(
        SimpleNamespace(model=[module], optimizer=optimizer)
    )
    residency._offload_unbuffered_weights([module], set())
    assert len(residency._master_backed_weights) == 1
    slab[4:].add_(100)
    residency._reload_unbuffered_weights()
    torch.testing.assert_close(
        module.weight, master.view(2, 2).bfloat16(), rtol=0, atol=0
    )


def test_snapshot_allocation_failure_preserves_storage_and_can_retry(monkeypatch):
    module = torch.nn.Linear(4, 3)
    expected = {name: param.clone() for name, param in module.named_parameters()}
    residency = MegatronWeightResidency(SimpleNamespace(model=[module]))
    original = torch.empty
    allocations = 0

    def fail_second(*args, **kwargs):
        nonlocal allocations
        if "pin_memory" in kwargs:
            allocations += 1
            if allocations == 2:
                raise RuntimeError("injected allocation failure")
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", fail_second)
        with pytest.raises(RuntimeError, match="injected allocation failure"):
            residency._offload_unbuffered_weights([module], set())
    assert not residency._unbuffered_weights and not residency._master_backed_weights
    residency._offload_unbuffered_weights([module], set())
    residency._reload_unbuffered_weights()
    for name, param in module.named_parameters():
        torch.testing.assert_close(param, expected[name], rtol=0, atol=0)


def test_mixed_ddp_rejected_before_unbuffered_offload(monkeypatch):
    from megatron.core import distributed

    class DDP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.buffers = []
            self.expert_parallel_buffers = []
            self.weight = torch.nn.Parameter(torch.ones(4))

    monkeypatch.setattr(distributed, "DistributedDataParallel", DDP)
    good = DDP()
    residency = MegatronWeightResidency(
        SimpleNamespace(model=[good, torch.nn.Linear(2, 2)])
    )
    with pytest.raises(RuntimeError, match="flat-buffer residency requires MCore DDP"):
        residency._offload_model_weights()
    assert good.weight.untyped_storage().nbytes() == 16


def test_managed_flat_buffer_excluded_from_offloaded_bytes(monkeypatch):
    from megatron.core import distributed

    from areal.engine.megatron_utils import weight_residency as wr

    class DDP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.expert_parallel_buffers = []
            self.buffers = [
                SimpleNamespace(
                    param_data=torch.ones(3),
                    _weftmoe_fp8_master_managed=True,
                    offload_to_cpu=lambda move_params: moves.append(move_params),
                ),
                SimpleNamespace(
                    param_data=torch.ones(2),
                    offload_to_cpu=lambda move_params: moves.append(move_params),
                ),
            ]

    moves = []
    records = []
    monkeypatch.setattr(distributed, "DistributedDataParallel", DDP)
    monkeypatch.setattr(wr.current_platform, "synchronize", lambda: None)
    monkeypatch.setattr(wr.logger, "info", lambda fmt, *args: records.append(args))
    residency = MegatronWeightResidency(SimpleNamespace(model=[DDP()]))
    residency._offload_model_weights()
    assert moves == [False, True]
    assert records == [(1, 0, 8, 0)]


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires device-backed storage"
)
def test_unbuffered_copy_syncs_via_platform_before_release_and_after_reload(
    monkeypatch,
):
    from areal.engine.megatron_utils import weight_residency as wr

    model = torch.nn.Linear(4, 4, bias=False, device="cuda")
    storage = model.weight.untyped_storage()
    sizes = []

    def synchronize():
        torch.cuda.synchronize()
        sizes.append(storage.nbytes())

    monkeypatch.setattr(wr.current_platform, "synchronize", synchronize)
    residency = MegatronWeightResidency(SimpleNamespace(model=[model]))
    residency._offload_unbuffered_weights([model], set())
    assert storage.nbytes() == 0 and sizes == [64, 64]
    residency._reload_unbuffered_weights()
    assert sizes == [64, 64, 64]


def test_release_retry_preserves_committed_optimizer_and_unbuffered_snapshots(
    monkeypatch,
):
    from megatron.core import distributed

    from areal.engine.megatron_utils import weight_residency as wr

    attempts = []

    def offload(move_params):
        attempts.append(move_params)
        if len(attempts) == 1:
            raise RuntimeError("injected flat-buffer allocation failure")

    class DDP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.arange(4.0))
            self.expert_parallel_buffers = []
            self.buffers = [SimpleNamespace(param_data=None, offload_to_cpu=offload)]

    monkeypatch.setattr(distributed, "DistributedDataParallel", DDP)
    monkeypatch.setattr(wr.current_platform, "clear_memory", lambda: None)
    monkeypatch.setattr(wr.current_platform, "synchronize", lambda: None)
    module = DDP()
    residency = MegatronWeightResidency(SimpleNamespace(model=[module]))
    optimizer_calls = []
    monkeypatch.setattr(
        residency, "_offload_optimizer_states", lambda: optimizer_calls.append(True)
    )
    with pytest.raises(RuntimeError, match="allocation failure"):
        residency.release_memory()
    assert residency.released_tags == {"optimizer"}
    residency.release_memory()
    assert residency.released_tags == {"weights", "optimizer"}
    assert optimizer_calls == [True]
    residency._reload_unbuffered_weights()
    torch.testing.assert_close(module.weight, torch.arange(4.0), rtol=0, atol=0)
