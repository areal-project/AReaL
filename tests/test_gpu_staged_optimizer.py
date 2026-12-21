# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from megatron.core.optimizer import OptimizerConfig as MCoreOptimizerConfig
from megatron.core.optimizer import distrib_optimizer as distrib_optimizer_module
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

from areal.engine.megatron_utils.gpu_staged_optimizer import (
    AdamWCPUSlabs,
    GPUStagedAdamW,
    GPUStagedAdamWConfig,
    SlotStateMachine,
    _align_staged_param_indices,
    _ParamLayout,
    _resolve_adamw_update_backend,
    bind_gpu_staged_adamw,
    get_megatron_optimizer_with_gpu_staged_adamw,
)

CUDA_AVAILABLE = torch.cuda.is_available()


def _tiny_config(buffer_count: int = 2, bucket_numel: int = 16):
    return GPUStagedAdamWConfig(
        buffer_count=buffer_count,
        bucket_size_mb=bucket_numel * 4 / (1024 * 1024),
    )


def test_auto_backend_balances_foreach_speed_and_fused_memory() -> None:
    """Auto uses fused for small units and foreach for many parameter slices."""
    config = GPUStagedAdamWConfig(update_backend="auto")

    assert _resolve_adamw_update_backend(config, 1) == "fused"
    assert _resolve_adamw_update_backend(config, 31) == "fused"
    assert _resolve_adamw_update_backend(config, 32) == "foreach"


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for pinned allocation")
def test_cpu_slabs_are_contiguous_pinned_and_zero_initialized() -> None:
    """Each state kind occupies one flat pinned allocation."""
    slabs = AdamWCPUSlabs.allocate(37)

    assert slabs.master.shape == (37,)
    assert slabs.master.is_pinned()
    assert slabs.exp_avg.is_pinned()
    assert slabs.exp_avg_sq.is_pinned()
    assert slabs.master.dtype is torch.float32
    torch.testing.assert_close(slabs.exp_avg, torch.zeros(37), rtol=0.0, atol=0.0)
    torch.testing.assert_close(slabs.exp_avg_sq, torch.zeros(37), rtol=0.0, atol=0.0)


def test_slot_state_machine_waits_before_reuse_and_drain() -> None:
    """Pending D2H is waited exactly on reuse or drain."""
    waited: list[int] = []
    machine = SlotStateMachine(2, waited.append)

    machine.acquire(0)
    machine.mark_d2h_pending(0)
    machine.mark_d2h_pending(1)
    machine.acquire(0)

    assert waited == [0]
    assert machine.phases == ("FREE", "D2H_PENDING")
    machine.drain()
    assert waited == [0, 1]
    assert machine.phases == ("FREE", "FREE")


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for staged AdamW")
def test_bind_adamw_empty_dp_shard_uses_buffer_device() -> None:
    """A padding-only DP owner binds and steps without allocating CUDA slots."""
    inner = GPUStagedAdamW([{"params": []}], staged_config=_tiny_config())
    bucket = SimpleNamespace(grad_data=torch.zeros(64, device="cuda"))
    wrapper = SimpleNamespace(
        optimizer=inner,
        opt_group_ranges=[{"orig_group": inner.param_groups[0]}],
        gbuf_ranges=[],
        model_param_group_index_map={},
        model_fp32_groups=[[]],
        model_float16_groups=[[]],
        shard_fp32_groups=[[]],
        shard_float16_groups=[[]],
        model_param_gbuf_map={},
        buffers=[SimpleNamespace(buckets=[bucket])],
    )

    assert bind_gpu_staged_adamw(wrapper) == 1
    inner.step()
    inner.prepare_checkpoint_save()

    assert inner.residency == "CPU_RESIDENT"
    assert not inner.units
    assert not inner.state
    assert inner.cuda_state_numel == 0
    torch.testing.assert_close(
        bucket.grad_data, torch.zeros_like(bucket.grad_data), rtol=0, atol=0
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for staged AdamW")
def test_bind_builds_cpu_state_views_and_bounded_units() -> None:
    """Binding initializes slab-backed state without persistent CUDA state."""
    params = [
        torch.nn.Parameter(torch.randn(11, device="cuda", dtype=torch.bfloat16)),
        torch.nn.Parameter(torch.randn(13, device="cuda", dtype=torch.bfloat16)),
    ]
    optimizer = GPUStagedAdamW(params, staged_config=_tiny_config(bucket_numel=8))

    optimizer.bind_owned_params(optimizer.param_groups)

    assert optimizer.residency == "CPU_RESIDENT"
    assert [unit.numel for unit in optimizer.units] == [8, 8, 8]
    assert optimizer.cpu_slabs is not None
    expected_offsets = [0, params[0].numel()]
    for param, expected_offset in zip(params, expected_offsets):
        state = optimizer.state[param]
        assert set(state) == {"master_param", "exp_avg", "exp_avg_sq"}
        assert all(tensor.device.type == "cpu" for tensor in state.values())
        assert all(tensor.is_pinned() for tensor in state.values())
        assert state["master_param"].untyped_storage().data_ptr() == (
            optimizer.cpu_slabs.master.untyped_storage().data_ptr()
        )
        assert state["master_param"].storage_offset() == expected_offset
        torch.testing.assert_close(
            state["master_param"], param.detach().cpu().float(), rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            state["exp_avg"], torch.zeros_like(state["exp_avg"]), rtol=0.0, atol=0.0
        )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for staged AdamW")
@pytest.mark.parametrize("moment_dtype", [torch.float32, torch.bfloat16])
def test_multiple_steps_match_fp32_master_adamw(moment_dtype) -> None:
    """DP=1 shard updates match ordinary FP32-master AdamW over many steps."""
    torch.manual_seed(1234)
    initial = torch.randn(41, device="cuda", dtype=torch.bfloat16)
    staged_param = torch.nn.Parameter(initial.clone())
    baseline_param = torch.nn.Parameter(initial.float())
    kwargs = {
        "lr": 3e-3,
        "betas": (0.8, 0.95),
        "eps": 1e-6,
        "weight_decay": 0.07,
    }
    staged = GPUStagedAdamW(
        [staged_param],
        staged_config=_tiny_config(bucket_numel=9),
        exp_avg_dtype=moment_dtype,
        exp_avg_sq_dtype=moment_dtype,
        **kwargs,
    )
    staged.bind_owned_params(staged.param_groups)
    baseline = torch.optim.AdamW([baseline_param], **kwargs)

    for _ in range(7):
        grad = torch.randn_like(staged_param)
        staged_param.decoupled_grad = grad
        baseline_param.grad = grad.float()
        staged.step()
        baseline.step()
        staged.drain()

        state = staged.state[staged_param]
        baseline_state = baseline.state[baseline_param]
        for name in ("exp_avg", "exp_avg_sq"):
            baseline_state[name].copy_(baseline_state[name].to(moment_dtype))
        torch.testing.assert_close(
            state["master_param"], baseline_param.detach().cpu(), rtol=2e-6, atol=2e-6
        )
        torch.testing.assert_close(
            state["exp_avg"],
            baseline_state["exp_avg"].to(moment_dtype).cpu(),
            rtol=2e-6,
            atol=2e-6,
        )
        torch.testing.assert_close(
            state["exp_avg_sq"],
            baseline_state["exp_avg_sq"].to(moment_dtype).cpu(),
            rtol=2e-6,
            atol=2e-6,
        )
        torch.testing.assert_close(
            staged_param, baseline_param.detach().bfloat16(), rtol=0.0, atol=0.0
        )


@pytest.mark.parametrize("backend", ["single", "foreach", "fused", "auto"])
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for staged AdamW")
def test_functional_backends_match_pytorch_adamw(backend: str) -> None:
    """Single-tensor, foreach, and fused slot updates match native AdamW."""
    torch.manual_seed(20260901)
    initial = [
        torch.randn(numel, device="cuda", dtype=torch.bfloat16)
        for numel in (5, 7, 11, 13)
    ]
    staged_params = [torch.nn.Parameter(value.clone()) for value in initial]
    baseline_params = [torch.nn.Parameter(value.float()) for value in initial]
    kwargs = {
        "lr": 2e-3,
        "betas": (0.77, 0.94),
        "eps": 1e-6,
        "weight_decay": 0.05,
    }
    staged = GPUStagedAdamW(
        staged_params,
        staged_config=GPUStagedAdamWConfig(
            buffer_count=1,
            bucket_size_mb=64 * 4 / (1024 * 1024),
            update_backend=backend,
        ),
        **kwargs,
    )
    staged.bind_owned_params(staged.param_groups)
    use_foreach = backend == "foreach"
    use_fused = backend in {"fused", "auto"}
    baseline = torch.optim.AdamW(
        baseline_params, foreach=use_foreach, fused=use_fused, **kwargs
    )

    assert len(staged.units) == 1
    assert len(staged.units[0].parts) == len(staged_params)
    for step in range(5):
        for param_index, (staged_param, baseline_param) in enumerate(
            zip(staged_params, baseline_params, strict=True)
        ):
            grad = torch.randn_like(staged_param).mul_(step + param_index + 1)
            staged_param.decoupled_grad = grad
            baseline_param.grad = grad.float()
        staged.step()
        baseline.step()
        staged.drain()

        for staged_param, baseline_param in zip(
            staged_params, baseline_params, strict=True
        ):
            staged_state = staged.state[staged_param]
            baseline_state = baseline.state[baseline_param]
            torch.testing.assert_close(
                staged_state["master_param"],
                baseline_param.detach().cpu(),
                rtol=3e-6,
                atol=3e-6,
            )
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    staged_state[key],
                    baseline_state[key].cpu(),
                    rtol=3e-6,
                    atol=3e-6,
                )
            torch.testing.assert_close(
                staged_param,
                baseline_param.detach().bfloat16(),
                rtol=0.0,
                atol=0.0,
            )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for staged AdamW")
def test_param_groups_and_bucket_slices_match_pytorch_adamw() -> None:
    """Group overrides and sliced parameters match native PyTorch AdamW."""
    torch.manual_seed(20260827)
    initial = [
        torch.randn(numel, device="cuda", dtype=torch.bfloat16) for numel in (7, 11, 13)
    ]
    staged_params = [torch.nn.Parameter(value.clone()) for value in initial]
    baseline_params = [torch.nn.Parameter(value.float()) for value in initial]
    group_options = [
        {
            "lr": 3e-3,
            "betas": (0.8, 0.95),
            "eps": 1e-6,
            "weight_decay": 0.07,
        },
        {
            "lr": 7e-4,
            "betas": (0.6, 0.9),
            "eps": 3e-7,
            "weight_decay": 0.02,
        },
    ]
    staged_groups = [
        {"params": staged_params[:2], **group_options[0]},
        {"params": staged_params[2:], **group_options[1]},
    ]
    baseline_groups = [
        {"params": baseline_params[:2], **group_options[0]},
        {"params": baseline_params[2:], **group_options[1]},
    ]
    staged = GPUStagedAdamW(
        staged_groups, staged_config=_tiny_config(buffer_count=2, bucket_numel=9)
    )
    staged.bind_owned_params(staged.param_groups)
    baseline = torch.optim.AdamW(baseline_groups)

    assert [unit.numel for unit in staged.units] == [9, 9, 9, 4]
    assert len(staged.units[0].parts) == 2
    assert len(staged.units[1].parts) == 1

    for step in range(5):
        for param_index, (staged_param, baseline_param) in enumerate(
            zip(staged_params, baseline_params, strict=True)
        ):
            grad = torch.randn_like(staged_param).mul_(0.1 + step + param_index)
            staged_param.decoupled_grad = grad
            baseline_param.grad = grad.float()
        staged.step()
        baseline.step()
        staged.drain()

        for staged_param, baseline_param in zip(
            staged_params, baseline_params, strict=True
        ):
            staged_state = staged.state[staged_param]
            baseline_state = baseline.state[baseline_param]
            torch.testing.assert_close(
                staged_state["master_param"],
                baseline_param.detach().cpu(),
                rtol=2e-6,
                atol=2e-6,
            )
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    staged_state[key],
                    baseline_state[key].cpu(),
                    rtol=2e-6,
                    atol=2e-6,
                )
            torch.testing.assert_close(
                staged_param,
                baseline_param.detach().bfloat16(),
                rtol=0.0,
                atol=0.0,
            )
            assert int(baseline_state["step"].item()) == step + 1
        assert [group["step"] for group in staged.param_groups] == [step + 1] * 2


@pytest.mark.parametrize("use_non_default_stream", [False, True])
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for staged AdamW")
def test_step_waits_for_caller_stream_gradient_write(
    use_non_default_stream: bool,
) -> None:
    """Delayed caller-stream gradients are visible to all staging streams."""
    torch.manual_seed(111)
    initial = torch.randn(37, device="cuda", dtype=torch.bfloat16)
    staged_param = torch.nn.Parameter(initial.clone())
    baseline_param = torch.nn.Parameter(initial.float())
    kwargs = {
        "lr": 2e-3,
        "betas": (0.7, 0.91),
        "eps": 1e-6,
        "weight_decay": 0.03,
    }
    staged = GPUStagedAdamW(
        [staged_param], staged_config=_tiny_config(bucket_numel=8), **kwargs
    )
    staged.bind_owned_params(staged.param_groups)
    baseline = torch.optim.AdamW([baseline_param], **kwargs)
    expected_grad = torch.linspace(
        -1, 1, staged_param.numel(), device="cuda", dtype=torch.bfloat16
    )
    delayed_grad = torch.zeros_like(expected_grad)
    caller_stream = (
        torch.cuda.Stream() if use_non_default_stream else torch.cuda.current_stream()
    )

    with torch.cuda.stream(caller_stream):
        torch.cuda._sleep(10_000_000)
        delayed_grad.copy_(expected_grad)
        staged_param.decoupled_grad = delayed_grad
        staged.step()

    caller_stream.synchronize()
    staged.drain()
    baseline_param.grad = expected_grad.float()
    baseline.step()
    staged_state = staged.state[staged_param]
    baseline_state = baseline.state[baseline_param]
    torch.testing.assert_close(
        staged_param, baseline_param.detach().bfloat16(), rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        staged_state["master_param"],
        baseline_param.detach().cpu(),
        rtol=2e-6,
        atol=2e-6,
    )
    torch.testing.assert_close(
        staged_state["exp_avg"],
        baseline_state["exp_avg"].cpu(),
        rtol=2e-6,
        atol=2e-6,
    )
    torch.testing.assert_close(
        staged_state["exp_avg_sq"],
        baseline_state["exp_avg_sq"].cpu(),
        rtol=2e-6,
        atol=2e-6,
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for staged AdamW")
def test_mcore_distributed_optimizer_dp1_preserves_step_and_sync_order(
    monkeypatch,
) -> None:
    """MCore's real DP-shard and step path matches AdamW and syncs last."""
    pytest.importorskip("transformer_engine")

    class _RankOneGroup:
        @staticmethod
        def rank() -> int:
            return 0

        @staticmethod
        def size() -> int:
            return 1

    class _ModelChunk:
        def __init__(self, ddp_config, bucket):
            self.ddp_config = ddp_config
            self.bucket_groups = [SimpleNamespace(buckets=[bucket])]
            self.expert_parallel_bucket_groups = []
            self.expected_param = None
            self.param_sync_count = 0

        def _start_bucket_group_param_sync(
            self, bucket_group, force_sync: bool
        ) -> None:
            assert bucket_group is self.bucket_groups[0]
            assert force_sync is False
            assert self.expected_param is not None
            torch.testing.assert_close(
                model_param, self.expected_param, rtol=0.0, atol=0.0
            )
            self.param_sync_count += 1

    monkeypatch.setattr(distrib_optimizer_module, "partition_buckets", lambda _: [])
    torch.manual_seed(4321)
    model_param = torch.nn.Parameter(
        torch.randn(41, device="cuda", dtype=torch.bfloat16)
    )
    baseline_param = torch.nn.Parameter(model_param.detach().float().clone())
    adam_kwargs = {
        "lr": 3e-3,
        "betas": (0.8, 0.95),
        "eps": 1e-6,
        "weight_decay": 0.07,
    }
    inner = GPUStagedAdamW(
        [
            {
                "params": [model_param],
                "lr_mult": 1.0,
                "wd_mult": 1.0,
                "is_decoupled_lr": False,
            }
        ],
        staged_config=_tiny_config(bucket_numel=9),
        **adam_kwargs,
    )
    group = _RankOneGroup()
    ddp_config = SimpleNamespace(use_megatron_fsdp=False, overlap_param_gather=False)
    bucket = SimpleNamespace(
        grad_data=torch.empty_like(model_param),
        param_data=model_param.detach(),
        offset=0,
        numel_unpadded=model_param.numel(),
        params_list=[model_param],
    )
    buffer = SimpleNamespace(
        param_dtype=torch.bfloat16,
        grad_dtype=torch.bfloat16,
        buckets=[bucket],
        param_index_map={model_param: (0, model_param.numel(), 0)},
        data_parallel_group=group,
        num_optimizer_shards=None,
        params=[model_param],
    )
    model_chunk = _ModelChunk(ddp_config, bucket)
    config = MCoreOptimizerConfig(
        optimizer="adam",
        lr=adam_kwargs["lr"],
        min_lr=0.0,
        weight_decay=adam_kwargs["weight_decay"],
        adam_beta1=adam_kwargs["betas"][0],
        adam_beta2=adam_kwargs["betas"][1],
        adam_eps=adam_kwargs["eps"],
        bf16=True,
        use_distributed_optimizer=True,
        use_precision_aware_optimizer=True,
        main_grads_dtype=torch.bfloat16,
        main_params_dtype=torch.float32,
        exp_avg_dtype=torch.float32,
        exp_avg_sq_dtype=torch.float32,
        clip_grad=0.0,
    )
    optimizer = DistributedOptimizer(
        inner,
        config,
        grad_scaler=None,
        init_state_fn=None,
        model_chunks=[model_chunk],
        per_model_buffers={0: [buffer]},
        data_parallel_group=group,
        data_parallel_group_gloo=None,
        data_parallel_group_idx=0,
        distributed_optimizer_instance_id=0,
    )
    assert all(
        main_param is None
        for param_group in optimizer.shard_fp32_from_float16_groups
        for main_param in param_group
    )
    assert bind_gpu_staged_adamw(optimizer) == 1
    baseline = torch.optim.AdamW([baseline_param], **adam_kwargs)
    owned_shard = optimizer.optimizer.param_groups[0]["params"][0]

    for step in range(5):
        grad = torch.randn_like(model_param)
        model_param.main_grad = grad
        baseline_param.grad = grad.float()
        baseline.step()
        model_chunk.expected_param = baseline_param.detach().bfloat16()

        success, grad_norm, num_zeros = optimizer.step()
        inner.drain()

        assert success
        assert grad_norm == 0.0
        assert num_zeros == 0
        assert model_chunk.param_sync_count == step + 1
        staged_state = inner.state[owned_shard]
        baseline_state = baseline.state[baseline_param]
        torch.testing.assert_close(
            staged_state["master_param"],
            baseline_param.detach().cpu(),
            rtol=2e-6,
            atol=2e-6,
        )
        torch.testing.assert_close(
            staged_state["exp_avg"],
            baseline_state["exp_avg"].cpu(),
            rtol=2e-6,
            atol=2e-6,
        )
        torch.testing.assert_close(
            staged_state["exp_avg_sq"],
            baseline_state["exp_avg_sq"].cpu(),
            rtol=2e-6,
            atol=2e-6,
        )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for staged AdamW")
def test_gpu_state_residency_is_bounded_by_slots_not_total_state() -> None:
    """Larger owned state does not create additional resident CUDA master/moments."""
    optimizers = []
    observed = []
    for numel in (64, 1024):
        param = torch.nn.Parameter(
            torch.linspace(-1, 1, numel, device="cuda", dtype=torch.bfloat16)
        )
        optimizer = GPUStagedAdamW(
            [param], staged_config=_tiny_config(buffer_count=2, bucket_numel=16)
        )
        optimizer.bind_owned_params(optimizer.param_groups)
        param.decoupled_grad = torch.ones_like(param)
        optimizer.step()
        optimizer.drain()
        optimizers.append(optimizer)
        observed.append(optimizer.gpu_staging_state_numel)
        assert all(
            not tensor.is_cuda
            for state in optimizer.state.values()
            for tensor in state.values()
            if isinstance(tensor, torch.Tensor)
        )

    assert observed == [2 * 16 * 3, 2 * 16 * 3]


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for staged AdamW")
def test_checkpoint_state_dict_aliases_cpu_slabs_and_save_drains(monkeypatch) -> None:
    """Synchronous schema reads the authoritative pinned views without CUDA state."""
    param = torch.nn.Parameter(
        torch.linspace(-1, 1, 19, device="cuda", dtype=torch.bfloat16)
    )
    optimizer = GPUStagedAdamW(
        [param], staged_config=_tiny_config(buffer_count=1, bucket_numel=7)
    )
    optimizer.bind_owned_params(optimizer.param_groups)
    param.decoupled_grad = torch.ones_like(param)
    optimizer.step()
    drain_calls = 0
    original_drain = optimizer.drain

    def tracked_drain() -> None:
        nonlocal drain_calls
        drain_calls += 1
        original_drain()

    monkeypatch.setattr(optimizer, "drain", tracked_drain)
    optimizer.prepare_checkpoint_save()
    state_dict = optimizer.state_dict()
    state = state_dict["state"][0]
    live_state = optimizer.state[param]

    assert drain_calls >= 2
    assert optimizer.residency == "CPU_RESIDENT"
    assert optimizer.cuda_state_numel == 0
    assert set(state) == {"master_param", "exp_avg", "exp_avg_sq"}
    for key, tensor in state.items():
        assert tensor.device.type == "cpu"
        assert tensor.dtype is torch.float32
        assert tensor.is_pinned()
        assert (
            tensor.untyped_storage().data_ptr()
            == live_state[key].untyped_storage().data_ptr()
        )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for staged AdamW")
def test_checkpoint_resume_continues_to_match_pytorch_adamw() -> None:
    """A staged checkpoint resumes on the native AdamW optimization path."""
    torch.manual_seed(20260828)
    initial = torch.randn(31, device="cuda", dtype=torch.bfloat16)
    kwargs = {
        "lr": 2e-3,
        "betas": (0.75, 0.93),
        "eps": 2e-6,
        "weight_decay": 0.04,
    }
    source_param = torch.nn.Parameter(initial.clone())
    source = GPUStagedAdamW(
        [source_param], staged_config=_tiny_config(bucket_numel=8), **kwargs
    )
    source.bind_owned_params(source.param_groups)
    baseline_param = torch.nn.Parameter(initial.float())
    baseline = torch.optim.AdamW([baseline_param], **kwargs)

    for _ in range(3):
        grad = torch.randn_like(source_param)
        source_param.decoupled_grad = grad
        baseline_param.grad = grad.float()
        source.step()
        baseline.step()
        source.drain()

    live_checkpoint = source.state_dict()
    checkpoint = {
        "state": {
            state_id: {key: value.clone() for key, value in state.items()}
            for state_id, state in live_checkpoint["state"].items()
        },
        "param_groups": [dict(group) for group in live_checkpoint["param_groups"]],
    }
    resumed_param = torch.nn.Parameter(source_param.detach().clone())
    resumed = GPUStagedAdamW(
        [resumed_param], staged_config=_tiny_config(bucket_numel=8), **kwargs
    )
    resumed.bind_owned_params(resumed.param_groups)
    resumed.begin_checkpoint_load()
    resumed.load_state_dict(checkpoint)
    resumed.complete_checkpoint_load()

    for _ in range(4):
        grad = torch.randn_like(resumed_param)
        resumed_param.decoupled_grad = grad
        baseline_param.grad = grad.float()
        resumed.step()
        baseline.step()
        resumed.drain()

        resumed_state = resumed.state[resumed_param]
        baseline_state = baseline.state[baseline_param]
        torch.testing.assert_close(
            resumed_state["master_param"],
            baseline_param.detach().cpu(),
            rtol=2e-6,
            atol=2e-6,
        )
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                resumed_state[key],
                baseline_state[key].cpu(),
                rtol=2e-6,
                atol=2e-6,
            )
        torch.testing.assert_close(
            resumed_param,
            baseline_param.detach().bfloat16(),
            rtol=0.0,
            atol=0.0,
        )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for staged AdamW")
def test_checkpoint_load_failure_fails_closed_without_rollback() -> None:
    """A malformed load fail-stops the optimizer until process recovery."""
    param = torch.nn.Parameter(torch.ones(13, device="cuda", dtype=torch.bfloat16))
    optimizer = GPUStagedAdamW([param], staged_config=_tiny_config(bucket_numel=5))
    optimizer.bind_owned_params(optimizer.param_groups)
    live_state_dict = optimizer.state_dict()
    malformed = {
        "state": {
            index: {key: value.clone() for key, value in state.items()}
            for index, state in live_state_dict["state"].items()
        },
        "param_groups": [dict(group) for group in live_state_dict["param_groups"]],
    }
    del malformed["state"][0]["exp_avg_sq"]
    optimizer.begin_checkpoint_load()

    with pytest.raises(KeyError, match="fields do not match") as exc_info:
        optimizer.load_state_dict(malformed)
    optimizer.mark_checkpoint_load_failed(exc_info.value)

    param.decoupled_grad = torch.ones_like(param)
    with pytest.raises(RuntimeError, match="failed checkpoint load"):
        optimizer.step()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for staged AdamW")
def test_model_only_recovery_streams_master_and_zeros_moments() -> None:
    """Missing optimizer state rebuilds CPU slabs from the loaded model shard."""
    param = torch.nn.Parameter(torch.zeros(23, device="cuda", dtype=torch.bfloat16))
    optimizer = GPUStagedAdamW([param], staged_config=_tiny_config(bucket_numel=6))
    optimizer.bind_owned_params(optimizer.param_groups)
    optimizer.cpu_slabs.exp_avg.fill_(4)
    optimizer.cpu_slabs.exp_avg_sq.fill_(9)
    optimizer.param_groups[0]["step"] = 17
    with torch.no_grad():
        param.copy_(torch.linspace(-2, 2, param.numel(), device="cuda"))

    optimizer.reset_from_model_params()

    assert optimizer.residency == "CPU_RESIDENT"
    assert optimizer.cuda_state_numel == 0
    assert optimizer.param_groups[0]["step"] == 0
    torch.testing.assert_close(
        optimizer.cpu_slabs.master, param.detach().cpu().float(), rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        optimizer.cpu_slabs.exp_avg,
        torch.zeros_like(optimizer.cpu_slabs.exp_avg),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        optimizer.cpu_slabs.exp_avg_sq,
        torch.zeros_like(optimizer.cpu_slabs.exp_avg_sq),
        rtol=0.0,
        atol=0.0,
    )


def test_bind_helper_leaves_non_managed_optimizer_unchanged() -> None:
    """Capability dispatch is a no-op for ordinary optimizers."""
    param = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([param], lr=0.1)
    wrapper = SimpleNamespace(optimizer=optimizer)
    original_groups = optimizer.param_groups

    assert bind_gpu_staged_adamw(wrapper) == 0
    assert optimizer.param_groups is original_groups
    param.grad = torch.tensor([0.25])
    optimizer.step()
    assert param.item() != 1.0


def _compatible_mcore_config() -> SimpleNamespace:
    return SimpleNamespace(
        optimizer="adam",
        use_distributed_optimizer=True,
        bf16=True,
        optimizer_cpu_offload=False,
        use_precision_aware_optimizer=True,
        use_precision_aware_optimizer_no_fp8_or_ds_fp8=True,
        main_params_dtype=torch.float32,
        exp_avg_dtype=torch.float32,
        exp_avg_sq_dtype=torch.float32,
        optimizer_cuda_graph=False,
        fp8_recipe=None,
        lr=1e-3,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_eps=1e-8,
        weight_decay=0.01,
        decoupled_weight_decay=True,
    )


@pytest.mark.parametrize("with_overrides", [False, True])
def test_builder_concurrency_never_mutates_global_adam(
    monkeypatch, with_overrides: bool
) -> None:
    """Concurrent staged/staged and staged/ordinary builds leave Adam untouched."""
    import megatron.core.optimizer as mcore_optimizer

    from areal.engine.megatron_utils import gpu_staged_optimizer as staged_module

    original_adam = mcore_optimizer.Adam
    overrides = {object(): object()} if with_overrides else None

    def run_pair(staged_flags: tuple[bool, bool]) -> None:
        barrier = threading.Barrier(2)

        def fake_builder(config, model, **kwargs):
            del config, model
            assert kwargs.get("config_overrides") is overrides
            barrier.wait(timeout=5)
            return object()

        monkeypatch.setattr(mcore_optimizer, "get_megatron_optimizer", fake_builder)
        monkeypatch.setattr(
            staged_module,
            "_replace_metadata_optimizers_with_staged_adamw",
            lambda optimizer, mcore_config, staged_config: 1,
        )
        monkeypatch.setattr(staged_module, "bind_gpu_staged_adamw", lambda _: 1)

        def build(staged: bool):
            if staged:
                return get_megatron_optimizer_with_gpu_staged_adamw(
                    _compatible_mcore_config(),
                    [torch.nn.Identity()],
                    GPUStagedAdamWConfig(buffer_count=1, bucket_size_mb=1),
                    config_overrides=overrides,
                )
            return mcore_optimizer.get_megatron_optimizer(
                _compatible_mcore_config(),
                [torch.nn.Identity()],
                config_overrides=overrides,
            )

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(build, staged_flags))
        assert len(results) == 2
        assert mcore_optimizer.Adam is original_adam

    run_pair((True, True))
    run_pair((True, False))
    run_pair((False, False))


@pytest.mark.parametrize("stub_flags", [(), (True,), (True, True), (True, False)])
def test_builder_preserves_all_stub_pipeline_optimizer(monkeypatch, stub_flags):
    """A frozen pipeline rank keeps MCore's stubs; malformed real leaves fail."""
    import megatron.core.optimizer as mcore_optimizer

    leaves = [
        SimpleNamespace(optimizer=None, is_stub_optimizer=stub) for stub in stub_flags
    ]
    optimizer = (
        leaves[0]
        if len(leaves) == 1
        else SimpleNamespace(
            chained_optimizers=leaves, is_stub_optimizer=all(stub_flags)
        )
    )
    monkeypatch.setattr(
        mcore_optimizer, "get_megatron_optimizer", lambda *args, **kwargs: optimizer
    )

    def build():
        return get_megatron_optimizer_with_gpu_staged_adamw(
            _compatible_mcore_config(), [torch.nn.Identity()], _tiny_config()
        )

    if all(stub_flags):
        assert build() is optimizer
        assert all(leaf.optimizer is None for leaf in leaves)
    else:
        with pytest.raises(RuntimeError, match="managed distributed optimizer"):
            build()


@pytest.mark.parametrize("fp32_size", [2, 4])
def test_mixed_adamw_checkpoint_matches_final_shard_order(fp32_size):
    # Buffer order is BF16 first, but the optimizer groups FP32 shards first.
    low = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    high = torch.nn.Parameter(torch.zeros(fp32_size))
    low_shard, high_shard = low.detach(), high.detach()
    leaf = SimpleNamespace(
        optimizer=SimpleNamespace(param_groups=[{"params": [high_shard, low_shard]}]),
        gbuf_ranges=[
            {
                torch.float32: [
                    {"param_map": {}},
                    {
                        "param_map": {
                            p: {"param": SimpleNamespace(size=p.numel())}
                            for p in (high, low)
                        }
                    },
                ]
            }
        ],
        model_param_group_index_map={low: (0, 0), high: (0, 1)},
        model_fp32_groups=[[high]],
        model_float16_groups=[[low]],
        shard_fp32_groups=[[high_shard]],
        shard_float16_groups=[[low_shard]],
    )
    _align_staged_param_indices(leaf)
    assert leaf.model_param_group_index_map == {low: (0, 1), high: (0, 0)}
    leaf.shard_fp32_groups[0][0] = high_shard.clone()
    with pytest.raises(RuntimeError, match="identity"):
        _align_staged_param_indices(leaf)
    leaf.shard_fp32_groups[0][0] = high_shard
    leaf.gbuf_ranges[0][torch.float32][1]["param_map"][high]["param"].size += 1
    with pytest.raises(RuntimeError, match="size"):
        _align_staged_param_indices(leaf)


def test_staged_adamw_preserves_fp32_view_shard(monkeypatch):
    """MCore slices FP32 parameters without detach and writes grads on that view."""
    import megatron.core.optimizer as mcore_optimizer

    from areal.engine.megatron_utils import gpu_staged_optimizer as staged_module

    param = torch.nn.Parameter(torch.arange(4, dtype=torch.float32))

    def build(config, model):
        shard = param.view(-1)[1:3]
        inner = SimpleNamespace(param_groups=[{"params": [shard]}], state={})
        return SimpleNamespace(optimizer=inner, shard_fp32_groups=[[shard]])

    monkeypatch.setattr(mcore_optimizer, "get_megatron_optimizer", build)
    monkeypatch.setattr(staged_module, "bind_gpu_staged_adamw", lambda _: 1)
    with torch.enable_grad():
        wrapper = get_megatron_optimizer_with_gpu_staged_adamw(
            _compatible_mcore_config(), [torch.nn.Identity()], _tiny_config()
        )
        assert torch.is_grad_enabled()
        param.sum().backward()
    shard = wrapper.shard_fp32_groups[0][0]
    assert shard.is_leaf
    shard.decoupled_grad = param.grad[1:3]
    owned = wrapper.optimizer.param_groups[0]["params"][0]
    assert owned is shard
    assert owned.data_ptr() == param[1:].data_ptr()
    torch.testing.assert_close(owned.decoupled_grad, torch.ones(2), rtol=0, atol=0)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for staged AdamW")
@pytest.mark.parametrize(
    "first,second", [(torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16)]
)
def test_mixed_moment_checkpoint_matches_uninterrupted_step(first, second):
    def build(initial):
        param = torch.nn.Parameter(initial.detach().clone())
        optimizer = GPUStagedAdamW(
            [param],
            staged_config=_tiny_config(bucket_numel=8),
            lr=1e-3,
            exp_avg_dtype=first,
            exp_avg_sq_dtype=second,
        )
        optimizer.bind_owned_params(optimizer.param_groups)
        return param, optimizer

    param, live = build(torch.randn(19, device="cuda", dtype=torch.bfloat16))
    param.decoupled_grad = torch.randn_like(param)
    live.step()
    live.drain()
    other, resumed = build(param)
    resumed.begin_checkpoint_load()
    resumed.load_state_dict(live.state_dict())
    resumed.complete_checkpoint_load()
    assert resumed.cpu_slabs.exp_avg.dtype == first
    assert resumed.cpu_slabs.exp_avg_sq.dtype == second

    grad = torch.randn_like(param)
    for p, optimizer in ((param, live), (other, resumed)):
        p.decoupled_grad = grad.clone()
        optimizer.step()
        optimizer.drain()
    torch.testing.assert_close(param, other, rtol=0, atol=0)
    for key in ("master_param", "exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(
            live.state[param][key], resumed.state[other][key], rtol=0, atol=0
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("exp_avg_dtype", torch.float16),
        ("exp_avg_sq_dtype", torch.float16),
        ("use_precision_aware_optimizer_no_fp8_or_ds_fp8", False),
    ],
)
def test_invalid_staging_config_fails_before_collectives(monkeypatch, field, value):
    config = _compatible_mcore_config()
    setattr(config, field, value)
    monkeypatch.setattr(
        "megatron.core.optimizer.get_megatron_optimizer",
        lambda *_: pytest.fail("entered MCore"),
    )
    with pytest.raises(ValueError, match="moments|incompatible"):
        get_megatron_optimizer_with_gpu_staged_adamw(
            config, [torch.nn.Identity()], _tiny_config()
        )


@pytest.mark.parametrize(
    "predicate",
    [
        "fp8_utils.is_float8tensor",
        "fp8_utils.is_grouped_tensor_with_quantized_storage",
        "fp4_utils.is_nvfp4tensor",
    ],
)
def test_staged_rejects_quantized_storage_without_recipe(monkeypatch, predicate):
    monkeypatch.setattr(f"megatron.core.{predicate}", lambda _: True)
    with pytest.raises(ValueError, match="quantized parameter storage"):
        get_megatron_optimizer_with_gpu_staged_adamw(
            _compatible_mcore_config(), [torch.nn.Linear(1, 1)], _tiny_config()
        )


@pytest.fixture
def cpu_slab_optimizer():
    # Exercise MCore's per-parameter reads with CPU views instead of CUDA staging.
    params = [torch.nn.Parameter(torch.zeros(1)) for _ in range(8)]
    optimizer = GPUStagedAdamW(params)
    slabs = AdamWCPUSlabs(
        *(torch.arange(len(params), dtype=torch.float32) for _ in range(3))
    )
    optimizer.cpu_slabs = slabs
    optimizer._layouts = tuple(_ParamLayout(p, 0, i, 1) for i, p in enumerate(params))
    optimizer._runtime.bind(capacity=None, device=None)
    optimizer._bound = True
    for i, param in enumerate(params):
        optimizer.state[param] = {
            "master_param": slabs.master[i : i + 1],
            "exp_avg": slabs.exp_avg[i : i + 1],
            "exp_avg_sq": slabs.exp_avg_sq[i : i + 1],
        }
    return optimizer, params


def test_dcp_validates_staged_state_once_per_save(cpu_slab_optimizer):
    optimizer, params = cpu_slab_optimizer
    leaf = SimpleNamespace(
        optimizer=optimizer,
        config=_compatible_mcore_config(),
        model_param_group_index_map={p: (0, i) for i, p in enumerate(params)},
    )
    with patch.object(
        optimizer, "prepare_checkpoint_save", wraps=optimizer.prepare_checkpoint_save
    ) as prepare:
        for save in (1, 2):
            optimizer.state_dict()
            for param in params:
                tensors = DistributedOptimizer._get_main_param_and_optimizer_states(
                    leaf, param
                )
                state = optimizer.state[param]
                assert tensors["param"] is state["master_param"]
                assert tensors["exp_avg"] is state["exp_avg"]
                assert tensors["exp_avg_sq"] is state["exp_avg_sq"]
            assert prepare.call_count == save


def test_direct_read_drains_and_rejects_failed_load(cpu_slab_optimizer):
    optimizer, params = cpu_slab_optimizer
    optimizer._runtime.residency = "STEP_ACTIVE"
    optimizer.get_unscaled_state(params[0], "master_param")
    assert optimizer.residency == "CPU_RESIDENT"

    optimizer.mark_checkpoint_load_failed(ValueError("bad checkpoint"))
    with pytest.raises(RuntimeError, match="failed checkpoint load"):
        optimizer.get_unscaled_state(params[0], "master_param")


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for staged AdamW")
def test_master_writer_preserves_complete_matrix_and_skips_bf16_writeback() -> None:
    """A matrix crossing the old bucket boundary is updated and consumed once."""
    torch.manual_seed(21)
    params = [
        torch.nn.Parameter(torch.randn(n, device="cuda", dtype=torch.bfloat16))
        for n in (5, 7, 9)
    ]
    references = [torch.nn.Parameter(p.detach().float()) for p in params]
    kwargs = dict(lr=0.003, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.1)
    staged = GPUStagedAdamW(
        params, staged_config=_tiny_config(bucket_numel=8), **kwargs
    )
    staged.bind_owned_params(staged.param_groups)
    baseline = torch.optim.AdamW(references, **kwargs)
    written = []
    staged.set_master_writers(
        {params[1]: lambda master: written.append(master.clone())}
    )
    # The selected BF16 storage is absent during the step, as in the FP8 adapter.
    storage = params[1].untyped_storage()
    size = storage.nbytes()
    storage.resize_(0)
    for step in range(3):
        for param, reference in zip(params, references, strict=True):
            grad = torch.randn(param.shape, device="cuda")
            param.decoupled_grad = grad
            reference.grad = grad
        staged.step()
        baseline.step()
        staged.drain()
        assert len(written) == step + 1
        assert storage.nbytes() == 0
        torch.testing.assert_close(written[-1], references[1], rtol=2e-6, atol=2e-6)
        for index in (0, 2):
            torch.testing.assert_close(
                params[index], references[index].bfloat16(), rtol=0, atol=0
            )
        for param, reference in zip(params, references, strict=True):
            torch.testing.assert_close(
                staged.state[param]["master_param"],
                reference.detach().cpu(),
                rtol=2e-6,
                atol=2e-6,
            )
    storage.resize_(size)
    staged.set_master_writers({})
    staged.step()
    baseline.step()
    staged.drain()
    assert len(written) == 3
    torch.testing.assert_close(params[1], references[1].bfloat16(), rtol=0, atol=0)
    with pytest.raises(ValueError, match="fitting one staging slot"):
        staged.set_master_writers({params[2]: lambda master: None})


def test_oversized_whole_parameter_rejected_before_planning():
    from areal.engine.megatron_utils.gpu_staged_optimizer import _ParamLayout

    param = torch.nn.Parameter(torch.ones(9))
    with pytest.raises(ValueError, match="exceeds the staging bucket"):
        GPUStagedAdamW._build_units([_ParamLayout(param, 0, 0, 9)], 8, {id(param)})


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for staged AdamW")
def test_master_writer_removal_after_restore_preserves_slot_capacity():
    params = [torch.nn.Parameter(torch.ones(5, device="cuda")) for _ in range(2)]
    staged = GPUStagedAdamW(params, staged_config=_tiny_config(bucket_numel=8))
    staged.bind_owned_params(staged.param_groups)
    staged.set_master_writers({params[1]: lambda master: None})
    staged.offload_to_cpu()
    staged.restore_from_cpu()
    staged.set_master_writers({})
    for param in params:
        param.decoupled_grad = torch.ones_like(param)
    staged.step()
    staged.drain()
    assert all(slot.master.numel() == 8 for slot in staged._slots)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for staged AdamW")
def test_partial_writer_unit_fails_with_runtime_error():
    param = torch.nn.Parameter(torch.ones(9, device="cuda", dtype=torch.bfloat16))
    staged = GPUStagedAdamW([param], staged_config=_tiny_config(bucket_numel=8))
    staged.bind_owned_params(staged.param_groups)
    # Simulate a stale writer paired with a split layout, past the public guard.
    staged._master_writers[id(param)] = lambda master: pytest.fail("partial write")
    param.decoupled_grad = torch.ones_like(param, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="complete parameter in one staging slot"):
        staged.step()
