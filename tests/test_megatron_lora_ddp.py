# SPDX-License-Identifier: Apache-2.0

"""LoRA adapters must be known to Megatron DDP, or their gradients stay rank-local."""

import copy
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist

from tests.utils import get_model_path

from areal.api import FinetuneSpec
from areal.api.alloc_mode import ModelAllocation
from areal.api.cli_args import MegatronEngineConfig, TrainEngineConfig
from areal.utils.network import find_free_ports

pytest.importorskip("mbridge")
pytest.importorskip("megatron.core")

from areal.engine import megatron_engine as engine_module  # noqa: E402
from areal.engine.megatron_engine import MegatronEngine  # noqa: E402
from areal.engine.megatron_utils.qwen3_vl_token_mask import (  # noqa: E402
    install_qwen3_vl_token_mask,
)
from areal.models.mcore import registry  # noqa: E402

CUDA_AVAILABLE = torch.cuda.is_available()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA not available")
def test_lora_engine_registers_every_adapter_in_ddp(monkeypatch):
    model_path = get_model_path(
        "/storage/openpsi/models/Qwen__Qwen3-0.6B/", "Qwen/Qwen3-0.6B"
    )
    for name, value in {
        "WORLD_SIZE": "1",
        "RANK": "0",
        "LOCAL_RANK": "0",
        "MASTER_ADDR": "localhost",
        "MASTER_PORT": str(find_free_ports(1)[0]),
    }.items():
        monkeypatch.setenv(name, value)
    engine = MegatronEngine(
        TrainEngineConfig(
            backend="megatron:d1",
            experiment_name="test",
            trial_name="test",
            path=model_path,
            optimizer=None,
            use_lora=True,
            megatron=MegatronEngineConfig(bridge_type="megatron-bridge"),
        )
    )
    engine.create_process_group(ModelAllocation.from_str("megatron:d1").parallel)
    try:
        engine.initialize(
            addr=None,
            ft_spec=FinetuneSpec(
                total_train_epochs=1, dataset_size=128, train_batch_size=8
            ),
        )
        registered = {
            param for chunk in engine.model for param in chunk.param_to_bucket_group
        }
        trainable = {
            name: param
            for name, param in engine.model.named_parameters()
            if param.requires_grad
        }

        assert trainable and all(".adapter." in name for name in trainable)
        assert [name for name, p in trainable.items() if p not in registered] == []
    finally:
        engine.destroy()
        assert not dist.is_initialized()


def test_make_mcore_model_pre_wrap_hook_keeps_registered_hooks():
    hooks = []
    provide = mock.Mock(return_value=[])
    provider = SimpleNamespace(
        freeze_vision_model=False,
        freeze_vision_projection=False,
        gradient_accumulation_fusion=True,
        register_pre_wrap_hook=hooks.append,
        finalize=lambda: None,
        provide_distributed_model=provide,
    )

    def lora_hook(model):
        return model

    with mock.patch.multiple(
        registry.mpu,
        get_tensor_model_parallel_world_size=lambda: 1,
        get_pipeline_model_parallel_world_size=lambda: 1,
        get_context_parallel_world_size=lambda: 1,
        get_expert_model_parallel_world_size=lambda: 1,
        get_expert_tensor_parallel_world_size=lambda: 1,
    ):
        registry.make_mcore_model(
            hf_config=SimpleNamespace(model_type="qwen3_vl"),
            tf_config=SimpleNamespace(params_dtype=None, fp16=False, bf16=True),
            mcore_config=MegatronEngineConfig(bridge_type="megatron-bridge"),
            bridge=SimpleNamespace(to_megatron_provider=lambda load_weights: provider),
            bridge_type="megatron-bridge",
            use_lora=True,
            pre_wrap_hook=lora_hook,
        )

    assert hooks == [install_qwen3_vl_token_mask, lora_hook]
    # An explicit pre_wrap_hook would replace the registered hooks.
    assert "pre_wrap_hook" not in provide.call_args.kwargs


def test_lora_hook_deepcopy_does_not_copy_engine():
    """Some MoE layers deepcopy the provider, including its hooks."""
    engine = MegatronEngine.__new__(MegatronEngine)
    engine.bridge_cls = "megatron-bridge"
    engine.config = SimpleNamespace(target_modules=[], lora_rank=4, lora_alpha=4)

    hook = engine._create_megatron_bridge_lora_hook()

    assert copy.deepcopy(hook) is hook


@pytest.mark.parametrize("registered", [True, False])
def test_lora_param_without_ddp_buffer_raises(monkeypatch, registered):
    class _DDP(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            for param in module.parameters():
                if param.requires_grad:
                    param.main_grad = torch.zeros_like(param)

    monkeypatch.setattr(engine_module, "DDP", _DDP)
    layer = torch.nn.Linear(2, 2).requires_grad_(False)
    adapter = torch.nn.Linear(2, 2, bias=False)
    engine = MegatronEngine.__new__(MegatronEngine)
    if registered:
        layer.adapter = adapter
        engine.model = [_DDP(layer)]
        engine._check_lora_params_in_ddp()
    else:
        engine.model = [_DDP(layer)]
        layer.adapter = adapter
        with pytest.raises(RuntimeError, match="module.adapter.weight"):
            engine._check_lora_params_in_ddp()
