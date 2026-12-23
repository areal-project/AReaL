import json
import os
import time
from contextlib import nullcontext
from importlib.metadata import version as get_version
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, call

import pytest
import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from tests.utils import get_model_path

from areal.api import FinetuneSpec, SaveLoadMeta
from areal.api.alloc_mode import ModelAllocation
from areal.api.cli_args import (
    MegatronEngineConfig,
    OptimizerConfig,
    TrainEngineConfig,
)
from areal.engine import MegatronEngine
from areal.infra.platforms import current_platform
from areal.models.mcore.bailing_v3_bridge import BailingV3Bridge
from areal.utils import logging

logger = logging.getLogger("TestMegatronEngine")

VOCAB_SIZE = 100
MODEL_PATH = get_model_path(
    "/storage/openpsi/models/Qwen__Qwen3-0.6B/", "Qwen/Qwen3-0.6B"
)


@pytest.fixture(scope="module")
def mock_input(
    batch_size=5,
    min_seqlen=10,
    max_seqlen=20,
    device=current_platform.device_type,
) -> dict[str, Any]:
    """Create mock padded input data (same format for huggingface) for testing.
    Returns a dict with input_ids, attention_mask, and position_ids.
    """
    pad_token_id = 0
    seqlens = torch.randint(
        min_seqlen, max_seqlen, (batch_size,), dtype=torch.int, device=device
    )
    max_seqlen = int(max(seqlens))
    input_ids = torch.randint(
        0, VOCAB_SIZE, (batch_size, max_seqlen), dtype=torch.long, device=device
    )
    attn_mask = torch.zeros((batch_size, max_seqlen), dtype=torch.bool, device=device)

    attn_mask[
        torch.arange(0, max_seqlen, device=device).unsqueeze(0) < seqlens.unsqueeze(1)
    ] = 1
    input_ids.masked_fill_(~attn_mask, pad_token_id)

    return dict(
        input_ids=input_ids,
        attention_mask=attn_mask,
    )


def mock_loss_fn(
    logprobs: torch.Tensor,
    entropy: torch.Tensor,
    input_data: dict,
    **kwargs,
) -> torch.Tensor:
    """Mock loss function for testing."""
    return torch.mean(logprobs)


def test_mark_duplicated_params_clears_tp_metadata_for_replicated_params():
    model = torch.nn.Module()

    duplicated_linear = torch.nn.Linear(2, 2, bias=False)
    duplicated_linear.tp_size = 1
    duplicated_linear.weight.tensor_model_parallel = True

    expert_linear = torch.nn.Linear(2, 2, bias=False)
    expert_linear.tp_size = 1
    expert_linear.weight.tensor_model_parallel = True

    sharded_linear = torch.nn.Linear(2, 2, bias=False)
    sharded_linear.tp_size = 4
    sharded_linear.weight.tensor_model_parallel = True

    model.add_module("duplicated_linear", duplicated_linear)
    model.add_module("moe_expert_linear", expert_linear)
    model.add_module("sharded_linear", sharded_linear)

    engine = type("DummyEngine", (), {"model": [model]})()

    MegatronEngine._mark_duplicated_params(engine)

    assert duplicated_linear.weight._is_duplicated
    assert not duplicated_linear.weight.tensor_model_parallel

    assert not hasattr(expert_linear.weight, "_is_duplicated")
    assert expert_linear.weight.tensor_model_parallel

    assert not hasattr(sharded_linear.weight, "_is_duplicated")
    assert sharded_linear.weight.tensor_model_parallel


def test_native_mbridge_save_finalizes_hf_config(monkeypatch, tmp_path):
    """The native mbridge saver runs the shared rank-zero HF finalizer."""
    engine = MegatronEngine.__new__(MegatronEngine)
    engine.model = [object()]
    engine.bridge_cls = "mbridge"
    engine.mcore_config = SimpleNamespace(use_mbridge_save=True)
    engine.config = SimpleNamespace(is_critic=False, path="/models/source")
    engine.bridge = Mock(safetensor_io=object(), prepare_hf_export=None)
    engine.process_group_initialized = True
    engine._cpu_group = object()

    finalize = Mock()
    source_config = {"model_type": "runtime_only", "torch_dtype": "bfloat16"}
    snapshot = Mock(return_value=source_config)
    monkeypatch.setattr(
        "areal.engine.megatron_engine.finalize_hf_export",
        finalize,
    )
    monkeypatch.setattr(
        "areal.engine.megatron_engine.load_hf_config_snapshot",
        snapshot,
    )
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "barrier", lambda **_kwargs: None)
    monkeypatch.setattr(dist, "broadcast_object_list", Mock())
    monkeypatch.setattr("areal.engine.megatron_engine.current_platform", Mock())

    engine._save_model_to_hf(str(tmp_path), base_model_path=str(tmp_path))

    snapshot.assert_called_once_with(str(tmp_path))
    engine.bridge.save_weights.assert_called_once_with(
        models=engine.model,
        weights_path=str(tmp_path),
    )
    finalize.assert_called_once_with(
        engine.bridge.hf_config,
        str(tmp_path),
        source_model_path=str(tmp_path),
        source_config=source_config,
    )


def test_bailing_v3_mbridge_declared_mtp_is_scrubbed(tmp_path):
    """Bailing V3 declares MTP in HF config but intentionally drops its head."""
    engine = MegatronEngine.__new__(MegatronEngine)
    engine.bridge_cls = "mbridge"
    engine.mcore_config = SimpleNamespace(enable_mtp=False)
    engine.logger = Mock()
    engine.bridge = Mock(spec=BailingV3Bridge)
    engine.hf_config = SimpleNamespace(num_nextn_predict_layers=1)
    with open(tmp_path / "config.json", "w") as f:
        json.dump({"num_nextn_predict_layers": 1}, f)

    assert engine._mtp_head_dropped
    engine._scrub_mtp_from_saved_config(str(tmp_path))

    with open(tmp_path / "config.json") as f:
        assert json.load(f)["num_nextn_predict_layers"] == 0


def test_bailing_v3_bridge_rejects_virtual_pipeline_parallelism(monkeypatch):
    """Bailing V3 fails before model construction when VPP is requested."""
    engine = MegatronEngine.__new__(MegatronEngine)
    engine.bridge_cls = "mbridge"
    engine.config = SimpleNamespace(path="organization/ling-v3")
    engine.mcore_config = SimpleNamespace(
        enable_mtp=False, virtual_pipeline_parallel_size=2
    )
    monkeypatch.setattr(
        "areal.engine.megatron_engine.PretrainedConfig.from_pretrained",
        lambda *_args, **_kwargs: SimpleNamespace(
            architectures=["BailingMoeV3ForCausalLM"]
        ),
    )

    with pytest.raises(ValueError, match="does not support virtual pipeline"):
        engine._build_hf_mcore_bridge()


def test_bailing_v3_bridge_rejects_mtp_construction(monkeypatch):
    """Bailing V3 cannot claim an MTP head that its mbridge never constructs."""
    engine = MegatronEngine.__new__(MegatronEngine)
    engine.bridge_cls = "mbridge"
    engine.config = SimpleNamespace(path="organization/ling-v3")
    engine.mcore_config = SimpleNamespace(
        enable_mtp=True, virtual_pipeline_parallel_size=1
    )
    monkeypatch.setattr(
        "areal.engine.megatron_engine.PretrainedConfig.from_pretrained",
        lambda *_args, **_kwargs: SimpleNamespace(
            architectures=["BailingMoeV3ForCausalLM"]
        ),
    )

    with pytest.raises(ValueError, match="does not support enable_mtp"):
        engine._build_hf_mcore_bridge()


def test_dcp_save_waits_for_async_save_when_requested(tmp_path):
    engine = MegatronEngine.__new__(MegatronEngine)
    engine._weight_residency = None
    engine._offload_aware_context = MagicMock(return_value=nullcontext())
    engine.checkpointer = MagicMock()
    meta = SaveLoadMeta(
        path=str(tmp_path / "checkpoint"),
        weight_format="dcp",
        with_optim=True,
        wait_for_async_save=True,
    )

    engine.save(meta)

    assert engine.checkpointer.method_calls == [
        call.save_checkpoint(meta.path, with_optimizer=True),
        call.wait_async_saves(),
    ]


def test_dcp_save_does_not_wait_after_schedule_failure(tmp_path):
    engine = MegatronEngine.__new__(MegatronEngine)
    engine._weight_residency = None
    engine._offload_aware_context = MagicMock(return_value=nullcontext())
    engine.checkpointer = MagicMock()
    engine.checkpointer.save_checkpoint.side_effect = RuntimeError("save failed")
    meta = SaveLoadMeta(
        path=str(tmp_path / "checkpoint"),
        weight_format="dcp",
        with_optim=True,
        wait_for_async_save=True,
    )

    with pytest.raises(RuntimeError, match="save failed"):
        engine.save(meta)

    engine.checkpointer.wait_async_saves.assert_not_called()


def test_dcp_save_does_not_wait_when_not_requested(tmp_path):
    engine = MegatronEngine.__new__(MegatronEngine)
    engine._weight_residency = None
    engine._offload_aware_context = MagicMock(return_value=nullcontext())
    engine.checkpointer = MagicMock()
    meta = SaveLoadMeta(
        path=str(tmp_path / "checkpoint"),
        weight_format="dcp",
        with_optim=True,
    )

    engine.save(meta)

    engine.checkpointer.wait_async_saves.assert_not_called()


# Cannot use a "module" scope since process groups can only be initialized once.
@pytest.fixture
def engine():
    logger.info(f"megatron.core version={get_version('megatron.core')}")
    os.environ.update(
        {
            "WORLD_SIZE": "1",
            "RANK": "0",
            "LOCAL_RANK": "0",
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": "7777",
        }
    )
    config = TrainEngineConfig(
        backend="fsdp:d1",
        experiment_name="test",
        trial_name="test",
        path=MODEL_PATH,
        optimizer=OptimizerConfig(),
        megatron=MegatronEngineConfig(),
    )
    alloc_mode = ModelAllocation.from_str("fsdp:d1p1t1")
    ft_spec = FinetuneSpec(total_train_epochs=1, dataset_size=128, train_batch_size=8)
    engine = MegatronEngine(config)
    engine.create_process_group(alloc_mode.parallel)
    engine.initialize(addr=None, ft_spec=ft_spec)
    logger.info(f"mcore GPTModel initialized: {engine.model}")
    engine.get_device_stats().log("initialize")
    try:
        yield engine
    finally:
        engine.destroy()
        assert not dist.is_initialized()


def test_simple_forward(engine, mock_input):
    engine.eval()
    result = engine.forward(mock_input)
    logger.info(f"Forward done, result: {result}")


def test_simple_train(engine, mock_input):
    engine.train()
    train_result = engine.train_batch(
        mock_input,
        loss_fn=mock_loss_fn,
        loss_weight_fn=lambda x: torch.tensor(1.0, device=engine.device),
    )
    engine.step_lr_scheduler()
    logger.info(f"Train done, result={train_result}")


@torch.no_grad()
def test_hf_save_load_weights(tmp_path_factory, engine, mock_input):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    path = tmp_path_factory.mktemp("hf_engine_test")
    save_load_meta = SaveLoadMeta(
        path=path,
        weight_format="hf",
        tokenizer=tokenizer,
        with_optim=False,
        base_model_path=None,
    )

    old = engine.forward(input_=mock_input)
    start = time.perf_counter()
    engine.save(save_load_meta)
    logger.info(f"Save done, time cost: {time.perf_counter() - start:.4f} seconds.")
    with open(path / "config.json") as f:
        saved_config = json.load(f)
    assert saved_config["model_type"] == engine.hf_config.model_type
    for name, param in engine.model.named_parameters():
        param.zero_()

    start = time.perf_counter()
    engine.load(save_load_meta)
    logger.info(f"Load done, time cost: {time.perf_counter() - start:.4f} seconds.")
    new = engine.forward(input_=mock_input)
    assert torch.allclose(old, new)


@torch.no_grad()
@pytest.mark.slow
def test_dcp_save_load_weights(tmp_path_factory, engine, mock_input):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    path = tmp_path_factory.mktemp("megatron_engine_dcp_test")
    save_load_meta = SaveLoadMeta(
        path=path,
        weight_format="dcp",
        tokenizer=tokenizer,
        with_optim=True,
        base_model_path=None,
    )

    old = engine.forward(input_=mock_input)
    start = time.perf_counter()
    engine.save(save_load_meta)
    logger.info(f"Save done, time cost: {time.perf_counter() - start:.4f} seconds.")
    for name, param in engine.model.named_parameters():
        param.zero_()

    start = time.perf_counter()
    engine.load(save_load_meta)
    logger.info(f"Load done, time cost: {time.perf_counter() - start:.4f} seconds.")
    new = engine.forward(input_=mock_input)
    assert torch.allclose(old, new)


@pytest.mark.parametrize("sequence_parallel,expected", [(True, 64), (False, 256)])
def test_weftmoe_token_capacity_includes_padding_and_effective_parallelism(
    monkeypatch, sequence_parallel, expected
):
    from areal.engine import megatron_engine as mod

    engine = MegatronEngine.__new__(MegatronEngine)
    engine.model = [object()]
    engine.config = SimpleNamespace(
        mb_spec=SimpleNamespace(max_tokens_per_mb=257), pad_to_maximum=False
    )
    engine.enable_fp8 = False
    monkeypatch.delenv("WEFTMOE_FP8", raising=False)
    monkeypatch.setattr(mod.mpu, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(mod.mpu, "get_context_parallel_world_size", lambda: 2)
    monkeypatch.setattr(
        mod,
        "get_model_config",
        lambda chunk: SimpleNamespace(sequence_parallel=sequence_parallel),
    )
    assert engine._weftmoe_token_capacity() == expected
    engine.config.mb_spec.max_tokens_per_mb = None
    with pytest.raises(ValueError, match="max_tokens_per_mb"):
        engine._weftmoe_token_capacity()


@pytest.mark.parametrize(
    "optimizer,staged,ddp,lora",
    [
        (None, True, True, False),
        ("sgd", True, True, False),
        ("adam", False, True, False),
        ("adam", True, False, False),
        ("adam", True, True, True),
    ],
)
def test_weftmoe_fp8_requires_bound_distributed_adamw(
    monkeypatch, optimizer, staged, ddp, lora
):
    engine = MegatronEngine.__new__(MegatronEngine)
    engine.config = SimpleNamespace(use_lora=lora)
    engine.optimizer_config = SimpleNamespace(type=optimizer) if optimizer else None
    engine.mcore_config = SimpleNamespace(
        cpu_staged_offload=SimpleNamespace(enabled=staged),
        ddp=SimpleNamespace(use_distributed_optimizer=ddp),
    )
    monkeypatch.setenv("AREAL_USE_WEFTMOE", "1")
    monkeypatch.setenv("WEFTMOE_FP8", "1")
    with pytest.raises(
        ValueError, match="use_lora" if lora else "distributed CPU-staged AdamW"
    ):
        engine._weftmoe_token_capacity()


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("awex", [False, True])
@pytest.mark.parametrize("operation", ["save", "failed_save", "load", "failed_load"])
def test_weftmoe_checkpoint_materializes_inside_lease_and_cleans_up(
    tmp_path, monkeypatch, awex, operation, fp8
):
    from contextlib import contextmanager

    engine = MegatronEngine.__new__(MegatronEngine)
    events = []

    @contextmanager
    def lease(**kwargs):
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    def record(name):
        events.append(name)

    def materialize():
        assert events[-1] == "enter"
        primary.materialized = True
        record("materialize")

    def discard():
        primary.materialized = False
        record("discard")

    def refresh():
        primary.materialized = False
        record("refresh")

    primary = SimpleNamespace(
        materialized=False, refresh=refresh, discard_materialized=discard
    )
    engine._weftmoe_adapter = SimpleNamespace(
        _masters=primary,
        master_weights=primary if fp8 else None,
        weights_updated=refresh,
        restore_bf16_weights=materialize,
        release_bf16_weights=discard,
    )
    engine._weight_residency = (
        SimpleNamespace(checkpoint_residency=lease, release_grad_memory=lambda: None)
        if awex
        else None
    )
    engine._assert_checkpoint_model_resident = lambda: record("check")
    engine._offload_aware_context = lease

    def checkpoint(*args, **kwargs):
        assert primary.materialized
        record("io")
        if operation.startswith("failed"):
            raise OSError("checkpoint error")

    engine.checkpointer = SimpleNamespace(
        save_checkpoint=checkpoint,
        load_checkpoint=checkpoint,
        wait_async_saves=lambda: record("wait"),
    )
    monkeypatch.setattr(current_platform, "clear_memory", lambda: None)
    method = engine.save if operation.endswith("save") else engine.load
    with (
        pytest.raises(OSError, match="checkpoint error")
        if operation.startswith("failed")
        else nullcontext()
    ):
        method(SaveLoadMeta(path=str(tmp_path), weight_format="dcp", with_optim=True))
    assert events == ["enter", "materialize"] + (["check"] if awex else []) + ["io"] + (
        ["wait"] if operation == "save" else []
    ) + (["refresh"] if operation == "load" else ["discard"]) + ["exit"]


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("failure", ["init", "convert", "group"])
def test_awex_publish_restores_bf16_only_after_residency(monkeypatch, fp8, failure):
    from areal.engine.awex.adapters import megatron_adapter as mod
    from areal.engine.awex.adapters.megatron_adapter import AwexMegatronAdapter

    events = []
    weft = SimpleNamespace(
        master_weights=object() if fp8 else None,
        restore_bf16_weights=lambda: events.append("materialize"),
        release_bf16_weights=lambda: events.append("release"),
    )
    awex = object.__new__(AwexMegatronAdapter)
    awex._legacy_meta_server_client = object()
    awex._pending_ipc_export = None
    awex._engine = SimpleNamespace(_weftmoe_adapter=weft)
    awex._prepare_residency_for_publish = lambda: events.append("resident")

    def fail(*args):
        events.append(failure)
        raise RuntimeError("end of test")

    awex._lazy_initialize_legacy_colocate = fail if failure == "init" else lambda: None
    awex.get_local_shard_parameters = fail if failure == "convert" else lambda: {}
    monkeypatch.setattr(mod, "cuda_ipc_allocation", nullcontext)
    monkeypatch.setattr(mod, "group_tensors_by_shape_and_dtype", fail)
    monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: None)
    with pytest.raises(RuntimeError, match="end of test"):
        awex.execute_legacy_colocate_weight_update(1)
    assert events == ["resident"] + (
        [failure] if fp8 else ["materialize", failure, "release"]
    )


def test_weftmoe_offload_without_tms_keeps_runtime(monkeypatch):
    engine = MegatronEngine.__new__(MegatronEngine)
    engine._weight_residency = None
    engine._weftmoe_adapter = Mock()
    engine.is_offload = False
    monkeypatch.setattr("areal.engine.megatron_engine.is_tms_enabled", lambda: False)
    with pytest.raises(RuntimeError, match="enable_offload"):
        engine.offload()
    engine._weftmoe_adapter.suspend.assert_not_called()
    assert not engine.is_offload


@pytest.mark.parametrize("bridge", ["mbridge", "mcore-bridge"])
def test_attention_backend_bridge_construction(monkeypatch, bridge):
    from megatron.core.transformer.enums import AttnBackend

    from areal.engine import megatron_engine as mod

    engine = MegatronEngine.__new__(MegatronEngine)
    engine.bridge_cls = bridge
    engine.config = SimpleNamespace(path="test", gradient_checkpointing=False)
    engine.mcore_config = MegatronEngineConfig(attention_backend="flash")
    engine.enable_tree_training = engine._r3_enabled = False
    engine.dtype = torch.bfloat16
    engine.logger = Mock()
    engine.parallel_strategy = Mock()
    mocked = Mock()
    if bridge == "mbridge":
        from megatron.core.transformer import TransformerConfig

        mocked.TransformerConfigClass = TransformerConfig
        monkeypatch.setattr(
            mod.PretrainedConfig, "from_pretrained", lambda *a, **kw: SimpleNamespace()
        )
        monkeypatch.setattr(
            mod.mbridge.AutoBridge, "from_pretrained", lambda *a, **kw: mocked
        )
    else:
        monkeypatch.setattr(mod, "MCoreBridgeAdapter", mocked)
    engine._build_hf_mcore_bridge()
    if bridge == "mbridge":
        overrides = mocked.set_extra_args.call_args_list[0].kwargs
    else:
        overrides = mocked.call_args.kwargs["transformer_config_overrides"]
    assert overrides["attention_backend"] == AttnBackend.flash


@pytest.mark.parametrize("mode", ["off", "legacy", "current", "pending"])
def test_weftmoe_optimizer_and_terminal_close(monkeypatch, mode):
    events = []
    engine = MegatronEngine.__new__(MegatronEngine)
    engine._dte_runtime_config = SimpleNamespace(enabled=False)

    def step():
        events.append("write")
        return True, 0.5, None

    engine.optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}], step=step)
    engine.model = [object()]
    engine.own_global_group = False
    engine.checkpointer = SimpleNamespace(close=lambda: events.append("checkpoint"))
    monkeypatch.setattr(current_platform, "empty_cache", lambda: None)

    def before_step():
        events.append("prefetch")
        if mode == "pending":
            raise RuntimeError("Outstanding expert gradients")

    if mode != "off":
        adapter = SimpleNamespace(
            weights_updated=lambda: events.append("publish"),
            close=lambda: events.append("close"),
        )
        if mode != "legacy":
            adapter.before_optimizer_step = before_step
            adapter.close_for_destroy = lambda: events.append("destroy")
        engine._weftmoe_adapter = adapter

    if mode == "pending":
        with pytest.raises(RuntimeError, match="Outstanding expert"):
            engine.optimizer_step()
        assert events == ["prefetch"]
        return
    assert engine.optimizer_step()["update_successful"] == 1.0
    engine.destroy()
    expected = {
        "off": ["write", "checkpoint"],
        "legacy": ["write", "publish", "checkpoint", "close"],
        "current": ["prefetch", "write", "publish", "checkpoint", "destroy"],
    }
    assert events == expected[mode]
    assert engine._weftmoe_adapter is None and engine.model is None
