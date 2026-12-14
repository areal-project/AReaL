# SPDX-License-Identifier: Apache-2.0

"""Check AWEX residency and single-GPU recovery of legacy Megatron critics."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist


def test_model_only_dcp_leases_awex_optimizer(monkeypatch) -> None:
    """Keep master weights resident during the load without reading optimizer state."""
    pytest.importorskip("megatron.core")
    pytest.importorskip("mbridge")
    from areal.api import SaveLoadMeta
    from areal.engine.megatron_engine import MegatronEngine
    from areal.engine.megatron_utils import weight_residency

    monkeypatch.setattr(weight_residency, "current_platform", Mock())
    engine = MegatronEngine.__new__(MegatronEngine)
    engine.model = [torch.nn.Linear(4, 1)]
    engine.optimizer = torch.optim.AdamW(engine.model[0].parameters())
    residency = weight_residency.MegatronWeightResidency(engine)
    engine._weight_residency = residency
    monkeypatch.setattr(residency, "_purge_te_cache", Mock())
    residency.release_memory(tags=["optimizer"])

    def check_residency(*args, **kwargs):
        assert not residency.is_released("optimizer")

    engine.checkpointer = Mock()
    engine.checkpointer.load_checkpoint.side_effect = check_residency
    engine.load(SaveLoadMeta(path="checkpoint", weight_format="dcp", with_optim=False))

    engine.checkpointer.load_checkpoint.assert_called_once_with(
        "checkpoint", with_optimizer=False
    )
    assert residency.is_released("optimizer")


@pytest.mark.slow
@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
    reason="Megatron DCP requires a BF16-capable CUDA device",
)
def test_legacy_critic_dcp_model_only_restart(tmp_path: Path) -> None:
    """Restore old critic weights and take the first step with fresh Adam state."""
    pytest.importorskip("megatron.core")
    pytest.importorskip("mbridge")
    from megatron.core import parallel_state as mpu
    from megatron.core import tensor_parallel
    from megatron.core.distributed import DistributedDataParallel as DDP
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
    from megatron.core.transformer import TransformerConfig

    from areal.engine.megatron_utils.checkpointer import MegatronCheckpointManager
    from areal.models.mcore.registry import (
        _install_value_head_on_model,
        _replace_output_layer_with_value_head,
    )

    def make_critic(*, legacy: bool) -> MegatronCheckpointManager:
        # Tiny tied Qwen2 with a 64-element value head.
        config = TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            num_query_groups=2,
            ffn_hidden_size=128,
            add_bias_linear=False,
            add_qkv_bias=True,
            gated_linear_unit=True,
            activation_func=torch.nn.functional.silu,
            normalization="RMSNorm",
            gradient_accumulation_fusion=False,
            bf16=True,
            params_dtype=torch.bfloat16,
        )
        model = GPTModel(
            config,
            get_gpt_layer_local_spec(normalization="RMSNorm"),
            vocab_size=256,
            max_sequence_length=16,
            position_embedding_type="rope",
            share_embeddings_and_output_weights=True,
        ).to(device="cuda", dtype=torch.bfloat16)
        if not legacy:
            _install_value_head_on_model(model, config)
        ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=True)
        wrapped = DDP(config, ddp_config, model)
        if legacy:
            # Before #1950 the head was checkpointed but absent from DDP buckets.
            _replace_output_layer_with_value_head(model, config)
            torch.nn.init.normal_(model.output_layer.weight, std=0.02)
            assert not hasattr(model.output_layer.weight, "main_grad")
        opt_config = OptimizerConfig(
            lr=1e-3,
            weight_decay=0.0,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_distributed_optimizer=True,
        )
        optimizer = get_megatron_optimizer(opt_config, [wrapped])
        return MegatronCheckpointManager(
            torch.nn.ModuleList([wrapped]), optimizer, None
        )

    def step(manager: MegatronCheckpointManager) -> None:
        model = manager.model[0]
        model.zero_grad_buffer()
        manager.optimizer.zero_grad()
        ids = torch.arange(16, device="cuda").unsqueeze(0)
        values = model(input_ids=ids, position_ids=ids, attention_mask=None)
        values.float().square().mean().backward()
        model.finish_grad_sync()
        updated, _, _ = manager.optimizer.step()
        assert updated

    dist.init_process_group(
        "nccl", init_method=(tmp_path / "init").as_uri(), rank=0, world_size=1
    )
    try:
        mpu.initialize_model_parallel()
        tensor_parallel.model_parallel_cuda_manual_seed(17)
        path = tmp_path / "checkpoint"
        path.mkdir()
        old = make_critic(legacy=True)
        step(old)
        assert old.optimizer.state
        old.save_checkpoint(str(path), with_optimizer=True, with_rng=False)

        saved = old.model[0].module
        new = make_critic(legacy=False)
        restored = new.model[0].module
        assert not torch.equal(
            restored.embedding.word_embeddings.weight[-1],
            saved.embedding.word_embeddings.weight[-1],
        )
        new.load_checkpoint(str(path), with_optimizer=False, with_rng=False)
        assert not new.optimizer.state
        head = restored.output_layer.weight
        expected = saved.output_layer.weight
        torch.testing.assert_close(head, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            head.main_param.view_as(head), expected.float(), rtol=0, atol=0
        )

        step(new)
        assert torch.isfinite(head).all() and not torch.equal(head, expected)
        # An unused row with zero weight decay must not revert to its fresh init.
        torch.testing.assert_close(
            restored.embedding.word_embeddings.weight[-1],
            saved.embedding.word_embeddings.weight[-1],
            rtol=0,
            atol=0,
        )
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()
