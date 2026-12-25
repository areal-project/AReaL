import subprocess
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from transformers import Qwen3Config, Qwen3ForCausalLM

from areal.api import FinetuneSpec
from areal.api.alloc_mode import ModelAllocation
from areal.api.cli_args import FSDPEngineConfig
from areal.engine import FSDPEngine
from areal.infra.platforms import current_platform
from areal.utils.network import find_free_ports


def test_memory_efficient_lora_preserves_pretrained_logits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fresh LoRA adapter should leave the pretrained model's output unchanged."""
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        tie_word_embeddings=True,
        attn_implementation="eager",
    )
    reference = Qwen3ForCausalLM(config).eval()
    reference.save_pretrained(tmp_path)
    monkeypatch.setattr("areal.engine.fsdp_engine.load_hf_tokenizer", lambda _: None)
    # Keep process-wide timeouts and CPU affinity unchanged for other tests.
    monkeypatch.setattr(
        "areal.engine.fsdp_engine.patch_dist_group_timeout", lambda _: None
    )
    monkeypatch.setattr(current_platform, "set_numa_affinity", lambda _: None)
    monkeypatch.setenv("LOCAL_RANK", "0")
    engine = FSDPEngine.from_pretrained(
        str(tmp_path),
        "test",
        "lora",
        dtype="float32",
        attn_impl="eager",
        use_lora=True,
        lora_rank=4,
        fsdp=FSDPEngineConfig(memory_efficient_load=True),
    )
    dist.init_process_group(
        current_platform.communication_backend,
        init_method=(tmp_path / "rdzv").as_uri(),
        rank=0,
        world_size=1,
    )
    try:
        engine.create_process_group()
        engine.initialize(None, FinetuneSpec(1, 1, 1))
        trainable = [
            name for name, p in engine.model.named_parameters() if p.requires_grad
        ]
        assert trainable and all("lora_" in name for name in trainable)
        engine.model.eval()
        ids = torch.tensor([[1, 2, 3, 4]], device=engine.device)
        with torch.no_grad():
            expected = reference.to(engine.device)(ids).logits
            actual = engine.model(ids).logits
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    finally:
        engine.destroy()
        dist.destroy_process_group()


def _run_test_with_torchrun(alloc_mode: str, output: str):
    port = find_free_ports(1)[0]
    n_gpus = ModelAllocation.from_str(alloc_mode).parallel.world_size
    try:
        subprocess.run(
            [
                "torchrun",
                f"--nproc_per_node={n_gpus}",
                "--nnodes=1",
                "--master-addr=localhost",
                f"--master_port={port}",
                "tests/torchrun/run_fsdp_memory_efficient_lora.py",
                f"--backend={alloc_mode}",
                f"--output={output}",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as e:
        pytest.fail(f"Test failed with error: {e.stderr}, {e.stdout}")
    with open(output) as f:
        result = f.read().strip()
    assert result == "Passed", f"Test failed: {result}"


@pytest.mark.slow
def test_fsdp_memory_efficient_lora(tmp_path_factory):
    if current_platform.device_type == "cpu" or current_platform.device_count() < 1:
        pytest.skip("Test requires at least 1 GPU")
    output = tmp_path_factory.mktemp("test_output") / "fsdp_memory_efficient_lora.out"
    _run_test_with_torchrun("fsdp:d1t1c1", str(output))
