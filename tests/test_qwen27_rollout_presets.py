# SPDX-License-Identifier: Apache-2.0
"""Verify the dense 27B presets through the SGLang and proxy config boundary."""

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from areal.api import cli_args
from areal.api.cli_args import InferenceEngineConfig, SGLangConfig
from areal.engine.sglang_remote import RemoteSGLangEngine

RECIPE = Path(__file__).parents[1] / "examples/swe/rl/qwen38_27b"


@pytest.mark.parametrize("preset", ["train.yaml", "train_fine_released64_bs16.yaml"])
@pytest.mark.parametrize("external_draft", [False, True])
def test_qwen27_rollout_settings_reach_sglang_and_proxy(
    preset, external_draft, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        cli_args.pkg_version, "is_version_greater_or_equal", lambda *args: True
    )
    model = str(tmp_path / "model")
    draft = str(tmp_path / "draft") if external_draft else model
    monkeypatch.setenv("QWEN_MODEL", model)
    monkeypatch.delenv("QWEN_DRAFT_MODEL", raising=False)
    if external_draft:
        monkeypatch.setenv("QWEN_DRAFT_MODEL", draft)
    cfg = OmegaConf.load(RECIPE / preset)
    server = SGLangConfig(**OmegaConf.to_container(cfg.sglang, resolve=True))
    backend = cfg.rollout.backend
    dp, tp = map(int, backend.split(":d")[1].split("t"))
    args = SGLangConfig.build_args(server, tp_size=tp, base_gpu_id=0)
    proxy = RemoteSGLangEngine(
        InferenceEngineConfig(backend=backend),
        mm_process_config=args["mm_process_config"],
    )

    bounds = {"min_pixels": 65536, "max_pixels": 1048576}
    assert json.loads(args["mm_process_config"]) == {"image": bounds}
    assert proxy.image_pixel_bounds == bounds
    assert json.loads(args["limit_mm_data_per_request"])["image"] == 64
    for role in (cfg.rollout, cfg.actor):
        for spec in role.scheduling_spec:
            assert spec.env_vars.SGLANG_VLM_QWEN_LIMIT_PIXEL == "true"
            assert spec.env_vars.AREAL_VLM_ALIGN_SGLANG == "true"
    assert args["attention_backend"] == "trtllm_mha"
    assert args["mamba_ssm_dtype"] == "float32"
    assert cfg.gconfig.top_k == cfg.eval_gconfig.top_k == 1_000_000
    assert args["speculative_algorithm"] == "EAGLE"
    assert args["speculative_num_steps"] == 3
    assert args["speculative_eagle_topk"] == 1
    assert args["speculative_num_draft_tokens"] == 4
    assert args["speculative_draft_model_path"] == draft
    assert args["enable_draft_weights_cpu_backup"]
    limit = args["context_length"] - args["speculative_num_draft_tokens"]
    assert cfg.rollout.agent.engine_max_tokens == limit
    assert cfg.gconfig.max_tokens == cfg.eval_gconfig.max_tokens == limit
    capacity = (
        cfg.train_dataset.batch_size
        * cfg.gconfig.n_samples
        * (1 + cfg.rollout.max_head_offpolicyness)
        / dp
    )
    assert cfg.rollout.backend_routing.enabled
    assert cfg.rollout.backend_routing.capacity == capacity
    assert not args["disable_cuda_graph"]
    assert args["max_running_requests"] == args["cuda_graph_max_bs"] == capacity
