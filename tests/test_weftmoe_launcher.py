# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "examples/weftmoe/run.sh"


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    """Run the real shell wrapper without starting training or allocating GPUs."""
    python = tmp_path / "python"
    python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "if sys.argv[1] == '-c':\n"
        "    if os.environ.get('FAIL_KEY_GENERATION'):\n"
        "        sys.exit(23)\n"
        "    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n"
        "assert sys.argv[1] == 'examples/cpu_staged_offload/dapo-math_rl_cpu_staged.py'\n"
        "Path(os.environ['LAUNCH_CAPTURE']).write_text(json.dumps({\n"
        "    'env': {k: os.environ[k] for k in ('AREAL_USE_WEFTMOE', 'WEFTMOE_FP8', 'WEFTMOE_TRIAL')},\n"
        "    'key': os.environ['AREAL_PROXY_ADMIN_API_KEY'], 'argv': sys.argv[1:]}))\n"
    )
    python.chmod(0o755)
    capture = tmp_path / "capture.json"
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("LAUNCH_CAPTURE", str(capture))
    monkeypatch.delenv("AREAL_PROXY_ADMIN_API_KEY", raising=False)
    monkeypatch.delenv("FAIL_KEY_GENERATION", raising=False)

    def run(*args):
        result = subprocess.run(
            ["bash", "-x", str(SCRIPT), *args],
            capture_output=True,
            text=True,
            timeout=10,
        )
        recorded = json.loads(capture.read_text()) if capture.exists() else None
        return result, recorded

    return run


@pytest.mark.parametrize("configured", [None, "", "areal-admin-key", "custom-test-key"])
def test_launcher_exports_private_key_without_logging(
    launcher, monkeypatch, configured
):
    """Replace insecure defaults, preserve explicit keys, and suppress shell tracing."""
    if configured is not None:
        monkeypatch.setenv("AREAL_PROXY_ADMIN_API_KEY", configured)
    result, recorded = launcher("baseline", "total_train_steps=1")
    assert result.returncode == 0, result.stderr
    key = recorded["key"]
    if configured == "custom-test-key":
        assert key == configured
    else:
        assert len(key) >= 43 and key != "areal-admin-key"
    assert key not in result.stdout + result.stderr
    assert all(key not in arg for arg in recorded["argv"])
    assert recorded["argv"][-1] == "total_train_steps=1"


def test_launcher_generates_independent_keys(launcher):
    """Independent launches should not reuse the public default or a fixed secret."""
    first_result, first = launcher()
    second_result, second = launcher()
    assert first_result.returncode == second_result.returncode == 0
    assert first["key"] != second["key"]


def test_launcher_does_not_start_when_key_generation_fails(launcher, monkeypatch):
    """A failed generator must not be hidden by a successful shell export builtin."""
    monkeypatch.setenv("FAIL_KEY_GENERATION", "1")
    result, recorded = launcher()
    assert result.returncode == 23
    assert recorded is None


@pytest.mark.parametrize("enabled", ["0", "1"])
def test_recipe_uses_same_nccl_cumem_for_actor_and_rollout(monkeypatch, enabled):
    from omegaconf import OmegaConf

    monkeypatch.setenv("AREAL_USE_WEFTMOE", enabled)
    recipe = OmegaConf.load(SCRIPT.with_name("dapo_math_grpo.yaml"))
    for role in (recipe.actor, recipe.rollout):
        assert role.scheduling_spec[0].env_vars.NCCL_CUMEM_ENABLE == enabled


@pytest.mark.parametrize("v2", [False, True])
def test_weftmoe_rejects_non_awex_sglang_at_launch(monkeypatch, v2):
    from areal.engine.sglang_remote import SGLangBackend
    from areal.v2.inference_service.sglang.launch_server import areal_launch_server

    monkeypatch.setenv("AREAL_USE_WEFTMOE", "1")
    monkeypatch.delenv("AWEX_META_SERVER_ADDR", raising=False)
    with pytest.raises(ValueError, match="v1 colocated AWEX"):
        if v2:
            areal_launch_server(None)
        else:
            SGLangBackend().launch_server({"nccl_port": 1234})


@pytest.mark.parametrize("variant", [None, "bf16", "fp8", "baseline"])
def test_weftmoe_recipe_and_worker_overrides(launcher, monkeypatch, variant):
    """Compose the wrapper's actual arguments, including optional worker settings."""
    from examples.multi_turn_math.config import MultiTurnGRPOConfig

    from areal.api import cli_args

    monkeypatch.chdir(SCRIPT.parents[2])
    for key in (
        "WEFTMOE_MODEL_PATH",
        "WEFTMOE_TENSOR_EXTENSION",
        "DAPO_MATH_17K_PATH",
        "SGLANG_INKLING_FA4_USE_PIP",
    ):
        monkeypatch.delenv(key, raising=False)
    flags = {
        "WEFTMOE_SHARED_EXPERT": "0",
        "WEFTMOE_GRAD_ADD": "0",
        "WEFTMOE_SYMM_BACKEND": "NCCL",
    }
    tuning = {
        "WEFTMOE_STATIC_RING_TOKENS": "4096",
        "WEFTMOE_STATIC_RING_CONTRIBUTION_WINDOWS": "3",
        "WEFTMOE_PF_MIN_RING_DEPTH": "4",
        "WEFTMOE_PF_CREDIT_WINDOWS": "5",
    }
    for key, value in (flags | tuning).items():
        if variant == "bf16":
            monkeypatch.setenv(key, value)
        else:
            monkeypatch.delenv(key, raising=False)

    if variant == "fp8":
        monkeypatch.setenv("WEFTMOE_TENSOR_EXTENSION", "model.so")
        monkeypatch.setenv("WEFTMOE_ROOT", "custom cache")
        monkeypatch.setenv("SGLANG_INKLING_FA4_USE_PIP", "0")
    args = (variant, "total_train_steps=2") if variant else ()
    result, recorded = launcher(*args)
    assert result.returncode == 0, result.stderr
    for key, value in recorded["env"].items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(cli_args.name_resolve, "reconfigure", lambda _: None)
    monkeypatch.setenv("RANK", "1")
    cfg, _ = cli_args.load_expr_config(recorded["argv"], MultiTurnGRPOConfig)
    assert cfg.trial_name == (variant or "bf16")
    assert cfg.total_train_epochs == 3
    assert cfg.total_train_steps == (2 if variant else None)
    assert cfg.train_dataset.path == "./datasets/DAPO-Math-17k-dedup"
    assert (cfg.train_dataset.batch_size, cfg.train_dataset.max_length) == (32, 2048)
    assert cfg.train_dataset.shuffle and cfg.train_dataset.drop_last
    assert cfg.actor.path == cfg.tokenizer_path == "Qwen/Qwen3.5-35B-A3B"
    assert cfg.actor.backend == "megatron:(attn:d8p1t1c1|ffn:d1e8)"
    assert cfg.actor.mb_spec.max_tokens_per_mb == 65536
    assert cfg.actor.optimizer.type == "adam"
    assert cfg.actor.megatron.cpu_staged_offload.enabled
    assert cfg.actor.megatron.moe_enable_deepep == (variant == "baseline")
    assert cfg.actor.megatron.moe_token_dispatcher_type == (
        "flex" if variant == "baseline" else "alltoall"
    )
    assert cfg.gconfig.n_samples == 16
    assert cfg.rollout.agent.engine_max_tokens == cfg.gconfig.max_tokens == 8191
    assert cfg.sglang.context_length == 8208
    assert cfg.sglang.dp_size == cfg.sglang.ep_size == 8
    assert cfg.sglang.enable_dp_attention
    assert cfg.sglang.attention_backend == "fa4"
    assert cfg.sglang.linear_attn_prefill_backend == "flashinfer"
    assert cfg.sglang.linear_attn_decode_backend == "triton"
    assert cfg.sglang.mamba_ssm_dtype == "float32"
    rollout_env = cfg.rollout.scheduling_spec[0].env_vars
    assert rollout_env["SGLANG_INKLING_FA4_USE_PIP"] == (
        "0" if variant == "fp8" else "1"
    )
    for role in (cfg.actor, cfg.rollout):
        env = role.scheduling_spec[0].env_vars
        assert env["AREAL_USE_WEFTMOE"] == str(int(variant != "baseline"))
        assert env["WEFTMOE_FP8"] == str(int(variant == "fp8"))
        if variant == "fp8":
            assert env["WEFTMOE_TENSOR_EXTENSION"] == "model.so"
            assert env["WEFTMOE_ROOT"] == "custom cache"
        else:
            assert env["WEFTMOE_TENSOR_EXTENSION"] == ""
        if variant == "bf16":
            assert tuning.items() <= env.items()
        else:
            assert tuning.keys().isdisjoint(env)
        if role is cfg.actor and variant == "bf16":
            assert flags.items() <= env.items()
        else:
            assert flags.keys().isdisjoint(env)


@pytest.mark.parametrize("enabled", [False, True])
def test_weftmoe_rollout_layout_on_sglang_0520(monkeypatch, enabled):
    """Keep the native runner unchanged outside WeftMoE."""
    from areal.engine import sglang_remote
    from areal.utils import pkg_version

    monkeypatch.setenv("AREAL_USE_WEFTMOE", "1" if enabled else "0")
    monkeypatch.setattr(pkg_version, "is_version_greater_or_equal", lambda *_: True)
    popen = MagicMock()
    monkeypatch.setattr(sglang_remote.subprocess, "Popen", popen)
    sglang_remote.SGLangBackend().launch_server(
        {"awex_colocate_mode": True, "nccl_port": 1234, "cuda_graph_max_bs": 64}
    )
    cmd = popen.call_args.args[0]
    assert "areal.engine.awex.plugins.sglang_plugin" in cmd
    assert cmd[cmd.index("--cuda-graph-max-bs-decode") + 1] == "64"
    assert ("--disable-shared-experts-fusion" in cmd) == enabled
    assert ("--moe-runner-backend" in cmd) == enabled
    if enabled:
        assert cmd[cmd.index("--moe-runner-backend") + 1] == "triton"


@pytest.mark.parametrize("top_k", [None, 7, 0])
def test_weftmoe_entrypoint_forwards_sampling(monkeypatch, top_k):
    """Exercise the shared DAPO entrypoint up to PPOTrainer.train."""
    import runpy

    import areal
    from areal.api import cli_args

    root = SCRIPT.parents[2]
    monkeypatch.chdir(root)
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setattr(cli_args.name_resolve, "reconfigure", lambda _: None)
    trainer = MagicMock()
    monkeypatch.setattr(areal, "PPOTrainer", trainer)
    monkeypatch.setattr("areal.utils.hf_utils.load_hf_tokenizer", MagicMock())
    monkeypatch.setattr("areal.dataset.get_custom_dataset", MagicMock())
    entry = root / "examples/cpu_staged_offload/dapo-math_rl_cpu_staged.py"
    args = ["--config", str(SCRIPT.with_name("dapo_math_grpo.yaml"))]
    if top_k is not None:
        args.append(f"gconfig.top_k={top_k}")
    runpy.run_path(str(entry))["main"](args)
    kwargs = trainer.return_value.__enter__.return_value.train.call_args.kwargs
    assert kwargs["workflow"] == "areal.workflow.openai.math_agent.MathAgent"
    expected = {"temperature": 1.0, "top_p": 0.95, "max_completion_tokens": 8192}
    if top_k != 0:
        expected["extra_body"] = {"top_k": 50 if top_k is None else top_k}
    assert kwargs["workflow_kwargs"] == expected
