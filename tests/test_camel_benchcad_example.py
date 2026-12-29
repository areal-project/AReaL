# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import pickle
import tomllib
from pathlib import Path

import pytest

from examples.camel.BenchCAD.prepare_tasks import generate_tasks
from examples.harbor.train import HarborTrainConfig

from areal.api.cli_args import SGLangConfig, load_expr_config
from areal.experimental.env.harbor import HarborBackend

BENCHCAD_DIR = Path(__file__).resolve().parents[1] / "examples" / "camel" / "BenchCAD"


@pytest.mark.parametrize(
    ("config_name", "env_overrides", "expected_tool_parser", "expected_reasoning"),
    [
        (
            "qwen4_35b_a3b_harbor_grpo.yaml",
            {"QWEN4_MODEL_PATH": "/models/qwen4-35b-a3b"},
            "qwen4",
            "qwen4",
        ),
        (
            "qwen35_9b_harbor_smoke.yaml",
            {"QWEN35_MODEL_PATH": "/models/qwen35-9b"},
            "qwen3_coder",
            "qwen3",
        ),
    ],
)
def test_benchcad_harbor_configs_load_and_build_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_name: str,
    env_overrides: dict[str, str],
    expected_tool_parser: str,
    expected_reasoning: str,
) -> None:
    monkeypatch.setenv("BENCHCAD_TASKS_DIR", str(tmp_path / "tasks"))
    monkeypatch.setenv("AREAL_OUTPUT_ROOT", str(tmp_path / "outputs"))
    monkeypatch.setenv("AREAL_PROXY_ADMIN_KEY", "test-admin-key")
    for key, value in env_overrides.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr("areal.api.cli_args.name_resolve.reconfigure", lambda cfg: None)
    monkeypatch.setattr(
        "areal.api.cli_args.pkg_version.is_version_greater_or_equal",
        lambda package, version: True,
    )

    cfg, _ = load_expr_config(
        ["--config", str(BENCHCAD_DIR / config_name)],
        HarborTrainConfig,
    )

    assert cfg.agent_name == "claude-code"
    assert cfg.environment_type == "docker"
    assert cfg.environment_import_path is None
    assert cfg.proxy_bridge_import_path is None
    assert cfg.rollout.agent.chat_template_type == "concat"
    assert cfg.rollout.agent.export_style == "concat"
    assert cfg.rollout.agent.tool_call_parser == expected_tool_parser
    assert cfg.rollout.agent.reasoning_parser == expected_reasoning
    assert (
        cfg.rollout.agent.message_preprocessors[0]
        == "examples.swe.preprocessors.MergeSystemMessages"
    )
    assert (
        cfg.rollout.agent.prefix_matcher
        == "examples.swe.prefix_matchers.swe_prefix_matcher"
    )

    wf_kwargs = cfg.build_workflow_kwargs()
    backend = HarborBackend(**wf_kwargs)
    restored = pickle.loads(pickle.dumps(backend))
    assert restored.agent_name == "claude-code"
    assert restored.environment_type == "docker"

    sglang_args = SGLangConfig.build_args(cfg.sglang, tp_size=1, base_gpu_id=0)
    assert sglang_args["enable_memory_saver"] is True
    assert sglang_args["enable_multimodal"] is True


def test_prepare_tasks_generates_valid_harbor_13_structure(tmp_path: Path) -> None:
    staged = tmp_path / "staged"
    part_case = staged / "task1_case011"
    (part_case / "oracle" / "gt").mkdir(parents=True)
    (part_case / "Target.md").write_text("# Build part in /work\n", encoding="utf-8")
    (part_case / "oracle" / "case.json").write_text(
        json.dumps({"id": "case011", "env": "t1_part", "kind": "part"}),
        encoding="utf-8",
    )
    (part_case / "oracle" / "gt" / "gt.step").write_text(
        "ISO-10303-21;\nEND-ISO-10303-21;\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "harbor_tasks"
    built = generate_tasks(
        staged_dir=staged,
        out_dir=out_dir,
        agent_image="benchcad2-agent-harbor:v2.1",
        verifier_image="benchcad2-verifier-harbor:v2.1",
    )

    assert len(built) == 1
    assert built[0]["name"] == "t1-case011"

    task_dir = out_dir / "t1-case011"
    parsed = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    assert parsed["schema_version"] == "1.3"
    assert parsed["artifacts"] == ["/work/answer.py", "/work/_oracle"]
    assert parsed["environment"]["docker_image"] == "benchcad2-agent-harbor:v2.1"
    assert parsed["verifier"]["environment_mode"] == "separate"
    assert parsed["verifier"]["network_mode"] == "no-network"
    assert (
        parsed["verifier"]["environment"]["docker_image"]
        == "benchcad2-verifier-harbor:v2.1"
    )
    assert (
        (task_dir / "instruction.md").read_text(encoding="utf-8").startswith("# Build")
    )
    assert (task_dir / "environment" / ".benchcad_case").read_text(
        encoding="utf-8"
    ) == "t1-case011\n"
    assert (task_dir / "tests" / "test.sh").is_file()
    assert (task_dir / "solution" / "solve.sh").is_file()
    assert (task_dir / "solution" / "_oracle" / "ref.step").is_file()
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["count"] == 1
