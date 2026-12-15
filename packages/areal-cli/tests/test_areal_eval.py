# SPDX-License-Identifier: Apache-2.0

"""Focused pure-CPU unit tests for ``areal eval run`` and ``run_eval``."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from areal_cli.cli import cli
from areal_cli.eval_runner import (
    load_dataset,
    load_eval_config,
    parse_backend_args,
    run_eval,
)
from click.testing import CliRunner


@dataclass
class _StubOutcome:
    status: str = "ok"
    reward: float | dict[str, float] | None = 1.0
    reason: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class _StubBackend:
    name = "stub_env"

    def __init__(
        self,
        *,
        model: str = "default",
        max_turns: int = 5,
        env_backend: Any = None,
    ) -> None:
        self.model = model
        self.max_turns = max_turns
        self.env_backend = env_backend
        self.closed = False
        self.seen_proxies: list[str] = []

    async def run_episode(self, task: dict[str, Any], proxy: Any) -> _StubOutcome:
        self.seen_proxies.append(proxy.base_url)
        kind = task.get("kind", "pass")
        if kind == "pass":
            meta: dict[str, Any] = {
                "task_name": task.get("task_name"),
                "model": self.model,
                "max_turns": self.max_turns,
            }
            if self.env_backend is not None:
                meta["env_backend"] = self.env_backend
            return _StubOutcome(
                status="ok",
                reward=1.0,
                metrics={"env_truncated": 0.0},
                metadata=meta,
            )
        if kind == "dense":
            return _StubOutcome(
                status="ok",
                reward={"c-1": -0.1, "c-2": 0.5},
                metrics={"env_truncated": 0.0},
            )
        if kind == "env_error":
            return _StubOutcome(
                status="env_error",
                reward=None,
                reason="max_turns",
                metrics={"env_truncated": 1.0},
            )
        raise RuntimeError("boom")

    async def aclose(self) -> None:
        self.closed = True


def test_load_dataset_jsonl_json_and_python_loader(tmp_path: Path) -> None:
    jsonl = tmp_path / "dataset.jsonl"
    jsonl.write_text('{"task_name": "a"}\n\n{"task_name": "b"}\n', encoding="utf-8")
    assert load_dataset(jsonl) == [{"task_name": "a"}, {"task_name": "b"}]

    json_file = tmp_path / "dataset.json"
    json_file.write_text('[{"task_name": "c"}]', encoding="utf-8")
    assert load_dataset(json_file) == [{"task_name": "c"}]

    loader_file = tmp_path / "custom_data.py"
    loader_file.write_text(
        "def load(limit=2):\n"
        "    return [{'task_name': f't-{i}'} for i in range(limit)]\n",
        encoding="utf-8",
    )
    assert load_dataset(f"{loader_file}:load", dataset_kwargs={"limit": 3}) == [
        {"task_name": "t-0"},
        {"task_name": "t-1"},
        {"task_name": "t-2"},
    ]


def test_load_eval_config_parses_toml_and_rejects_unknown_keys(tmp_path: Path) -> None:
    cfg_file = tmp_path / "eval.toml"
    cfg_file.write_text(
        'backend = "my_agent.py:MyBackend"\n'
        'dataset = "data.jsonl"\n'
        'base_url = "http://127.0.0.1:8080/v1"\n'
        'model = "qwen"\n'
        "concurrency = 2\n"
        "[env_backend]\n"
        'type = "openenv"\n'
        'env = "browsergym"\n'
        'url = "http://127.0.0.1:8000"\n'
        "[args]\n"
        "max_turns = 8\n"
        "[dataset_args]\n"
        'split = "test"\n',
        encoding="utf-8",
    )
    cfg = load_eval_config(cfg_file)
    assert cfg.backend == "my_agent.py:MyBackend"
    assert cfg.env_backend == {
        "type": "openenv",
        "env": "browsergym",
        "url": "http://127.0.0.1:8000",
    }
    assert cfg.dataset == "data.jsonl"
    assert cfg.base_url == "http://127.0.0.1:8080/v1"
    assert cfg.model == "qwen"
    assert cfg.concurrency == 2
    assert cfg.args == {"max_turns": 8}
    assert cfg.dataset_args == {"split": "test"}

    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text('tasks = "legacy.jsonl"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown keys"):
        load_eval_config(bad_cfg)


def test_parse_backend_args_parses_yaml_types() -> None:
    parsed = parse_backend_args(["max_turns=10", "include_screenshot=true", "temp=0.2"])
    assert parsed == {"max_turns": 10, "include_screenshot": True, "temp": 0.2}

    with pytest.raises(ValueError, match="Expected key=value"):
        parse_backend_args(["invalid"])


def test_run_eval_aggregates_outcomes_and_writes_jsonl(tmp_path: Path) -> None:
    backend = _StubBackend(model="test-model")
    out_file = tmp_path / "results.jsonl"
    dataset = [
        {"task_name": "t1", "kind": "pass"},
        {"task_name": "t2", "kind": "dense"},
        {"task_name": "t3", "kind": "env_error"},
        {"task_name": "t4", "kind": "crash"},
    ]

    summary, records = asyncio.run(
        run_eval(
            backend,
            dataset=dataset,
            base_url="http://127.0.0.1:8080/v1/",
            concurrency=2,
            output_path=out_file,
        )
    )

    assert backend.closed is True
    assert backend.seen_proxies == ["http://127.0.0.1:8080/v1"] * 4
    assert summary.total == 4
    assert summary.ok == 2
    assert summary.env_error == 1
    assert summary.exception == 1
    assert summary.mean_reward == pytest.approx(0.75)
    assert summary.pass_rate == pytest.approx(0.5)
    assert summary.metrics["env_truncated"] == pytest.approx(1.0 / 3.0)
    assert len(records) == 4
    written = [
        json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()
    ]
    assert len(written) == 4
    assert written[3]["status"] == "exception"
    assert "RuntimeError: boom" in written[3]["reason"]


def test_cli_eval_run_supports_toml_config_and_cli_overrides(tmp_path: Path) -> None:
    loader_file = tmp_path / "data_loader.py"
    loader_file.write_text(
        "def load_items(task_name='click-test'):\n"
        "    return [{'task_name': task_name, 'kind': 'pass'}]\n",
        encoding="utf-8",
    )
    external_backend_file = tmp_path / "external_agent.py"
    external_backend_file.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass, field\n"
        "from typing import Any\n\n"
        "@dataclass\n"
        "class Outcome:\n"
        "    status: str = 'ok'\n"
        "    reward: float = 1.0\n"
        "    reason: str | None = None\n"
        "    metrics: dict[str, float] = field(default_factory=dict)\n"
        "    metadata: dict[str, Any] = field(default_factory=dict)\n\n"
        "class ExternalBackend:\n"
        "    name = 'external_env'\n"
        "    def __init__(self, *, model: str = 'default', max_turns: int = 5, env_backend: Any = None) -> None:\n"
        "        self.model = model\n"
        "        self.max_turns = max_turns\n"
        "        self.env_backend = env_backend\n"
        "    async def run_episode(self, task: dict[str, Any], proxy: Any) -> Outcome:\n"
        "        return Outcome(\n"
        "            metadata={\n"
        "                'task_name': task.get('task_name'),\n"
        "                'model': self.model,\n"
        "                'max_turns': self.max_turns,\n"
        "                'env_backend': self.env_backend,\n"
        "            }\n"
        "        )\n",
        encoding="utf-8",
    )
    env_factory_file = tmp_path / "custom_env.py"
    env_factory_file.write_text(
        "def build_env(url='http://default'):\n    return {'built_url': url}\n",
        encoding="utf-8",
    )
    out_file = tmp_path / "out.jsonl"
    cfg_file = tmp_path / "eval.toml"
    cfg_file.write_text(
        f'backend = "{external_backend_file}:ExternalBackend"\n'
        f'dataset = "{loader_file}:load_items"\n'
        'base_url = "http://127.0.0.1:8080/v1"\n'
        'model = "toml-model"\n'
        "concurrency = 1\n"
        f'output = "{out_file}"\n'
        "[env_backend]\n"
        f'type = "{env_factory_file}:build_env"\n'
        'url = "http://127.0.0.1:9000"\n'
        "[args]\n"
        "max_turns = 8\n"
        "[dataset_args]\n"
        'task_name = "click-button"\n',
        encoding="utf-8",
    )

    runner = CliRunner()
    res = runner.invoke(
        cli,
        [
            "eval",
            "run",
            "-c",
            str(cfg_file),
            "--model",
            "cli-model",
            "--arg",
            "max_turns=12",
        ],
    )

    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["backend"] == "external_env"
    assert data["total"] == 1
    assert data["ok"] == 1
    assert data["mean_reward"] == 1.0
    assert data["pass_rate"] == 1.0
    assert data["output_path"] == str(out_file)
    record = json.loads(out_file.read_text(encoding="utf-8").strip())
    assert record["metadata"] == {
        "task_name": "click-button",
        "model": "cli-model",
        "max_turns": 12,
        "env_backend": {"built_url": "http://127.0.0.1:9000"},
    }


def test_eval_runner_validation_precedence_and_all_exception_exit(
    tmp_path: Path,
) -> None:
    class _BadBackend:
        name = "bad_env"

        def __init__(self) -> None:
            self._returns = iter([None, {"status": "env_error"}, 1.0])

        async def run_episode(self, task: dict[str, Any], proxy: Any) -> Any:
            return next(self._returns)

    summary, records = asyncio.run(
        run_eval(
            _BadBackend(),
            dataset=[{"i": 0}, {"i": 1}, {"i": 2}],
            base_url="http://127.0.0.1:8080/v1",
            concurrency=1,
        )
    )
    assert summary.ok == 0
    assert summary.exception == 3
    assert all(r.status == "exception" for r in records)

    class _SparseDenseBackend:
        name = "sparse_dense"

        async def run_episode(self, task: dict[str, Any], proxy: Any) -> _StubOutcome:
            return _StubOutcome(
                status="ok",
                reward={"c-1": 1.0},
                metadata={"env_terminal_reward": 0.0},
            )

    sparse_summary, _ = asyncio.run(
        run_eval(
            _SparseDenseBackend(),
            dataset=[{"i": 0}],
            base_url="http://127.0.0.1:8080/v1",
        )
    )
    assert sparse_summary.mean_reward == 0.0
    assert sparse_summary.pass_rate == 0.0

    # Explicit session_factory wins over **kwargs, and CLI --model overrides [args].model.
    sf_file = tmp_path / "sf_agent.py"
    sf_file.write_text(
        "from dataclasses import dataclass, field\n"
        "from typing import Any\n"
        "@dataclass\n"
        "class Out:\n"
        "    status: str = 'ok'\n"
        "    reward: float = 1.0\n"
        "    metadata: dict[str, Any] = field(default_factory=dict)\n"
        "class SFAgent:\n"
        "    name = 'sf'\n"
        "    def __init__(self, *, session_factory: Any, model: str = 'init', **kwargs: Any) -> None:\n"
        "        self.sf = session_factory\n"
        "        self.model = model\n"
        "    async def run_episode(self, task: dict[str, Any], proxy: Any) -> Out:\n"
        "        return Out(metadata={'sf': self.sf, 'model': self.model})\n",
        encoding="utf-8",
    )
    env_file = tmp_path / "sf_env.py"
    env_file.write_text("def make():\n    return 'built-sf'\n", encoding="utf-8")
    ds_file = tmp_path / "ds.jsonl"
    ds_file.write_text('{"x": 1}\n', encoding="utf-8")
    out_file = tmp_path / "sf_out.jsonl"
    cfg_file = tmp_path / "sf.toml"
    cfg_file.write_text(
        f'backend = "{sf_file}:SFAgent"\n'
        f'dataset = "{ds_file}"\n'
        'base_url = "http://127.0.0.1:8080/v1"\n'
        f'output = "{out_file}"\n'
        "[env_backend]\n"
        f'type = "{env_file}:make"\n'
        "[args]\n"
        'model = "toml-arg-model"\n',
        encoding="utf-8",
    )
    runner = CliRunner()
    res = runner.invoke(
        cli, ["eval", "run", "-c", str(cfg_file), "--model", "cli-override"]
    )
    assert res.exit_code == 0, res.output
    rec = json.loads(out_file.read_text(encoding="utf-8").strip())
    assert rec["metadata"] == {"sf": "built-sf", "model": "cli-override"}

    # All-exception run must exit nonzero while still printing JSON summary.
    crash_file = tmp_path / "crash_agent.py"
    crash_file.write_text(
        "class CrashAgent:\n"
        "    name = 'crash'\n"
        "    async def run_episode(self, task, proxy):\n"
        "        raise RuntimeError('upstream 401')\n",
        encoding="utf-8",
    )
    crash_res = runner.invoke(
        cli,
        [
            "eval",
            "run",
            f"{crash_file}:CrashAgent",
            "--base-url",
            "http://127.0.0.1:8080/v1",
            "--dataset",
            str(ds_file),
        ],
    )
    assert crash_res.exit_code != 0
    assert "upstream 401" in crash_res.output
