# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU unit tests for ``HarborBackend``, ``areal.dataset.harbor``, and ``examples.harbor.train``."""

from __future__ import annotations

import asyncio
import json
import os
import pickle
import re
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
import yaml

from examples.harbor.train import HarborTrainConfig

from areal.api.cli_args import TrainDatasetConfig
from areal.api.env_api import EnvBackend, EpisodeOutcome, ProxyEndpoint
from areal.dataset import get_custom_dataset
from areal.dataset.harbor import HarborDatasetLoader, get_harbor_rl_dataset
from areal.experimental.env.harbor import HarborBackend


def _serialize_obj(obj: Any) -> Any:
    if isinstance(obj, _FakeModel):
        return {k: _serialize_obj(v) for k, v in obj.__dict__.items()}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _serialize_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serialize_obj(v) for v in obj]
    return obj


class _FakeModel:
    model_fields: dict[str, Any] = {}

    def __init__(self, **kwargs: Any) -> None:
        self.__dict__.update(kwargs)

    def model_dump_json(self) -> str:
        return json.dumps(_serialize_obj(self))


class _FakeAgentConfig(_FakeModel):
    model_fields = {
        "name": None,
        "import_path": None,
        "model_name": None,
        "base_url": None,
        "model_api_key_name": None,
        "override_timeout_sec": None,
        "extra_allowed_hosts": None,
        "kwargs": None,
        "env": None,
    }


class _FakeEnvironmentConfig(_FakeModel):
    model_fields = {
        "type": None,
        "import_path": None,
        "delete": None,
        "force_build": None,
        "override_cpus": None,
        "override_memory_mb": None,
        "override_storage_mb": None,
        "kwargs": None,
        "env": None,
    }


class _FakeTaskConfig(_FakeModel):
    model_fields = {
        "path": None,
        "name": None,
        "ref": None,
        "git_url": None,
        "git_commit_id": None,
    }


class _FakeTrialConfig(_FakeModel):
    model_fields = {
        "task": None,
        "trial_name": None,
        "trials_dir": None,
        "timeout_multiplier": None,
        "agent": None,
        "environment": None,
    }


@dataclass
class _FakeTiming:
    started_at: datetime
    finished_at: datetime


@dataclass
class _FakeExceptionInfo:
    exception_type: str
    exception_message: str = ""


@dataclass
class _FakeHarbor023TrialResult:
    """Matches Harbor 0.23 TrialResult (no reward_valid or recorded_exceptions)."""

    trial_name: str = "trial-1"
    trial_uri: str = "file:///tmp/trials/trial-1"
    task_name: str = "sample-task"
    verifier_result: Any = None
    exception_info: Any = None
    agent_execution: Any = None
    verifier: Any = None


@dataclass
class _FakeTrialResult:
    trial_name: str = "trial-1"
    trial_uri: str = "file:///tmp/trials/trial-1"
    task_name: str = "sample-task"
    verifier_result: Any = None
    exception_info: Any = None
    reward_valid: bool | None = None
    agent_execution: Any = None
    verifier: Any = None
    extra_exceptions: list[Any] = field(default_factory=list)

    def recorded_exceptions(self) -> list[Any]:
        out: list[Any] = []
        if self.exception_info is not None:
            out.append(self.exception_info)
        out.extend(self.extra_exceptions)
        return out


def _install_fake_harbor(
    monkeypatch: pytest.MonkeyPatch,
    *,
    result_factory: Any,
    use_create_classmethod: bool = True,
    on_run: Any = None,
    agent_config_cls: type[_FakeModel] = _FakeAgentConfig,
) -> tuple[list[Any], list[Any]]:
    seen_configs: list[Any] = []
    seen_trials: list[Any] = []

    class _FakeTrial:
        def __init__(self, config: Any) -> None:
            self.config = config
            self.agent = SimpleNamespace(_llm=SimpleNamespace(_llm_kwargs={}))
            seen_configs.append(config)
            seen_trials.append(self)

        async def run(self) -> Any:
            if on_run is not None:
                on_run(self)
            return result_factory(self.config)

    if use_create_classmethod:

        @classmethod  # type: ignore[misc]
        async def _create(cls: Any, config: Any) -> Any:
            return cls(config)

        _FakeTrial.create = _create  # type: ignore[attr-defined]

    harbor_mod = ModuleType("harbor")
    models_mod = ModuleType("harbor.models")
    models_trial_mod = ModuleType("harbor.models.trial")
    config_mod = ModuleType("harbor.models.trial.config")
    config_mod.AgentConfig = agent_config_cls  # type: ignore[attr-defined]
    config_mod.EnvironmentConfig = _FakeEnvironmentConfig  # type: ignore[attr-defined]
    config_mod.TaskConfig = _FakeTaskConfig  # type: ignore[attr-defined]
    config_mod.TrialConfig = _FakeTrialConfig  # type: ignore[attr-defined]
    trial_pkg = ModuleType("harbor.trial")
    trial_mod = ModuleType("harbor.trial.trial")
    trial_mod.Trial = _FakeTrial  # type: ignore[attr-defined]

    for name, mod in (
        ("harbor", harbor_mod),
        ("harbor.models", models_mod),
        ("harbor.models.trial", models_trial_mod),
        ("harbor.models.trial.config", config_mod),
        ("harbor.trial", trial_pkg),
        ("harbor.trial.trial", trial_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    return seen_configs, seen_trials


def _make_proxy() -> ProxyEndpoint:
    return ProxyEndpoint(
        base_url="http://10.0.0.5:8080/v1",
        api_key="sess-secret-key",
        session_id="eval-session-42",
        export_style="individual",
    )


def _create_valid_harbor_task(task_dir: Path, *, docker_image: str = "") -> None:
    task_dir.mkdir(parents=True, exist_ok=True)
    if docker_image:
        (task_dir / "task.toml").write_text(
            f'[environment]\ndocker_image = "{docker_image}"\n',
            encoding="utf-8",
        )
    else:
        (task_dir / "task.toml").write_text('version = "1.0"\n', encoding="utf-8")
        (task_dir / "environment").mkdir(exist_ok=True)
        (task_dir / "environment" / "Dockerfile").write_text(
            "FROM python:3.12-slim\n", encoding="utf-8"
        )
    (task_dir / "instruction.md").write_text("Solve it\n", encoding="utf-8")
    (task_dir / "tests").mkdir(exist_ok=True)
    (task_dir / "tests" / "test.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")


def test_harbor_backend_terminus2_keeps_secret_out_of_config_and_sandbox_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t0 = datetime(2026, 12, 15, 12, 0, 0, tzinfo=UTC)
    observed_during_run: dict[str, Any] = {}

    def _on_run(trial: Any) -> None:
        key_var = getattr(trial.config.agent, "model_api_key_name", None)
        observed_during_run["env_var_name"] = key_var
        observed_during_run["env_var_val"] = os.environ.get(key_var or "")
        observed_during_run["runtime_llm_api_key"] = trial.agent._llm._llm_kwargs.get(
            "api_key"
        )

    seen_configs, _ = _install_fake_harbor(
        monkeypatch,
        result_factory=lambda cfg: _FakeTrialResult(
            trial_name=cfg.trial_name,
            task_name="chess-best-move",
            verifier_result=SimpleNamespace(rewards={"reward": 1.0}),
            reward_valid=True,
            agent_execution=_FakeTiming(t0, t0 + timedelta(seconds=12.5)),
            verifier=_FakeTiming(
                t0 + timedelta(seconds=12.5), t0 + timedelta(seconds=15.0)
            ),
        ),
        on_run=_on_run,
    )

    backend = HarborBackend(
        agent_name="terminus-2",
        model="openai/qwen3-8b",
        environment_type="daytona",
        trials_dir=tmp_path / "trials",
        override_cpus=2,
        override_memory_mb=4096,
        terminus_kwargs={
            "max_turns": 32,
            "enable_summarize": False,
            "llm_call_kwargs": {"max_tokens": 4096},
        },
        agent_kwargs={"max_turns": 20},
    )
    backend = pickle.loads(pickle.dumps(backend))
    assert isinstance(backend, EnvBackend)

    outcome = asyncio.run(
        backend.run_episode(
            {
                "task_id": "chess-alias",
                "task_path": str(tmp_path / "task1"),
                "manifest_index": 0,
            },
            _make_proxy(),
        )
    )

    assert len(seen_configs) == 1
    cfg = seen_configs[0]
    serialized = cfg.model_dump_json()
    # Secret must never be serialized into TrialConfig / lock.json.
    assert "sess-secret-key" not in serialized
    # Host-side Terminus must never forward proxy credentials into container env.
    assert not hasattr(cfg.agent, "env")
    assert cfg.task.path == tmp_path / "task1"
    assert cfg.environment.type == "daytona"
    assert cfg.environment.override_cpus == 2
    assert cfg.environment.override_memory_mb == 4096
    assert cfg.agent.name == "terminus-2"
    assert cfg.agent.model_name == "openai/qwen3-8b"
    assert cfg.agent.base_url == "http://10.0.0.5:8080/v1"
    assert cfg.agent.extra_allowed_hosts == ["10.0.0.5"]
    assert cfg.agent.kwargs["api_base"] == "http://10.0.0.5:8080/v1"
    assert cfg.agent.kwargs["session_id"] == "eval-session-42"
    assert cfg.agent.kwargs["max_turns"] == 20
    assert cfg.agent.kwargs["enable_summarize"] is False
    assert cfg.agent.kwargs["llm_call_kwargs"] == {"max_tokens": 4096}
    assert "llm_kwargs" not in cfg.agent.kwargs

    # Runtime credentials were supplied host-side and cleaned up after run_episode.
    assert observed_during_run["runtime_llm_api_key"] == "sess-secret-key"
    assert observed_during_run["env_var_val"] == "sess-secret-key"
    assert observed_during_run["env_var_name"] not in os.environ

    assert outcome.status == "ok"
    assert outcome.reward == 1.0
    assert outcome.reason is None
    assert outcome.metrics["harbor_reward_reward"] == 1.0
    assert outcome.metrics["harbor_agent_execution_seconds"] == pytest.approx(12.5)
    assert outcome.metrics["harbor_verifier_seconds"] == pytest.approx(2.5)
    assert outcome.metadata["harbor_agent"] == "terminus-2"
    assert outcome.metadata["harbor_environment"] == "daytona"
    assert outcome.metadata["harbor_task_id"] == "chess-alias"
    assert outcome.metadata["harbor_manifest_index"] == 0


def test_harbor_backend_codex_ignores_terminus_kwargs_and_templates_env_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_env_value: list[str | None] = []

    def _on_run(trial: Any) -> None:
        m = re.fullmatch(r"\$\{([^}]+)\}", trial.config.agent.env["OPENAI_API_KEY"])
        assert m is not None
        observed_env_value.append(os.environ.get(m.group(1)))

    seen_configs, _ = _install_fake_harbor(
        monkeypatch,
        result_factory=lambda cfg: _FakeHarbor023TrialResult(
            trial_name=cfg.trial_name,
            verifier_result=SimpleNamespace(rewards={"reward": 1.0}),
        ),
        on_run=_on_run,
    )

    backend = HarborBackend(
        agent_name="codex",
        model="default",
        terminus_kwargs={
            "max_turns": 32,
            "temperature": 0.0,
            "enable_summarize": False,
        },
    )
    outcome = asyncio.run(
        backend.run_episode({"task_path": str(tmp_path / "t")}, _make_proxy())
    )

    cfg = seen_configs[0]
    assert "sess-secret-key" not in cfg.model_dump_json()
    assert not hasattr(cfg.agent, "kwargs")
    assert cfg.agent.env["OPENAI_BASE_URL"] == "http://10.0.0.5:8080/v1"
    assert cfg.agent.env["AREAL_SESSION_ID"] == "eval-session-42"
    assert cfg.agent.env["OPENAI_API_KEY"].startswith("${AREAL_HARBOR_API_KEY_")
    assert observed_env_value == ["sess-secret-key"]
    var_name = cfg.agent.env["OPENAI_API_KEY"][2:-1]
    assert var_name not in os.environ
    assert outcome.status == "ok"
    assert outcome.reward == 1.0


def test_harbor_backend_oracle_skips_proxy_and_supports_legacy_trial_init(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_configs, _ = _install_fake_harbor(
        monkeypatch,
        result_factory=lambda cfg: _FakeHarbor023TrialResult(
            trial_name=cfg.trial_name,
            verifier_result=SimpleNamespace(rewards={"reward": 1}),
        ),
        use_create_classmethod=False,
    )

    backend = HarborBackend(
        agent_name="oracle",
        model="openai/ignored",
        terminus_kwargs={"max_turns": 32},
    )
    outcome = asyncio.run(
        backend.run_episode(
            {"task_path": str(tmp_path / "task-oracle")},
            _make_proxy(),
        )
    )

    cfg = seen_configs[0]
    assert cfg.agent.name == "oracle"
    assert not hasattr(cfg.agent, "base_url")
    assert not hasattr(cfg.agent, "model_name")
    assert not hasattr(cfg.agent, "env")
    assert not hasattr(cfg.agent, "kwargs")
    assert outcome.status == "ok"
    assert outcome.reward == 1.0


def test_harbor_backend_classifies_harbor023_infra_failure_with_zero_score_as_env_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results = iter(
        [
            # Harbor 0.23 runs verifier after NonZeroAgentExitCodeError (e.g. auth/network)
            # and writes reward=0.0 without reward_valid. Must be rejected as env_error.
            _FakeHarbor023TrialResult(
                verifier_result=SimpleNamespace(rewards={"reward": 0.0}),
                exception_info=_FakeExceptionInfo(
                    "NonZeroAgentExitCodeError", "401 Unauthorized"
                ),
            ),
            # Harbor 0.23 graded timeout: retain numeric reward.
            _FakeHarbor023TrialResult(
                verifier_result=SimpleNamespace(rewards={"reward": 1.0}),
                exception_info=_FakeExceptionInfo("AgentTimeoutError", "timed out"),
            ),
            # Newer Harbor explicitly marks reward_valid=False on timeout.
            _FakeTrialResult(
                verifier_result=SimpleNamespace(rewards={"reward": 0.0}),
                exception_info=_FakeExceptionInfo("AgentTimeoutError", "timed out"),
                reward_valid=False,
            ),
            _FakeTrialResult(
                verifier_result=None,
                exception_info=_FakeExceptionInfo(
                    "EnvironmentStartTimeoutError", "docker pull failed"
                ),
                reward_valid=False,
            ),
        ]
    )
    _install_fake_harbor(monkeypatch, result_factory=lambda _cfg: next(results))

    backend = HarborBackend(agent_name="codex", model="default")
    task = {"task_path": str(tmp_path / "t")}

    auth_err = asyncio.run(backend.run_episode(task, _make_proxy()))
    assert auth_err.status == "env_error"
    assert auth_err.reward is None
    assert auth_err.reason == "NonZeroAgentExitCodeError"

    graded_timeout = asyncio.run(backend.run_episode(task, _make_proxy()))
    assert graded_timeout.status == "ok"
    assert graded_timeout.reward == 1.0
    assert graded_timeout.reason == "AgentTimeoutError"

    model_err = asyncio.run(backend.run_episode(task, _make_proxy()))
    assert model_err.status == "model_error"
    assert model_err.reward is None
    assert model_err.reason == "AgentTimeoutError"

    env_err = asyncio.run(backend.run_episode(task, _make_proxy()))
    assert env_err.status == "env_error"
    assert env_err.reward is None
    assert env_err.reason == "EnvironmentStartTimeoutError"


def test_harbor_backend_rejects_reserved_proxy_overrides_and_preloads_trial_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_configs, _ = _install_fake_harbor(
        monkeypatch,
        result_factory=lambda cfg: _FakeHarbor023TrialResult(
            trial_name=cfg.trial_name,
            verifier_result=SimpleNamespace(rewards={"reward": 1.0}),
        ),
    )

    base_cfg_path = tmp_path / "base_trial.yaml"
    base_cfg_path.write_text(
        "agent:\n  kwargs:\n    parser_name: xml\n",
        encoding="utf-8",
    )
    backend = HarborBackend(
        agent_name="terminus-2",
        trial_config_path=base_cfg_path,
    )
    # Delete file before run_episode to prove __init__ preloaded it (no async-loop I/O).
    base_cfg_path.unlink()
    outcome = asyncio.run(
        backend.run_episode({"task_path": str(tmp_path / "t")}, _make_proxy())
    )
    assert outcome.status == "ok"
    assert seen_configs[0].agent.kwargs["parser_name"] == "xml"

    # Reserved proxy overrides must raise ValueError rather than silently bypassing proxy.
    for bad_backend in (
        HarborBackend(
            agent_name="terminus-2",
            agent_kwargs={"api_base": "https://stale.example/v1"},
        ),
        HarborBackend(
            agent_name="terminus-2",
            agent_kwargs={"llm_kwargs": {"api_key": "raw-key"}},
        ),
        HarborBackend(
            agent_name="codex",
            agent_env={"OPENAI_BASE_URL": "https://stale.example/v1"},
        ),
    ):
        with pytest.raises(ValueError, match="Harbor"):
            asyncio.run(
                bad_backend.run_episode(
                    {"task_path": str(tmp_path / "t")}, _make_proxy()
                )
            )


def test_harbor_backend_validates_override_cpus_and_propagates_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="override_cpus"):
        HarborBackend(override_cpus=0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="override_cpus"):
        HarborBackend(override_cpus=True)  # type: ignore[arg-type]

    def _raise_runtime(_cfg: Any) -> Any:
        raise RuntimeError("sandbox API 503")

    _install_fake_harbor(monkeypatch, result_factory=_raise_runtime)
    backend = HarborBackend(agent_name="terminus-2")
    task = {"task_name": "harbor/hello-world", "ref": "1.0"}

    outcome = asyncio.run(backend.run_episode(task, _make_proxy()))
    assert outcome.status == "env_error"
    assert outcome.reason == "RuntimeError: sandbox API 503"

    def _raise_cancel(_cfg: Any) -> Any:
        raise asyncio.CancelledError()

    _install_fake_harbor(monkeypatch, result_factory=_raise_cancel)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(backend.run_episode(task, _make_proxy()))


def test_load_harbor_tasks_validates_structure_ignores_stray_root_instruction(
    tmp_path: Path,
) -> None:
    # A stray instruction.md at dataset root must not hide valid child tasks.
    (tmp_path / "instruction.md").write_text("root README\n", encoding="utf-8")

    # Incomplete child directory (missing tests/ and environment/) must be skipped
    # before applying `limit`.
    (tmp_path / "00-incomplete").mkdir()
    (tmp_path / "00-incomplete" / "task.toml").write_text(
        'version = "1.0"\n', encoding="utf-8"
    )
    (tmp_path / "00-incomplete" / "instruction.md").write_text(
        "no tests\n", encoding="utf-8"
    )

    _create_valid_harbor_task(tmp_path / "task-b", docker_image="python:3.12-slim")
    _create_valid_harbor_task(tmp_path / "task-a")

    all_tasks = HarborDatasetLoader.load_rows(tmp_path)
    assert [t["task_id"] for t in all_tasks] == ["task-a", "task-b"]

    selected = HarborDatasetLoader.load_rows(
        tmp_path, task_ids=["task-b", "task-a"], limit=1
    )
    assert selected == [
        {"task_id": "task-b", "task_path": str((tmp_path / "task-b").resolve())}
    ]

    ds = get_harbor_rl_dataset(str(tmp_path), limit=1)
    assert len(ds) == 1
    assert ds[0]["task_id"] == "task-a"

    routed_ds = get_custom_dataset(
        split="train",
        dataset_config=TrainDatasetConfig(
            path=str(tmp_path),
            type="rl",
            dataset_kwargs={"limit": 2},
            scheduling_spec=None,
        ),
    )
    assert [row["task_id"] for row in routed_ds] == ["task-a", "task-b"]

    with pytest.raises(ValueError, match="not found"):
        HarborDatasetLoader.load_rows(tmp_path, task_ids=["missing-task"])


def test_harbor_train_helpers_select_terminus_options_and_validate_batch_size() -> None:
    cfg_terminus = HarborTrainConfig(agent_name="terminus-2")
    cfg_terminus.gconfig.max_new_tokens = 4096
    cfg_terminus.gconfig.temperature = 0.7
    cfg_terminus.gconfig.top_p = 0.95
    wf_terminus = cfg_terminus.build_workflow_kwargs()
    assert wf_terminus["terminus_kwargs"] == {
        "max_turns": 32,
        "temperature": 0.7,
        "enable_summarize": False,
        "llm_call_kwargs": {"max_tokens": 4096, "top_p": 0.95},
    }

    cfg_codex = HarborTrainConfig(agent_name="codex")
    wf_codex = cfg_codex.build_workflow_kwargs()
    assert wf_codex["terminus_kwargs"] == {}
    assert wf_codex["agent_kwargs"] == {}

    cfg_codex.train_dataset.path = "/tmp/tasks"
    cfg_codex.train_dataset.batch_size = 4
    with pytest.raises(ValueError, match="train_dataset.batch_size=4"):
        cfg_codex.validate_dataset_size(1)


def test_harbor_backend_preserves_trial_config_defaults_unless_overridden(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    task_dir = tmp_path / "task-base"
    _create_valid_harbor_task(task_dir)
    base_cfg = tmp_path / "base_trial.yaml"
    base_cfg.write_text(
        yaml.safe_dump(
            {
                "trials_dir": str(tmp_path / "custom_trials"),
                "timeout_multiplier": 2.5,
                "agent": {"name": "claude-code", "model_name": "default"},
                "environment": {
                    "type": "daytona",
                    "delete": False,
                    "force_build": True,
                },
            }
        ),
        encoding="utf-8",
    )

    def _ok_result(cfg: Any) -> Any:
        return SimpleNamespace(
            trial_name=cfg.trial_name,
            trial_uri=f"file://{cfg.trials_dir}/{cfg.trial_name}",
            task_name="task-base",
            verifier_result=SimpleNamespace(rewards={"reward": 1.0}),
            exception_info=None,
            reward_valid=True,
        )

    seen_configs, _ = _install_fake_harbor(monkeypatch, result_factory=_ok_result)
    backend = HarborBackend(trial_config_path=base_cfg)
    outcome = asyncio.run(
        backend.run_episode(
            {"task_id": "t-base", "task_path": str(task_dir)}, _make_proxy()
        )
    )
    assert outcome.status == "ok"
    cfg = seen_configs[-1]
    assert cfg.agent.name == "claude-code"
    assert cfg.environment.type == "daytona"
    assert cfg.environment.delete is False
    assert cfg.environment.force_build is True
    assert cfg.trials_dir == Path(tmp_path / "custom_trials")
    assert cfg.timeout_multiplier == 2.5

    # Explicit overrides still take precedence over base_trial.yaml.
    seen_override, _ = _install_fake_harbor(monkeypatch, result_factory=_ok_result)
    backend_override = HarborBackend(
        trial_config_path=base_cfg,
        environment_type="opensandbox",
        delete_environment=True,
    )
    asyncio.run(
        backend_override.run_episode(
            {"task_id": "t-override", "task_path": str(task_dir)}, _make_proxy()
        )
    )
    assert seen_override[-1].environment.type == "opensandbox"
    assert seen_override[-1].environment.delete is True


def test_harbor_backend_rejects_invalid_primary_reward_and_ambiguous_multi_metrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    task_dir = tmp_path / "task-rewards"
    _create_valid_harbor_task(task_dir)
    task = {"task_id": "t-rew", "task_path": str(task_dir)}

    with pytest.raises(ValueError, match="reward_aggregation"):
        HarborBackend(reward_aggregation="max")  # type: ignore[arg-type]

    # Case 1: configured reward_key is present with NaN -> never substitute runtime.
    _install_fake_harbor(
        monkeypatch,
        result_factory=lambda cfg: SimpleNamespace(
            trial_name=cfg.trial_name,
            trial_uri=f"file://{cfg.trials_dir}/{cfg.trial_name}",
            task_name="task-rewards",
            verifier_result=SimpleNamespace(
                rewards={"reward": float("nan"), "runtime": 12.0}
            ),
            exception_info=None,
            reward_valid=True,
        ),
    )
    backend_mean = HarborBackend(trials_dir=tmp_path, reward_aggregation="mean")
    nan_outcome = asyncio.run(backend_mean.run_episode(task, _make_proxy()))
    assert nan_outcome.status == "env_error"
    assert nan_outcome.reward is None
    assert nan_outcome.reason == "invalid_verifier_reward"
    assert nan_outcome.metrics["harbor_reward_runtime"] == 12.0

    # Case 2: reward_key absent with multiple numeric metrics -> rejected in strict mode,
    # averaged only when reward_aggregation="mean" is explicitly configured.
    _install_fake_harbor(
        monkeypatch,
        result_factory=lambda cfg: SimpleNamespace(
            trial_name=cfg.trial_name,
            trial_uri=f"file://{cfg.trials_dir}/{cfg.trial_name}",
            task_name="task-rewards",
            verifier_result=SimpleNamespace(rewards={"accuracy": 0.8, "latency": 12.0}),
            exception_info=None,
            reward_valid=True,
        ),
    )
    backend_strict = HarborBackend(trials_dir=tmp_path)
    strict_outcome = asyncio.run(backend_strict.run_episode(task, _make_proxy()))
    assert strict_outcome.status == "env_error"
    assert strict_outcome.reward is None
    assert strict_outcome.reason == "invalid_verifier_reward"

    mean_outcome = asyncio.run(backend_mean.run_episode(task, _make_proxy()))
    assert mean_outcome.status == "ok"
    assert mean_outcome.reward == pytest.approx(6.4)


def test_harbor_backend_weighted_rewards() -> None:
    """Explicit weights override the primary reward and require every metric."""
    rewards = {"reward": 0.0, "accuracy": 0.8, "latency": 12.0}
    result = _FakeTrialResult(verifier_result=SimpleNamespace(rewards=rewards))
    assert HarborBackend()._result_to_outcome(result).reward == 0.0
    backend = HarborBackend(reward_weights={"accuracy": 2.0, "latency": -0.05})
    outcome = backend._result_to_outcome(result)
    assert outcome.reward == pytest.approx(1.0)
    assert outcome.metrics["harbor_reward_latency"] == 12.0

    del rewards["latency"]
    assert backend._result_to_outcome(result).status == "env_error"
    rewards["latency"] = float("nan")
    assert backend._result_to_outcome(result).status == "env_error"
    with pytest.raises(ValueError, match="reward_weights"):
        HarborBackend(reward_weights={"accuracy": float("inf")})


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["default", "opt_in", "timeout", "invalid_tool"])
async def test_harbor_overflow_reward_requires_explicit_opt_in(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Preserve a grade only for an isolated overflow with backend approval."""
    from areal.experimental.openai.proxy import workflow as proxy

    class GradedBackend(HarborBackend):
        preserve_reward_on_context_overflow = Mock(return_value=True)

    backend = HarborBackend() if case == "default" else GradedBackend()
    grade = EpisodeOutcome(reward=1.0)
    workflow = proxy.OpenAIProxyWorkflow(
        mode="inline", agent=backend, export_style="concat"
    )
    client = AsyncMock(
        context_overflow=True,
        interaction_count=1,
        system_error=False,
        invalid_tool_json=case == "invalid_tool",
        model_execution_timeout=case == "timeout",
    )
    client.export_interactions.return_value = {}
    monkeypatch.setattr(proxy, "OpenAIProxyClient", lambda **kwargs: client)
    monkeypatch.setattr(proxy, "stats_tracker", Mock())
    monkeypatch.setattr(proxy.workflow_context, "get_aiohttp_session", AsyncMock())
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    monkeypatch.setattr(workflow, "_run_agent", AsyncMock(return_value=grade))

    await workflow.arun_episode(None, {})

    client.set_last_reward.assert_awaited_once_with(1.0, final_task_reward=True)
    options = client.export_interactions.await_args.kwargs
    assert options.get("reset_task_reward", False) == (case != "opt_in")
    if case == "opt_in":
        GradedBackend.preserve_reward_on_context_overflow.assert_called_once_with(
            grade, export_style="concat"
        )


def test_harbor_backend_infra_exception_after_timeout_vetoes_model_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    task_dir = tmp_path / "task-multi-exc"
    _create_valid_harbor_task(task_dir)
    task = {"task_id": "t-exc", "task_path": str(task_dir)}

    timeout_exc = SimpleNamespace(
        exception_type="AgentTimeoutError", exception_message="agent timed out"
    )
    infra_exc = SimpleNamespace(
        exception_type="SandboxDisconnectedError",
        exception_message="container lost during verification",
    )

    # Unscored trial with timeout followed by infra failure -> env_error (not model_error).
    _install_fake_harbor(
        monkeypatch,
        result_factory=lambda cfg: SimpleNamespace(
            trial_name=cfg.trial_name,
            trial_uri=f"file://{cfg.trials_dir}/{cfg.trial_name}",
            task_name="task-multi-exc",
            verifier_result=None,
            exception_info=timeout_exc,
            recorded_exceptions=lambda: [timeout_exc, infra_exc],
            reward_valid=False,
        ),
    )
    backend = HarborBackend(trials_dir=tmp_path)
    outcome = asyncio.run(backend.run_episode(task, _make_proxy()))
    assert outcome.status == "env_error"
    assert outcome.reward is None
    assert outcome.reason == "SandboxDisconnectedError"
    assert outcome.metadata["harbor_exception_types"] == [
        "AgentTimeoutError",
        "SandboxDisconnectedError",
    ]

    # Harbor 0.23 (reward_valid absent) with 0.0 reward + trailing infra failure -> env_error.
    _install_fake_harbor(
        monkeypatch,
        result_factory=lambda cfg: SimpleNamespace(
            trial_name=cfg.trial_name,
            trial_uri=f"file://{cfg.trials_dir}/{cfg.trial_name}",
            task_name="task-multi-exc",
            verifier_result=SimpleNamespace(rewards={"reward": 0.0}),
            exception_info=timeout_exc,
            recorded_exceptions=lambda: [timeout_exc, infra_exc],
        ),
    )
    legacy_outcome = asyncio.run(backend.run_episode(task, _make_proxy()))
    assert legacy_outcome.status == "env_error"
    assert legacy_outcome.reward is None
    assert legacy_outcome.reason == "SandboxDisconnectedError"

    # Timeout alone without valid reward -> still classified as model_error.
    _install_fake_harbor(
        monkeypatch,
        result_factory=lambda cfg: SimpleNamespace(
            trial_name=cfg.trial_name,
            trial_uri=f"file://{cfg.trials_dir}/{cfg.trial_name}",
            task_name="task-multi-exc",
            verifier_result=None,
            exception_info=timeout_exc,
            recorded_exceptions=lambda: [timeout_exc],
            reward_valid=False,
        ),
    )
    timeout_only = asyncio.run(backend.run_episode(task, _make_proxy()))
    assert timeout_only.status == "model_error"
    assert timeout_only.reward is None
    assert timeout_only.reason == "AgentTimeoutError"


def test_harbor_backend_invalid_verifier_output_with_timeout_returns_env_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    task_dir = tmp_path / "task-timeout-rewards"
    _create_valid_harbor_task(task_dir)
    task = {"task_id": "t-timeout-rew", "task_path": str(task_dir)}
    timeout_exc = _FakeExceptionInfo("AgentTimeoutError", "agent timed out")

    results = iter(
        [
            # Invalid NaN reward + timeout -> env_error (must not become trainable 0).
            _FakeTrialResult(
                verifier_result=SimpleNamespace(rewards={"reward": float("nan")}),
                exception_info=timeout_exc,
            ),
            # Non-numeric primary reward + timeout -> env_error.
            _FakeTrialResult(
                verifier_result=SimpleNamespace(rewards={"reward": "bad"}),
                exception_info=timeout_exc,
            ),
            # Ambiguous multi-metric output under strict mode + timeout -> env_error.
            _FakeTrialResult(
                verifier_result=SimpleNamespace(rewards={"a": 1.0, "b": 0.0}),
                exception_info=timeout_exc,
            ),
            # Absent verifier output + timeout -> model_error.
            _FakeTrialResult(
                verifier_result=None,
                exception_info=timeout_exc,
                reward_valid=False,
            ),
            # Valid zero reward without exception -> ok with 0.0.
            _FakeTrialResult(
                verifier_result=SimpleNamespace(rewards={"reward": 0.0}),
                exception_info=None,
                reward_valid=True,
            ),
            # Valid graded timeout reward -> ok with 0.0.
            _FakeTrialResult(
                verifier_result=SimpleNamespace(rewards={"reward": 0.0}),
                exception_info=timeout_exc,
                reward_valid=True,
            ),
        ]
    )
    _install_fake_harbor(monkeypatch, result_factory=lambda _cfg: next(results))
    backend = HarborBackend(trials_dir=tmp_path)

    for _ in range(3):
        rejected = asyncio.run(backend.run_episode(task, _make_proxy()))
        assert rejected.status == "env_error"
        assert rejected.reward is None
        assert rejected.reason == "invalid_verifier_reward"
        assert rejected.metadata["harbor_exception_type"] == "AgentTimeoutError"

    absent_timeout = asyncio.run(backend.run_episode(task, _make_proxy()))
    assert absent_timeout.status == "model_error"
    assert absent_timeout.reward is None
    assert absent_timeout.reason == "AgentTimeoutError"

    valid_zero = asyncio.run(backend.run_episode(task, _make_proxy()))
    assert valid_zero.status == "ok"
    assert valid_zero.reward == 0.0
    assert valid_zero.reason is None

    graded_zero_timeout = asyncio.run(backend.run_episode(task, _make_proxy()))
    assert graded_zero_timeout.status == "ok"
    assert graded_zero_timeout.reward == 0.0
    assert graded_zero_timeout.reason == "AgentTimeoutError"


def test_harbor_backend_agent_import_path_overrides_inherited_name_and_rejects_conflict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    task_dir = tmp_path / "task-custom-agent"
    _create_valid_harbor_task(task_dir)
    task = {"task_id": "t-custom", "task_path": str(task_dir)}

    base_cfg = tmp_path / "base_trial.yaml"
    base_cfg.write_text(
        yaml.safe_dump(
            {
                "agent": {
                    "name": "terminus-2",
                    "model_name": "default",
                    "kwargs": {"parser_name": "xml"},
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="agent_name"):
        HarborBackend(
            agent_name="terminus-2",
            agent_import_path="pkg.mod:Custom",
        )
    with pytest.raises(ValueError, match="agent_name"):
        HarborBackend(
            trial_config_path=base_cfg,
            agent_name="terminus-2",
            agent_import_path="pkg.mod:Custom",
        )

    seen_configs, _ = _install_fake_harbor(
        monkeypatch,
        result_factory=lambda cfg: _FakeTrialResult(
            trial_name=cfg.trial_name,
            verifier_result=SimpleNamespace(rewards={"reward": 1.0}),
            reward_valid=True,
        ),
    )

    # Standalone custom agent import path must not populate agent.name.
    standalone = HarborBackend(
        trials_dir=tmp_path,
        agent_import_path="pkg.mod:Custom",
    )
    standalone_outcome = asyncio.run(standalone.run_episode(task, _make_proxy()))
    assert standalone_outcome.status == "ok"
    assert standalone_outcome.metadata["harbor_agent"] == "pkg.mod:Custom"
    assert seen_configs[-1].agent.import_path == "pkg.mod:Custom"
    assert not hasattr(seen_configs[-1].agent, "name")

    # Explicit agent_import_path overrides inherited agent.name from trial_config_path.
    overriding = HarborBackend(
        trials_dir=tmp_path,
        trial_config_path=base_cfg,
        agent_import_path="pkg.mod:Custom",
    )
    override_outcome = asyncio.run(overriding.run_episode(task, _make_proxy()))
    assert override_outcome.status == "ok"
    assert override_outcome.metadata["harbor_agent"] == "pkg.mod:Custom"
    cfg = seen_configs[-1]
    assert cfg.agent.import_path == "pkg.mod:Custom"
    assert not hasattr(cfg.agent, "name")
    assert cfg.agent.kwargs == {"parser_name": "xml"}
    assert cfg.agent.env["OPENAI_BASE_URL"] == "http://10.0.0.5:8080/v1"


def test_harbor_backend_environment_import_path_and_proxy_bridge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from contextlib import asynccontextmanager
    from dataclasses import replace

    task_dir = tmp_path / "task-custom-env-bridge"
    _create_valid_harbor_task(task_dir)
    task = {"task_id": "t-bridge", "task_path": str(task_dir)}

    with pytest.raises(ValueError, match="environment_type"):
        HarborBackend(
            environment_type="docker",
            environment_import_path="custom.env:RemoteEnv",
        )

    bridge_events: list[tuple[str, Any]] = []

    class _FakeProxyBridge:
        def __init__(self, *, gateway_url: str, fail_bind: bool = False) -> None:
            self.gateway_url = gateway_url
            self.fail_bind = fail_bind
            bridge_events.append(("init", gateway_url))

        @asynccontextmanager
        async def bind(self, proxy: ProxyEndpoint, *, model: str | None = None):
            bridge_events.append(("enter", (proxy.base_url, proxy.api_key, model)))
            if self.fail_bind:
                raise RuntimeError("bridge register failed")
            bridged = replace(
                proxy,
                base_url=self.gateway_url,
                api_key="bridged-gateway-secret",
            )
            try:
                yield bridged, "bridged-model-alias-1"
            finally:
                bridge_events.append(("exit", proxy.session_id))

        async def aclose(self) -> None:
            bridge_events.append(("aclose", None))

    bridge_mod = ModuleType("_test_proxy_bridge_mod")
    bridge_mod.FakeBridge = _FakeProxyBridge  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "_test_proxy_bridge_mod", bridge_mod)

    observed_env_key: list[str | None] = []

    def _on_run(trial: Any) -> None:
        key_var = getattr(trial.config.agent, "model_api_key_name", None)
        observed_env_key.append(os.environ.get(key_var or ""))

    seen_configs, _ = _install_fake_harbor(
        monkeypatch,
        result_factory=lambda cfg: _FakeTrialResult(
            trial_name=cfg.trial_name,
            verifier_result=SimpleNamespace(rewards={"reward": 1.0}),
            reward_valid=True,
        ),
        on_run=_on_run,
    )

    backend = HarborBackend(
        trials_dir=tmp_path,
        agent_import_path="custom.agent:CustomHarborAgent",
        model="default",
        environment_import_path="custom.env:RemoteEnv",
        proxy_bridge_import_path="_test_proxy_bridge_mod:FakeBridge",
        proxy_bridge_kwargs={"gateway_url": "https://gateway.example/api/v1"},
        inject_extra_allowed_hosts=False,
    )

    # Backend must remain picklable across RPC worker serialization.
    restored = pickle.loads(pickle.dumps(backend))
    assert restored.environment_import_path == "custom.env:RemoteEnv"
    assert restored.environment_type is None
    assert restored.proxy_bridge_import_path == "_test_proxy_bridge_mod:FakeBridge"

    outcome = asyncio.run(restored.run_episode(task, _make_proxy()))
    assert outcome.status == "ok"
    assert outcome.reward == 1.0
    assert outcome.metadata["harbor_environment"] == "custom.env:RemoteEnv"

    cfg = seen_configs[-1]
    assert cfg.environment.import_path == "custom.env:RemoteEnv"
    assert not hasattr(cfg.environment, "type")
    assert cfg.agent.model_name == "bridged-model-alias-1"
    assert cfg.agent.base_url == "https://gateway.example/api/v1"
    assert cfg.agent.env["OPENAI_BASE_URL"] == "https://gateway.example/api/v1"
    assert not hasattr(cfg.agent, "extra_allowed_hosts")
    # Secret must live only in the scoped env var during the trial, never in lock.json.
    assert "bridged-gateway-secret" not in cfg.model_dump_json()
    assert observed_env_key == ["bridged-gateway-secret"]
    assert os.environ.get(cfg.agent.model_api_key_name) is None

    # Non-LLM oracle skips the proxy bridge cleanly.
    oracle_outcome = asyncio.run(
        restored.run_episode({**task, "agent_name": "oracle"}, _make_proxy())
    )
    assert oracle_outcome.status == "ok"
    assert len([e for e in bridge_events if e[0] == "enter"]) == 1

    asyncio.run(restored.aclose())
    assert ("exit", "eval-session-42") in bridge_events
    assert ("aclose", None) in bridge_events

    # Bridge bind failure returns env_error without crashing the rollout worker.
    failing = HarborBackend(
        trials_dir=tmp_path,
        agent_import_path="custom.agent:Agent",
        environment_import_path="custom.env:RemoteEnv",
        proxy_bridge_import_path="_test_proxy_bridge_mod:FakeBridge",
        proxy_bridge_kwargs={
            "gateway_url": "https://gateway.example/api/v1",
            "fail_bind": True,
        },
    )
    failed_outcome = asyncio.run(failing.run_episode(task, _make_proxy()))
    assert failed_outcome.status == "env_error"
    assert failed_outcome.reward is None
    assert "bridge register failed" in (failed_outcome.reason or "")


def test_harbor_train_config_custom_import_paths() -> None:
    cfg = HarborTrainConfig(
        agent_name=None,
        agent_import_path="custom.agent:CustomHarborAgent",
        harbor_model="default",
        environment_type=None,
        environment_import_path="custom.env:RemoteEnv",
        proxy_bridge_import_path="custom.bridge:GatewayBridge",
        proxy_bridge_kwargs={"renew_interval_sec": 90},
        agent_env={"EXTRA_A": "1"},
        environment_env={"EXTRA_E": "2"},
        inject_extra_allowed_hosts=False,
    )
    wf_kwargs = cfg.build_workflow_kwargs()
    assert wf_kwargs["agent_name"] is None
    assert wf_kwargs["agent_import_path"] == "custom.agent:CustomHarborAgent"
    assert wf_kwargs["environment_type"] is None
    assert wf_kwargs["environment_import_path"] == "custom.env:RemoteEnv"
    assert wf_kwargs["proxy_bridge_import_path"] == "custom.bridge:GatewayBridge"
    assert wf_kwargs["proxy_bridge_kwargs"] == {"renew_interval_sec": 90}
    assert wf_kwargs["agent_env"] == {"EXTRA_A": "1"}
    assert wf_kwargs["environment_env"] == {"EXTRA_E": "2"}
    assert wf_kwargs["inject_extra_allowed_hosts"] is False
    assert wf_kwargs["terminus_kwargs"] == {}

    # Constructed HarborBackend validates cleanly.
    backend = HarborBackend(**wf_kwargs)
    assert backend.agent_name is None
    assert backend.environment_type is None
    assert backend.environment_import_path == "custom.env:RemoteEnv"
    assert backend.inject_proxy_env is True


def test_harbor_train_config_inject_proxy_env_false_preserves_claude_code_bearer_auth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    task = {"task_id": "t1-case011", "task_path": str(tmp_path / "t1-case011")}
    seen_configs, _ = _install_fake_harbor(
        monkeypatch,
        result_factory=lambda cfg: _FakeTrialResult(
            trial_name=cfg.trial_name,
            verifier_result=SimpleNamespace(rewards={"reward": 0.5}),
            reward_valid=True,
        ),
    )
    cfg = HarborTrainConfig(
        agent_name="claude-code",
        harbor_model="hosted_vllm/default",
        environment_type=None,
        environment_import_path="custom.env:RemoteEnv",
        agent_env={"CLAUDE_CODE_MAX_OUTPUT_TOKENS": "16384"},
        inject_proxy_env=False,
        inject_extra_allowed_hosts=False,
        trials_dir=str(tmp_path),
    )
    wf_kwargs = cfg.build_workflow_kwargs()
    assert wf_kwargs["inject_proxy_env"] is False

    backend = HarborBackend(**wf_kwargs)
    proxy = ProxyEndpoint(
        base_url="https://gateway.example/api",
        api_key="gateway-bearer-secret",
        session_id="sess-cc-1",
    )
    outcome = asyncio.run(backend.run_episode(task, proxy))
    assert outcome.status == "ok"
    assert outcome.reward == 0.5

    trial_cfg = seen_configs[-1]
    assert trial_cfg.agent.base_url == "https://gateway.example/api"
    assert trial_cfg.agent.model_api_key_name.startswith("AREAL_HARBOR_API_KEY_")
    # Custom agent_env is preserved without injecting conflicting ANTHROPIC_API_KEY.
    assert trial_cfg.agent.env == {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": "16384"}
    assert "gateway-bearer-secret" not in trial_cfg.model_dump_json()


def test_harbor_backend_export_reward_hooks_for_split_concat_rollouts() -> None:
    backend = HarborBackend(agent_name="claude-code")

    assert (
        backend.get_episode_reward_for_export({}, 0.25, export_style="concat") == 0.25
    )
    assert backend.get_episode_reward_for_export({}, 0.0, export_style="concat") == 0.0
    assert (
        backend.get_episode_reward_for_export({}, float("nan"), export_style="concat")
        is None
    )
    assert (
        backend.get_episode_reward_for_export({}, 0.25, export_style="individual")
        is None
    )

    assert backend.get_failure_reward_for_export({}, export_style="concat") == 0.0
    assert backend.get_failure_reward_for_export({}, export_style="individual") is None

    assert (
        backend.get_response_validation_policy_for_export(
            {}, 0.25, export_style="concat"
        )
        == "artifact_reward"
    )
    assert (
        backend.get_response_validation_policy_for_export(
            {}, 0.25, export_style="individual"
        )
        == "final_response"
    )
    assert (
        backend.get_response_validation_policy_for_export(
            {}, float("inf"), export_style="concat"
        )
        == "final_response"
    )
    assert (
        backend.get_deduplicate_shared_ancestors_for_export({}, export_style="concat")
        is True
    )
    assert (
        backend.get_deduplicate_shared_ancestors_for_export(
            {}, export_style="individual"
        )
        is False
    )
