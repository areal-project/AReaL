# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import pickle
import secrets
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from examples.agent_service.evaluation.swe_mm_backend import (
    SWEAgentOpenSandboxBackend,
    _normalize_issue_markdown,
    _normalize_litellm_model,
    _runtime_type,
)

from areal.api.env_api import EnvBackend, ProxyEndpoint


def test_backend_pickle_preserves_protocol() -> None:
    backend = SWEAgentOpenSandboxBackend(model="qwen3")
    restored = pickle.loads(pickle.dumps(backend))
    assert isinstance(restored, EnvBackend)
    assert restored == backend


def test_normalize_issue_markdown_converts_html_and_bare_data_uris() -> None:
    uri = "data:image/png;base64,aW1hZ2U="
    raw = (
        f'HTML <img width="400" src="{uri}" /> '
        f"Link [shot]({uri}) "
        f"Bare {uri} "
        f"Existing ![ok]({uri})"
    )
    out = _normalize_issue_markdown(raw)
    assert "<img" not in out
    assert f"![issue]({uri})" in out
    assert f"![shot]({uri})" in out
    assert f"![ok]({uri})" in out
    assert out.count(f"]({uri})") == 4


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("/storage/models/Qwen", "openai//storage/models/Qwen"),
        ("qwen3", "openai/qwen3"),
        ("openai/default", "openai/default"),
        ("anthropic/claude-example", "anthropic/claude-example"),
    ],
)
def test_normalize_litellm_model(model: str, expected: str) -> None:
    assert _normalize_litellm_model(model) == expected


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    modules = {}

    def install(name: str, **attrs: Any) -> ModuleType:
        if name not in modules:
            module = ModuleType(name)
            modules[name] = module
            monkeypatch.setitem(sys.modules, name, module)
            if "." in name:
                parent, attr = name.rsplit(".", 1)
                setattr(install(parent), attr, module)
        vars(modules[name]).update(attrs)
        return modules[name]

    proxy = ProxyEndpoint("https://model.invalid/v1", secrets.token_hex(), "session/1")
    key = secrets.token_hex()
    config_path = tmp_path / "config" / "default_mm_with_images.yaml"
    config_path.parent.mkdir()
    config_path.touch()
    backend = SWEAgentOpenSandboxBackend(
        sweagent_root=str(tmp_path),
        trajectories_dir=str(tmp_path / "outputs"),
        opensandbox_domain="sandbox.invalid",
        opensandbox_api_key=key,
    )
    state = SimpleNamespace(
        proxy=proxy,
        backend=backend,
        key=key,
        fail=None,
        resolved=True,
        patch="diff --git a/file b/file",
        deleted=[],
        closed=[],
        connected=[],
        probes=[],
        sessions=[],
        reports=[],
        outputs=[],
        registered={},
        task={
            "image": "test-image",
            "instance_id": "repo/issue",
            "base_commit": "HEAD",
            "problem_statement": "fix it",
            "images_b64": ["aW1hZ2U="],
        },
    )
    main_thread = threading.get_ident()
    monkeypatch.setattr(
        "examples.agent_service.evaluation.swe_mm_backend.getproxies", dict
    )
    monkeypatch.setattr(
        "examples.agent_service.evaluation.swe_mm_backend._logger",
        lambda: SimpleNamespace(warning=lambda *args: None),
    )

    class Remote:
        def __init__(self, *, host: str, port: None, auth_token: str) -> None:
            assert port is None
            self.token = auth_token

        @property
        def _headers(self) -> dict[str, str]:
            return {"X-API-Key": self.token}

        async def is_alive(self, *, timeout: float) -> SimpleNamespace:
            state.probes.append((timeout, self._headers))
            remote.aiohttp.ClientSession()
            return SimpleNamespace(is_alive=True)

        async def wait_until_alive(self, *, timeout: float) -> None:
            await self.is_alive(timeout=0.15)
            if state.fail == "start":
                raise RuntimeError(key)

        async def run_in_session(self, action: str) -> None:
            assert action == "ls"

    def session(**kwargs: Any) -> None:
        state.sessions.append(kwargs)

    aiohttp = install("aiohttp", ClientSession=session)
    remote = install("swerex.runtime.remote", RemoteRuntime=Remote, aiohttp=aiohttp)
    install("swerex.deployment.abstract", AbstractDeployment=object)

    class Sandbox:
        id = "sandbox-id"

        def __init__(self, phase: str) -> None:
            self.loop = asyncio.get_running_loop()
            self.phase = phase
            self.files = self.commands = self

        @classmethod
        async def create(
            cls, image: str, *, connection_config: Any, **kwargs: Any
        ) -> Sandbox:
            expected_image = state.task.get("local_image") or state.task["image"]
            assert image == expected_image and connection_config.use_server_proxy
            assert kwargs.get("resource") == {"cpu": "2", "memory": "4Gi"}
            return cls("start")

        @classmethod
        async def connect(cls, sandbox_id: str, *, connection_config: Any) -> Sandbox:
            assert state.closed == ["start"] and connection_config.use_server_proxy
            state.connected.append(sandbox_id)
            return cls("verify")

        async def get_endpoint(self, port: int) -> SimpleNamespace:
            assert port == 8000
            return SimpleNamespace(
                endpoint="sandbox.invalid/proxy/8000", headers={"Route": "test"}
            )

        async def write_files(self, entries: list[Any]) -> None:
            assert entries[0].path == "/tmp/eval.sh" and entries[0].data == "run tests"

        async def run(self, command: str) -> SimpleNamespace:
            if self.phase == "start":
                assert "core.fileMode false" in command
                assert "--maxWorkers=2" in command
                assert "nohup swerex-remote" in command
                return SimpleNamespace(error=None)
            assert "cd /testbed && bash /tmp/eval.sh" in command
            if state.fail == "verify":
                raise TimeoutError(key)
            return SimpleNamespace(
                error=None,
                logs=SimpleNamespace(
                    stdout=[SimpleNamespace(text="out")],
                    stderr=[SimpleNamespace(text="err")],
                ),
            )

        async def close(self) -> None:
            assert self.loop is asyncio.get_running_loop()
            state.closed.append(self.phase)

    class Client:
        def __init__(self, *, trust_env: bool, timeout: float) -> None:
            assert trust_env and timeout == 30

        async def __aenter__(self) -> Client:
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

        async def delete(self, url: str, *, headers: dict[str, str]) -> SimpleNamespace:
            assert headers["OPEN-SANDBOX-API-KEY"] == key
            assert url.endswith("/v1/sandboxes/sandbox-id")
            state.deleted.append(url)
            return SimpleNamespace(status_code=404)

    install("opensandbox", Sandbox=Sandbox)
    install("opensandbox.config", ConnectionConfig=SimpleNamespace)
    install("opensandbox.models.filesystem", WriteEntry=SimpleNamespace)
    install("httpx", AsyncClient=Client)

    class Env:
        def __init__(self, *, deployment: Any, **kwargs: Any) -> None:
            self.deployment = deployment

        def start(self) -> None:
            assert threading.get_ident() != main_thread
            asyncio.run(self.deployment.start())

        def close(self) -> None:
            asyncio.run(self.deployment.stop())

    class Agent:
        def __init__(self, config: dict[str, Any]) -> None:
            state.config = config
            self.model = SimpleNamespace(query=lambda: None)

        def run(
            self, *, env: Env, problem_statement: Any, output_dir: Path
        ) -> SimpleNamespace:
            assert threading.get_ident() != main_thread
            assert "data:image/png;base64," in problem_statement.text
            env_problem = problem_statement.get_problem_statement_for_env()
            assert "data:image/png;base64," not in env_problem
            assert len(env_problem) <= 32768
            state.outputs.append(output_dir)
            self.model.query()
            asyncio.run(env.deployment.runtime.run_in_session("ls"))
            if state.fail == "agent":
                raise RuntimeError(proxy.api_key)
            if state.fail == "cancel":
                raise asyncio.CancelledError
            return SimpleNamespace(info={"submission": state.patch})

    def report(
        *,
        test_spec: Any,
        prediction: dict[str, Any],
        test_log_path: str | Path,
        include_tests_status: bool,
    ) -> dict[str, Any]:
        assert include_tests_status and prediction["model_patch"] == state.patch
        assert isinstance(test_log_path, str)
        state.reports.append(Path(test_log_path).read_text())
        return {
            test_spec.instance_id: {
                "resolved": state.resolved,
                "patch_successfully_applied": True,
                "tests_status": {
                    "FAIL_TO_PASS": {"success": ["test"]},
                    "PASS_TO_PASS": {"failure": []},
                },
                "private": key,
            }
        }

    install("sweagent.agent.problem_statement", TextProblemStatement=SimpleNamespace)
    install("sweagent.environment.repo", PreExistingRepoConfig=SimpleNamespace)
    install("sweagent.environment.swe_env", SWEEnv=Env)
    install(
        "sweagent.agent.agents",
        DefaultAgentConfig=SimpleNamespace(model_validate=dict),
        get_agent_from_config=Agent,
    )
    install(
        "litellm", model_cost=state.registered, register_model=state.registered.update
    )
    install(
        "yaml",
        safe_load=lambda _: {
            "agent": {
                "tools": {
                    "bundles": [
                        {"path": "tools/registry"},
                        {"path": "tools/web_browser"},
                    ]
                }
            }
        },
    )
    install("swebench.harness.grading", get_eval_report=report)
    install(
        "swebench.harness.test_spec.test_spec",
        make_test_spec=lambda task: SimpleNamespace(
            instance_id=task["instance_id"], eval_script="run tests"
        ),
    )
    return state


@pytest.mark.asyncio
async def test_empty_patch_skips_verifier_and_isolates_outputs(
    sdk: SimpleNamespace,
) -> None:
    sdk.patch = "  \n"
    outcomes = await asyncio.gather(
        *(sdk.backend.run_episode(sdk.task, sdk.proxy) for _ in range(2))
    )
    for outcome in outcomes:
        assert (outcome.status, outcome.reward, outcome.reason) == (
            "ok",
            0.0,
            "empty_patch",
        )
    assert len(set(sdk.outputs)) == 2
    assert not sdk.connected and not sdk.reports
    assert len(sdk.deleted) == 2 and sdk.closed == ["start", "start"]


@pytest.mark.asyncio
@pytest.mark.parametrize("resolved", [True, False])
async def test_submission_grades_native_sse(
    sdk: SimpleNamespace, resolved: bool
) -> None:
    sdk.resolved = resolved
    outcome = await sdk.backend.run_episode(sdk.task, sdk.proxy)
    assert outcome.status == "ok" and outcome.reward == float(resolved)
    assert outcome.metadata["resolved"] is resolved
    assert outcome.metadata["f2p_success"] == 1 and outcome.metadata["p2p_failure"] == 0
    assert sdk.key not in repr(outcome) and sdk.proxy.api_key not in repr(outcome)
    assert sdk.connected == ["sandbox-id"] and sdk.reports == ["out\nerr"]
    assert sdk.closed == ["start", "verify"] and len(sdk.deleted) == 1
    assert outcome.metrics["llm_calls"] == outcome.metrics["tool_calls"] == 1
    assert outcome.metrics["patch_bytes"] == len(sdk.patch.encode())
    for metric in (
        "sandbox_start_seconds",
        "avg_net_rtt_seconds",
        "llm_total_seconds",
        "tool_total_seconds",
        "verifier_seconds",
    ):
        assert outcome.metrics[metric] >= 0
    assert sdk.config["model"]["api_base"] == sdk.proxy.base_url
    assert sdk.config["model"]["api_key"] == sdk.proxy.api_key
    assert sdk.config["model"]["max_output_tokens"] == 16384
    assert sdk.config["model"]["completion_kwargs"] == {"timeout": 600.0}
    assert sdk.config["model"]["retry"] == {
        "retries": 2,
        "min_wait": 5,
        "max_wait": 15,
    }
    assert sdk.registered["openai/default"]["supports_vision"]
    assert sdk.config["tools"]["execution_timeout"] == 50
    assert len(sdk.config["tools"]["bundles"]) == 1
    assert all(session["trust_env"] for session in sdk.sessions)
    assert sdk.probes[0][1]["Route"] == "test"


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["start", "agent", "verify"])
async def test_failure_always_deletes_sandbox(sdk: SimpleNamespace, phase: str) -> None:
    sdk.fail = phase
    outcome = await sdk.backend.run_episode(sdk.task, sdk.proxy)
    assert outcome.status == "env_error" and outcome.reward is None
    assert sdk.key not in repr(outcome) and sdk.proxy.api_key not in repr(outcome)
    error_logs = list(Path(sdk.backend.trajectories_dir).glob("*/error.log"))
    assert len(error_logs) == 1
    error_text = error_logs[0].read_text(encoding="utf-8")
    assert "[REDACTED]" in error_text
    assert sdk.key not in error_text and sdk.proxy.api_key not in error_text
    assert len(sdk.deleted) == 1
    assert sdk.closed == (["start", "verify"] if phase == "verify" else ["start"])


@pytest.mark.asyncio
async def test_cancel_propagates_after_cleanup(sdk: SimpleNamespace) -> None:
    sdk.fail = "cancel"
    with pytest.raises(asyncio.CancelledError):
        await sdk.backend.run_episode(sdk.task, sdk.proxy)
    assert len(sdk.deleted) == 1


@pytest.mark.asyncio
async def test_runtime_preserves_auth_and_floors_probe_timeout(
    sdk: SimpleNamespace,
) -> None:
    token = secrets.token_hex()
    headers = {"OPEN-SANDBOX-API-KEY": sdk.key}
    runtime = _runtime_type()(
        host="sandbox.invalid",
        port=None,
        auth_token=token,
        headers=headers,
        min_alive_timeout=10,
        metrics={},
    )
    for timeout in (0.15, None, 20):
        await runtime.is_alive(timeout=timeout)
    assert [probe[0] for probe in sdk.probes] == [10, 10, 20]
    assert sdk.probes[0][1] == {**headers, "X-API-Key": token}


@pytest.mark.asyncio
async def test_inline_base64_local_image_and_eval_script_list_schema(
    sdk: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk.task = {
        "instance_id": "chartjs__Chart.js-10157",
        "image": "swebench/base:latest",
        "local_image": "swemm-dev-chartjs-10157:latest",
        "base_commit": "HEAD",
        "problem_statement": "fix it\n![img](data:image/png;base64,aW1hZ2U=)",
    }
    monkeypatch.setitem(
        sys.modules["swebench.harness.test_spec.test_spec"].__dict__,
        "make_test_spec",
        lambda task: SimpleNamespace(
            instance_id=task["instance_id"],
            eval_script_list=["run tests"],
        ),
    )
    outcome = await sdk.backend.run_episode(sdk.task, sdk.proxy)
    assert outcome.status == "ok" and outcome.reward == 1.0
    assert len(sdk.deleted) == 1


def test_train_swe_mm_kwargs_and_dataset_loader(tmp_path: Path) -> None:
    import json

    from examples.agent_service.evaluation.train_swe_mm import (
        SWEMMTrainConfig,
        build_workflow_kwargs,
        load_swe_mm_dataset,
    )

    jsonl = tmp_path / "swemm.jsonl"
    jsonl.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "instance_id": "a__b-1",
                        "problem_statement": "bug 1",
                        "local_image": "img-1:latest",
                    }
                ),
                json.dumps(
                    {
                        "instance_id": "a__b-2",
                        "problem_statement": "bug 2",
                        "local_image": "img-2:latest",
                        "images_b64": ["aW1n"],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    ds = load_swe_mm_dataset(str(jsonl), min_items=4)
    assert len(ds) == 4
    assert "images_b64" in ds.column_names

    cfg = SWEMMTrainConfig(
        dataset_path=str(jsonl),
        opensandbox_domain="sandbox.invalid:80",
        max_steps=40,
        sandbox_cpu="2",
        sandbox_memory="4Gi",
    )
    kwargs = build_workflow_kwargs(cfg)
    backend = SWEAgentOpenSandboxBackend(**kwargs)
    assert isinstance(backend, EnvBackend)
    assert backend.opensandbox_domain == "sandbox.invalid:80"
    assert backend.max_steps == 40
    assert backend.sandbox_cpu == "2" and backend.sandbox_memory == "4Gi"
