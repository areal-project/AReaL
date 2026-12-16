# SPDX-License-Identifier: Apache-2.0

"""Run SWE-agent locally and operate an isolated remote testbed per episode."""

from __future__ import annotations

import asyncio
import os
import re
import secrets
import threading
import traceback
import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from time import monotonic
from typing import Any, ClassVar
from urllib.parse import quote
from urllib.request import getproxies, proxy_bypass

from areal.api.env_api import EpisodeOutcome, ProxyEndpoint

_SDK_LOCK = threading.Lock()
_TRUST_ENV = ContextVar("swe_mm_trust_env", default=False)
_KEY_HEADER = "OPEN-SANDBOX-API-KEY"
_DATA_URI_RE = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+")
_HTML_IMG_DATA_URI_RE = re.compile(
    r"""<img\b[^>]*?\bsrc=["'](data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+)["'][^>]*?>""",
    re.IGNORECASE,
)
_MD_LINK_DATA_URI_RE = re.compile(
    r"(?<!!)\[([^\]]*)\]\((data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+)\)"
)
_BARE_DATA_URI_RE = re.compile(
    r"(?<!\()(data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]+)"
)
_MAX_ENV_PROBLEM_CHARS = 32768


@lru_cache(maxsize=1)
def _logger() -> Any:
    from areal.utils import logging

    return logging.getLogger("SWEAgentOpenSandboxBackend")


def _normalize_litellm_model(model: str) -> str:
    if not model.strip():
        raise ValueError("A model name is required")
    return f"openai/{model}" if model.startswith("/") or "/" not in model else model


def _safe_id(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", value)[:100].strip(".") or "episode"


def _redact_secrets(text: str, *candidates: str | None) -> str:
    for secret in candidates:
        if secret and len(secret) >= 4:
            text = text.replace(secret, "[REDACTED]")
    return text


def _normalize_issue_markdown(
    problem_statement: str, images_b64: list[str] | None = None
) -> str:
    """Ensure inline base64 images use Markdown syntax SWE-agent parses into image_url."""
    text = _HTML_IMG_DATA_URI_RE.sub(r"![issue](\1)", problem_statement)
    text = _MD_LINK_DATA_URI_RE.sub(r"![\1](\2)", text)
    text = _BARE_DATA_URI_RE.sub(r"![issue](\1)", text)
    if images_b64:
        text += "".join(
            f"\n\n![issue](data:image/png;base64,{image})" for image in images_b64
        )
    return text


def _jest_worker_count(sandbox_cpu: str) -> int:
    try:
        return max(1, int(float(sandbox_cpu)))
    except (TypeError, ValueError):
        return 2


def _build_startup_command(token: str, jest_workers: int) -> str:
    jest_wrap = (
        "for J in /testbed/node_modules/.bin/jest "
        "/testbed/packages/*/node_modules/.bin/jest; do "
        'if [ -L "$J" ]; then '
        'R=$(readlink -f "$J") && [ -f "$R" ] && rm -f "$J" && '
        "printf '#!/usr/bin/env node\\n"
        "const a=process.argv.slice(2);\\n"
        'if(!a.some(x=>x==="-i"||x==="--runInBand"||x==="-w"||'
        'x==="--maxWorkers"||x.startsWith("--maxWorkers=")||x.startsWith("-w=")))'
        f'{{process.argv.splice(2,0,"--maxWorkers={jest_workers}");}}\\n'
        'require("%s");\\n\' "$R" > "$J" && chmod +x "$J"; '
        "fi; done"
    )
    return (
        "git -C /testbed config core.fileMode false || true; "
        f"{jest_wrap}; "
        "nohup swerex-remote --host 0.0.0.0 --port 8000 "
        f"--auth-token {token} >/tmp/swerex.log 2>&1 </dev/null &"
    )


def _make_spec(task: dict[str, Any]) -> Any:
    try:
        from swebench.harness.utils import make_test_spec
    except ImportError:
        from swebench.harness.test_spec.test_spec import make_test_spec

    return make_test_spec({"patch": "", **task})


def _eval_script(spec: Any, task: dict[str, Any]) -> str:
    script = getattr(spec, "eval_script", None)
    if script:
        return str(script)
    script_list = getattr(spec, "eval_script_list", None)
    if script_list:
        return "\n".join(str(line) for line in script_list)
    if task.get("eval_script"):
        return str(task["eval_script"])
    raise ValueError(f"No eval_script found for task {task.get('instance_id')!r}")


def _task_image(task: dict[str, Any]) -> str:
    image = task.get("local_image") or task.get("image") or task.get("docker_image")
    if not image:
        raise ValueError(
            f"Task {task.get('instance_id')!r} must provide 'local_image', 'image', or 'docker_image'"
        )
    return str(image)


def _grade(spec: Any, patch: str, log: Path) -> dict[str, Any]:
    from swebench.harness.grading import get_eval_report

    prediction = {
        "instance_id": spec.instance_id,
        "model_name_or_path": "swe-mm",
        "model_patch": patch,
    }
    report = get_eval_report(
        test_spec=spec,
        prediction=prediction,
        test_log_path=str(log),
        include_tests_status=True,
    )[spec.instance_id]
    summary = {
        "resolved": bool(report["resolved"]),
        "patch_successfully_applied": bool(report["patch_successfully_applied"]),
    }
    for group, prefix in (("FAIL_TO_PASS", "f2p"), ("PASS_TO_PASS", "p2p")):
        counts = report.get("tests_status", {}).get(group, {})
        for status in ("success", "failure"):
            summary[f"{prefix}_{status}"] = len(counts.get(status, []))
    return summary


class _RexHTTP:
    """Scope proxy opt-in to the worker context, not process-wide aiohttp."""

    def __getattr__(self, name: str) -> Any:
        import aiohttp

        return getattr(aiohttp, name)

    def ClientSession(self, *args: Any, **kwargs: Any) -> Any:
        import aiohttp

        if _TRUST_ENV.get():
            kwargs["trust_env"] = True
        return aiohttp.ClientSession(*args, **kwargs)


def _runtime_type() -> type:
    from swerex.runtime import remote

    with _SDK_LOCK:
        if not isinstance(remote.aiohttp, _RexHTTP):
            remote.aiohttp = _RexHTTP()

    class OpenSandboxRemoteRuntime(remote.RemoteRuntime):
        def __init__(
            self,
            *,
            headers: dict[str, str],
            min_alive_timeout: float,
            metrics: dict[str, float],
            **kwargs: Any,
        ) -> None:
            super().__init__(**kwargs)
            self.extra_headers = headers
            self.min_alive_timeout = min_alive_timeout
            self.metrics = metrics

        @property
        def _headers(self) -> dict[str, str]:
            return {**self.extra_headers, **super()._headers}

        async def is_alive(self, timeout: float | None = None) -> Any:
            floor = self.min_alive_timeout
            return await super().is_alive(timeout=max(timeout or floor, floor))

        async def run_in_session(self, action: Any) -> Any:
            start = monotonic()
            try:
                return await super().run_in_session(action)
            finally:
                self.metrics["tool_calls"] += 1
                self.metrics["tool_total_seconds"] += monotonic() - start

    return OpenSandboxRemoteRuntime


def _deployment_type() -> type:
    from swerex.deployment.abstract import AbstractDeployment

    class OpenSandboxDeployment(AbstractDeployment):
        def __init__(
            self,
            backend: SWEAgentOpenSandboxBackend,
            image: str,
            metrics: dict[str, float],
        ) -> None:
            super().__init__()
            self.logger = _logger()
            self.backend = backend
            self.image = image
            self.metrics = metrics
            domain = (
                backend.opensandbox_domain
                or os.getenv("OPENSANDBOX_DOMAIN")
                or os.getenv("OPEN_SANDBOX_DOMAIN")
            )
            if not domain:
                raise ValueError(
                    "OpenSandbox domain is required: set opensandbox_domain or "
                    "export OPENSANDBOX_DOMAIN."
                )
            self.domain = (
                domain.removeprefix("http://").removeprefix("https://").rstrip("/")
            )
            self.protocol = (
                backend.opensandbox_protocol
                or os.getenv("OPENSANDBOX_PROTOCOL")
                or os.getenv("OPEN_SANDBOX_PROTOCOL")
                or "http"
            )
            self.key = (
                backend.opensandbox_api_key
                or os.getenv("OPENSANDBOX_API_KEY")
                or os.getenv("OPEN_SANDBOX_API_KEY")
            )
            self.headers = {_KEY_HEADER: self.key} if self.key else {}
            self.sandbox_id: str | None = None
            self._lock = threading.Lock()
            self._runtime: Any = None
            self._hooks: list[Any] = []

        def add_hook(self, hook: Any) -> None:
            self._hooks.append(hook)

        @property
        def runtime(self) -> Any:
            if self._runtime is None:
                raise RuntimeError("Sandbox not started")
            return self._runtime

        async def is_alive(self, timeout: float | None = None) -> Any:
            return await self.runtime.is_alive(timeout=timeout)

        @asynccontextmanager
        async def connection(self) -> AsyncIterator[Any]:
            import httpx
            from opensandbox.config import ConnectionConfig

            proxy = getproxies().get(self.protocol)
            async with AsyncExitStack() as stack:
                options = {}
                if proxy and not proxy_bypass(self.domain):
                    transport = httpx.AsyncHTTPTransport(proxy=proxy)
                    stack.push_async_callback(transport.aclose)
                    options["transport"] = transport
                yield ConnectionConfig(
                    domain=self.domain,
                    protocol=self.protocol,
                    api_key=self.key,
                    use_server_proxy=True,
                    request_timeout=timedelta(seconds=self.backend.verifier_timeout),
                    **options,
                )

        async def start(self) -> None:
            try:
                async with self.connection() as config:
                    await self._start(config)
            except BaseException:
                await self.stop()
                raise

        async def _start(self, config: Any) -> None:
            from opensandbox import Sandbox

            start = monotonic()
            resource: dict[str, str] = {}
            if self.backend.sandbox_cpu:
                resource["cpu"] = self.backend.sandbox_cpu
            if self.backend.sandbox_memory:
                resource["memory"] = self.backend.sandbox_memory
            create_kwargs: dict[str, Any] = {
                "connection_config": config,
                "timeout": timedelta(seconds=self.backend.sandbox_timeout),
                "ready_timeout": timedelta(seconds=self.backend.ready_timeout),
            }
            if resource:
                create_kwargs["resource"] = resource
            sb = await Sandbox.create(self.image, **create_kwargs)
            self.sandbox_id = sb.id
            try:
                await self._launch_runtime(sb, start)
            finally:
                await sb.close()

        async def _launch_runtime(self, sb: Any, start: float) -> None:
            token = secrets.token_hex(32)
            workers = _jest_worker_count(self.backend.sandbox_cpu)
            result = await sb.commands.run(_build_startup_command(token, workers))
            if result.error:
                raise RuntimeError("SWE-ReX startup failed")
            endpoint = await sb.get_endpoint(8000)
            host = endpoint.endpoint.rstrip("/")
            if "://" not in host:
                host = f"{self.protocol}://{host}"
            self._runtime = _runtime_type()(
                host=host,
                port=None,
                auth_token=token,
                headers={**(endpoint.headers or {}), **self.headers},
                min_alive_timeout=self.backend.min_alive_timeout,
                metrics=self.metrics,
            )
            await self.runtime.wait_until_alive(timeout=self.backend.ready_timeout)
            self.metrics["sandbox_start_seconds"] = monotonic() - start
            samples = []
            for _ in range(3):
                probe = monotonic()
                if (await self.is_alive()).is_alive:
                    samples.append(monotonic() - probe)
            if samples:
                self.metrics["avg_net_rtt_seconds"] = sum(samples) / len(samples)

        async def stop(self) -> None:
            with self._lock:
                sandbox_id, self.sandbox_id = self.sandbox_id, None
            if sandbox_id is None:
                return
            import httpx

            url = f"{self.protocol}://{self.domain}/v1/sandboxes/{quote(sandbox_id, safe='')}"
            for attempt in range(3):
                try:
                    async with httpx.AsyncClient(
                        trust_env=True, timeout=30.0
                    ) as client:
                        response = await client.delete(url, headers=self.headers)
                        if response.status_code != 404:
                            response.raise_for_status()
                    return
                except httpx.HTTPError:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(2**attempt)

        async def verify(self, script: str) -> str:
            async with self.connection() as config:
                return await self._verify(script, config)

        async def _verify(self, script: str, config: Any) -> str:
            from opensandbox import Sandbox
            from opensandbox.models.filesystem import WriteEntry

            sb = await Sandbox.connect(self.sandbox_id, connection_config=config)
            try:
                await sb.files.write_files(
                    [WriteEntry(path="/tmp/eval.sh", data=script)]
                )
                result = await asyncio.wait_for(
                    sb.commands.run("cd /testbed && bash /tmp/eval.sh 2>&1"),
                    timeout=self.backend.verifier_timeout,
                )
                stdout_lines = getattr(result.logs, "stdout", None) or []
                stderr_lines = getattr(result.logs, "stderr", None) or []
                output = "\n".join(
                    line.text.rstrip("\r\n") for line in [*stdout_lines, *stderr_lines]
                )
                if not output.strip():
                    raise RuntimeError("Verifier produced no output")
                return output
            finally:
                await sb.close()

    return OpenSandboxDeployment


@dataclass(frozen=True)
class SWEAgentOpenSandboxBackend:
    """Serializable settings only. Each worker creates its own SDK objects."""

    name: ClassVar[str] = "swe_mm_opensandbox"
    model: str = "default"
    sweagent_root: str | None = None
    config_path: str | None = None
    trajectories_dir: str = "trajectories"
    opensandbox_domain: str | None = None
    opensandbox_protocol: str | None = None
    opensandbox_api_key: str | None = field(default=None, repr=False)
    max_steps: int = 35
    tool_execution_timeout: int = 50
    enable_web_browser: bool = False
    trust_env_for_swerex: bool = True
    min_alive_timeout: float = 10.0
    ready_timeout: float = 120.0
    sandbox_timeout: int = 3600
    verifier_timeout: int = 600
    sandbox_cpu: str = "2"
    sandbox_memory: str = "4Gi"
    max_output_tokens: int | None = 16384
    llm_timeout: float | None = 600.0
    llm_retries: int = 2
    temperature: float = 0.0

    def _agent(self, proxy: ProxyEndpoint, metrics: dict[str, float]) -> Any:
        import litellm
        import yaml
        from sweagent.agent.agents import DefaultAgentConfig, get_agent_from_config

        root = Path(self.sweagent_root or os.environ["SWEAGENT_ROOT"]).resolve()
        path = root / (self.config_path or "config/default_mm_with_images.yaml")
        config = yaml.safe_load(path.read_text(encoding="utf-8"))["agent"]
        tools = config["tools"]
        tools["execution_timeout"] = self.tool_execution_timeout
        bundles = []
        for bundle in tools["bundles"]:
            bundle_path = (root / bundle["path"]).resolve()
            if bundle_path.name != "web_browser" or self.enable_web_browser:
                bundles.append({**bundle, "path": str(bundle_path)})
        tools["bundles"] = bundles
        model = _normalize_litellm_model(self.model)
        registered_max_output = self.max_output_tokens or 16384
        with _SDK_LOCK:
            if model not in litellm.model_cost or model.startswith("openai//"):
                litellm.register_model(
                    {
                        model: {
                            "litellm_provider": model.split("/", 1)[0],
                            "mode": "chat",
                            "supports_function_calling": True,
                            "supports_vision": True,
                            "max_input_tokens": 131072,
                            "max_output_tokens": registered_max_output,
                            "input_cost_per_token": 0,
                            "output_cost_per_token": 0,
                        }
                    }
                )
        model_cfg: dict[str, Any] = {
            "name": model,
            "api_base": proxy.base_url,
            "api_key": proxy.api_key,
            "temperature": self.temperature,
            "per_instance_cost_limit": 0,
            "per_instance_call_limit": self.max_steps,
            "retry": {
                "retries": self.llm_retries,
                "min_wait": 5,
                "max_wait": 15,
            },
        }
        if self.max_output_tokens is not None:
            model_cfg["max_output_tokens"] = self.max_output_tokens
        if self.llm_timeout is not None:
            model_cfg["completion_kwargs"] = {"timeout": self.llm_timeout}
        config["model"] = model_cfg
        agent = get_agent_from_config(DefaultAgentConfig.model_validate(config))
        query = agent.model.query

        def timed_query(*args: Any, **kwargs: Any) -> Any:
            if metrics["llm_calls"] >= self.max_steps:
                from sweagent.exceptions import InstanceCallLimitExceededError

                raise InstanceCallLimitExceededError("SWE-MM call limit reached")
            start = monotonic()
            try:
                return query(*args, **kwargs)
            finally:
                metrics["llm_calls"] += 1
                metrics["llm_total_seconds"] += monotonic() - start

        agent.model.query = timed_query
        return agent

    def _run(
        self, task: dict[str, Any], proxy: ProxyEndpoint, output: Path
    ) -> EpisodeOutcome:
        from sweagent.agent.problem_statement import TextProblemStatement
        from sweagent.environment.repo import PreExistingRepoConfig
        from sweagent.environment.swe_env import SWEEnv

        class OfflineIssue(TextProblemStatement):
            def get_problem_statement_for_env(self) -> str:
                stripped = _DATA_URI_RE.sub(
                    "[image omitted in env]", task["problem_statement"]
                )
                return stripped[:_MAX_ENV_PROBLEM_CHARS]

        metrics = dict.fromkeys(
            (
                "sandbox_start_seconds",
                "avg_net_rtt_seconds",
                "llm_total_seconds",
                "llm_calls",
                "tool_total_seconds",
                "tool_calls",
                "verifier_seconds",
                "patch_bytes",
            ),
            0.0,
        )
        instance = _safe_id(task["instance_id"])
        output.mkdir(parents=True, mode=0o700, exist_ok=True)
        issue_text = _normalize_issue_markdown(
            task["problem_statement"], task.get("images_b64")
        )
        issue = OfflineIssue(id=instance, text=issue_text)
        agent = self._agent(proxy, metrics)
        deployment = _deployment_type()(self, _task_image(task), metrics)
        env = SWEEnv(
            deployment=deployment,
            repo=PreExistingRepoConfig(
                repo_name="testbed", base_commit=task["base_commit"], reset=False
            ),
            post_startup_commands=[],
        )
        context = _TRUST_ENV.set(self.trust_env_for_swerex)
        try:
            env.start()
            result = agent.run(env=env, problem_statement=issue, output_dir=output)
            patch = result.info.get("submission") or ""
            metrics["patch_bytes"] = len(patch.encode())
            if not patch.strip():
                return EpisodeOutcome(
                    status="ok",
                    reward=0.0,
                    reason="empty_patch",
                    metrics=metrics,
                    metadata={"resolved": False, "empty_patch": True},
                )
            start = monotonic()
            spec = _make_spec(task)
            eval_script = _eval_script(spec, task)
            log = output / "eval.log"
            log.write_text(
                asyncio.run(deployment.verify(eval_script)), encoding="utf-8"
            )
            metadata = _grade(spec, patch, log)
            metrics["verifier_seconds"] = monotonic() - start
            return EpisodeOutcome(
                status="ok",
                reward=float(metadata["resolved"]),
                metrics=metrics,
                metadata=metadata,
            )
        finally:
            try:
                if deployment.sandbox_id is not None:
                    env.close()
            finally:
                _TRUST_ENV.reset(context)
                asyncio.run(deployment.stop())

    async def run_episode(
        self, task: dict[str, Any], proxy: ProxyEndpoint
    ) -> EpisodeOutcome:
        instance = _safe_id(str(task.get("instance_id", "episode")))
        suffix = f"{_safe_id(proxy.session_id)}-{uuid.uuid4().hex[:8]}"
        output = Path(self.trajectories_dir) / f"{instance}-{suffix}"
        try:
            return await asyncio.to_thread(self._run, task, proxy, output)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            error_log = output / "error.log"
            try:
                output.mkdir(parents=True, mode=0o700, exist_ok=True)
                redacted = _redact_secrets(
                    traceback.format_exc(),
                    proxy.api_key,
                    self.opensandbox_api_key,
                    os.getenv("OPENSANDBOX_API_KEY"),
                    os.getenv("OPEN_SANDBOX_API_KEY"),
                    os.getenv("OPENAI_API_KEY"),
                )
                error_log.write_text(redacted, encoding="utf-8")
            except OSError:
                pass
            _logger().warning(
                "SWE-MM episode failed: %s (see %s)", type(exc).__name__, error_log
            )
            return EpisodeOutcome(
                status="env_error",
                reward=None,
                reason=f"swe_mm_failure:{type(exc).__name__}",
            )

    async def aclose(self) -> None:
        """All resources belong to individual episode workers."""
