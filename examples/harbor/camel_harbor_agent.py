# SPDX-License-Identifier: Apache-2.0
"""Harbor BaseAgent for Terminal-Bench RL with persistent container shell tools.

Supports two system prompt styles:

- ``prompt_style="clean"`` (recommended for RL): concise, tool-accurate prompt
  with no legacy ``shell_view`` / ``block=False`` / missing-tool traps.
- ``prompt_style="legacy_camel"``: byte-identical prompt matching
  ``examples/terminal_bench`` (``get_developer_agent_prompt``).

Exposes 4 shell tool schemas (``shell_exec``, ``shell_view``,
``shell_write_to_process``, ``shell_write_content_to_file``) and ``<tool_call>``
JSON/XML parse-error recovery while executing commands natively through Harbor's
async ``BaseEnvironment.exec()`` and routing every LLM request through AReaL's
proxy server without mutating process-wide ``os.environ``.
"""

from __future__ import annotations

import asyncio
import base64
import datetime
import importlib.util
import json
import os
import re
import shlex
import threading
import uuid
from functools import cache
from pathlib import Path
from typing import Any

import httpx
from harbor.agents.base import BaseAgent
from harbor.agents.options import AgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from pydantic import Field


@cache
def _load_get_developer_agent_prompt():
    """Load ``examples/terminal_bench/agent/prompts.py`` directly without triggering
    ``examples/terminal_bench/agent/__init__.py`` (which imports ``camel_ai`` and
    ``terminal_bench``). Keeps the prompt byte-identical with zero extra deps.
    """
    prompts_path = (
        Path(__file__).resolve().parents[1] / "terminal_bench" / "agent" / "prompts.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_areal_tb_prompts_isolated", prompts_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load prompts module from {prompts_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.get_developer_agent_prompt


try:
    from harbor.agents.agent_auth_resolution import (
        ModelConnectionSpec,
        ProviderAccess,
    )
    from harbor.agents.capabilities import AgentCapabilities
    from harbor.models.model_api_format import ModelApiFormat

    _MODEL_CONNECTION: Any = ModelConnectionSpec(
        base_url_destination_names={"default": None},
        agent_provider_access=ProviderAccess(
            # Keep host-side session credentials out of Harbor's extra_env /
            # container scoped_exec_env; CamelHarborAgent resolves per-session
            # secrets via in-process credential_ref (or llm_kwargs / env on CLI).
            api_key_candidate_names=[],
            base_url_candidate_names=["OPENAI_BASE_URL", "OPENAI_API_BASE"],
        ),
        supported_api_formats=[ModelApiFormat.OPENAI_CHAT_COMPLETIONS],
    )
    _CAPABILITIES: Any = AgentCapabilities(base_url=True)
except ImportError:
    _MODEL_CONNECTION = None
    _CAPABILITIES = None


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_XML_FUNCTION_RE = re.compile(
    r"\A<function=([^>\s]+)>\s*(.*?)\s*</function>\Z",
    re.DOTALL,
)
_XML_PARAM_OPEN_RE = re.compile(r"<parameter=([^>\s]+)>")
_XML_PARAM_PAIR_RE = re.compile(
    r"<parameter=([^>\s]+)>(.*?)</parameter>",
    re.DOTALL,
)
_SESSION_DIR = "/tmp/.camel_harbor_sessions"
_SAFE_SESSION_RE = re.compile(r"[^A-Za-z0-9._-]+")
SANDBOX_TRANSPORT_ERROR_CODE = "sandbox_transport_error"

_EPHEMERAL_CREDENTIAL_LOCK = threading.Lock()
_EPHEMERAL_CREDENTIALS: dict[str, str] = {}


class HarborSandboxTransportError(RuntimeError):
    """Infrastructure/sandbox transport failure raised by ``CamelHarborAgent``."""

    error_code: str = SANDBOX_TRANSPORT_ERROR_CODE


def register_ephemeral_credential(api_key: str) -> str:
    """Store a per-session secret in process memory and return an opaque reference."""
    if not api_key:
        raise ValueError("api_key must not be empty.")
    ref = f"cred-{uuid.uuid4().hex}"
    with _EPHEMERAL_CREDENTIAL_LOCK:
        _EPHEMERAL_CREDENTIALS[ref] = str(api_key)
    return ref


def resolve_ephemeral_credential(ref: str) -> str:
    """Resolve an opaque in-process credential reference, failing closed if absent."""
    with _EPHEMERAL_CREDENTIAL_LOCK:
        secret = _EPHEMERAL_CREDENTIALS.get(ref)
    if not secret:
        raise ValueError(f"Missing or expired ephemeral credential reference: {ref!r}.")
    return secret


def release_ephemeral_credential(ref: str | None) -> None:
    """Remove an ephemeral credential reference from process memory."""
    if not ref:
        return
    with _EPHEMERAL_CREDENTIAL_LOCK:
        _EPHEMERAL_CREDENTIALS.pop(ref, None)


# OpenAI function-calling schemas matching CAMEL TerminalToolkit's 4 exposed tools.
CAMEL_TERMINAL_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "shell_exec",
            "description": (
                "Execute a shell command in the specified terminal session inside "
                "the container. Use block=False for long-running commands."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Unique identifier for the terminal session.",
                    },
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute.",
                    },
                    "block": {
                        "type": "boolean",
                        "description": (
                            "Wait for command completion before returning (default True)."
                        ),
                        "default": True,
                    },
                },
                "required": ["id", "command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shell_view",
            "description": "View recent output from a terminal session identified by id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Terminal session identifier.",
                    },
                },
                "required": ["id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shell_write_to_process",
            "description": "Send input or a follow-up command to a terminal session.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Terminal session identifier.",
                    },
                    "command": {
                        "type": "string",
                        "description": "Input string or command to send.",
                    },
                },
                "required": ["id", "command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shell_write_content_to_file",
            "description": "Write text content to a file path inside the container.",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "Content to write to the file.",
                    },
                    "file_path": {
                        "type": "string",
                        "description": "Absolute or relative file path inside the container.",
                    },
                },
                "required": ["content", "file_path"],
            },
        },
    },
]


_CLEAN_TERMINAL_SYSTEM_PROMPT = """\
You are a Linux software engineering agent operating inside an isolated Docker container ({system}, {machine}). Current date: {current_date}.

Your goal is to fully solve the user's task and verify the final result inside the container.

Available tools (use ONLY these 4 tool names and pass ONLY the parameter names defined in their schemas):
- `shell_exec`: Run a shell command in a persistent session. Parameters: `id` (string), `command` (string), optional `block` (boolean, default `true`).
  - Keep `block` set to `true` (or omit `block`) for regular commands, package installs (`apt-get`, `pip`, `uv`), compilation, scripts, and tests.
  - Set `block` to `false` ONLY for long-running background daemons/servers that never exit on their own.
- `shell_write_content_to_file`: Write or overwrite a file cleanly using absolute paths. Parameters: `file_path` (string), `content` (string).
- `shell_view`: Read output of a background command previously started with `block` set to `false`. Parameters: `id` (string). NEVER call `shell_view` on a session unless you already started a background command in that session.
- `shell_write_to_process`: Send stdin or a follow-up command to an interactive background process. Parameters: `id` (string), `command` (string).

Workflow rules:
1. Start by inspecting the workspace (`pwd`, `ls -la`, and relevant files) with blocking `shell_exec`.
2. Plan concisely before calling tools; avoid redundant or unverified edits.
3. After every `shell_write_content_to_file`, immediately execute and test the script/output with blocking `shell_exec` before modifying it again.
4. Check all requirements from the task instruction (exact file paths, formats, permissions, edge cases, and non-empty outputs).
5. Once your verification checks confirm the task is completely solved, stop calling tools and provide a brief final summary.
"""


def build_clean_developer_prompt(
    *,
    current_date: str,
    system: str,
    machine: str,
    non_think_mode: bool = True,
) -> str:
    """Build a concise, tool-accurate system prompt without legacy CAMEL artifacts."""
    prompt = _CLEAN_TERMINAL_SYSTEM_PROMPT.format(
        current_date=current_date,
        system=system,
        machine=machine,
    ).strip()
    if non_think_mode:
        prompt = f"{prompt}\n/no_think"
    return prompt


class CamelHarborOptions(AgentOptions):
    """Typed options for :class:`CamelHarborAgent`."""

    api_base: str | None = Field(default=None, description="Proxy OpenAI base URL.")
    credential_ref: str | None = Field(
        default=None,
        description=(
            "Opaque handle into the host-process ephemeral credential registry. "
            "Keeps per-session proxy tokens out of container env and trial files."
        ),
    )
    llm_kwargs: dict[str, Any] | None = Field(
        default=None, description="Optional LLM kwargs (e.g. api_key)."
    )
    temperature: float | None = Field(default=1.0, description="Sampling temperature.")
    top_p: float | None = Field(
        default=None, description="Optional nucleus sampling top_p."
    )
    max_tokens_per_turn: int = Field(
        default=1024, description="Maximum completion tokens per LLM turn."
    )
    max_total_tokens: int = Field(
        default=40000, description="Approximate context token budget for an episode."
    )
    max_iteration: int = Field(
        default=50, description="Maximum tool-calling turns per episode."
    )
    max_parse_errors: int = Field(
        default=3, description="Maximum malformed <tool_call> recovery retries."
    )
    command_timeout_sec: float = Field(
        default=20.0, description="Timeout for blocking shell_exec commands."
    )
    request_timeout_sec: float = Field(
        default=300.0, description="Per-request HTTP timeout to AReaL proxy."
    )
    prompt_style: str = Field(
        default="legacy_camel",
        description=(
            "System prompt variant: 'legacy_camel' matches examples/terminal_bench "
            "byte-for-byte; 'clean' removes legacy shell_view/block=False/diverse-tool traps."
        ),
    )
    non_think_mode: bool = Field(
        default=True, description="Append /no_think to system prompt (matches SETA)."
    )
    fixed_date: str | None = Field(
        default=None,
        description="Optional fixed YYYY-MM-DD date string for byte-identical prompts.",
    )
    machine: str = Field(
        default="x86_64",
        description="Machine architecture string inserted into the developer prompt.",
    )
    task_name: str | None = Field(
        default=None,
        description="Optional explicit task name inserted into the user message.",
    )


def _safe_session_id(session_id: str) -> str:
    cleaned = _SAFE_SESSION_RE.sub("_", str(session_id or "default")).strip("_")
    return (cleaned or "default")[:48]


def _coerce_bool(value: Any, *, default: bool = True) -> bool:
    """Safely parse booleans from LLM tool arguments (including string ``"false"``)."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("false", "0", "no", "off", ""):
            return False
        if norm in ("true", "1", "yes", "on"):
            return True
    return default


def detect_tool_call_parse_error(content: str) -> str | None:
    """Detect malformed JSON or XML ``<tool_call>`` blocks matching ``ChatAgentTrace``."""
    if not content or "<tool_call>" not in content:
        return None
    if content.count("<tool_call>") != content.count("</tool_call>"):
        return (
            "Malformed <tool_call> block: unmatched <tool_call> / </tool_call> tags. "
            "Please emit a complete, well-formed <tool_call> block adhering strictly "
            "to the tool schema."
        )
    matches = _TOOL_CALL_RE.findall(content)
    for raw in matches:
        stripped = raw.strip()
        if (
            stripped.startswith("<function")
            or "<function=" in stripped
            or "<parameter=" in stripped
        ):
            fn_match = _XML_FUNCTION_RE.match(stripped)
            if fn_match is None:
                return (
                    "XML parse error in <tool_call> block: expected "
                    "<function=NAME>...</function>. "
                    "Please emit a valid <tool_call> block adhering strictly "
                    "to the tool schema."
                )
            fn_body = fn_match.group(2)
            open_count = len(_XML_PARAM_OPEN_RE.findall(fn_body))
            close_count = fn_body.count("</parameter>")
            pair_count = len(_XML_PARAM_PAIR_RE.findall(fn_body))
            if open_count != close_count or open_count != pair_count:
                return (
                    "XML parse error in <tool_call> block: unmatched "
                    "<parameter=NAME>...</parameter> tags. "
                    "Please emit a valid <tool_call> block adhering strictly "
                    "to the tool schema."
                )
            continue
        try:
            json.loads(stripped)
        except json.JSONDecodeError as exc:
            return (
                f"JSON parse error in <tool_call> block: {exc}. "
                "Please emit valid JSON adhering strictly to the tool schema."
            )
    return None


def _strip_provider_prefix(model_name: str | None) -> str:
    if not model_name:
        return "default"
    if "/" in model_name:
        provider, rest = model_name.split("/", 1)
        if provider in ("openai", "anthropic", "hosted_vllm"):
            return rest
    return model_name


class CamelHarborAgent(BaseAgent):
    """Host-side Harbor ``BaseAgent`` aligned with ``CamelTerminalAgent``."""

    MODEL_CONNECTION = _MODEL_CONNECTION
    if _CAPABILITIES is not None:
        capabilities = _CAPABILITIES
    options_model = CamelHarborOptions
    options: CamelHarborOptions

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        extra_env: dict[str, str] | None = None,
        http_client: httpx.AsyncClient | None = None,
        **kwargs: Any,
    ) -> None:
        self._injected_http_client = http_client
        super().__init__(
            logs_dir=logs_dir,
            model_name=model_name,
            extra_env=extra_env,
            **kwargs,
        )

    @staticmethod
    def name() -> str:
        return "camel-harbor-agent"

    def version(self) -> str:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        try:
            res = await environment.exec(
                command=f"mkdir -p {shlex.quote(_SESSION_DIR)}"
            )
        except Exception as exc:
            raise HarborSandboxTransportError(
                f"Sandbox transport error during setup: {type(exc).__name__}: {exc}"
            ) from exc
        if res.return_code != 0:
            raise HarborSandboxTransportError(
                f"Cannot create session directory (exit_code={res.return_code}): "
                f"{res.stderr or res.stdout or ''}"
            )

    def _resolve_endpoint_and_key(self) -> tuple[str, str]:
        base_url = (
            getattr(self, "_base_url", None)
            or self.options.api_base
            or self._extra_env.get("OPENAI_BASE_URL")
            or self._extra_env.get("OPENAI_API_BASE")
        )
        if self.options.credential_ref is not None:
            # Fail closed when an ephemeral credential reference was configured:
            # never fall back to llm_kwargs, extra_env, or ambient os.environ.
            api_key = resolve_ephemeral_credential(self.options.credential_ref)
        else:
            api_key = (
                (self.options.llm_kwargs or {}).get("api_key")
                or self._extra_env.get("OPENAI_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
            )
        if not base_url:
            raise ValueError(
                "CamelHarborAgent requires base_url / api_base / OPENAI_BASE_URL."
            )
        if not api_key:
            raise ValueError(
                "CamelHarborAgent requires api_key via credential_ref, llm_kwargs, or extra_env."
            )
        return str(base_url).rstrip("/"), str(api_key)

    def build_initial_messages(self, instruction: str) -> list[dict[str, Any]]:
        """Construct system + user messages according to ``prompt_style``."""
        date_str = self.options.fixed_date or str(datetime.date.today())
        style = (self.options.prompt_style or "legacy_camel").strip().lower()
        if style == "clean":
            system_prompt = build_clean_developer_prompt(
                current_date=date_str,
                system="Linux (in Docker)",
                machine=self.options.machine,
                non_think_mode=self.options.non_think_mode,
            )
        elif style == "legacy_camel":
            system_prompt = _load_get_developer_agent_prompt()(
                current_date=date_str,
                system="Linux (in Docker)",
                machine=self.options.machine,
                is_workforce=False,
                non_think_mode=self.options.non_think_mode,
            )
        else:
            raise ValueError(
                f"Unsupported CamelHarborAgent prompt_style {self.options.prompt_style!r}; "
                "expected 'legacy_camel' or 'clean'."
            )
        task_name = (
            self.options.task_name
            or (self.session_id.split("__", 1)[0] if self.session_id else None)
            or self.logs_dir.parent.name
        )
        user_content = f"Task name:{task_name}\nTask instruction: {instruction}"
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    async def _run_blocking_command(
        self, environment: BaseEnvironment, command: str, timeout_hint: str
    ) -> str:
        deadline = asyncio.timeout(self.options.command_timeout_sec)
        try:
            async with deadline:
                res = await environment.exec(command=command)
        except TimeoutError:
            if not deadline.expired():
                # A backend timeout is a transport failure, not a slow command.
                raise
            return f"Command timed out after {self.options.command_timeout_sec}s{timeout_hint}"
        output = (res.stdout or "") + (f"\n{res.stderr}" if res.stderr else "")
        return f"[exit_code={res.return_code}]\n{output[:12000]}"

    async def _execute_tool(
        self,
        environment: BaseEnvironment,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> str:
        if tool_name == "shell_exec":
            sid = _safe_session_id(str(arguments.get("id", "default")))
            cmd = str(arguments.get("command", ""))
            block = _coerce_bool(arguments.get("block"), default=True)
            log_path = f"{_SESSION_DIR}/{sid}.log"
            cwd_path = f"{_SESSION_DIR}/{sid}.cwd"
            tmux_session = f"camel_{sid}"

            if block:
                script = (
                    f"mkdir -p {shlex.quote(_SESSION_DIR)}; "
                    f"if [ -f {shlex.quote(cwd_path)} ]; then "
                    f'cd "$(cat {shlex.quote(cwd_path)})" 2>/dev/null || true; fi; '
                    f"trap 'pwd > {shlex.quote(cwd_path)}' EXIT; "
                    f"{cmd}"
                )
                wrapped = (
                    f"bash -lc {shlex.quote(script)} 2>&1 | tee {shlex.quote(log_path)}; "
                    "exit ${PIPESTATUS[0]}"
                )
                return await self._run_blocking_command(
                    environment, wrapped, ". Use block=False for long-running commands."
                )

            bg_inner = (
                f"if [ -f {shlex.quote(cwd_path)} ]; then "
                f'cd "$(cat {shlex.quote(cwd_path)})" 2>/dev/null || true; fi; '
                f"{cmd}"
            )
            bg_cmd = (
                f"mkdir -p {shlex.quote(_SESSION_DIR)} && "
                f"if command -v tmux >/dev/null 2>&1; then "
                f"tmux kill-session -t {shlex.quote(tmux_session)} 2>/dev/null || true; "
                f"tmux new-session -d -s {shlex.quote(tmux_session)} "
                f"{shlex.quote(f'bash -lc {shlex.quote(bg_inner)}')} && "
                f"tmux pipe-pane -o -t {shlex.quote(tmux_session)} "
                f"{shlex.quote(f'cat >> {shlex.quote(log_path)}')}; "
                f"else "
                f"command -v nohup >/dev/null || exit 127; "
                f": > {shlex.quote(log_path)} || exit $?; "
                f"nohup bash -lc {shlex.quote(bg_inner)} > {shlex.quote(log_path)} 2>&1 & "
                f"fi"
            )
            res = await environment.exec(command=bg_cmd)
            if res.return_code != 0:
                return (
                    f"Error starting or logging background command in session '{sid}' "
                    f"(exit_code={res.return_code}): {res.stderr or res.stdout or ''}"
                )
            return f"Started background command in session '{sid}' (log: {log_path})."

        if tool_name == "shell_view":
            sid = _safe_session_id(str(arguments.get("id", "default")))
            log_path = f"{_SESSION_DIR}/{sid}.log"
            tmux_session = f"camel_{sid}"
            res = await environment.exec(
                command=(
                    f"if command -v tmux >/dev/null 2>&1 && "
                    f"tmux has-session -t {shlex.quote(tmux_session)} 2>/dev/null; then "
                    f"tmux capture-pane -p -S -200 -t {shlex.quote(tmux_session)}; "
                    f"elif [ -f {shlex.quote(log_path)} ]; then "
                    f"tail -c 12000 {shlex.quote(log_path)}; "
                    f"else echo 'No output recorded for session {sid}.'; fi"
                )
            )
            return res.stdout or ""

        if tool_name == "shell_write_to_process":
            sid = _safe_session_id(str(arguments.get("id", "default")))
            raw_cmd = (
                arguments["command"]
                if "command" in arguments
                else arguments.get("input", "")
            )
            cmd = str(raw_cmd)
            log_path = f"{_SESSION_DIR}/{sid}.log"
            cwd_path = f"{_SESSION_DIR}/{sid}.cwd"
            tmux_session = f"camel_{sid}"
            fallback_script = (
                f"mkdir -p {shlex.quote(_SESSION_DIR)}; "
                f"if [ -f {shlex.quote(cwd_path)} ]; then "
                f'cd "$(cat {shlex.quote(cwd_path)})" 2>/dev/null || true; fi; '
                f"trap 'pwd > {shlex.quote(cwd_path)}' EXIT; "
                f"{cmd}"
            )
            wrapped = (
                f"mkdir -p {shlex.quote(_SESSION_DIR)} && "
                f"if command -v tmux >/dev/null 2>&1 && "
                f"tmux has-session -t {shlex.quote(tmux_session)} 2>/dev/null; then "
                f"tmux send-keys -t {shlex.quote(tmux_session)} -l {shlex.quote(cmd)} && "
                f"tmux send-keys -t {shlex.quote(tmux_session)} Enter && "
                f"sleep 0.5 && "
                f"tmux capture-pane -p -S -200 -t {shlex.quote(tmux_session)}; "
                f"else "
                f"bash -lc {shlex.quote(fallback_script)} 2>&1 | tee -a {shlex.quote(log_path)}; "
                "exit ${PIPESTATUS[0]}; "
                f"fi"
            )
            return await self._run_blocking_command(
                environment, wrapped, f" in session '{sid}'."
            )

        if tool_name == "shell_write_content_to_file":
            file_path = str(arguments.get("file_path", ""))
            content = str(arguments.get("content", ""))
            if not file_path:
                return "Error: file_path must not be empty."
            encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
            write_cmd = (
                f'mkdir -p "$(dirname {shlex.quote(file_path)})" && '
                f"printf '%s' {shlex.quote(encoded)} | base64 -d > {shlex.quote(file_path)}"
            )
            res = await environment.exec(command=write_cmd)
            if res.return_code != 0:
                return (
                    f"Error writing {file_path} (exit_code={res.return_code}): "
                    f"{res.stderr or res.stdout or ''}"
                )
            return f"Successfully wrote {len(content)} characters to {file_path}."

        return f"Error: unknown tool '{tool_name}'."

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        base_url, api_key = self._resolve_endpoint_and_key()
        endpoint = (
            f"{base_url}/chat/completions"
            if base_url.endswith("/v1")
            else f"{base_url}/v1/chat/completions"
        )
        wire_model = _strip_provider_prefix(self.model_name)

        messages = self.build_initial_messages(instruction)
        parse_errors = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        turns_executed = 0

        owns_client = self._injected_http_client is None
        client = self._injected_http_client or httpx.AsyncClient(
            timeout=self.options.request_timeout_sec
        )

        try:
            for _ in range(self.options.max_iteration):
                turns_executed += 1
                payload: dict[str, Any] = {
                    "model": wire_model,
                    "messages": messages,
                    "tools": CAMEL_TERMINAL_TOOL_SCHEMAS,
                    "max_tokens": self.options.max_tokens_per_turn,
                }
                if self.options.temperature is not None:
                    payload["temperature"] = self.options.temperature
                if self.options.top_p is not None:
                    payload["top_p"] = self.options.top_p

                resp = await client.post(
                    endpoint,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=payload,
                )
                if resp.status_code == 400:
                    err_text = resp.text.lower()
                    if any(
                        tok in err_text
                        for tok in (
                            "context_length",
                            "context length",
                            "maximum context",
                            "max_model_len",
                            "too many tokens",
                            "token limit",
                            "prompt is too long",
                        )
                    ):
                        break
                resp.raise_for_status()
                body = resp.json()

                usage = body.get("usage") or {}
                turn_prompt_tokens = int(usage.get("prompt_tokens") or 0)
                turn_completion_tokens = int(usage.get("completion_tokens") or 0)
                total_prompt_tokens += turn_prompt_tokens
                total_completion_tokens += turn_completion_tokens

                choices = body.get("choices") or []
                if not choices:
                    break

                assistant_msg = choices[0].get("message") or {}
                content = assistant_msg.get("content") or ""
                tool_calls = assistant_msg.get("tool_calls") or []

                recorded_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": content,
                }
                if tool_calls:
                    recorded_msg["tool_calls"] = tool_calls
                messages.append(recorded_msg)

                # The server's usage ends at this assistant response. Account
                # for the new observations before requesting another turn.
                # UTF-8 bytes conservatively bound Qwen's byte-level BPE text
                # tokens. The proxy applies the exact limit after templating.
                remaining = (
                    self.options.max_total_tokens
                    - turn_prompt_tokens
                    - turn_completion_tokens
                )
                if not tool_calls:
                    parse_err = detect_tool_call_parse_error(content)
                    if (
                        parse_err is not None
                        and parse_errors < self.options.max_parse_errors
                        and len(parse_err.encode("utf-8")) < remaining
                    ):
                        parse_errors += 1
                        messages.append({"role": "user", "content": parse_err})
                        continue
                    break

                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    tool_name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments") or "{}"
                    tc_id = str(tc.get("id") or f"call_{turns_executed}")
                    try:
                        parsed_args = (
                            json.loads(raw_args)
                            if isinstance(raw_args, str)
                            else dict(raw_args)
                        )
                        if not isinstance(parsed_args, dict):
                            raise ValueError(
                                "Tool arguments must decode to a JSON object."
                            )
                    except (
                        json.JSONDecodeError,
                        TypeError,
                        ValueError,
                        KeyError,
                    ) as exc:
                        tool_output = f"Tool execution error ({tool_name}): {exc}"
                    else:
                        try:
                            tool_output = await self._execute_tool(
                                environment, tool_name, parsed_args
                            )
                        except Exception as exc:
                            existing_meta = getattr(context, "metadata", None)
                            merged_meta = (
                                dict(existing_meta)
                                if isinstance(existing_meta, dict)
                                else {}
                            )
                            merged_meta["harbor_infra_error_code"] = (
                                SANDBOX_TRANSPORT_ERROR_CODE
                            )
                            merged_meta["harbor_infra_error"] = (
                                f"{type(exc).__name__}: {exc}"
                            )
                            if hasattr(context, "metadata"):
                                context.metadata = merged_meta
                            raise HarborSandboxTransportError(
                                f"Sandbox transport error during {tool_name}: "
                                f"{type(exc).__name__}: {exc}"
                            ) from exc

                    remaining -= len(tool_output.encode("utf-8"))
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": tool_name,
                            "content": tool_output,
                        }
                    )

                if remaining <= 0:
                    break
        finally:
            if owns_client:
                await client.aclose()

            transcript = {
                "agent": self.name(),
                "model": wire_model,
                "turns": turns_executed,
                "parse_errors": parse_errors,
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "messages": messages,
            }
            transcript_payload = json.dumps(transcript, indent=2)

            def _write_transcript() -> None:
                self.logs_dir.mkdir(parents=True, exist_ok=True)
                (self.logs_dir / "camel_harbor_transcript.json").write_text(
                    transcript_payload, encoding="utf-8"
                )

            await asyncio.to_thread(_write_transcript)
            if hasattr(context, "n_input_tokens"):
                context.n_input_tokens = total_prompt_tokens
            if hasattr(context, "n_output_tokens"):
                context.n_output_tokens = total_completion_tokens
