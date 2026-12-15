# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU async evaluation runner for ``EnvBackend`` implementations."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import inspect
import json
import math
import sys
import time
import tomllib
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import yaml

DEFAULT_EVAL_API_KEY = "areal-eval"
DEFAULT_EVAL_CONCURRENCY = 4

BUILTIN_ENV_BACKENDS: dict[str, str] = {
    "openenv": "areal.experimental.env.openenv:create_openenv_session_factory",
}

_VALID_EVAL_CONFIG_KEYS = frozenset(
    {
        "backend",
        "env_backend",
        "dataset",
        "base_url",
        "api_key",
        "model",
        "concurrency",
        "output",
        "args",
        "dataset_args",
    }
)


@dataclass(frozen=True, slots=True)
class _FallbackProxyEndpoint:
    """Minimal ProxyEndpoint duck-type used when full ``areal`` is not installed."""

    base_url: str
    api_key: str
    session_id: str
    protocol: str = "openai"
    http_client: Any = None
    export_style: str | None = None


@dataclass(frozen=True)
class EvalConfig:
    """Parsed TOML configuration for ``areal eval run``."""

    backend: str | None = None
    env_backend: str | dict[str, Any] | None = None
    dataset: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    concurrency: int | None = None
    output: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    dataset_args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EpisodeEvalRecord:
    """Normalized per-task evaluation output written to JSONL."""

    index: int
    task: dict[str, Any]
    status: str
    reward: float | dict[str, float] | None
    scalar_reward: float | None
    reason: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    duration_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "task": self.task,
            "status": self.status,
            "reward": self.reward,
            "scalar_reward": self.scalar_reward,
            "reason": self.reason,
            "metrics": dict(self.metrics),
            "metadata": dict(self.metadata),
            "duration_seconds": round(self.duration_seconds, 3),
        }


@dataclass(frozen=True)
class EvalSummary:
    """Aggregate summary returned by ``areal eval run``."""

    backend: str
    base_url: str
    total: int
    ok: int
    model_error: int
    env_error: int
    exception: int
    mean_reward: float | None
    pass_rate: float
    metrics: dict[str, float] = field(default_factory=dict)
    duration_seconds: float = 0.0
    output_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "base_url": self.base_url,
            "total": self.total,
            "ok": self.ok,
            "model_error": self.model_error,
            "env_error": self.env_error,
            "exception": self.exception,
            "mean_reward": (
                round(self.mean_reward, 6) if self.mean_reward is not None else None
            ),
            "pass_rate": round(self.pass_rate, 6),
            "metrics": {k: round(v, 6) for k, v in sorted(self.metrics.items())},
            "duration_seconds": round(self.duration_seconds, 3),
            "output_path": self.output_path,
        }


def load_eval_config(path: str | Path) -> EvalConfig:
    """Load an evaluation configuration from a TOML file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Eval config file not found: {file_path}")

    with file_path.open("rb") as fh:
        raw = tomllib.load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"Expected a TOML table in {file_path}")

    unknown = sorted(set(raw) - _VALID_EVAL_CONFIG_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown keys in eval config {file_path}: {', '.join(unknown)}. "
            f"Supported keys: {', '.join(sorted(_VALID_EVAL_CONFIG_KEYS))}"
        )

    def _opt_str(key: str) -> str | None:
        val = raw.get(key)
        if val is None:
            return None
        if not isinstance(val, str):
            raise ValueError(
                f"Eval config key {key!r} must be a string, got {type(val).__name__}"
            )
        return val

    def _opt_table(key: str) -> dict[str, Any]:
        val = raw.get(key)
        if val is None:
            return {}
        if not isinstance(val, dict):
            raise ValueError(
                f"Eval config table [{key}] must be a TOML table, "
                f"got {type(val).__name__}"
            )
        return dict(val)

    env_backend = raw.get("env_backend")
    if env_backend is not None:
        if isinstance(env_backend, str):
            if not env_backend.strip():
                raise ValueError("Eval config key 'env_backend' must be non-empty")
        elif isinstance(env_backend, dict):
            backend_type = env_backend.get("type")
            if not isinstance(backend_type, str) or not backend_type.strip():
                raise ValueError(
                    "Eval config table [env_backend] must define a non-empty string 'type' "
                    "(e.g. 'openenv' or 'my_env.py:make_env')"
                )
            env_backend = dict(env_backend)
        else:
            raise ValueError(
                "Eval config key 'env_backend' must be a string or TOML table, "
                f"got {type(env_backend).__name__}"
            )

    concurrency = raw.get("concurrency")
    if concurrency is not None and (
        isinstance(concurrency, bool) or not isinstance(concurrency, int)
    ):
        raise ValueError(
            f"Eval config key 'concurrency' must be an integer, "
            f"got {type(concurrency).__name__}"
        )

    return EvalConfig(
        backend=_opt_str("backend"),
        env_backend=env_backend,
        dataset=_opt_str("dataset"),
        base_url=_opt_str("base_url"),
        api_key=_opt_str("api_key"),
        model=_opt_str("model"),
        concurrency=concurrency,
        output=_opt_str("output"),
        args=_opt_table("args"),
        dataset_args=_opt_table("dataset_args"),
    )


def _load_attr_from_file(file_path: Path, attr_path: str) -> Any:
    if not file_path.is_file():
        raise FileNotFoundError(f"Python file not found: {file_path}")
    resolved = file_path.resolve()
    module_name = f"_areal_eval_dynamic_{abs(hash(resolved))}"
    module = sys.modules.get(module_name)
    if module is None:
        spec = importlib.util.spec_from_file_location(module_name, resolved)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load Python module from {file_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(module_name, None)
            raise
    obj: Any = module
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    return obj


def _load_python_attr(target: str) -> Any:
    """Resolve ``path/to/file.py:Attr``, ``pkg.mod:Attr``, or ``pkg.mod.Attr``."""
    if ":" in target:
        source, attr_path = target.rsplit(":", 1)
        source_path = Path(source)
        if source.endswith(".py") or source_path.is_file():
            return _load_attr_from_file(source_path, attr_path)
        module = importlib.import_module(source)
    else:
        mod_path, attr_path = target.rsplit(".", 1)
        module = importlib.import_module(mod_path)

    obj: Any = module
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    return obj


def _normalize_dataset_items(items: Iterable[Any], source: str) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(
                f"Dataset item at index {idx} from {source} must be a mapping, "
                f"got {type(item).__name__}"
            )
        normalized.append(dict(item))
    return normalized


def load_dataset(
    spec: str | Path,
    *,
    dataset_kwargs: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Load evaluation task dicts from a JSONL/JSON file or a Python loader.

    Supported formats:

    - Local ``.jsonl`` or ``.json`` file (a JSON list of objects or one JSON object per line).
    - Python callable loader ``path/to/file.py:fn`` or ``pkg.mod:fn`` returning an
      iterable of task mappings (optionally invoked with ``**dataset_kwargs``).
    """
    spec_str = str(spec).strip()
    if not spec_str:
        raise ValueError("Dataset path or loader must be non-empty")

    file_path = Path(spec_str)
    if not file_path.is_file() and ":" in spec_str:
        loader = _load_python_attr(spec_str)
        if not callable(loader):
            raise TypeError(f"Dataset loader {spec_str!r} is not callable")
        raw_items = loader(**(dataset_kwargs or {}))
        if isinstance(raw_items, (str, bytes, Mapping)) or not isinstance(
            raw_items, Iterable
        ):
            raise TypeError(
                f"Dataset loader {spec_str!r} must return an iterable of mappings, "
                f"got {type(raw_items).__name__}"
            )
        return _normalize_dataset_items(raw_items, spec_str)

    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    raw_text = file_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    if file_path.suffix.lower() == ".json":
        parsed = json.loads(raw_text)
        if not isinstance(parsed, list):
            raise ValueError(
                f"Expected a JSON list of task objects in {file_path}, "
                f"got {type(parsed).__name__}"
            )
        items = parsed
    else:
        items = [
            json.loads(line) for line in raw_text.splitlines() if line.strip() != ""
        ]

    return _normalize_dataset_items(items, str(file_path))


def parse_backend_args(items: list[str] | tuple[str, ...] | None) -> dict[str, Any]:
    """Parse repeatable ``key=value`` backend constructor kwargs using YAML typing."""
    parsed: dict[str, Any] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"Expected key=value for --arg, got: {item!r}")
        key, raw_value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty argument name in: {item!r}")
        parsed[key] = yaml.safe_load(raw_value)
    return parsed


def _make_proxy_endpoint(
    *,
    base_url: str,
    api_key: str,
    session_id: str,
    http_client: Any,
    export_style: str = "individual",
) -> Any:
    try:
        from areal.api.env_api import ProxyEndpoint
    except ImportError:
        return _FallbackProxyEndpoint(
            base_url=base_url,
            api_key=api_key,
            session_id=session_id,
            http_client=http_client,
            export_style=export_style,
        )
    return ProxyEndpoint(
        base_url=base_url,
        api_key=api_key,
        session_id=session_id,
        http_client=http_client,
        export_style=export_style,
    )


def _resolve_backend_class(target: str) -> Any:
    """Resolve an ``EnvBackend`` class from ``ENV_REGISTRY``, file path, or import path."""
    target = target.strip()
    if not target:
        raise ValueError("Backend target must be non-empty")

    if "." not in target and ":" not in target:
        try:
            from areal.api.env_api import ENV_REGISTRY
        except ImportError as exc:
            raise ValueError(
                f"Cannot look up registry backend {target!r} without full `areal` "
                "installed; pass a dotted import path like 'pkg.mod.ClassName'."
            ) from exc
        return ENV_REGISTRY.get(target)

    return _load_python_attr(target)


def _resolve_env_backend_factory(backend_type: str) -> Any:
    key = backend_type.strip()
    if not key:
        raise ValueError("env_backend type must be non-empty")
    builtin_target = BUILTIN_ENV_BACKENDS.get(key.lower())
    if builtin_target is not None:
        return _load_python_attr(builtin_target)
    if "." not in key and ":" not in key:
        supported = ", ".join(sorted(BUILTIN_ENV_BACKENDS))
        raise ValueError(
            f"Unknown env_backend type {key!r}. Built-in types: {supported}; "
            "or pass a custom factory path like 'my_env.py:make_env'."
        )
    return _load_python_attr(key)


def build_env_backend(spec: Any) -> Any:
    """Build a custom environment session factory/backend from a TOML spec.

    Accepts:

    - An already-instantiated object (returned as-is).
    - A built-in short name (e.g. ``"openenv"``) or Python factory path
      (``path/to/file.py:fn``, ``pkg.mod:fn``, or ``pkg.mod.Cls``).
    - A mapping containing ``type`` plus constructor/factory kwargs.
    """
    if isinstance(spec, str):
        factory = _resolve_env_backend_factory(spec)
        return factory() if callable(factory) else factory

    if isinstance(spec, Mapping):
        backend_type = spec.get("type")
        if not isinstance(backend_type, str) or not backend_type.strip():
            raise ValueError(
                "env_backend mapping must include a non-empty 'type' "
                "(e.g. 'openenv' or 'my_env.py:make_env')"
            )
        kwargs = {k: v for k, v in spec.items() if k != "type"}
        factory = _resolve_env_backend_factory(backend_type)
        if not callable(factory):
            raise TypeError(f"env_backend type {backend_type!r} is not callable")
        return factory(**kwargs)

    return spec


_VALID_OUTCOME_STATUSES = frozenset({"ok", "model_error", "env_error"})


def _instantiate_backend(
    target: str,
    *,
    backend_kwargs: dict[str, Any] | None = None,
    env_backend: Any = None,
    model: str | None = None,
    override_model: bool = False,
) -> Any:
    cls = _resolve_backend_class(target)
    kwargs = dict(backend_kwargs or {})

    try:
        sig = inspect.signature(cls)
    except (TypeError, ValueError):
        sig = None
    has_var_kw = sig is not None and any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )

    if (
        env_backend is not None
        and "env_backend" not in kwargs
        and "session_factory" not in kwargs
    ):
        built_env = build_env_backend(env_backend)
        if sig is not None and "env_backend" in sig.parameters:
            kwargs["env_backend"] = built_env
        elif sig is not None and "session_factory" in sig.parameters:
            kwargs["session_factory"] = built_env
        elif has_var_kw:
            kwargs["env_backend"] = built_env
        else:
            raise TypeError(
                f"Backend {target!r} does not accept an 'env_backend' or "
                "'session_factory' parameter"
            )

    if model is not None and (override_model or "model" not in kwargs):
        if sig is not None and ("model" in sig.parameters or has_var_kw):
            kwargs["model"] = model

    backend = cls(**kwargs)
    if not callable(getattr(backend, "run_episode", None)):
        raise TypeError(
            f"Resolved backend {target!r} does not provide an async "
            "`run_episode(task, proxy)` method"
        )
    return backend


def _validate_outcome(
    outcome: Any,
) -> tuple[
    str,
    float | dict[str, float] | None,
    str | None,
    dict[str, float],
    dict[str, Any],
]:
    """Validate an ``EpisodeOutcome`` or duck-typed outcome object."""
    if outcome is None or isinstance(
        outcome, (Mapping, str, bytes, int, float, bool, list, tuple)
    ):
        raise TypeError(
            "Backend run_episode() must return an EpisodeOutcome object, "
            f"got {type(outcome).__name__}"
        )
    if not hasattr(outcome, "status"):
        raise TypeError(
            "Backend outcome is missing required 'status' attribute "
            f"(got {type(outcome).__name__})"
        )
    status = outcome.status
    if not isinstance(status, str) or status not in _VALID_OUTCOME_STATUSES:
        raise ValueError(
            f"Outcome status must be one of {sorted(_VALID_OUTCOME_STATUSES)}, "
            f"got {status!r}"
        )

    raw_reward = getattr(outcome, "reward", None)
    reward: float | dict[str, float] | None
    if raw_reward is None:
        if status == "ok":
            raise ValueError("Outcome reward is required when status == 'ok'")
        reward = None
    elif isinstance(raw_reward, bool):
        raise ValueError("Outcome reward must be float or dict, not bool")
    elif isinstance(raw_reward, (int, float)):
        fval = float(raw_reward)
        if not math.isfinite(fval):
            raise ValueError(f"Outcome reward must be finite, got {raw_reward!r}")
        reward = fval
    elif isinstance(raw_reward, Mapping):
        validated_map: dict[str, float] = {}
        for key, value in raw_reward.items():
            if not isinstance(key, str) or not key:
                raise ValueError("Outcome reward dict keys must be non-empty strings")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"Outcome reward[{key!r}] must be numeric, got {type(value).__name__}"
                )
            fval = float(value)
            if not math.isfinite(fval):
                raise ValueError(
                    f"Outcome reward[{key!r}] must be finite, got {value!r}"
                )
            validated_map[key] = fval
        reward = validated_map
    else:
        raise ValueError(
            "Outcome reward must be float, dict[str, float], or None, "
            f"got {type(raw_reward).__name__}"
        )

    raw_reason = getattr(outcome, "reason", None)
    reason = None if raw_reason is None else str(raw_reason)

    raw_metrics = getattr(outcome, "metrics", None)
    if raw_metrics is None:
        metrics: dict[str, float] = {}
    elif isinstance(raw_metrics, Mapping):
        metrics = dict(raw_metrics)
    else:
        raise TypeError(
            f"Outcome metrics must be a mapping or None, got {type(raw_metrics).__name__}"
        )

    raw_metadata = getattr(outcome, "metadata", None)
    if raw_metadata is None:
        metadata: dict[str, Any] = {}
    elif isinstance(raw_metadata, Mapping):
        metadata = dict(raw_metadata)
    else:
        raise TypeError(
            "Outcome metadata must be a mapping or None, "
            f"got {type(raw_metadata).__name__}"
        )

    return status, reward, reason, metrics, metadata


def _extract_scalar_reward(
    reward: float | dict[str, float] | None,
    metadata: Mapping[str, Any] | None = None,
) -> float | None:
    if reward is None:
        return None
    if isinstance(reward, (int, float)) and not isinstance(reward, bool):
        return float(reward)
    if isinstance(reward, dict):
        if metadata is not None and "env_terminal_reward" in metadata:
            terminal = metadata["env_terminal_reward"]
            if terminal is None:
                return 0.0
            if isinstance(terminal, (int, float)) and not isinstance(terminal, bool):
                return float(terminal)
        if not reward:
            return 0.0
        last_val = reward[next(reversed(reward))]
        if isinstance(last_val, (int, float)) and not isinstance(last_val, bool):
            return float(last_val)
    return None


def _summarize_records(
    *,
    backend_name: str,
    base_url: str,
    records: list[EpisodeEvalRecord],
    duration_seconds: float,
    output_path: str | None,
) -> EvalSummary:
    counts = {"ok": 0, "model_error": 0, "env_error": 0, "exception": 0}
    ok_rewards: list[float] = []
    passed = 0
    metric_values: dict[str, list[float]] = defaultdict(list)

    for rec in records:
        if rec.status in counts:
            counts[rec.status] += 1
        if rec.status == "ok" and rec.scalar_reward is not None:
            ok_rewards.append(rec.scalar_reward)
            if rec.scalar_reward > 0.0:
                passed += 1
        for key, value in rec.metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                metric_values[key].append(float(value))

    total = len(records)
    mean_reward = sum(ok_rewards) / len(ok_rewards) if ok_rewards else None
    pass_rate = passed / total if total > 0 else 0.0
    avg_metrics = {
        key: sum(vals) / len(vals) for key, vals in metric_values.items() if vals
    }

    return EvalSummary(
        backend=backend_name,
        base_url=base_url,
        total=total,
        ok=counts["ok"],
        model_error=counts["model_error"],
        env_error=counts["env_error"],
        exception=counts["exception"],
        mean_reward=mean_reward,
        pass_rate=pass_rate,
        metrics=avg_metrics,
        duration_seconds=duration_seconds,
        output_path=output_path,
    )


async def run_eval(
    backend_target: str | Any,
    *,
    dataset: list[dict[str, Any]],
    base_url: str,
    api_key: str = DEFAULT_EVAL_API_KEY,
    model: str | None = None,
    override_model: bool = False,
    concurrency: int = DEFAULT_EVAL_CONCURRENCY,
    backend_kwargs: dict[str, Any] | None = None,
    env_backend: Any = None,
    output_path: str | Path | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> tuple[EvalSummary, list[EpisodeEvalRecord]]:
    """Run an ``EnvBackend`` concurrently over *dataset* against an OpenAI-compatible API."""
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if not base_url.strip():
        raise ValueError("base_url must be non-empty")

    normalized_url = base_url.strip().rstrip("/")
    effective_key = api_key.strip() or DEFAULT_EVAL_API_KEY
    backend = (
        _instantiate_backend(
            backend_target,
            backend_kwargs=backend_kwargs,
            env_backend=env_backend,
            model=model,
            override_model=override_model,
        )
        if isinstance(backend_target, str)
        else backend_target
    )
    backend_name = str(getattr(backend, "name", type(backend).__name__))

    started = time.monotonic()
    semaphore = asyncio.Semaphore(concurrency)
    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=300.0)

    async def _run_one(idx: int, task: dict[str, Any]) -> EpisodeEvalRecord:
        async with semaphore:
            ep_start = time.monotonic()
            proxy = _make_proxy_endpoint(
                base_url=normalized_url,
                api_key=effective_key,
                session_id=f"eval-{idx}",
                http_client=client,
                export_style="individual",
            )
            try:
                outcome = await backend.run_episode(task, proxy)
                status, reward, reason, metrics, metadata = _validate_outcome(outcome)
            except Exception as exc:
                return EpisodeEvalRecord(
                    index=idx,
                    task=task,
                    status="exception",
                    reward=None,
                    scalar_reward=None,
                    reason=f"{type(exc).__name__}: {exc}",
                    duration_seconds=time.monotonic() - ep_start,
                )

            return EpisodeEvalRecord(
                index=idx,
                task=task,
                status=status,
                reward=reward,
                scalar_reward=_extract_scalar_reward(reward, metadata),
                reason=reason,
                metrics=metrics,
                metadata=metadata,
                duration_seconds=time.monotonic() - ep_start,
            )

    episode_tasks = [
        asyncio.create_task(_run_one(i, task)) for i, task in enumerate(dataset)
    ]
    try:
        records = list(await asyncio.gather(*episode_tasks))
    except BaseException:
        for t in episode_tasks:
            if not t.done():
                t.cancel()
        if episode_tasks:
            await asyncio.gather(*episode_tasks, return_exceptions=True)
        raise
    finally:
        try:
            aclose = getattr(backend, "aclose", None)
            if callable(aclose):
                await aclose()
        finally:
            if owns_client:
                await client.aclose()

    output_str: str | None = None
    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(r.to_dict(), ensure_ascii=False) for r in records]
        out_file.write_text(
            ("\n".join(lines) + "\n") if lines else "", encoding="utf-8"
        )
        output_str = str(out_file)

    summary = _summarize_records(
        backend_name=backend_name,
        base_url=normalized_url,
        records=records,
        duration_seconds=time.monotonic() - started,
        output_path=output_str,
    )
    return summary, records
