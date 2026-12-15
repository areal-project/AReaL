# SPDX-License-Identifier: Apache-2.0

"""Reusable Click commands for ``areal eval run``."""

from __future__ import annotations

import asyncio
import json
import os

import click

from areal_cli.eval_runner import (
    DEFAULT_EVAL_API_KEY,
    DEFAULT_EVAL_CONCURRENCY,
    EvalConfig,
    load_dataset,
    load_eval_config,
    parse_backend_args,
    run_eval,
)


def build_eval_run_command() -> click.Command:
    @click.command(
        name="run",
        help=(
            "Evaluate an EnvBackend locally against an OpenAI-compatible model endpoint "
            "(e.g. `areal inf`, SGLang, vLLM, or OpenAI API).\n\n"
            "Examples:\n\n"
            "  areal eval run -c examples/openenv/eval_browsergym.toml\n\n"
            "  areal eval run examples/openenv/browsergym_agent.py:BrowserGymAgent "
            "--base-url http://127.0.0.1:8080/v1 "
            "--dataset examples/openenv/browsergym_miniwob.jsonl"
        ),
    )
    @click.argument("backend", required=False, default=None)
    @click.option(
        "-c",
        "--config",
        "config_path",
        default=None,
        type=click.Path(exists=True, dir_okay=False),
        help="Optional TOML config file (CLI flags override TOML values).",
    )
    @click.option(
        "--base-url",
        default=None,
        help="OpenAI-compatible inference endpoint URL (env: OPENAI_BASE_URL).",
    )
    @click.option(
        "--api-key",
        default=None,
        help="API key for the model endpoint (env: OPENAI_API_KEY).",
    )
    @click.option(
        "--model",
        default=None,
        help="Model name passed to the backend when supported.",
    )
    @click.option(
        "-d",
        "--dataset",
        "dataset_spec",
        default=None,
        help="Path to JSONL/JSON dataset or Python loader (`file.py:fn` / `mod:fn`).",
    )
    @click.option(
        "--concurrency",
        type=int,
        default=None,
        help=f"Maximum concurrent evaluation episodes (default: {DEFAULT_EVAL_CONCURRENCY}).",
    )
    @click.option(
        "-o",
        "--output",
        "output_path",
        default=None,
        help="Optional JSONL path to save per-episode evaluation results.",
    )
    @click.option(
        "--arg",
        "backend_args",
        multiple=True,
        help="Backend constructor kwarg as key=value (YAML-typed, repeatable).",
    )
    def eval_run_cmd(
        backend: str | None,
        config_path: str | None,
        base_url: str | None,
        api_key: str | None,
        model: str | None,
        dataset_spec: str | None,
        concurrency: int | None,
        output_path: str | None,
        backend_args: tuple[str, ...],
    ) -> None:
        try:
            cfg = (
                load_eval_config(config_path)
                if config_path is not None
                else EvalConfig()
            )
            effective_backend = backend or cfg.backend
            effective_dataset = dataset_spec or cfg.dataset
            effective_base_url = (
                base_url or cfg.base_url or os.environ.get("OPENAI_BASE_URL")
            )
            effective_api_key = (
                api_key
                or cfg.api_key
                or os.environ.get("OPENAI_API_KEY")
                or os.environ.get("AREAL_INF_ADMIN_API_KEY")
                or DEFAULT_EVAL_API_KEY
            )
            effective_model = model if model is not None else cfg.model
            effective_concurrency = (
                concurrency
                if concurrency is not None
                else (
                    cfg.concurrency
                    if cfg.concurrency is not None
                    else DEFAULT_EVAL_CONCURRENCY
                )
            )
            effective_output = output_path if output_path is not None else cfg.output

            missing = []
            if not effective_backend:
                missing.append("backend (positional argument or TOML `backend`)")
            if not effective_base_url:
                missing.append("--base-url (or TOML `base_url` / OPENAI_BASE_URL)")
            if not effective_dataset:
                missing.append("--dataset (or TOML `dataset`)")
            if missing:
                raise ValueError(
                    f"Missing required eval settings: {', '.join(missing)}"
                )

            cli_kwargs = parse_backend_args(backend_args)
            merged_kwargs = {**cfg.args, **cli_kwargs}
            dataset = load_dataset(
                effective_dataset,
                dataset_kwargs=cfg.dataset_args or None,
            )
            summary, records = asyncio.run(
                run_eval(
                    effective_backend,
                    dataset=dataset,
                    base_url=effective_base_url,
                    api_key=effective_api_key,
                    model=effective_model,
                    override_model=model is not None,
                    concurrency=effective_concurrency,
                    backend_kwargs=merged_kwargs,
                    env_backend=cfg.env_backend,
                    output_path=effective_output,
                )
            )
        except Exception as exc:
            raise click.ClickException(str(exc)) from exc

        click.echo(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False))
        if summary.total > 0 and summary.exception == summary.total:
            first_error = next(
                (rec.reason for rec in records if rec.reason),
                "unknown error",
            )
            raise click.ClickException(
                f"All {summary.total} evaluation episodes failed with exceptions "
                f"(first error: {first_error})"
            )

    return eval_run_cmd


def register_eval_commands(eval_group: click.Group) -> click.Group:
    """Attach evaluation subcommands onto an ``areal eval`` Click group."""
    run_cmd = build_eval_run_command()
    if run_cmd.name and run_cmd.name not in eval_group.commands:
        eval_group.add_command(run_cmd)
    return eval_group
