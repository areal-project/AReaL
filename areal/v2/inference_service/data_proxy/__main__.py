# SPDX-License-Identifier: Apache-2.0

"""CLI entrypoint: python -m areal.v2.inference_service.data_proxy"""

from __future__ import annotations

import argparse
import json

import uvicorn
from pydantic import TypeAdapter

from areal.api.cli_args import PRMConfig
from areal.infra.utils.http import (
    get_default_uvicorn_kwargs,
    validate_admin_api_key,
)
from areal.utils.generation_context import GenerationLimits
from areal.utils.logging import suppress_http_loggers
from areal.utils.network import format_hostport
from areal.v2.inference_service.data_proxy.app import create_app
from areal.v2.inference_service.data_proxy.config import DataProxyConfig


def main():
    parser = argparse.ArgumentParser(description="AReaL Data Proxy")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument(
        "--backend-addr",
        default="http://localhost:30000",
    )
    parser.add_argument(
        "--backend-type",
        default="sglang",
        choices=("sglang", "vllm"),
    )
    parser.add_argument(
        "--tokenizer-path",
        required=True,
    )
    parser.add_argument(
        "--log-level",
        default="warning",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=120.0,
    )
    parser.add_argument(
        "--set-reward-finish-timeout",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--admin-api-key",
        default="areal-admin-key",
    )
    parser.add_argument(
        "--callback-server-addr",
        default="",
    )
    parser.add_argument(
        "--deterministic-sampling",
        action="store_true",
        help="Derive stable per-session request seeds.",
    )
    parser.add_argument(
        "--tool-call-parser",
        default="qwen",
    )
    parser.add_argument(
        "--tool-call-parser-allow-recovery",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--reasoning-parser",
        default="qwen3",
    )
    parser.add_argument("--generation-limits", default="{}")
    parser.add_argument(
        "--engine-max-tokens",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--chat-template-type",
        default="hf",
        choices=("hf", "concat"),
    )
    parser.add_argument(
        "--chat-template-kwargs",
        default="{}",
        help="JSON-encoded default chat_template_kwargs merged into proxy requests.",
    )
    parser.add_argument(
        "--return-routed-experts",
        action="store_true",
    )
    parser.add_argument(
        "--r3-num-moe-layers",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--r3-topk",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--message-preprocessor",
        action="append",
        default=[],
    )
    parser.add_argument(
        "--prefix-matcher",
        default=None,
    )
    parser.add_argument(
        "--prm-config",
        default="{}",
        help="JSON-encoded PRMConfig for complete concat trajectory scoring.",
    )
    args, _ = parser.parse_known_args()

    validate_admin_api_key(args.host, args.admin_api_key)

    # Resolve the actual serving host (replace 0.0.0.0 with real IP)
    from areal.utils.network import gethostip

    serving_host = args.host
    if serving_host == "0.0.0.0":
        serving_host = gethostip()

    chat_template_kwargs = json.loads(args.chat_template_kwargs)
    if not isinstance(chat_template_kwargs, dict):
        raise ValueError("--chat-template-kwargs must decode to a JSON object")

    config = DataProxyConfig(
        host=args.host,
        port=args.port,
        backend_addr=args.backend_addr,
        backend_type=args.backend_type,
        tokenizer_path=args.tokenizer_path,
        log_level=args.log_level,
        request_timeout=args.request_timeout,
        set_reward_finish_timeout=args.set_reward_finish_timeout,
        admin_api_key=args.admin_api_key,
        callback_server_addr=args.callback_server_addr,
        deterministic_sampling=args.deterministic_sampling,
        serving_addr=format_hostport(serving_host, args.port),
        tool_call_parser=args.tool_call_parser,
        tool_call_parser_allow_recovery=args.tool_call_parser_allow_recovery,
        reasoning_parser=args.reasoning_parser,
        engine_max_tokens=args.engine_max_tokens,
        generation_limits=TypeAdapter(GenerationLimits).validate_json(
            args.generation_limits
        ),
        chat_template_type=args.chat_template_type,
        chat_template_kwargs=chat_template_kwargs,
        return_routed_experts=args.return_routed_experts,
        r3_num_moe_layers=args.r3_num_moe_layers,
        r3_topk=args.r3_topk,
        message_preprocessors=tuple(args.message_preprocessor),
        prefix_matcher=args.prefix_matcher,
        prm=TypeAdapter(PRMConfig).validate_json(args.prm_config),
    )
    suppress_http_loggers()
    app = create_app(config)
    uvicorn.run(
        app,
        host=config.host,
        port=config.port,
        log_level=config.log_level,
        access_log=False,
        **get_default_uvicorn_kwargs(),
    )


if __name__ == "__main__":
    main()
