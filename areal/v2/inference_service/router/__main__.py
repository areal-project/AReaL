# SPDX-License-Identifier: Apache-2.0

"""CLI entrypoint for the router: ``python -m areal.v2.inference_service.router``."""

from __future__ import annotations

import argparse
import os


def main():
    parser = argparse.ArgumentParser(description="AReaL Router")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address")
    parser.add_argument("--port", type=int, default=8081, help="Bind port")
    parser.add_argument(
        "--admin-api-key",
        default=os.environ.get("AREAL_ROUTER_ADMIN_API_KEY", "areal-admin-key"),
        help="Admin API key for privileged operations",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=5.0,
        help="Seconds between worker health polls",
    )
    parser.add_argument(
        "--worker-health-timeout",
        type=float,
        default=2.0,
        help="Timeout (seconds) per worker health check",
    )
    parser.add_argument(
        "--backend-health-timeout",
        type=float,
        default=10.0,
        help="Timeout (seconds) per inference backend health check",
    )
    parser.add_argument(
        "--routing-strategy",
        default="round_robin",
        choices=["round_robin", "least_busy"],
        help="Worker selection strategy",
    )
    parser.add_argument(
        "--log-level",
        default="warning",
        choices=["debug", "info", "warning", "error"],
        help="Log level",
    )
    parser.add_argument(
        "--max-concurrent-sessions",
        type=int,
        help="Shared elastic Rollout session admission limit",
    )
    args, _ = parser.parse_known_args()

    from areal.infra.utils.http import (
        get_default_uvicorn_kwargs,
        validate_admin_api_key,
    )
    from areal.utils.logging import suppress_http_loggers
    from areal.v2.inference_service.router.app import create_app
    from areal.v2.inference_service.router.config import RouterConfig

    validate_admin_api_key(args.host, args.admin_api_key)

    config = RouterConfig(
        host=args.host,
        port=args.port,
        admin_api_key=args.admin_api_key,
        poll_interval=args.poll_interval,
        worker_health_timeout=args.worker_health_timeout,
        backend_health_timeout=args.backend_health_timeout,
        routing_strategy=args.routing_strategy,
        log_level=args.log_level,
        max_concurrent_sessions=args.max_concurrent_sessions,
    )

    import uvicorn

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
