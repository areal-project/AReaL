# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU CLI and Python SDK for AReaL remote training runs."""

from areal_cli.client import ArealClient
from areal_cli.config import (
    DEFAULT_RAY_ADDRESS,
    ENV_RAY_ADDRESS,
    ENV_REMOTE_USER,
    SubmitSpec,
    resolve_ray_address,
)
from areal_cli.eval_runner import (
    EpisodeEvalRecord,
    EvalConfig,
    EvalSummary,
    build_env_backend,
    load_dataset,
    load_eval_config,
    run_eval,
)
from areal_cli.ray_client import (
    ArealCLIError,
    RayAPIError,
    RayConnectionError,
    RunInfo,
    RunNotFoundError,
    SubmitResult,
)

__version__ = "0.1.0"

__all__ = [
    "ArealCLIError",
    "ArealClient",
    "DEFAULT_RAY_ADDRESS",
    "ENV_RAY_ADDRESS",
    "ENV_REMOTE_USER",
    "EpisodeEvalRecord",
    "EvalConfig",
    "EvalSummary",
    "RayAPIError",
    "RayConnectionError",
    "RunInfo",
    "RunNotFoundError",
    "SubmitResult",
    "SubmitSpec",
    "__version__",
    "build_env_backend",
    "load_dataset",
    "load_eval_config",
    "resolve_ray_address",
    "run_eval",
]
