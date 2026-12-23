# SPDX-License-Identifier: Apache-2.0
"""Configuration dataclasses for Arena RL training."""

from dataclasses import dataclass, field
from typing import Any

from examples.arena.arena_types import ArenaRewardRefConfig as ArenaRewardRefConfig
from examples.arena.arena_types import ArenaStreamConfig

from areal.api.cli_args import PPOConfig


@dataclass
class ArenaEnvConfig:
    """Environment configuration for Arena Stream RL training."""

    dataset_source: str = field(
        default="arena",
        metadata={
            "help": "Dataset and agent backend.",
            "choices": ["arena"],
        },
    )
    dataset_path: str = field(
        default="",
        metadata={"help": "Optional fallback dataset path."},
    )
    stream_id: str = field(
        default="",
        metadata={
            "help": (
                "Arena Stream id. When empty, the first active Stream returned by "
                "the Arena OpenAPI is used."
            )
        },
    )
    arena_streams: list[ArenaStreamConfig] = field(
        default_factory=list,
        metadata={
            "help": (
                "Optional inline Arena Stream mixture. The default epoch uses "
                "every Stream row once; sampling_weight controls deterministic "
                "interleaving and explicit subset allocation."
            )
        },
    )
    arena_streams_yaml_b64: str = field(
        default="",
        metadata={
            "help": (
                "Optional base64-encoded inline YAML containing a top-level "
                "'streams' list. "
                "Mutually exclusive with arena_streams and arena_streams_file."
            )
        },
    )
    arena_streams_file: str = field(
        default="",
        metadata={
            "help": (
                "Optional YAML/JSON file containing a top-level 'streams' list. "
                "Mutually exclusive with inline arena_streams."
            )
        },
    )
    arena_mixture_epoch_size: int = field(
        default=0,
        metadata={
            "help": (
                "Prompt rows in a deterministic weighted Arena virtual epoch. The "
                "value cannot exceed the unique source rows; zero uses the complete "
                "raw union without batch-padding repeats."
            )
        },
    )
    arena_result_dump_dir: str = field(
        default="",
        metadata={
            "help": (
                "Optional directory for mode-0600 per-process Arena result JSONL "
                "audit shards. Empty disables full raw-result persistence."
            )
        },
    )
    arena_result_dump_max_bytes: int = field(
        default=1_000_000,
        metadata={
            "help": "Maximum serialized Arena raw payload bytes per audit record."
        },
    )
    arena_log_per_task_reward: bool = field(
        default=False,
        metadata={
            "help": "Emit a separate raw reward metric for each Arena dataset task."
        },
    )
    arena_base_url: str = field(
        default="",
        metadata={
            "help": (
                "Arena OpenAPI base URL. Defaults to the ARENA_OPENAPI_BASE "
                "environment variable."
            )
        },
    )
    arena_request_timeout: float = field(
        default=60.0,
        metadata={"help": "Arena Stream and dataset request timeout in seconds."},
    )
    arena_request_retries: int = field(
        default=3,
        metadata={"help": "Retries for transient Arena HTTP request failures."},
    )
    arena_poll_interval: float = field(
        default=5.0,
        metadata={"help": "Arena task-result polling interval in seconds."},
    )
    arena_registration_timeout: float = field(
        default=180.0,
        metadata={"help": "Arena LLM registration request timeout in seconds."},
    )
    arena_registration_probe_interval: float = field(
        default=60.0,
        metadata={
            "help": (
                "Seconds between worker-scoped Arena Session Gateway liveness "
                "probes while tasks are unfinished."
            )
        },
    )
    arena_llm_route_mode: str = field(
        default="gateway",
        metadata={
            "help": ("Arena LLM route: 'gateway', 'session_gateway', or 'direct'."),
            "choices": ["gateway", "session_gateway", "direct"],
        },
    )
    arena_llm_protocol: str = field(
        default="",
        metadata={
            "help": "Optional Arena Harness client protocol label.",
            "choices": ["", "anthropic", "responses", "chat_completions"],
        },
    )
    arena_response_validation_policy: str = field(
        default="final_response",
        metadata={
            "help": "Response validation for successfully scored concat episodes.",
            "choices": ["final_response", "artifact_reward"],
        },
    )
    arena_auxiliary_system_prompts: list[str] = field(
        default_factory=list,
        metadata={
            "help": (
                "Exact system prompts identifying tool-free auxiliary model calls."
            )
        },
    )
    arena_harness: str = field(
        default="",
        metadata={
            "help": "Optional Arena Harness key and version passed to launch_one_task."
        },
    )
    arena_task_envs: dict[str, str] = field(
        default_factory=dict,
        metadata={
            "help": "Additional environment variables passed to launch_one_task."
        },
    )
    arena_reward_threshold: float | None = field(
        default=None,
        metadata={"help": "Optional threshold for Arena reward mapping."},
    )
    arena_reward_transform_fn: str = field(
        default="",
        metadata={"help": "Optional import path for a callable reward transform."},
    )
    max_completion_tokens: int = field(
        default=16384,
        metadata={"help": "Maximum completion tokens for the agent LLM."},
    )
    timeout: float = field(
        default=1800.0,
        metadata={"help": "Maximum time allowed for a single episode in seconds."},
    )


@dataclass
class ArenaPPOConfig(PPOConfig):
    """PPO configuration with Arena-specific settings."""

    econfig: ArenaEnvConfig = field(default_factory=ArenaEnvConfig)
    should_accept_fn: str | None = field(
        default=None,
        metadata={
            "help": "Import path of the filter function for accepting rollout samples."
        },
    )
    should_accept_kwargs: dict[str, Any] = field(
        default_factory=dict,
        metadata={
            "help": "Keyword arguments for should_accept_fn, such as min_accuracy and max_accuracy."
        },
    )

    @property
    def workflow(self) -> str:
        """The v2 inference service still invokes the scalar agent API."""
        if self.rollout._version == "v2":
            return "examples.arena.arena_agent.ArenaStreamAgentWorkflow"
        return "examples.arena.arena_agent.ArenaBackend"

    def __post_init__(self):
        super().__post_init__()
        if self.should_accept_kwargs and self.should_accept_fn is None:
            raise ValueError("should_accept_kwargs requires should_accept_fn")
        if self.should_accept_fn == "examples.swe.filter_function.filter_by_accuracy":
            from examples.swe.filter_function import validate_accuracy_filter

            validate_accuracy_filter(**self.should_accept_kwargs)


# Compatibility aliases for older recipe imports.
SWEEnvConfig = ArenaEnvConfig
SWEPPOConfig = ArenaPPOConfig
