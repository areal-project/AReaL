# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field

from areal.api.cli_args import PRMConfig
from areal.utils.generation_context import GenerationLimits


@dataclass
class DataProxyConfig:
    host: str = "0.0.0.0"
    port: int = 8082
    backend_addr: str = "http://localhost:30000"  # co-located SGLang/vLLM
    backend_type: str = "sglang"
    # Select the versioned LoRA adapter (named by gconfig.lora_name) on every
    # generation request. Mirrors InferenceEngineConfig.use_lora / lora_name.
    use_lora: bool = False
    lora_name: str = ""
    tokenizer_path: str = ""
    log_level: str = "warning"
    request_timeout: float = 120.0  # seconds per SGLang call
    set_reward_finish_timeout: float = 0.0
    max_resubmit_retries: int = 20  # max abort/resubmit cycles before giving up
    resubmit_wait: float = 0.5  # seconds between is_paused polls
    admin_api_key: str = "areal-admin-key"  # admin key for authentication
    callback_server_addr: str = ""
    deterministic_sampling: bool = False
    # Resolved serving address (host:port) used as node_addr for RTensor shards.
    # Set at startup by __main__.py after the host is resolved.
    serving_addr: str = ""

    # ArealOpenAI client parameters (forwarded from AgentConfig)
    tool_call_parser: str = "qwen"
    tool_call_parser_allow_recovery: bool = True
    reasoning_parser: str = "qwen3"
    engine_max_tokens: int | None = None
    chat_template_type: str = "hf"

    # Internal R3 / native router replay parameters.
    return_routed_experts: bool = False
    r3_num_moe_layers: int | None = None
    r3_topk: int | None = None
    message_preprocessors: tuple[str, ...] = ()
    prefix_matcher: str | None = None
    prm: PRMConfig = field(default_factory=PRMConfig)

    # Backend capacity is independent of client defaults.
    generation_limits: GenerationLimits = field(default_factory=GenerationLimits)

    def __post_init__(self) -> None:
        if self.prm.enabled and self.prm.scorers and self.prm.error_policy != "reject":
            raise ValueError(
                "PRM keep_original error policy is only supported by the v1 proxy"
            )
        if (
            self.prm.enabled
            and self.prm.scorers
            and self.chat_template_type != "concat"
        ):
            raise ValueError("PRM scorers require chat_template_type='concat'")
