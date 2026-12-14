"""Compatibility imports for Arena recipes. New workflows can import the core client."""

from areal.infra import arena_client
from areal.infra.arena_client import (
    ArenaAPIError,
    ArenaConfigurationError,
    ArenaNotFound,
    ArenaOpenAPIClient,
    ArenaTaskFailedError,
    ArenaTaskResult,
    LLMProtocol,
    infer_llm_protocol,
    infer_llm_protocol_from_harness,
    resolve_arena_credentials,
    resolve_llm_protocol,
)

__all__ = [
    "ArenaAPIError",
    "ArenaConfigurationError",
    "ArenaNotFound",
    "ArenaOpenAPIClient",
    "ArenaTaskFailedError",
    "ArenaTaskResult",
    "LLMProtocol",
    "infer_llm_protocol",
    "infer_llm_protocol_from_harness",
    "resolve_arena_credentials",
    "resolve_llm_protocol",
]


def __getattr__(name: str):
    return getattr(arena_client, name)
