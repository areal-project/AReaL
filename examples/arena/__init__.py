# SPDX-License-Identifier: Apache-2.0
"""Arena Stream integration for AReaL. Import the backend only on demand."""

from areal.api.env_api import ENV_REGISTRY

ENV_REGISTRY.register("arena", "examples.arena.arena_agent:ArenaBackend")
