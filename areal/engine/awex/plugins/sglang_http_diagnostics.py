# SPDX-License-Identifier: Apache-2.0

"""Record native SGLang generation failures without logging request data."""

import logging
import re
import traceback

logger = logging.getLogger("sglang.areal.generate")
LEASE_HEADER = b"x-areal-route-lease"


class GenerateFailureLogging:
    """Observe native failures while preserving the original ASGI behavior."""

    def __init__(self, app, *, server_port: int):
        self.app = app
        self.server_port = server_port

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/generate":
            await self.app(scope, receive, send)
            return

        lease_id = next(
            (
                value.decode("ascii")
                for name, value in scope["headers"]
                if name == LEASE_HEADER and re.fullmatch(rb"[a-f0-9]{32}", value)
            ),
            None,
        )

        async def observe_response(message):
            if message["type"] == "http.response.start" and message["status"] >= 500:
                logger.error(
                    "SGLANG_GENERATE_HTTP_ERROR port=%d lease=%s status=%d",
                    self.server_port,
                    lease_id,
                    message["status"],
                )
            await send(message)

        try:
            await self.app(scope, receive, observe_response)
        except Exception as exc:
            frames = [
                (frame.filename.rsplit("/", 1)[-1], frame.lineno, frame.name)
                for frame in traceback.extract_tb(exc.__traceback__)
            ]
            logger.error(
                "SGLANG_GENERATE_ASGI_ERROR port=%d lease=%s error_type=%s frames=%s",
                self.server_port,
                lease_id,
                type(exc).__name__,
                frames,
            )
            raise
