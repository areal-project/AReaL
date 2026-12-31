# SPDX-License-Identifier: Apache-2.0

"""Agent Gateway — public-facing HTTP/WebSocket server."""

from __future__ import annotations

import hmac
import json
import traceback
from typing import Any

import httpx
from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Query,
    WebSocket,
    WebSocketDisconnect,
)

from areal.utils import logging

from ..auth import admin_headers, make_admin_dependency
from ..protocol import (
    FrameType,
    RequestFrame,
    RequestMethod,
    RunStatus,
    generate_run_id,
    make_complete_response,
    make_delta_event,
    make_failed_response,
    make_tool_call_event,
    parse_frame,
    serialize_frame,
)
from .config import GatewayConfig

logger = logging.getLogger("AgentGateway")


def _make_accepted_json(request_id: str, run_id: str) -> str:
    return json.dumps(
        {
            "type": FrameType.RES,
            "id": request_id,
            "ok": True,
            "payload": {"runId": run_id, "status": RunStatus.ACCEPTED},
        }
    )


def create_gateway_app(config: GatewayConfig) -> FastAPI:
    app = FastAPI(title="AReaL Agent Gateway")
    http_client = httpx.AsyncClient(timeout=config.forward_timeout)
    _auth_headers = admin_headers(config.admin_api_key)
    _admin = make_admin_dependency(config.admin_api_key)

    async def _route(session_key: str) -> str:
        resp = await http_client.post(
            f"{config.router_addr}/route",
            json={"session_key": session_key},
            headers=_auth_headers,
            timeout=config.router_timeout,
        )
        resp.raise_for_status()
        return resp.json()["data_proxy_addr"]

    async def _send_turn(
        data_proxy_addr: str,
        session_key: str,
        message: str,
        run_id: str,
        queue_mode: str,
        metadata: dict,
    ) -> dict:
        resp = await http_client.post(
            f"{data_proxy_addr}/session/{session_key}/turn",
            json={
                "message": message,
                "run_id": run_id,
                "queue_mode": queue_mode,
                "metadata": metadata,
            },
        )
        resp.raise_for_status()
        return resp.json()

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/sessions/close", dependencies=[Depends(_admin)])
    async def close_session(body: dict[str, Any]):
        """Close a session, forwarding to the DataProxy that owns it.

        The ``session_key`` is supplied in the request body.  Session lifecycle
        is keyed solely by ``session_key`` and is identical across every gateway
        surface (WebSocket, ``/v1/responses``, ``/v1/chat/completions``): the
        Router pins a key to one DataProxy via route affinity, so resolving the
        key here lands on the DataProxy holding that session's state.  The
        DataProxy close is idempotent and propagates down to the Worker, so an
        unknown key is a no-op success.
        """
        session_key = body.get("session_key", "")
        if not session_key:
            raise HTTPException(status_code=400, detail="'session_key' is required")
        data_proxy_addr = await _route(session_key)
        resp = await http_client.post(f"{data_proxy_addr}/session/{session_key}/close")
        resp.raise_for_status()
        # Drop the Router's affinity entry too, otherwise every closed session
        # stays in the Router's session map for the lifetime of the service.
        try:
            resp = await http_client.post(
                f"{config.router_addr}/remove_session",
                json={"session_key": session_key},
                headers=_auth_headers,
                timeout=config.router_timeout,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning(
                "Failed to remove session %s from router: %s", session_key, exc
            )
        return {"status": "ok"}

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket, token: str = Query(default="")):
        if not hmac.compare_digest(token, config.admin_api_key):
            await websocket.close(code=4001, reason="Invalid admin key")
            return
        await websocket.accept()
        logger.info("WebSocket connection accepted")

        try:
            while True:
                raw = await websocket.receive_text()
                frame = parse_frame(raw)

                if not isinstance(frame, RequestFrame):
                    await websocket.send_text(
                        serialize_frame(
                            make_failed_response("unknown", "", "Expected req frame")
                        )
                    )
                    continue

                if frame.method != RequestMethod.AGENT:
                    await websocket.send_text(
                        serialize_frame(
                            make_failed_response(
                                frame.id, "", f"Unsupported method: {frame.method}"
                            )
                        )
                    )
                    continue

                session_key = frame.session_key
                if not session_key:
                    await websocket.send_text(
                        serialize_frame(
                            make_failed_response(
                                frame.id, "", "Missing sessionKey in params"
                            )
                        )
                    )
                    continue

                run_id = generate_run_id()
                await websocket.send_text(_make_accepted_json(frame.id, run_id))

                try:
                    data_proxy_addr = await _route(session_key)
                    result = await _send_turn(
                        data_proxy_addr=data_proxy_addr,
                        session_key=session_key,
                        message=frame.message,
                        run_id=run_id,
                        queue_mode=frame.queue_mode.value,
                        metadata=frame.params,
                    )

                    for evt in result.get("events", []):
                        if evt.get("type") == "delta":
                            await websocket.send_text(
                                serialize_frame(
                                    make_delta_event(run_id, evt.get("text", ""))
                                )
                            )
                        elif evt.get("type") == "tool_call":
                            await websocket.send_text(
                                serialize_frame(
                                    make_tool_call_event(
                                        run_id,
                                        evt.get("name", ""),
                                        evt.get("args", ""),
                                        call_id=evt.get("call_id"),
                                    )
                                )
                            )

                    await websocket.send_text(
                        serialize_frame(
                            make_complete_response(
                                frame.id, run_id, result.get("summary", "")
                            )
                        )
                    )
                except Exception as exc:
                    logger.error(
                        "Run %s failed: %s\n%s", run_id, exc, traceback.format_exc()
                    )
                    await websocket.send_text(
                        serialize_frame(
                            make_failed_response(frame.id, run_id, str(exc))
                        )
                    )

        except WebSocketDisconnect:
            logger.info("WebSocket disconnected")
        except Exception:
            logger.exception("Unexpected error in WebSocket handler")

    @app.on_event("shutdown")
    async def shutdown():
        await http_client.aclose()

    return app
