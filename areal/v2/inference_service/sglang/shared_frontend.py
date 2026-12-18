# SPDX-License-Identifier: Apache-2.0
"""CPU frontend for homogeneous elastic SGLang groups.

Each group has its own sockets, request table, health and generation controls.
Only the model configuration and tokenizer are shared. AWEX stays on each
group's Guard-owned backend.
"""

import argparse
import asyncio
import os
import pickle
import secrets
from contextvars import ContextVar
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from areal.v2.inference_service.sglang.shared_transport import FrontendChannels

NATIVE_PATHS = {
    "/generate",
    "/flush_cache",
    "/abort_request",
    "/pause_generation",
    "/continue_generation",
    "/release_memory_occupation",
    "/resume_memory_occupation",
    "/health",
    "/health_generate",
    "/ready",
    "/get_model_info",
    "/get_server_info",
    "/model_info",
    "/server_info",
}


class ReplicaFrontend:
    def __init__(self, args, channels, tokenizer_resources):
        from sglang.srt.managers.detokenizer_manager import DetokenizerManager
        from sglang.srt.managers.tokenizer_manager import ServerStatus, TokenizerManager

        class Manager(TokenizerManager):
            def init_ipc_channels(self, ports):
                self.recv_from_detokenizer = channels.sockets["tokenizer_ipc_name"]
                self.send_to_scheduler = channels.sockets["scheduler_input_ipc_name"]
                self.tokenizer_ipc_name = None
                self.load_snapshot_reader = None

            def init_tokenizer_and_processor(self):
                if not tokenizer_resources:
                    super().init_tokenizer_and_processor()
                    for name in (
                        "tokenizer",
                        "processor",
                        "mm_processor",
                        "async_dynamic_batch_tokenizer",
                    ):
                        tokenizer_resources[name] = getattr(self, name)
                else:
                    self.__dict__.update(tokenizer_resources)

            def auto_create_handle_loop(self):
                # The CPU service owns signals and shutdown for all live groups.
                if self.event_loop is None:
                    self.event_loop = asyncio.get_running_loop()
                    self.asyncio_tasks.add(
                        self.event_loop.create_task(self.handle_loop())
                    )

        self.tokenizer_manager = manager = Manager(
            args, None, start_pd_bootstrap_service=False
        )
        self.channels = channels
        self.template_manager = None
        self.scheduler_info = {}
        manager.server_status = ServerStatus.Starting

        class Detokenizer(DetokenizerManager):
            def init_ipc_channels(self, ports, args):
                pass

            def init_tokenizer(self, args):
                self.tokenizer = manager.tokenizer
                self.vocab_size = getattr(self.tokenizer, "vocab_size", None)
                if self.tokenizer is not None:
                    try:
                        self.vocab_size = len(self.tokenizer)
                    except TypeError:
                        pass

        self.detokenizer = Detokenizer(args, None)
        self.task = asyncio.create_task(self._decode())

    async def _decode(self):
        from sglang.srt.managers.io_struct import async_sock_recv
        from sglang.srt.managers.tokenizer_manager import real_time

        while True:
            with self.detokenizer.soft_watchdog.disable():
                obj = await async_sock_recv(
                    self.channels.sockets["detokenizer_ipc_name"]
                )
            result = self.detokenizer._request_dispatcher(obj)
            if result is not None:
                await self.tokenizer_manager._handle_batch_output(result)
                self.tokenizer_manager.last_receive_tstamp = real_time()
            self.detokenizer.soft_watchdog.feed()

    async def close(self):
        tasks = [self.task, *self.tokenizer_manager.asyncio_tasks]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.tokenizer_manager.cuda_vmm_feature_transport.shutdown()
        for component in (self.tokenizer_manager, self.detokenizer):
            watchdog = component.soft_watchdog
            if hasattr(watchdog, "stop"):
                watchdog.stop()
        self.channels.close()


def create_app(root, host, key):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    groups = {}
    active = ContextVar("sglang_frontend_group")
    resources = {}
    args = None
    native_app = None

    class State:
        def __getattr__(self, name):
            return getattr(active.get(), name)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/groups/{group}")
    async def attach(group: UUID, request: Request):
        nonlocal args, native_app
        from sglang.srt.entrypoints import http_server
        from sglang.srt.runtime_context import publish

        if group.hex in groups:
            return {
                "addresses": groups[group.hex].channels.addresses,
                "server_key": groups[group.hex].channels.server_key,
            }
        if args is None:
            # The owning Guard wrote SGLang's resolved spawn arguments to a
            # job-private directory. HTTP clients cannot supply a file path.
            with (root / group.hex / "resolved.pkl").open("rb") as f:
                args = pickle.load(f)
            publish(args, role="tokenizer")
            native_app = http_server.app
            http_server.set_global_state(State())
        data = await request.json()
        # Another caller may have attached this group while reading the body.
        if group.hex not in groups:
            channels = FrontendChannels(host, data["client_key"])
            try:
                groups[group.hex] = ReplicaFrontend(args, channels, resources)
            except BaseException:
                channels.close()
                raise
        channels = groups[group.hex].channels
        return {"addresses": channels.addresses, "server_key": channels.server_key}

    @app.post("/groups/{group}/ready")
    async def ready(group: UUID, request: Request):
        from sglang.srt.managers.tokenizer_manager import ServerStatus

        frontend = groups[group.hex]
        frontend.scheduler_info = await request.json()
        frontend.tokenizer_manager.max_req_input_len = frontend.scheduler_info[
            "max_req_input_len"
        ]
        frontend.tokenizer_manager.server_status = ServerStatus.Up
        return {"status": "ok"}

    @app.delete("/groups/{group}")
    async def detach(group: UUID):
        if replica := groups.pop(group.hex, None):
            await replica.close()
        return {"status": "ok"}

    async def dispatch(scope, receive, send):
        if scope["type"] != "http":
            return await app(scope, receive, send)
        headers = dict(scope["headers"])
        if scope["path"] == "/health" and b"x-areal-frontend-group" not in headers:
            return await app(scope, receive, send)
        if not secrets.compare_digest(
            headers.get(b"x-areal-frontend-key", b""), key.encode()
        ):
            return await JSONResponse({}, status_code=403)(scope, receive, send)
        if scope["path"].startswith("/groups/"):
            return await app(scope, receive, send)
        group = headers.get(b"x-areal-frontend-group", b"").decode("ascii")
        if group not in groups or scope["path"] not in NATIVE_PATHS:
            return await JSONResponse({}, status_code=404)(scope, receive, send)
        token = active.set(groups[group])
        try:
            await native_app(scope, receive, send)
        finally:
            active.reset(token)

    return dispatch


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    for field in ("root", "host", "port"):
        parser.add_argument("--" + field, required=True)
    cli = parser.parse_args()
    uvicorn.run(
        create_app(Path(cli.root), cli.host, os.environ["AREAL_PEER_COPY_KEY"]),
        host=cli.host,
        port=int(cli.port),
    )
