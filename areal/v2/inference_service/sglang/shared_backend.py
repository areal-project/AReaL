# SPDX-License-Identifier: Apache-2.0
"""Guard-owned scheduler group and its stable, independently removable address."""

import json
import os
import pickle
from pathlib import Path
from types import SimpleNamespace

import httpx


def supported(args):
    return (
        args.device == "cuda"
        and args.dp_size == 1
        and args.tokenizer_worker_num == 1
        and not args.enable_lora
        and not args.speculative_algorithm
        and not args.api_key
        and not getattr(args, "admin_api_key", None)
        and not args.enable_metrics
        and not getattr(args, "enable_dynamic_batch_tokenizer", False)
        and not getattr(args, "ssl_keyfile", None)
        and getattr(args, "mm_feature_transport", None) != "cuda_vmm"
        and getattr(args, "disaggregation_mode", "null") == "null"
    )


def run(args, scheduler_entry, result_ipc, ranks=()):
    import uvicorn
    import zmq
    from fastapi import FastAPI
    from sglang.srt.entrypoints.engine import Engine
    from starlette.requests import Request
    from starlette.responses import JSONResponse, StreamingResponse

    from areal.v2.inference_service.sglang.awex import register_awex_endpoints
    from areal.v2.inference_service.sglang.rpc_proxy import RpcProxy
    from areal.v2.inference_service.sglang.shared_frontend import NATIVE_PATHS

    directory = Path(os.environ["AREAL_FRONT_GROUP"])
    url = os.environ["AREAL_FRONT_URL"]
    group = directory.name
    headers = {
        "x-areal-frontend-key": os.environ["AREAL_PEER_COPY_KEY"],
        "x-areal-frontend-group": group,
    }
    os.environ["AREAL_USE_FRONT_CHANNELS"] = "1"
    admin = httpx.Client(
        base_url=url,
        headers=headers,
        timeout=float(os.environ["AREAL_FRONT_TIMEOUT"]),
        trust_env=False,
    )

    class WorkerEngine(Engine):
        @classmethod
        def _launch_scheduler_processes(cls, server_args, port_args, entry, **kwargs):
            if server_args.node_rank == 0:
                with (directory / "resolved.pkl").open("wb") as f:
                    pickle.dump(server_args, f)
                public, secret = zmq.curve_keypair()
                (directory / "client.secret").write_bytes(secret)
                res = admin.post(
                    f"/groups/{group}", json={"client_key": public.decode()}
                )
                res.raise_for_status()
                channel = {**res.json(), "client_key": public.decode()}
                tmp = directory / "channels.tmp"
                tmp.write_text(json.dumps(channel))
                tmp.replace(directory / "channels.json")
            if ranks:
                from areal.v2.inference_service.sglang.rank_launch import launch

                launched = launch(ranks, server_args, port_args)
                if launched is not None:
                    return launched
                for _, command in ranks:
                    command.close()
            return super()._launch_scheduler_processes(
                server_args, port_args, entry, **kwargs
            )

        @classmethod
        def _launch_detokenizer_subprocesses(cls, **kwargs):
            return [], []

        @staticmethod
        def _set_startup_time(*args):
            pass

    try:
        _, _, ports, init, watchdog, _ = WorkerEngine._launch_subprocesses(
            args, lambda *_: (SimpleNamespace(), None), scheduler_entry, None
        )
        if args.node_rank != 0:
            return
        response = admin.post(
            f"/groups/{group}/ready",
            json={"max_req_input_len": init.scheduler_infos[0]["max_req_input_len"]},
        )
        response.raise_for_status()
        if not os.environ.get("AREAL_PEER_LOADER_DIR"):
            admin.get("/health_generate").raise_for_status()

        rpc = RpcProxy(ports, result_ipc)
        app = FastAPI()
        register_awex_endpoints(app, rpc)
        upstream = httpx.AsyncClient(
            base_url=url, headers=headers, timeout=None, trust_env=False
        )

        async def proxy(path: str, request: Request):
            endpoint = "/" + path
            if endpoint not in NATIVE_PATHS:
                return JSONResponse(
                    {"detail": "Unsupported replica endpoint"}, status_code=404
                )
            req = upstream.build_request(
                request.method,
                endpoint,
                params=request.query_params,
                content=await request.body(),
                headers={
                    "content-type": request.headers.get(
                        "content-type", "application/json"
                    )
                },
            )
            res = await upstream.send(req, stream=True)
            from starlette.background import BackgroundTask

            return StreamingResponse(
                res.aiter_raw(),
                status_code=res.status_code,
                media_type=res.headers.get("content-type"),
                background=BackgroundTask(res.aclose),
            )

        app.add_api_route("/{path:path}", proxy, methods=["GET", "POST", "PUT"])

        @app.on_event("shutdown")
        async def close():
            await upstream.aclose()

        try:
            uvicorn.run(app, host=args.host, port=args.port)
        finally:
            rpc.close()
            if watchdog is not None:
                watchdog.stop()
    finally:
        admin.close()
