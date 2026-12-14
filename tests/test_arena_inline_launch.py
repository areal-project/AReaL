# SPDX-License-Identifier: Apache-2.0
"""A standalone 3D workflow can launch through AReaL's core Arena client."""

import asyncio
import json
from dataclasses import asdict
from unittest.mock import AsyncMock

import httpx
import pytest

from areal.experimental.openai.proxy.workflow import OpenAIProxyWorkflow
from areal.infra import workflow_context
from areal.infra.arena_client import (
    ArenaAPIError,
    ArenaOpenAPIClient,
    ArenaTaskFailedError,
)
from areal.infra.remote_inf_engine import RemoteInfEngine
from areal.infra.rollout_clock import POLICY, LaunchClock


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_inline_scene_agent_launches_with_its_worker_binding(
    monkeypatch, enabled
):
    root = "http://arena.test"
    binding = LaunchClock(root, "domain", "train", "fixture", 500)
    worker = object.__new__(RemoteInfEngine)
    if enabled:
        worker.configure_rollout_clock(**asdict(binding))
    stream = "example-scene-stream"
    data_id = "env:example-scene@1.0.0"
    client = ArenaOpenAPIClient(root, "bearer", request_retries=1)
    payloads = []

    async def gateway(request):
        assert request.url.path == f"/openapi/v1/streams/{stream}/launch_one_task"
        assert request.headers["authorization"] == "Bearer bearer"
        assert "x-rollout-owner" not in request.headers
        body = json.loads(request.content)
        assert body["data_id"] == data_id
        payloads.append(body)
        if enabled and len(payloads) == 1:
            raise httpx.ReadError("lost accepted receipt")
        reply = {"job_id": "scene-job", "task_id": "scene-task"}
        if enabled:
            reply.update(clock_policy=POLICY, max_pause_ms=500)
        return httpx.Response(202, json=reply)

    class SceneAgent:
        async def run_episode(self, data, proxy):
            return await client.launch_one_task_receipt(
                stream,
                data["data_id"],
                "scene-policy",
                proxy.base_url,
                proxy.api_key,
                session_id=proxy.session_id,
                client=proxy.http_client,
            )

    async with httpx.AsyncClient(transport=httpx.MockTransport(gateway)) as http:
        monkeypatch.setattr(
            workflow_context, "get_httpx_client", AsyncMock(return_value=http)
        )
        workflow = OpenAIProxyWorkflow(
            mode="inline", agent=SceneAgent(), proxy_addr="http://proxy.test"
        )
        receipt = await workflow._run_agent(
            "session-key",
            {"data_id": data_id},
            session_id="scene-1",
            worker_runtime=worker,
        )
    assert receipt["task_id"] == "scene-task"
    if enabled:
        assert len(payloads) == 2 and payloads[0] == payloads[1]
        launch = payloads[0]["rollout_clock"]
        assert launch["sender"] == "train" and launch["domain_id"] == binding.domain_id
        assert launch["binding_token"] == binding.binding_token and launch["launch_id"]
    else:
        assert len(payloads) == 1 and "rollout_clock" not in payloads[0]


@pytest.mark.asyncio
async def test_receipt_cancellation_during_post_cleans_up_accepted_scene():
    entered, release = asyncio.Event(), asyncio.Event()
    cancelled = []

    async def gateway(request):
        if request.url.path.endswith("/launch_one_task"):
            entered.set()
            await release.wait()
            return httpx.Response(
                202,
                json={
                    "task_id": "scene-task",
                    "job_id": "scene-job",
                    "status": "PENDING",
                },
            )
        cancelled.append(request.url.path)
        return httpx.Response(200, json={})

    client = ArenaOpenAPIClient("http://arena.test", "test")
    async with httpx.AsyncClient(transport=httpx.MockTransport(gateway)) as http:
        future = asyncio.create_task(
            client.launch_one_task_receipt(
                "scene",
                "example-scene",
                "model",
                "http://proxy.test",
                "session",
                client=http,
            )
        )
        await asyncio.wait_for(entered.wait(), 1)
        future.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(future, 1)
    assert cancelled == ["/openapi/v1/jobs/scene-job/cancel"]


@pytest.mark.asyncio
async def test_invalid_scene_receipt_cancels_an_identified_job():
    paths = []

    async def gateway(request):
        paths.append(request.url.path)
        return httpx.Response(202, json={"job_id": "scene-job"})

    client = ArenaOpenAPIClient("http://arena.test", "test")
    async with httpx.AsyncClient(transport=httpx.MockTransport(gateway)) as http:
        with pytest.raises(ArenaAPIError, match="202 job and task receipt"):
            await client.launch_one_task_receipt(
                "scene",
                "example-scene",
                "model",
                "http://proxy.test",
                "session",
                client=http,
            )
    assert paths[-1] == "/openapi/v1/jobs/scene-job/cancel"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["DONE", "FAILED"])
@pytest.mark.parametrize("clock_enabled", [False, True])
async def test_terminal_result_preserves_gateway_phase_receipts(status, clock_enabled):
    agent = dict(
        wall_ms=550,
        active_ms=300,
        paused_ms=250,
        remaining_ms=0,
        reason="AGENT_RUN_TIMEOUT" if status == "FAILED" else "AGENT_COMPLETED",
        revision=7,
    )
    phases = {"agent": agent, "session": {**agent, "revision": 8}}
    envelope = {
        "task_id": "scene-task",
        "status": status,
        "score": 0.5 if status == "DONE" else None,
        "raw": {"rollout_clock": "grader data"},
    }
    if clock_enabled:
        envelope["rollout_clock"] = phases

    async def gateway(request):
        if request.method == "POST":
            assert request.url.path.endswith("/launch_one_task")
            return httpx.Response(202, json={"task_id": "scene-task", "job_id": "job"})
        assert request.url.path == "/openapi/v1/tasks/scene-task/result"
        return httpx.Response(200, json=envelope)

    client = ArenaOpenAPIClient("http://arena.test", "test")
    async with httpx.AsyncClient(transport=httpx.MockTransport(gateway)) as http:
        launch = client.launch_one_task_result(
            "scene",
            "example-scene",
            "model",
            "http://proxy.test",
            "session",
            client=http,
        )
        if status == "FAILED":
            with pytest.raises(ArenaTaskFailedError) as error:
                await launch
            result = error.value.result
        else:
            result = await launch
    assert result.status == status
    assert result.rollout_clock == (phases if clock_enabled else None)
