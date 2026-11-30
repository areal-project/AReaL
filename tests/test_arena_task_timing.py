import httpx
import pytest

from examples.swe.arena_client import ArenaOpenAPIClient


@pytest.mark.asyncio
@pytest.mark.parametrize("include_trace", [False, True])
async def test_get_task_timing_uses_one_request_and_matches_reward_attempts(
    include_trace,
):
    """Shared-sandbox attempts and ordinary reward retries retain their own bounds."""
    task = {"task_id": "t", "timings": {"agent_ms": 6500, "eval_ms": 2000}}

    def event(at, attempt, phase, status, **fields):
        return {
            "attempt": attempt,
            "phase": phase,
            "status": status,
            "timestamp": f"1970-01-01T00:00:{at:02}Z",
            **fields,
        }

    events = [
        event(4, 1, "WAITING_REWARD_SBX_SLOT", "started"),
        event(7, 1, "EVALUATING", "error"),
        event(8, 2, "EVALUATING", "preparing"),
        event(15, 2, "EVALUATING", "done"),
        event(14, 2, "EVALUATING", "scored"),
        event(20, 3, "EVALUATING", "resumed"),
        event(22, 3, "EVALUATING", "scored"),
        event(25, 4, "EVALUATING", "started"),
        event(30, 5, "EVALUATING", "done"),
        event(30, 4, "EVALUATING", "done", task_id="other"),
    ]
    calls = []

    def handler(request):
        calls.append(request.url.path)
        data = {"task": task, "events": events[::-1]} if include_trace else task
        return httpx.Response(200, json={"data": data})

    api = ArenaOpenAPIClient(base_url="https://arena.example", api_token="test")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        timings, spans = await api.get_task_timing(
            "t", client=client, timeout=5, include_trace=include_trace
        )

    assert calls == ["/openapi/v1/tasks/t" + ("/trace" if include_trace else "")]
    assert timings == {"harness_wall_s": 6.5, "eval_wall_s": 2.0}
    assert spans == ([(4, 7), (8, 15), (20, 22)] if include_trace else [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "task",
    [
        {"task_id": "other", "timings": {"agent_ms": 1000}},
        {"task_id": "t", "timings": {"agent_ms": False, "eval_ms": -1}},
    ],
)
async def test_get_task_timing_invalid_optional_fields_are_omitted(task):
    """An unusable trace contributes neither an invented duration nor a stage."""
    api = ArenaOpenAPIClient(base_url="https://arena.example", api_token="test")
    reply = {"task": task, "events": {"invalid": True}}
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=reply))
    ) as client:
        assert await api.get_task_timing(
            "t", client=client, timeout=5, include_trace=True
        ) == ({}, [])
