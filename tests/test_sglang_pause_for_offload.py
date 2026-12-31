from types import SimpleNamespace

import pytest

from areal.engine.sglang_remote import ModelExecutionTimeoutError, SGLangBackend
from areal.infra.remote_inf_engine import RemoteInfEngine


def test_pause_generation_drains_then_pauses_scheduler():
    requests = []
    engine = RemoteInfEngine.__new__(RemoteInfEngine)
    engine.backend = SGLangBackend()
    engine.config = SimpleNamespace(pause_grace_period=0)
    engine._run_request_on_all_servers = requests.append

    pause = getattr(
        RemoteInfEngine.pause_generation,
        "__wrapped__",
        RemoteInfEngine.pause_generation,
    )
    pause(engine)

    assert [request.payload for request in requests] == [
        {},
        {"mode": "in_place"},
    ]


def test_default_pause_request_matches_upstream_payload():
    assert SGLangBackend().get_pause_request().payload == {}


def test_pause_generation_keeps_single_request_backends_compatible():
    requests = []

    class _SingleRequestBackend:
        def get_pause_request(self):
            return SimpleNamespace(payload={"backend": "single"})

    engine = RemoteInfEngine.__new__(RemoteInfEngine)
    engine.backend = _SingleRequestBackend()
    engine.config = SimpleNamespace(pause_grace_period=0)
    engine._run_request_on_all_servers = requests.append

    pause = getattr(
        RemoteInfEngine.pause_generation,
        "__wrapped__",
        RemoteInfEngine.pause_generation,
    )
    pause(engine)

    assert [request.payload for request in requests] == [{"backend": "single"}]


def test_queued_abort_with_empty_r3_routes():
    result = SGLangBackend().parse_generation_response(
        dict(
            output_ids=[],
            meta_info=dict(
                finish_reason=dict(type="abort", message="Abort in waiting queue"),
                routed_experts="",
                output_token_logprobs=[],
            ),
        )
    )
    assert (
        result.stop_reason == "abort"
        and not result.output_tokens
        and not result.output_logprobs
        and result.routed_experts is None
    )


def test_empty_r3_does_not_hide_execution_timeout():
    with pytest.raises(ModelExecutionTimeoutError):
        SGLangBackend().parse_generation_response(
            dict(
                meta_info=dict(
                    finish_reason=dict(
                        type="abort",
                        status_code=503,
                        message="Request running timeout reached.",
                    ),
                    routed_experts="",
                )
            )
        )


@pytest.mark.parametrize("reason,ids", [("stop", []), ("abort", [123])])
def test_empty_routes_require_token_counts_for_nonempty_or_completed_requests(
    reason, ids
):
    with pytest.raises(KeyError, match="prompt_tokens"):
        SGLangBackend().parse_generation_response(
            dict(
                output_ids=ids,
                meta_info=dict(
                    finish_reason=dict(type=reason),
                    routed_experts="",
                    output_token_logprobs=[],
                ),
            )
        )


def test_both_pause_phases_authenticate_without_logging_credentials(monkeypatch):
    backend = SGLangBackend()
    monkeypatch.setenv("SGLANG_ADMIN_API_KEY", "test-only")
    for request in backend.get_pause_requests():
        assert request.headers == {"Authorization": "Bearer test-only"}
        assert "test-only" not in repr(request)
    monkeypatch.delenv("SGLANG_ADMIN_API_KEY")
    assert backend.get_pause_request().headers == {}
