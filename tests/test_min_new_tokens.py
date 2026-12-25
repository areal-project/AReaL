"""``GenerationHyperparameters.min_new_tokens`` must reach the inference server."""

import asyncio
from types import SimpleNamespace
from unittest import mock

import pytest

from areal.api.cli_args import GenerationHyperparameters
from areal.api.io_struct import HttpGenerationResult, HttpRequest, ModelRequest
from areal.engine.sglang_remote import SGLangBackend
from areal.engine.vllm_remote import VLLMBackend
from areal.infra.remote_inf_engine import RemoteInfEngine
from areal.utils.generation_context import GenerationLimits
from areal.v2.inference_service.sglang.bridge import SGLangBridgeBackend
from areal.v2.inference_service.vllm.bridge import VLLMBridgeBackend


def _req(min_new_tokens, max_new_tokens=16):
    return ModelRequest(
        input_ids=[11, 12],
        gconfig=GenerationHyperparameters(
            max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens
        ),
    )


def _min_tokens(backend, payload):
    if isinstance(backend, (SGLangBackend, SGLangBridgeBackend)):
        return payload["sampling_params"]["min_new_tokens"]
    return payload["min_tokens"]


BACKENDS = [SGLangBackend, VLLMBackend, SGLangBridgeBackend, VLLMBridgeBackend]


@pytest.mark.parametrize("backend_cls", BACKENDS)
def test_min_new_tokens_is_forwarded(backend_cls):
    backend = backend_cls()
    payload = backend.build_generation_request(
        _req(4), with_lora=False, version=0
    ).payload
    assert _min_tokens(backend, payload) == 4


@pytest.mark.parametrize("backend_cls", BACKENDS)
def test_min_new_tokens_never_exceeds_max_new_tokens(backend_cls):
    backend = backend_cls()
    payload = backend.build_generation_request(
        _req(8, max_new_tokens=3), with_lora=False, version=0
    ).payload
    assert _min_tokens(backend, payload) == 3


@pytest.mark.parametrize("backend_cls", [SGLangBridgeBackend, VLLMBridgeBackend])
def test_v2_resubmission_only_requires_the_remaining_minimum(backend_cls):
    backend = backend_cls()
    req = _req(5)
    http_req = backend.build_generation_request(req, with_lora=False, version=0)
    backend.patch_generation_request(
        http_req, req, accumulated_tokens=[1, 2, 3], remaining_tokens=13
    )
    assert _min_tokens(backend, http_req.payload) == 2
    backend.patch_generation_request(
        http_req, req, accumulated_tokens=list(range(7)), remaining_tokens=9
    )
    assert _min_tokens(backend, http_req.payload) == 0


def test_v1_resubmission_only_requires_the_remaining_minimum():
    engine = RemoteInfEngine.__new__(RemoteInfEngine)
    engine._version = 0
    engine.config = SimpleNamespace(
        generation_limits=GenerationLimits(),
        use_lora=False,
        request_retries=1,
        request_timeout=1,
        return_routed_experts=False,
        enable_rollout_tracing=False,
        routing_strategy="round_robin",
    )
    engine.addresses = ["127.0.0.1:8000"]
    engine.rid_to_address = {}
    engine.rid_queue = []
    engine.server_idx = 0
    engine.workflow_executor = SimpleNamespace(is_paused=lambda: False)
    engine.get_version = lambda: engine._version

    sglang = SGLangBackend()
    sent_min = []
    segments = iter(
        [
            HttpGenerationResult(
                output_tokens=[1, 2, 3],
                output_logprobs=[0.0] * 3,
                stop_reason="abort",
                routed_experts=None,
            ),
            HttpGenerationResult(
                output_tokens=[4, 5],
                output_logprobs=[0.0] * 2,
                stop_reason="stop",
                routed_experts=None,
            ),
        ]
    )

    def _build(req, with_lora, version):
        http_req = sglang.build_generation_request(req, with_lora, version)
        sent_min.append(http_req.payload["sampling_params"]["min_new_tokens"])
        return HttpRequest(endpoint=http_req.endpoint, payload=http_req.payload)

    engine.backend = SimpleNamespace(
        build_generation_request=_build,
        parse_generation_response=lambda _resp: next(segments),
    )

    with (
        mock.patch(
            "areal.infra.remote_inf_engine.arequest_with_retry",
            new=mock.AsyncMock(return_value={}),
        ),
        mock.patch("areal.infra.remote_inf_engine.workflow_context") as ctx,
    ):
        ctx.get_aiohttp_session = mock.AsyncMock(return_value=None)
        response = asyncio.run(engine.agenerate(_req(5)))

    assert response.output_tokens == [1, 2, 3, 4, 5]
    assert sent_min == [5, 2]
