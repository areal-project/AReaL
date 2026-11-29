"""vLLM rollouts must sample what ``gconfig`` specifies.

vLLM fills every sampling field that a request leaves unset from the checkpoint's
``generation_config.json`` unless the server runs with ``--generation-config vllm``.
AReaL's requests do not carry ``repetition_penalty``, ``presence_penalty`` or
``min_p``.
"""

from types import SimpleNamespace

import pytest

from areal.api.cli_args import GenerationHyperparameters, vLLMConfig
from areal.api.io_struct import ModelRequest
from areal.engine.vllm_remote import VLLMBackend
from areal.v2.cli.inference.launcher import build_vllm_task_spec
from areal.v2.cli.inference.scheduler.base import TaskAllocation
from areal.v2.inference_service.vllm.bridge import VLLMBridgeBackend

# Sampling fields of Qwen2.5-0.5B-Instruct's generation_config.json, plus
# non-neutral min_p and presence_penalty, which vLLM also takes from a checkpoint.
_CHECKPOINT_GENERATION_CONFIG = {
    "repetition_penalty": 1.1,
    "temperature": 0.7,
    "top_k": 20,
    "top_p": 0.8,
    "min_p": 0.05,
    "presence_penalty": 1.5,
}


def _flag_value(cmd: list[str], flag: str) -> str:
    # vLLM's parser keeps the last value given for a flag
    positions = [i for i, arg in enumerate(cmd) if arg == flag]
    assert positions, f"{flag} is not in the command"
    return cmd[positions[-1] + 1]


@pytest.mark.parametrize(
    ("kwargs", "expected"), [({}, "vllm"), ({"generation_config": "auto"}, "auto")]
)
def test_vllm_build_cmd_generation_config_passes_flag(kwargs, expected):
    """The v1 launch command uses vLLM's neutral defaults unless the user asks
    for the checkpoint's."""
    # Arrange
    cfg = vLLMConfig(model="test-model", **kwargs)

    # Act
    cmd = vLLMConfig.build_cmd(cfg, tp_size=1, pp_size=1)

    # Assert
    assert _flag_value(cmd, "--generation-config") == expected


def test_v2_vllm_task_spec_default_and_override(tmp_path):
    """The v2 inference CLI launches with the same flag, and extra args given
    by the user come last, so vLLM's parser keeps the user's value."""
    # Arrange
    alloc = TaskAllocation(host="127.0.0.1", ports=[8000], gpu_devices=[0])

    def _cmd(extra_args: list[str]) -> list[str]:
        spec = build_vllm_task_spec(
            name="vllm",
            model_path="test-model",
            tp=1,
            pp=1,
            extra_args=extra_args,
            log_file=tmp_path / "vllm.log",
        )
        return spec.cmd_builder(alloc)

    # Act
    default_cmd = _cmd([])
    override_cmd = _cmd(["--generation-config", "auto"])

    # Assert
    assert _flag_value(default_cmd, "--generation-config") == "vllm"
    assert _flag_value(override_cmd, "--generation-config") == "auto"


@pytest.mark.vllm
@pytest.mark.parametrize("backend_cls", [VLLMBackend, VLLMBridgeBackend])
def test_vllm_default_request_resolves_to_neutral_sampling(backend_cls):
    """With the launch settings AReaL uses, vLLM's own request conversion turns
    AReaL's default request into the sampling parameters gconfig specifies, even
    when the checkpoint ships non-neutral defaults."""
    # Arrange
    protocol = pytest.importorskip("vllm.entrypoints.openai.completion.protocol")
    from vllm.config import ModelConfig
    from vllm.engine.arg_utils import EngineArgs

    server_args = vLLMConfig.build_args(
        vLLMConfig(model="test-model"), tp_size=1, pp_size=1
    )
    # vLLM's ModelConfig.get_diff_sampling_param decides which defaults the
    # server applies; only the read of generation_config.json is replaced.
    model_config = SimpleNamespace(
        generation_config=server_args.get(
            "generation_config", EngineArgs.generation_config
        ),
        override_generation_config={},
        try_get_generation_config=lambda: dict(_CHECKPOINT_GENERATION_CONFIG),
    )
    server_defaults = ModelConfig.get_diff_sampling_param(model_config)
    gconfig = GenerationHyperparameters(max_new_tokens=8)
    req = ModelRequest(input_ids=[11, 12], gconfig=gconfig)

    # Act
    payload = backend_cls().build_generation_request(req, with_lora=False, version=0)
    request = protocol.CompletionRequest(model="test-model", **payload.payload)
    params = request.to_sampling_params(
        max_tokens=payload.payload["max_tokens"],
        default_sampling_params=server_defaults,
    )

    # Assert
    assert params.repetition_penalty == 1.0
    assert params.presence_penalty == 0.0
    assert params.min_p == 0.0
    assert params.frequency_penalty == gconfig.frequency_penalty
    assert params.temperature == gconfig.temperature
    assert params.top_p == gconfig.top_p


@pytest.mark.vllm
def test_vllm_server_parser_accepts_launch_flags(tmp_path):
    """The argument parser of AReaL's vLLM server accepts the flags AReaL builds
    and turns them into the chosen engine settings."""
    # Arrange
    pytest.importorskip("vllm")
    from vllm.engine.arg_utils import EngineArgs

    # The parser that the server module builds in its __main__ block.
    from areal.engine.vllm_ext.areal_vllm_server import (
        FlexibleArgumentParser,
        make_arg_parser,
    )

    # A local folder as the model: with HF_HUB_OFFLINE=1, EngineArgs replaces a
    # model id by its cached snapshot and fails when there is none.
    cfg = vLLMConfig(model=str(tmp_path))
    cmd = vLLMConfig.build_cmd(cfg, tp_size=1, pp_size=1)
    parser = make_arg_parser(FlexibleArgumentParser())

    # Act
    # cmd is ["python3", "-m", "areal.engine.vllm_ext.areal_vllm_server", ...]
    engine_args = EngineArgs.from_cli_args(parser.parse_args(cmd[3:]))

    # Assert
    assert engine_args.generation_config == "vllm"
