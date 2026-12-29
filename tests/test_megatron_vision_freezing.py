# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from omegaconf import OmegaConf

from areal.api.cli_args import MegatronEngineConfig, TrainEngineConfig


@pytest.mark.parametrize("bridge_type", ["mbridge", "megatron-bridge"])
def test_vision_freezing_cli_overrides_survive_structured_config(bridge_type):
    config = OmegaConf.structured(
        TrainEngineConfig(
            backend="megatron:d1",
            experiment_name="vision-freezing",
            trial_name="test",
        )
    )

    parsed = OmegaConf.to_object(
        OmegaConf.merge(
            config,
            OmegaConf.from_dotlist(
                [
                    f"megatron.bridge_type={bridge_type}",
                    "megatron.freeze_vision_model=true",
                    "megatron.freeze_vision_projection=true",
                ]
            ),
        )
    )

    assert parsed.megatron.freeze_vision_model is True
    assert parsed.megatron.freeze_vision_projection is True


@pytest.mark.parametrize("option", ["freeze_vision_model", "freeze_vision_projection"])
def test_vision_freezing_unsupported_bridge_raises(option):
    with pytest.raises(ValueError, match="require bridge_type='megatron-bridge'"):
        MegatronEngineConfig(bridge_type="mcore-bridge", **{option: True})


@pytest.mark.parametrize("recompute", [None, "full"])
@pytest.mark.parametrize(
    "encoder,projection", [(False, False), (True, False), (False, True), (True, True)]
)
def test_ling_vision_freezing(monkeypatch, encoder, projection, recompute):
    from types import SimpleNamespace

    pytest.importorskip("megatron.core")
    from areal.models.mcore import ling_vl_bridge as ling

    class TinyVision(torch.nn.Linear):
        dtype = torch.float32
        config = SimpleNamespace(_attn_implementation="sdpa")

        def forward(self, pixels, grid_thw):
            return super().forward(pixels)

    def init_gpt(model):
        torch.nn.Module.__init__(model)
        model.pre_process = True
        model.config = SimpleNamespace(recompute_granularity=recompute)
        model.decoder = SimpleNamespace(layers=[])
        model.language_model = torch.nn.Linear(2, 1)

    monkeypatch.setattr(ling.GPTModel, "__init__", init_gpt)
    monkeypatch.setattr(
        ling,
        "load_vision_class",
        lambda _: SimpleNamespace(_from_config=lambda _: TinyVision(2, 2)),
    )
    config = SimpleNamespace(
        name_or_path="ling",
        text_config=SimpleNamespace(hidden_size=2),
        vision_config=SimpleNamespace(out_hidden_size=2),
    )
    flags = {}
    if encoder:
        flags["freeze_vision_model"] = True
    if projection:
        flags["freeze_vision_projection"] = True
    model = ling.LingVLGPTModel(vl_config=config, **flags)
    for param in model.parameters():
        torch.nn.init.constant_(param, 0.25)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad], lr=0.1
    )
    features = model._vision_features(
        torch.ones(3, 2), torch.tensor([[1, 1, 1], [1, 1, 2]])
    )
    model.language_model(features).sum().backward()
    optimizer.step()
    for name, param in model.named_parameters():
        frozen = (name.startswith("visual.") and encoder) or (
            name.startswith("linear_proj.") and projection
        )
        assert param.requires_grad is not frozen
        assert (param.grad is None) == frozen
        assert torch.equal(param, before[name]) == frozen


@pytest.mark.parametrize("freeze_encoder", [False, True])
@pytest.mark.parametrize("freeze_projection", [False, True])
def test_qwen35_native_freeze_keeps_frozen_weights_out_of_optimizer(
    freeze_encoder, freeze_projection
):
    # Exercise the installed provider's actual freeze contract without creating
    # a distributed VLM. In particular, encoder-only freezing re-enables mergers.
    module = pytest.importorskip(
        "megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model"
    )
    model = torch.nn.Module()
    model.language_model = torch.nn.Linear(2, 2)
    model.vision_model = torch.nn.Module()
    model.vision_model.encoder = torch.nn.Linear(2, 2)
    model.vision_model.merger = torch.nn.Linear(2, 2)
    model.vision_model.decoder = torch.nn.Module()
    model.vision_model.decoder.deepstack_merger_list = torch.nn.ModuleList(
        [torch.nn.Linear(2, 2)]
    )
    for parameter in model.parameters():
        torch.nn.init.constant_(parameter, 0.25)

    module.Qwen3VLModel.freeze(
        model,
        freeze_language_model=False,
        freeze_vision_model=freeze_encoder,
        freeze_vision_projection=freeze_projection,
    )
    before = {
        name: parameter.detach().clone() for name, parameter in model.named_parameters()
    }
    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=0.1,
    )
    hidden = model.vision_model.encoder(torch.ones(1, 2))
    visual = model.vision_model.merger(hidden)
    visual = visual + model.vision_model.decoder.deepstack_merger_list[0](hidden)
    model.language_model(visual).square().mean().backward()
    optimizer.step()

    for name, parameter in model.named_parameters():
        expected_frozen = (
            freeze_encoder
            if name.startswith("vision_model.encoder.")
            else freeze_projection
            if name.startswith("vision_model.")
            else False
        )
        assert parameter.requires_grad is not expected_frozen
        if expected_frozen:
            assert parameter.grad is None
            assert all(
                parameter is not candidate
                for group in optimizer.param_groups
                for candidate in group["params"]
            )
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
        else:
            assert parameter.grad is not None
            assert not torch.equal(parameter, before[name])


def test_ling_decoder_stage_skips_remote_code(monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("megatron.core")
    from areal.models.mcore import ling_vl_bridge as ling

    def init(model):
        torch.nn.Module.__init__(model)
        model.pre_process = False
        model.decoder = SimpleNamespace(layers=[])

    monkeypatch.setattr(ling.GPTModel, "__init__", init)
    monkeypatch.setattr(
        ling, "load_vision_class", lambda _: pytest.fail("loaded vision tower")
    )
    model = ling.LingVLGPTModel(vl_config=SimpleNamespace(text_config=None))
    assert not hasattr(model, "visual")


def test_ling_clipping_only_applies_to_present_grouped_experts(monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("megatron.core")
    from areal.models.mcore import ling_vl_bridge as ling

    expert = SimpleNamespace(config=SimpleNamespace())
    dense = SimpleNamespace(layer_number=1, mlp=SimpleNamespace())
    moe = SimpleNamespace(
        layer_number=2, mlp=SimpleNamespace(experts=expert, shared_experts=None)
    )

    def init(model):
        torch.nn.Module.__init__(model)
        model.pre_process = False
        model.config = SimpleNamespace(moe_grouped_gemm=grouped)
        model.decoder = SimpleNamespace(layers=[dense, moe])

    monkeypatch.setattr(ling.GPTModel, "__init__", init)
    grouped = False
    cfg = SimpleNamespace(text_config=SimpleNamespace())
    ling.LingVLGPTModel(vl_config=cfg)
    cfg.text_config.expert_swiglu_limit_list = [10, 5]
    cfg.text_config.share_expert_swiglu_limit_list = [10, 5]
    with pytest.raises(ValueError, match="grouped GEMM"):
        ling.LingVLGPTModel(vl_config=cfg)
    grouped = True
    ling.LingVLGPTModel(vl_config=cfg)
    assert expert.activation_func.limit == 5
