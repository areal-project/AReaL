# SPDX-License-Identifier: Apache-2.0
"""WeftMoE's ordinary AWEX wire tensors; AWEX itself remains unmodified."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from awex.meta.train_meta_resolver import McoreParamMetaResolver
    from weftmoe._master_weights import MasterWeights

    from areal.engine.megatron_engine import MegatronEngine


def convert_fp8(
    converter: Any, name: str, data: torch.Tensor, scales: torch.Tensor, **kwargs: Any
) -> Iterator[tuple[str, torch.Tensor]]:
    # Reuse the exact gate/up/expert/PP mapping for both weight bytes and block
    # scales. This is bit reinterpretation, never FP8 -> integer conversion.
    yield from converter.convert_param(name, data.view(torch.uint8), **kwargs)
    for target, value in converter.convert_param(name, scales, **kwargs):
        yield target + "_scale_inv", value


def train_primary(engine: MegatronEngine) -> MasterWeights | None:
    adapter = getattr(engine, "_weftmoe_adapter", None)
    return getattr(adapter, "master_weights", None)


def resident_tensors(primary: MasterWeights) -> Iterator[torch.Tensor]:
    """Include both die-local shards and the shared scale grid in IPC ownership."""
    for weights in primary.weights.values():
        for weight in weights:
            if hasattr(weight, "tensors"):
                yield from weight.tensors()
            else:  # Original Hopper adapter
                yield weight.data
                yield weight.scales


def train_parameter(
    primary: MasterWeights | None, parameter: torch.Tensor, *, metadata: bool = False
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if primary is None or id(parameter) not in primary.bindings:
        return None
    if parameter.ndim != 2 or any(dim % 128 for dim in parameter.shape):
        raise ValueError(
            f"WeftMoE FP8 requires a 2D expert weight with dimensions divisible by 128, got {tuple(parameter.shape)}"
        )
    if metadata:
        # Read the actual block grid (SM90: 128, SM103: 32) without
        # assembling die-local FP8 bytes just to determine their shape.
        layer, kind, _, _ = primary.bindings[id(parameter)]
        scales = primary.weights[layer][kind].scales
        return (
            torch.empty(parameter.shape, dtype=torch.uint8, device="meta"),
            torch.empty(scales.shape[-2:], dtype=scales.dtype, device="meta"),
        )
    weight = primary.primary(parameter)
    return weight.data, weight.scales


def train_meta_resolver(
    engine: MegatronEngine, shim: Any, infer_conf: dict[str, Any]
) -> McoreParamMetaResolver:
    from awex.converter.mcore_converter import get_mcore_model_parameters
    from awex.meta.train_meta_resolver import (
        McoreParamMetaResolver,
        _build_pp_stage_layer_id_map,
        _canonicalize_pp_layer_names_in_global_meta,
    )
    from awex.models.registry import get_train_weights_converter

    primary = train_primary(engine)
    assert primary is not None
    # Offload may release both die-local shards and their scale grid.
    primary.resume()

    class Resolver(McoreParamMetaResolver):
        def _collect_model_param_raw_info(
            self, convert_params: bool = False, **kwargs: Any
        ) -> list[dict[str, Any]]:
            if not convert_params:
                return super()._collect_model_param_raw_info(convert_params, **kwargs)
            converter = get_train_weights_converter(
                "mcore",
                self._model_arch_name,
                self.hf_config,
                self._rank_info,
                self._infer_conf,
                tf_config=self._tf_config,
            )
            params = []
            for stage, model in enumerate(self._mcore_model):
                for name, parameter in get_mcore_model_parameters(model).items():
                    fp8 = train_parameter(primary, parameter, metadata=True)
                    values = (
                        converter.convert_param(name, parameter, vp_stage=stage)
                        if fp8 is None
                        else convert_fp8(converter, name, *fp8, vp_stage=stage)
                    )
                    for target, tensor in values:
                        params.append(
                            dict(
                                name=target,
                                numel=tensor.numel(),
                                shape=tuple(tensor.shape),
                                dtype=tensor.dtype,
                                vp_stage=stage,
                            )
                        )
            if (
                getattr(self.hf_config, "tie_word_embeddings", False)
                and self._rank_info.pp_rank == self._rank_info.pp_size - 1
                and not any(p["name"] == "lm_head.weight" for p in params)
            ):
                for p in list(params):
                    if p["name"] == "model.embed_tokens.weight":
                        params.append({**p, "name": "lm_head.weight"})
            local = dict(
                rank_info=self._rank_info,
                params_meta=params,
                model_arch_name=self._model_arch_name,
            )
            gathered = [None] * dist.get_world_size()
            dist.all_gather_object(gathered, local)
            self._pp_stage_layer_id_map = _build_pp_stage_layer_id_map(gathered)
            return _canonicalize_pp_layer_names_in_global_meta(
                gathered, self._pp_stage_layer_id_map
            )

    return Resolver(shim, engine.hf_config, infer_conf)


class WireModel:
    """Reader-only view: tensor names already use AWEX's canonical mapping."""

    def __init__(
        self, model: torch.nn.Module, parameters: Mapping[str, torch.Tensor]
    ) -> None:
        self.model = model
        self.wire_parameters = parameters

    def __getattr__(self, name: str) -> Any:
        return getattr(self.model, name)

    def named_parameters(self) -> Iterable[tuple[str, torch.Tensor]]:
        return self.wire_parameters.items()


class WireConverter:
    def convert_param(
        self, name: str, parameter: torch.Tensor
    ) -> list[tuple[str, torch.Tensor]]:
        return [(name, parameter)]
