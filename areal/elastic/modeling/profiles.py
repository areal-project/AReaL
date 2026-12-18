# SPDX-License-Identifier: Apache-2.0

"""Load or construct Actor and Rollout performance/memory profiles."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

from areal.elastic.layout import ExecutionConfig, ParallelLayout

from .architecture import model_shape
from .contracts import (
    ActorConfig,
    Hardware,
    InferenceRates,
    RolloutConfig,
    positive,
)
from .cost.actor import Efficiency, ExpertActorModel, actor_config
from .cost.cutover import CutoverCosts
from .cost.rollout import ExpertRolloutModel, rollout_config


@dataclass(frozen=True)
class LoadedProfiles:
    actor_model: ExpertActorModel
    actor_template: ActorConfig
    rollout_model: ExpertRolloutModel
    rollout_template: RolloutConfig
    publication_GBps: float
    cutover: CutoverCosts = CutoverCosts()


def build_loaded_profiles(spec: dict) -> LoadedProfiles:
    """Build ``LoadedProfiles`` directly from an in-memory cluster/model/runtime spec."""
    hw = Hardware(**spec["cluster"]["hardware"])
    shape = model_shape(spec["model"])
    rt = spec["runtime"]
    actor_model = ExpertActorModel(
        model=shape,
        hardware=hw,
        runtime_revision="megatron-default",
        efficiency=Efficiency(
            dense=0.45, attention=0.3, hbm=0.65, network=1.0, kernel_launch_us=5.0
        ),
    )
    actor_template = ActorConfig(
        backend="megatron",
        parallel=ParallelLayout(),
        max_tokens_per_mb=rt["actor_max_tokens_per_mb"],
        n_mbs=1,
        gradient_checkpointing=True,
        distributed_optimizer=True,
        entropy_requires_grad=True,
        enable_chunked_logits=rt.get("enable_chunked_logits", False),
        lm_head_loss_chunk_size=rt.get("lm_head_loss_chunk_size", 0),
    )
    rollout_model = ExpertRolloutModel(
        model=shape,
        hardware=hw,
        rates=InferenceRates(
            dense=0.45, attention=0.3, hbm=0.65, network=1.0, launch_seconds=5e-6
        ),
        runtime_revision="sglang-default",
    )
    rollout_template = RolloutConfig(
        replicas=1,
        tp=1,
        max_batch_sequences=rt["max_batch_sequences"],
        max_batch_tokens=rt["max_batch_tokens"],
        prefill_chunk_tokens=rt["prefill_chunk_tokens"],
        kv_capacity_tokens=1,
        mem_fraction_static=rt["mem_fraction_static"],
    )
    return LoadedProfiles(
        actor_model=actor_model,
        actor_template=actor_template,
        rollout_model=rollout_model,
        rollout_template=rollout_template,
        publication_GBps=spec["cluster"]["publication_gbps"],
        cutover=CutoverCosts.from_settings(spec),
    )


def single_replica_rollout_config(
    profiles: LoadedProfiles, tp: int, pp: int = 1
) -> RolloutConfig:
    exec_cfg = ExecutionConfig(
        actor_backend="megatron:d1t1p1c1",
        rollout_backend=f"sglang:d1t{tp}p{pp}",
        sglang_max_running_requests=profiles.rollout_template.max_batch_sequences,
        sglang_max_prefill_tokens=profiles.rollout_template.max_batch_tokens,
        sglang_mem_fraction_static=profiles.rollout_template.mem_fraction_static,
    )
    return rollout_config(profiles.rollout_template, profiles.rollout_model, exec_cfg)


def actor_config_and_gpus(
    profiles: LoadedProfiles, actor_backend: str
) -> tuple[ActorConfig, int]:
    exec_cfg = ExecutionConfig(
        actor_backend=actor_backend,
        rollout_backend="sglang:d1t1p1",
        actor_max_tokens_per_mb=profiles.actor_template.max_tokens_per_mb,
        actor_n_mbs=1,
    )
    return actor_config(profiles.actor_template, exec_cfg), exec_cfg.actor_gpus


@dataclass(frozen=True)
class Catalog:
    root: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root).resolve())

    def profile(self, kind: str, name: str) -> dict:
        path = (self.root / f"profiles/{kind}/{name}.json").resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Profile path must remain inside catalog root")
        return json.loads(path.read_text(encoding="utf-8"))


def load_profiles(
    *,
    hardware: str,
    topology: str,
    model: str,
    actor: str,
    rollout: str,
    bandwidth_GBps: float,
    inter_node_GBps: float | None = None,
    catalog: Catalog,
    actor_runtime: ActorConfig | None = None,
) -> LoadedProfiles:
    positive("bandwidth_GBps", bandwidth_GBps)
    profs = {
        role: catalog.profile(kind, name)["values"]
        for role, kind, name in (
            ("hardware", "hardware", hardware),
            ("topology", "topology", topology),
            ("model", "models", model),
            ("actor", "execution/actor", actor),
            ("rollout", "execution/rollout", rollout),
        )
    }
    hw = Hardware(**profs["hardware"], **profs["topology"]["hardware"])
    if inter_node_GBps is not None:
        hw = replace(hw, inter_node_gbps=inter_node_GBps)
    shape = model_shape(profs["model"])
    a_prof, r_prof = profs["actor"], profs["rollout"]
    eff_dict = {
        k: v
        for k, v in a_prof["efficiency"].items()
        if k in {"dense", "attention", "hbm", "network", "kernel_launch_us"}
    }
    actor_model = ExpertActorModel(
        shape, hw, a_prof["runtime_revision"], Efficiency(**eff_dict)
    )
    rollout_model = ExpertRolloutModel(
        shape, hw, InferenceRates(**r_prof["rates"]), r_prof["runtime_revision"]
    )
    a_cfg_fields = {
        k: v
        for k, v in a_prof["config"].items()
        if k in ActorConfig.__dataclass_fields__
    }
    actor_template = actor_runtime or ActorConfig(
        **{**a_cfg_fields, "parallel": ParallelLayout()}
    )
    r_cfg_fields = {
        k: v
        for k, v in r_prof["config"].items()
        if k in RolloutConfig.__dataclass_fields__
    }
    rollout_template = RolloutConfig(
        **{
            **r_cfg_fields,
            "mem_fraction_static": r_cfg_fields.get("mem_fraction_static", 0.9),
        },
        tp=1,
        replicas=1,
        kv_capacity_tokens=1,
    )
    return LoadedProfiles(
        actor_model, actor_template, rollout_model, rollout_template, bandwidth_GBps
    )


def load_evaluator_settings(path: Path, catalog: Catalog, *, actor_runtime=None):
    path = Path(path)
    settings = json.loads(path.read_text(encoding="utf-8"))
    if "cluster" in settings and "model" in settings and "runtime" in settings:
        return settings, build_loaded_profiles(settings)
    models = load_profiles(
        **settings["profiles"],
        bandwidth_GBps=settings["publication_GBps"],
        catalog=catalog,
        actor_runtime=actor_runtime,
    )
    return settings, replace(models, cutover=CutoverCosts.from_settings(settings))
