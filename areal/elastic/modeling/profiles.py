# SPDX-License-Identifier: Apache-2.0

"""Load or construct Actor and Rollout performance/memory profiles."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

from .actor import Efficiency, ExpertActorModel, actor_config
from .contracts import (
    ActorConfig,
    Hardware,
    InferenceRates,
    ModelShape,
    ParallelLayout,
    RolloutConfig,
    positive,
)
from .rollout import ExpertRolloutModel, offered_fraction, rollout_config
from .sglang_sim import SGLANG_SCHEDULER
from .workload import EpisodeSample, ExecutionConfig, Forecast, ServingSLO, Turn


@dataclass(frozen=True)
class LoadedProfiles:
    actor_model: ExpertActorModel
    actor_template: ActorConfig
    rollout_model: ExpertRolloutModel
    rollout_template: RolloutConfig
    publication_GBps: float


def build_loaded_profiles(spec: dict) -> LoadedProfiles:
    """Build ``LoadedProfiles`` directly from an in-memory cluster/model/runtime spec."""
    hw = Hardware(**spec["cluster"]["hardware"])
    shape = ModelShape(**spec["model"]["shape"])
    rt = spec["runtime"]
    actor_model = ExpertActorModel(
        model=shape,
        hardware=hw,
        runtime_revision="megatron-b300",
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
    )
    rollout_model = ExpertRolloutModel(
        model=shape,
        hardware=hw,
        rates=InferenceRates(
            dense=0.45, attention=0.3, hbm=0.65, network=1.0, launch_seconds=5e-6
        ),
        runtime_revision="sglang-b300",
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


class ModelAdvisor:
    """Read-only capacity queries over ``LoadedProfiles``."""

    def rollout_slo_fraction(
        self,
        profiles: LoadedProfiles,
        reps: int,
        tp: int,
        plen: int,
        rlen: int,
        rate: float,
        ttft_slo: float,
        tpot_slo: float,
        pp: int = 1,
        batch_size: int = 16,
    ) -> float:
        rc0 = single_replica_rollout_config(profiles, tp, pp)
        rcfg = replace(rc0, replicas=reps)
        if rcfg.kv_capacity_tokens < plen + rlen:
            return 0.0
        slo = ServingSLO(ttft_slo, tpot_slo, 0.9)
        n_samples = max(16, 3 * batch_size)
        eff_rate = max(0.05, rate)
        samples = tuple(
            EpisodeSample(f"p-{i}", "f", i / eff_rate, (Turn(plen, rlen),))
            for i in range(n_samples)
        )
        return float(
            offered_fraction(
                Forecast(samples, n_samples / eff_rate + 120.0),
                rcfg,
                profiles.rollout_model,
                SGLANG_SCHEDULER,
                slo,
                64 * reps,
            )
        )

    def rollout_rate_ok(
        self,
        profiles: LoadedProfiles,
        reps: int,
        tp: int,
        plen: int,
        rlen: int,
        rate: float,
        ttft_slo: float,
        tpot_slo: float,
        pp: int = 1,
        batch_size: int = 16,
    ) -> bool:
        return (
            self.rollout_slo_fraction(
                profiles,
                reps,
                tp,
                plen,
                rlen,
                rate,
                ttft_slo,
                tpot_slo,
                pp=pp,
                batch_size=batch_size,
            )
            >= 0.92
        )

    def actor_capacity(
        self,
        profiles: LoadedProfiles,
        actor_backend: str,
        batch_size: int,
        plen: int,
        rlen: int,
    ) -> tuple[float, int]:
        cfg, gpus = actor_config_and_gpus(profiles, actor_backend)
        batch = tuple((Turn(plen, rlen),) for _ in range(batch_size))
        est = profiles.actor_model.estimate_batch(cfg, batch)
        cap = (
            0.0
            if est.infeasible or not est.duration or est.duration <= 0
            else batch_size / (est.duration + 1.0)
        )
        return cap, gpus

    def actor_rate_ok(
        self,
        profiles: LoadedProfiles,
        actor_backend: str,
        batch_size: int,
        plen: int,
        rlen: int,
        rate: float,
    ) -> tuple[bool, int]:
        cap, gpus = self.actor_capacity(profiles, actor_backend, batch_size, plen, rlen)
        return cap >= rate * 1.05, gpus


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
    shape = ModelShape(**profs["model"]["shape"])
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
    return settings, models
