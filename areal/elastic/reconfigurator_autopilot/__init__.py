# SPDX-License-Identifier: Apache-2.0

"""Public v0 policy used by online PPO and simulation."""

from dataclasses import dataclass

from areal.elastic.modeling.contracts import Layout

from .evaluator import CATCH_UP_SECONDS, observed_backlog, runtime_evaluator
from .optimizer import Evaluation, Optimizer
from .trigger import StableWorkloadTrigger, WorkloadChange


@dataclass(frozen=True)
class Decision:
    source: Layout
    target: Layout
    reason: str
    change: WorkloadChange
    evaluations: tuple[Evaluation, ...]


class Reconfigurator:
    requires_workload = True

    def __init__(self, runtime, batch_size, device_count, place):
        self.trigger = StableWorkloadTrigger()
        self.trigger.window_seconds = 20
        evaluator = runtime_evaluator(
            runtime["config"], runtime["layout"], place, runtime["warm_nodes"]
        )
        self.optimizer = Optimizer(evaluator, device_count, place)

    def poll(self, layout, now, arrivals, since_cutover, observation):
        view = observation["workload"]
        if view.busy or view.provider_version != view.training_version:
            return None
        change = self.trigger.observe(view, observation["batch_ids"])
        if change is None:
            return None
        forecast = change.pattern.forecast(view.now, CATCH_UP_SECONDS)
        if forecast is None:
            return None
        backlog = observed_backlog(
            view, change.pattern.templates, observation["progress"]
        )

        def decide():
            target = self.optimizer.choose(layout, view, forecast, backlog=backlog)
            return Decision(
                layout,
                target,
                self.optimizer.last_outcome,
                change,
                self.optimizer.last_evaluations,
            )

        signal = dict(
            reasons=change.reasons,
            rate=change.rate,
            shapes=change.shapes,
            rate_delta=change.rate_delta,
            shape_delta=change.shape_delta,
        )
        return signal, decide
