# SPDX-License-Identifier: Apache-2.0

"""Evaluate one layout using the fixed joint Actor and Rollout model."""

from dataclasses import asdict, dataclass, is_dataclass, replace
from functools import partial
from math import inf, isfinite
from pathlib import Path

from areal.elastic.modeling.actor import actor_config
from areal.elastic.modeling.contracts import ActorConfig, Layout
from areal.elastic.modeling.joint import (
    Backlog,
    FirstTokenRecovery,
    InflightCall,
    simulate,
)
from areal.elastic.modeling.profiles import (
    Catalog,
    LoadedProfiles,
    load_evaluator_settings,
)
from areal.elastic.modeling.reconfiguration import (
    Cutover,
    ReconfigurationModel,
    build_reconfiguration_model,
)
from areal.elastic.modeling.rollout import rollout_config
from areal.elastic.modeling.workload import (
    ExecutionConfig,
    Forecast,
    OnlineObservation,
    ServingSLO,
    WorkloadPattern,
)

CATCH_UP_SECONDS = 180.0
CAPACITY_BATCHES = 10
CAPACITY_MIN_SLO = 0.8


@dataclass(frozen=True)
class Prediction:
    layout: Layout
    first_call_passed: int
    first_call_offered: int
    completed_episodes: int
    unfinished_episodes: int
    completed_updates: int
    cutover_seconds: float
    gpu_seconds: float
    caught_up_seconds: float | None = None
    initial_waiting: int = 0
    final_waiting: int | None = None
    capacity_passed: int | None = None
    capacity_offered: int = 0

    @property
    def capacity_slo(self) -> float | None:
        if self.capacity_passed is not None and self.capacity_offered:
            return self.capacity_passed / self.capacity_offered
        return None

    @property
    def feasible(self) -> bool:
        return (
            self.final_waiting == 0
            and self.capacity_slo is not None
            and self.capacity_slo >= CAPACITY_MIN_SLO
        )

    @property
    def offered_slo(self) -> float | None:
        """Each episode with a first call to evaluate contributes once."""
        if self.first_call_offered:
            return self.first_call_passed / self.first_call_offered
        return None


def candidate_feedback(layout, prediction=None, error=None):
    """One ordered search entry. A failed evaluation has no measured queue."""
    # Archived policies may report only the recovery-window prediction.
    capacity_offered = getattr(prediction, "capacity_offered", None)
    return dict(
        layout=f"{layout.actor.backend}+{layout.rollout.backend}",
        actor_gpus=layout.actor.gpus,
        rollout_gpus=layout.rollout.gpus,
        actor_options=dict(layout.actor.options),
        rollout_options=dict(layout.rollout.options),
        measured=prediction is not None,
        slo=prediction.offered_slo if prediction else None,
        capacity_slo=prediction.capacity_slo if capacity_offered else None,
        capacity_passed=prediction.capacity_passed if capacity_offered else None,
        capacity_offered=capacity_offered,
        feasible=prediction.feasible if capacity_offered else None,
        completed=prediction.completed_episodes if prediction else None,
        gpu_seconds=prediction.gpu_seconds if prediction else None,
        cutover_seconds=prediction.cutover_seconds if prediction else None,
        initial_waiting=prediction.initial_waiting if prediction else None,
        caught_up_seconds=prediction.caught_up_seconds if prediction else None,
        final_waiting=prediction.final_waiting if prediction else None,
        error=error,
    )


def search_feedback(evaluations):
    """Serialize the optimizer's own measurements without running the evaluator again."""
    return [
        candidate_feedback(row.layout, row.prediction, row.error) for row in evaluations
    ]


def decision_candidates(decision):
    """Prefer native search measurements. Capacity-only policies record placements."""
    evaluations = getattr(decision, "evaluations", None)
    if evaluations is not None:
        return search_feedback(evaluations)
    attempts = getattr(decision, "candidates", ())
    return [candidate_feedback(layout, error=error) for layout, error in attempts]


@dataclass(frozen=True)
class JointEvaluator:
    models: LoadedProfiles
    template: ExecutionConfig
    slo: ServingSLO
    batch_size: int
    concurrency: int
    staleness: int
    reconfiguration: ReconfigurationModel
    memory_reserve_fraction: float = 0.0
    capacity_workload: Forecast | None = None

    def for_search(self, start: float, forecast: Forecast) -> "JointEvaluator":
        """Repeat the observed arrival sequence at its original pace for all trials."""
        period = forecast.input_closes_at - start
        arrivals = sorted(forecast.episodes, key=lambda episode: episode.available_at)
        if not isfinite(period) or period <= 0 or not arrivals:
            raise ValueError("Capacity evaluation requires a nonempty workload window")
        cohort = []
        for index in range(self.batch_size * CAPACITY_BATCHES):
            cycle, position = divmod(index, len(arrivals))
            episode = arrivals[position]
            cohort.append(
                replace(
                    episode,
                    episode_id=f"capacity-{index}",
                    available_at=(episode.available_at - start) + cycle * period,
                )
            )
        # The event loop drains the finite cohort, including the final publication.
        return replace(self, capacity_workload=Forecast(tuple(cohort), inf))

    def evaluate(
        self,
        current: Layout,
        target: Layout,
        observation: OnlineObservation,
        forecast: Forecast,
        *,
        backlog: Backlog | None = None,
    ) -> Prediction:
        """Predict holding or switching from a published-update boundary.

        The SLO cohort includes future offers and backlog whose first call has
        yet to finish at the boundary. First calls unfinished at the end of
        the forecast count as misses, matching the end-of-trace replay metric.
        Completed episodes count terminal turns finished within the window.
        """
        if (
            observation.busy
            or observation.provider_version != observation.training_version
        ):
            raise ValueError("Expected an idle Actor at a published-update boundary")
        start, end = observation.now, forecast.input_closes_at
        if not all(map(isfinite, (start, end))) or end <= start:
            raise ValueError("Forecast must end after the observation")
        if any(
            not start <= episode.available_at < end for episode in forecast.episodes
        ):
            raise ValueError("Forecast offers must be within the forecast window")
        if end > start + CATCH_UP_SECONDS:
            end = start + CATCH_UP_SECONDS
            forecast = Forecast(
                tuple(e for e in forecast.episodes if e.available_at < end), end
            )
        episode_ids = {episode.episode_id for episode in forecast.episodes}
        if len(episode_ids) != len(forecast.episodes) or (
            backlog is not None and episode_ids.intersection(backlog.shapes)
        ):
            raise ValueError("Forecast and backlog must contain distinct episode IDs")

        execution = replace(
            self.template,
            actor_backend=target.actor.backend,
            rollout_backend=target.rollout.backend,
            **dict(target.actor.options),
            **dict(target.rollout.options),
        )
        if (execution.actor_gpus, execution.rollout_gpus) != (
            target.actor.gpus,
            target.rollout.gpus,
        ):
            raise ValueError("Backend dimensions disagree with the target GPU counts")
        rollout = rollout_config(
            self.models.rollout_template, self.models.rollout_model, execution
        )
        actor = actor_config(self.models.actor_template, execution)
        if self.batch_size % actor.parallel.dp:
            raise ValueError("PPO batch size must be divisible by Actor DP")
        publication = self.models.publication_duration(execution)
        cut = Cutover(0.0, 0.0)
        if current != target:
            cut = self.reconfiguration.predict(
                current,
                target,
                self.models.publication_duration(execution, cutover=True),
            )
        if cut.seconds > end - start:
            raise ValueError("Cutover extends beyond the forecast")
        recovery = FirstTokenRecovery()
        run = partial(
            simulate,
            actor=actor,
            rollout_config=rollout,
            publication=publication,
            batch_size=self.batch_size,
            concurrency=min(
                self.concurrency,
                execution.rollout_max_concurrent_rollouts or self.concurrency,
            ),
            actor_model=self.models.actor_model,
            rollout_model=self.models.rollout_model,
            slo=self.slo,
            staleness=self.staleness,
            reserve=self.memory_reserve_fraction,
        )
        passed, offered, completed, updates, unfinished = run(
            observation, forecast, backlog, cut=cut, recovery=recovery
        )
        capacity_passed, capacity_offered = None, 0
        if self.capacity_workload is not None:
            capacity_passed, capacity_offered, done, batches, pending = run(
                OnlineObservation(0, (), 0, 0, False, False),
                self.capacity_workload,
                None,
                cut=Cutover(0, 0),
            )
            if (
                pending
                or done != self.batch_size * CAPACITY_BATCHES
                or batches != CAPACITY_BATCHES
            ):
                raise ValueError(
                    "Capacity replay could not complete all ten Actor batches"
                )
        return Prediction(
            capacity_passed=capacity_passed,
            capacity_offered=capacity_offered,
            layout=target,
            first_call_passed=passed,
            first_call_offered=offered,
            completed_episodes=completed,
            unfinished_episodes=unfinished,
            completed_updates=updates,
            cutover_seconds=cut.seconds,
            caught_up_seconds=recovery.caught_up_seconds,
            initial_waiting=recovery.initial_waiting,
            final_waiting=recovery.final_waiting,
            gpu_seconds=cut.gpu_seconds + (end - start - cut.seconds) * target.gpus,
        )


def recovery_inputs(view, batch_ids, progress, deadline):
    """Forecast from the last Actor batch and reconstruct observable pending work."""
    episodes = {e.episode_id: e for e in view.episodes}
    batch = tuple(episodes.get(key) for key in batch_ids)
    if not batch or any(e is None or not e.completed_turns for e in batch):
        return None
    period = min(60.0, view.now)
    if period <= 0:
        return None
    offsets = tuple(
        sorted(
            ((e.available_at - view.now) % period, e.family)
            for e in view.episodes
            if view.now - period < e.available_at <= view.now
        )
    )
    forecast = WorkloadPattern(period, offsets, batch).forecast(view.now, deadline)
    if forecast is None:
        return None

    return forecast, observed_backlog(view, batch, progress)


def observed_backlog(view, batch, progress):
    """Reconstruct unfinished work from causal progress and the observed templates."""
    shapes, queued, running, ready, tools = {}, [], [], [], []
    for e in view.episodes:
        key = e.episode_id
        admitted, calls, waiting_for_training = progress(key)
        if e.completed_at is not None:
            if waiting_for_training and e.completed_turns:
                shapes[key] = e.completed_turns
                ready.append(key)
            continue
        # Future turns cannot be observed online. Use a completed batch
        # trajectory for the unobserved suffix, as for incoming work.
        shape = batch[len(shapes) % len(batch)].completed_turns
        shapes[key] = shape
        if admitted is None or admitted > view.now:
            queued.append((key, e.available_at))
            continue
        if not calls:
            running.append(InflightCall(key, 0, e.available_at))
            continue
        # A completed first call has already left the first-token queue.
        i = len(calls)
        if i >= len(shape):
            ready.append(key)
            continue
        next_at = calls[-1] + (shape[i - 1].tool_seconds or 0)
        if next_at > view.now:
            tools.append((key, i, next_at))
        else:
            running.append(InflightCall(key, i, next_at))
    return Backlog(shapes, tuple(queued), tuple(running), tuple(tools), tuple(ready))


def runtime_evaluator(config, current, place, warm_nodes):
    """Construct a joint evaluator for the current binding and calibrated profiles."""
    actor_runtime = (
        ActorConfig.from_areal(asdict(config.actor))
        if is_dataclass(config.actor)
        else None
    )
    settings, models = load_evaluator_settings(
        Path(config.elastic.settings),
        Catalog(Path(config.elastic.catalog)),
        actor_runtime=actor_runtime,
    )
    if actor_runtime is None:
        models = replace(
            models,
            actor_template=replace(models.actor_template, gradient_checkpointing=True),
        )
    window = settings["window"]
    return JointEvaluator(
        models,
        ExecutionConfig.from_runtime(config, current),
        ServingSLO(
            window["ttft_seconds"], window["tpot_seconds"], window["pressure_fraction"]
        ),
        config.train_dataset.batch_size,
        config.rollout.max_concurrent_rollouts or config.rollout.consumer_batch_size,
        config.rollout.max_head_offpolicyness,
        build_reconfiguration_model(settings, models, place, *warm_nodes),
    )


def proposal_predictor(config, inputs, view, current, place, warm_nodes):
    """Evaluate selected live or replay proposals on one immutable forecast."""
    if inputs is None:
        return lambda target: {"error": "missing batch templates or observed arrivals"}
    evaluator = runtime_evaluator(config, current, place, warm_nodes)
    forecast, backlog = inputs

    def predict(target):
        template = replace(evaluator.template, rollout_backend=target.rollout.backend)
        slots = max(1, evaluator.concurrency // template.rollout_replicas)
        if template.sglang_max_running_requests:
            slots = min(slots, template.sglang_max_running_requests)
        try:
            prediction = replace(
                evaluator, template=replace(template, sglang_max_running_requests=slots)
            ).evaluate(current, target, view, forecast, backlog=backlog)
        except ValueError as exc:
            return {"error": str(exc)}
        return dict(
            caught_up_seconds=prediction.caught_up_seconds,
            final_waiting=prediction.final_waiting,
            cutover_seconds=prediction.cutover_seconds,
        )

    return predict
