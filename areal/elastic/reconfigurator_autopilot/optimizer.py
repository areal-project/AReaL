# SPDX-License-Identifier: Apache-2.0

"""Probe GPU counts and role splits for a low-cost layout that catches up."""

from collections import Counter, deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import product

from areal.elastic.modeling.contracts import Layout, RoleLayout
from areal.elastic.modeling.joint import Backlog
from areal.elastic.modeling.search_space import SearchSpace, coordinates
from areal.elastic.modeling.workload import Forecast, OnlineObservation

from .evaluator import JointEvaluator, Prediction


@dataclass(frozen=True)
class Evaluation:
    layout: Layout
    prediction: Prediction | None = None
    error: str | None = None


class Optimizer:
    """Bracket a feasible GPU count, then test other role splits near the boundary."""

    max_evaluations = 16

    def __init__(
        self,
        evaluator: JointEvaluator,
        gpu_capacity: int,
        place: Callable[[Layout], object],
        *,
        search_budget: int | None = None,
    ):
        if search_budget is not None:
            if search_budget < 1:
                raise ValueError("Search budget must include at least the incumbent")
            self.max_evaluations = search_budget
        self.last_outcome = "not_searched"
        self.evaluator = evaluator
        self.gpu_capacity = gpu_capacity
        self.place = place
        self.actors, self.rollouts = SearchSpace.full_roles(gpu_capacity, evaluator)
        self.last_evaluations: tuple[Evaluation, ...] = ()

    @staticmethod
    def _group(
        roles: tuple[RoleLayout, ...], current: RoleLayout
    ) -> dict[int, list[RoleLayout]]:
        def order(role: RoleLayout):
            changed = tuple(
                a != b
                for a, b in zip(coordinates(role), coordinates(current), strict=True)
            )
            # Prefer changing Actor DP or Rollout replicas while preserving TP/PP/CP.
            return (
                sum(changed[1:]),
                changed[0],
                role.options != current.options,
                role.key,
            )

        groups: dict[int, list[RoleLayout]] = {}
        for role in sorted(roles, key=order):
            groups.setdefault(role.gpus, []).append(role)
        return groups

    def _by_count(self, current: Layout) -> dict[int, Iterator[Layout]]:
        actors = self._group(self.actors, current.actor)
        rollouts = self._group(self.rollouts, current.rollout)

        def layouts(total: int, splits: list[int]) -> Iterator[Layout]:
            # Start near the deployed ratio. At equal distance give Rollout
            # the extra GPU. For the deployed count, retry a different split first.
            splits.sort(
                key=lambda a: (
                    total == current.gpus and a == current.actor.gpus,
                    abs(a * current.gpus - total * current.actor.gpus),
                    a,
                )
            )
            streams = deque(product(actors[a], rollouts[total - a]) for a in splits)
            while streams:
                stream = streams.popleft()
                for actor, rollout in stream:
                    layout = Layout(actor, rollout)
                    if layout == current:
                        continue
                    try:
                        self.place(layout)
                    except ValueError:
                        continue
                    streams.append(stream)
                    yield layout
                    break

        result = {}
        for total in range(2, self.gpu_capacity + 1):
            splits = [a for a in actors if total - a in rollouts]
            if splits:
                result[total] = layouts(total, splits)
        return result

    def candidates(self, current: Layout) -> Iterator[Layout]:
        for stream in self._by_count(current).values():
            yield from stream

    @staticmethod
    def _next_count(counts, probes, best):
        smallest = min(counts)
        if not probes[smallest]:
            return smallest
        lower = max(n for n in probes if n < best.gpus)
        interior = [n for n in counts if lower < n < best.gpus]
        if interior:
            midpoint = (lower + best.gpus) // 2
            # Even totals commonly preserve the deployed parallel dimensions.
            if best.gpus - lower > 3:
                midpoint -= midpoint % 2
            return min(interior, key=lambda n: (abs(n - midpoint), n))

        # Retry failed counts with different splits, nearest the best first.
        tried = [n for n in counts if probes[n] == 1]
        if tried:
            return max(tried)
        return min(counts, key=lambda n: (probes[n], -n))

    def choose(
        self,
        current: Layout,
        observation: OnlineObservation,
        forecast: Forecast,
        *,
        backlog: Backlog | None = None,
    ) -> Layout:
        evaluations = []

        if not forecast.episodes:
            self.last_evaluations = ()
            self.last_outcome = "no_workload"
            return current
        evaluator = self.evaluator.for_search(observation.now, forecast)

        def feasible(layout: Layout) -> bool:
            try:
                prediction = evaluator.evaluate(
                    current, layout, observation, forecast, backlog=backlog
                )
            except ValueError as error:
                evaluations.append(Evaluation(layout, error=str(error)))
                return False
            evaluations.append(Evaluation(layout, prediction))
            return prediction.feasible

        best = current if feasible(current) else None
        streams = self._by_count(current)
        probes = Counter({current.gpus: 1})
        while True:
            if best is None:
                # Search only full-pool layouts until one passes both checks.
                total = self.gpu_capacity
                if total not in streams:
                    self.last_outcome = "no_feasible_full_pool_layout"
                    break
            else:
                counts = [n for n in streams if n < best.gpus]
                if not counts:
                    self.last_outcome = "feasible"
                    break
                total = self._next_count(counts, probes, best)
            if len(evaluations) >= self.max_evaluations:
                self.last_outcome = "budget_exhausted"
                break
            layout = next(streams[total], None)
            if layout is None:
                del streams[total]
                continue
            probes[total] += 1
            if feasible(layout):
                best = layout
        self.last_evaluations = tuple(evaluations)
        if best is not None:
            return best

        # Every measured candidate saw exactly the same ten-batch cohort.
        measured = (
            row.prediction
            for row in evaluations
            if row.prediction is not None
            and row.prediction.capacity_passed is not None
            and row.prediction.final_waiting is not None
        )
        fallback = min(
            measured,
            key=lambda p: (
                -p.capacity_passed,
                p.final_waiting,
                p.layout.gpus,
                p.layout != current,
            ),
            default=None,
        )
        return fallback.layout if fallback is not None else current
