# SPDX-License-Identifier: Apache-2.0
"""Run logical rollout members until the group is known to be unusable."""

import asyncio
from collections.abc import Awaitable, Callable

from areal.utils import stats_tracker


async def run_rollout_group(
    run_member: Callable[[int], Awaitable[bool]],
    size: int,
    minimum: int,
) -> set[int]:
    """Drain all members and return indices cancelled by pruning."""
    failure_budget = size - minimum
    pruned: set[int] = set()

    async def run(index: int) -> bool:
        if minimum <= 1:
            # The last failure is the earliest the group can become unusable.
            return await run_member(index)
        with stats_tracker.buffer_sample_scalars() as discard_metrics:
            try:
                return await run_member(index)
            finally:
                if index in pruned:
                    discard_metrics()

    tasks = {asyncio.create_task(run(index)): index for index in range(size)}
    pending = set(tasks)
    try:
        while pending:
            done, pending = await asyncio.wait(
                pending, return_when=asyncio.FIRST_COMPLETED
            )
            failure_budget -= sum(not task.result() for task in done)
            if failure_budget < 0:
                pruned.update(tasks[task] for task in pending)
                break
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        drain = asyncio.gather(*tasks, return_exceptions=True)
        try:
            await asyncio.shield(drain)
        except asyncio.CancelledError:
            # Parent shutdown can race with pruning and its remote cleanup requests.
            await drain
            raise
    return pruned
