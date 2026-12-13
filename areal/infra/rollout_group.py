# SPDX-License-Identifier: Apache-2.0
"""Run logical rollout members until the group is known to be unusable."""

import asyncio
from collections.abc import Awaitable, Callable


async def run_rollout_group(
    run_member: Callable[[int], Awaitable[bool]],
    size: int,
    minimum: int,
) -> set[int]:
    """Run `size` samples concurrently and prune a group that cannot be used.

    `run_member(index)` returns whether that sample is usable. Once more
    than `size - minimum` members return false, even success from every
    remaining member would leave the group below `minimum`. Cancel those
    pending members, wait for them to exit, and return their indices.

    Reaching the minimum early still lets the remaining samples finish.
    Set `minimum=0` to disable pruning. If a member raises or the caller
    cancels the group, cancel and drain unfinished members before propagating
    the exception.
    """
    failure_budget = size - minimum
    pruned: set[int] = set()

    async def run(index: int) -> bool:
        """Invoke the factory inside its member task and await its result."""
        return await run_member(index)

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
