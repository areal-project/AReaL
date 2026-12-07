# SPDX-License-Identifier: Apache-2.0
"""Sample SGLang output lengths and match them to the routed generation segment."""

from __future__ import annotations

import asyncio
from collections import defaultdict

import httpx


def scheduler_output_lengths(scheduler) -> dict[str, int]:
    # PP keeps a separate pair of scheduling batches for each microbatch slot.
    batches = (
        (scheduler.running_batch, scheduler.last_batch)
        if scheduler.pp_size == 1
        else (*scheduler.running_mbs, *scheduler.mbs)
    )
    counts = {}
    for batch in batches:
        if batch is None:
            continue
        for req in batch.reqs:
            if not req.finished():
                counts[req.rid] = max(counts.get(req.rid, 0), len(req.output_ids))
    return counts


async def add_lease_progress(requests, addresses, client, key):
    """Add this segment's decoded tokens to the prefix retained before dispatch."""
    groups = defaultdict(list)
    for req in requests:
        if req.get("lease_id") and req["instance_id"] in addresses:
            groups[req["instance_id"]].append(req)

    async def sample(iid, leases):
        try:
            response = await client.get(
                f"{addresses[iid]}/awex/inflight_tokens",
                headers={"Authorization": f"Bearer {key}"},
                timeout=2.0,
            )
            response.raise_for_status()
            counts = response.json()
        except (httpx.HTTPError, ValueError):
            return
        if not isinstance(counts, dict):
            return
        for req in leases:
            count = counts.get(req["lease_id"])
            if type(count) is int and count >= 0:
                req["generated_tokens"] += count
                req["remaining_output_tokens"] = max(
                    0, req["remaining_output_tokens"] - count
                )

    await asyncio.gather(*(sample(iid, rows) for iid, rows in groups.items()))
