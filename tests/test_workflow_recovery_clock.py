# SPDX-License-Identifier: Apache-2.0
import asyncio

import pytest

from areal.infra.group_recovery import wait_for_completion


@pytest.mark.asyncio
async def test_recovery_clock_pauses_only_during_confirmed_outage(tmp_path):
    clock = tmp_path / "state"
    clock.write_text('{"generation": 1, "paused": true}')
    future = asyncio.get_running_loop().create_future()
    wait = asyncio.create_task(
        wait_for_completion(future, 0.02, str(clock), 42, False, (1, True, 0))
    )
    try:
        await asyncio.sleep(0.08)
        assert not wait.done()
        published = tmp_path / "next"
        published.write_text('{"generation": 2, "paused": false}')
        published.replace(clock)
        done, _ = await asyncio.wait({wait}, timeout=1)
        assert wait in done
        with pytest.raises(TimeoutError):
            await wait
    finally:
        future.cancel()
        wait.cancel()
