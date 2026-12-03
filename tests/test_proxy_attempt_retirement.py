# SPDX-License-Identifier: Apache-2.0
import asyncio

import pytest


@pytest.mark.asyncio
async def test_retirement_revokes_only_attempt_and_rejects_late_start_and_export(
    monkeypatch,
):
    from fastapi import BackgroundTasks, HTTPException

    from areal.experimental.openai.proxy import proxy_rollout_server as server
    from areal.experimental.openai.proxy.server import (
        ExportTrajectoriesRequest,
        ProcessorCacheGroupRequest,
        SessionData,
        StartSessionRequest,
    )

    def session(name, group):
        return SessionData(
            session_id=name, prefix_matcher=None, processor_cache_group_id=group
        )

    owned = session("obsolete", "attempt:a")
    other = session("sibling", "attempt:b")
    store = {"obsolete": owned, "sibling": other}
    monkeypatch.setattr(server, "_session_cache", store)
    monkeypatch.setattr(server, "_session_invalid_tool_errors", {})
    monkeypatch.setattr(server, "_retired_groups", {})
    monkeypatch.setattr(
        server,
        "_session_to_api_key",
        {"obsolete": "old-token", "sibling": "live-token"},
    )
    monkeypatch.setattr(
        server,
        "_api_key_to_session",
        {"old-token": "obsolete", "live-token": "sibling"},
    )
    monkeypatch.setattr(server, "_engine", None)
    old_export = asyncio.create_task(
        server.export_trajectories(ExportTrajectoriesRequest(session_id="obsolete"))
    )
    await asyncio.sleep(0)
    req = ProcessorCacheGroupRequest(group_id="attempt:a", retire_sessions=True)
    await server.end_processor_cache_group(req)
    await server.end_processor_cache_group(req)
    with pytest.raises(HTTPException) as err:
        await old_export
    assert err.value.status_code == 410
    assert list(store) == ["sibling"] and server._api_key_to_session == {
        "live-token": "sibling"
    }
    with pytest.raises(HTTPException) as err:
        await server.start_session(
            StartSessionRequest(
                task_id="late",
                processor_cache_group_id="attempt:a",
                processor_cache_group_size=12,
            ),
            BackgroundTasks(),
        )
    assert err.value.status_code == 410
