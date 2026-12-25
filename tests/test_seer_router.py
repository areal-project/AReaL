# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for the SEER online length-aware scheduling plugin.

These tests require no GPU, no Ray and no inference server: workers are plain
address strings, scheduler snapshots are injected through a fake fetcher.
"""

import asyncio

import pytest

from areal.api.cli_args import (
    InferenceEngineConfig,
    SeerRouterConfig,
    vLLMConfig,
)
from areal.api.io_struct import ModelRequest, ModelResponse
from areal.infra import workflow_context
from areal.infra.remote_inf_engine import RemoteInfEngine
from areal.infra.seer_router import SeerRequestMeta, SeerRouter
from areal.infra.workflow_context import WorkflowContext


def run(coro):
    return asyncio.run(coro)


async def _shutdown(router: SeerRouter) -> None:
    tasks = list(router._bg_tasks)
    router.close()
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    router._bg_tasks = []
    router._started = False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def test_seer_config_defaults_disabled():
    config = SeerRouterConfig()
    assert config.enable is False
    assert config.probe_k == 2
    assert config.max_running_per_worker is None
    assert config.effective_max_running_per_worker == 32
    engine_config = InferenceEngineConfig(backend="vllm:d2")
    assert engine_config.seer_router.enable is False


def test_seer_config_validation():
    with pytest.raises(ValueError):
        SeerRouterConfig(probe_k=-1)
    with pytest.raises(ValueError):
        SeerRouterConfig(kv_high_watermark=0.0)
    with pytest.raises(ValueError):
        SeerRouterConfig(max_running_per_worker=0)
    with pytest.raises(ValueError):
        SeerRouterConfig(ema_alpha=0.0)
    with pytest.raises(ValueError):
        SeerRouterConfig(snapshot_timeout=0)


def test_seer_config_derives_concurrency_from_server_args():
    config = InferenceEngineConfig(
        backend="vllm:d2", seer_router=SeerRouterConfig(enable=True)
    )
    vllm_args = vLLMConfig.build_args(vLLMConfig(), 1, 1)
    assert vllm_args["max_num_seqs"] == 256
    resolved = config.with_server_context(vllm_args)
    assert resolved.seer_router.max_running_per_worker == 256
    # Original shared config is unchanged.
    assert config.seer_router.max_running_per_worker is None

    sglang_like = config.with_server_context({"max_running_requests": 16})
    assert sglang_like.seer_router.max_running_per_worker == 16

    explicit = InferenceEngineConfig(
        backend="vllm:d2",
        seer_router=SeerRouterConfig(enable=True, max_running_per_worker=8),
    ).with_server_context(vllm_args)
    assert explicit.seer_router.max_running_per_worker == 8


# ---------------------------------------------------------------------------
# Admission queue: gate, probe priority, LPT, multi-turn bypass
# ---------------------------------------------------------------------------
def test_admission_gate_caps_first_turn_concurrency():
    async def scenario():
        router = SeerRouter(
            SeerRouterConfig(enable=True, probe_k=0, max_running_per_worker=1),
            ["w0", "w1"],
        )
        assert router.global_concurrency == 2
        first = await router.acquire(SeerRequestMeta("p0", 0, 0))
        second = await router.acquire(SeerRequestMeta("p1", 0, 0))
        third_task = asyncio.create_task(
            router.acquire(SeerRequestMeta("p2", 0, 0))
        )
        await asyncio.sleep(0.01)
        assert not third_task.done()
        assert router.stats_snapshot()["queued_waits"] == 1
        assert router.stats_snapshot()["queued"] == 1

        router.release(first, output_tokens=10)
        third = await asyncio.wait_for(third_task, timeout=1.0)
        assert third.gate_granted
        assert router.stats_snapshot()["inflight"] == 0
        router.release(second, output_tokens=10)
        router.release(third, output_tokens=10)
        await _shutdown(router)

    run(scenario())


def test_probe_request_admitted_before_queued_normal_request():
    async def scenario():
        router = SeerRouter(
            SeerRouterConfig(enable=True, probe_k=2, max_running_per_worker=1),
            ["w0"],
        )
        blocker = await router.acquire(SeerRequestMeta("blocker", 0, 0))
        normal_task = asyncio.create_task(
            router.acquire(SeerRequestMeta("normal", 5, 0))
        )
        await asyncio.sleep(0.01)
        probe_task = asyncio.create_task(
            router.acquire(SeerRequestMeta("probe", 0, 0))
        )
        await asyncio.sleep(0.01)

        router.release(blocker, output_tokens=10)
        probe_ticket = await asyncio.wait_for(probe_task, timeout=1.0)
        assert probe_ticket.is_probe
        assert not normal_task.done()

        router.release(probe_ticket, output_tokens=10)
        normal_ticket = await asyncio.wait_for(normal_task, timeout=1.0)
        assert not normal_ticket.is_probe
        router.release(normal_ticket, output_tokens=10)
        stats = router.stats_snapshot()
        assert stats["probe_dispatches"] == 2  # blocker + probe
        assert stats["lpt_dispatches"] == 1
        await _shutdown(router)

    run(scenario())


def test_lpt_admits_longest_estimated_prompt_first():
    async def scenario():
        router = SeerRouter(
            SeerRouterConfig(enable=True, probe_k=0, max_running_per_worker=1),
            ["w0"],
        )
        # Establish prompt length history: "long" observed 1000 tokens and
        # "short" observed 100 tokens (also keeps the global EMA low).
        warm = await router.acquire(SeerRequestMeta("long", 0, 0))
        warm_worker = router.select_worker(warm)
        router.release(warm, output_tokens=1000)
        warm_short = await router.acquire(SeerRequestMeta("short", 0, 0))
        router.select_worker(warm_short)
        router.release(warm_short, output_tokens=100)
        router._global_ema_tokens = 300.0
        assert router.estimate_length("long") == 1000.0
        assert router.estimate_length("short") == 100.0
        assert warm_worker == "w0"

        blocker = await router.acquire(SeerRequestMeta("blocker", 0, 0))
        short_task = asyncio.create_task(
            router.acquire(SeerRequestMeta("short", 0, 0))
        )
        await asyncio.sleep(0.01)
        long_task = asyncio.create_task(
            router.acquire(SeerRequestMeta("long", 1, 0))
        )
        await asyncio.sleep(0.01)

        router.release(blocker, output_tokens=1)
        long_ticket = await asyncio.wait_for(long_task, timeout=1.0)
        assert long_ticket.meta.prompt_id == "long"
        assert not short_task.done()

        router.release(long_ticket, output_tokens=1000)
        short_ticket = await asyncio.wait_for(short_task, timeout=1.0)
        router.release(short_ticket, output_tokens=1)
        stats = router.stats_snapshot()
        # warm long, warm short, blocker, long, short (probe_k=0 -> no probes)
        assert stats["lpt_dispatches"] == 5
        await _shutdown(router)

    run(scenario())


def test_multi_turn_continuation_bypasses_admission_queue():
    async def scenario():
        router = SeerRouter(
            SeerRouterConfig(enable=True, probe_k=0, max_running_per_worker=1),
            ["w0"],
        )
        blocker = await router.acquire(SeerRequestMeta("p", 0, 0))
        assert blocker.gated
        # The gate is full, yet a continuation must return immediately.
        continuation = await asyncio.wait_for(
            router.acquire(SeerRequestMeta("p", 0, 1)), timeout=1.0
        )
        assert not continuation.gated
        assert not continuation.gate_granted
        assert router.stats_snapshot()["bypass_dispatches"] == 1
        router.release(continuation, output_tokens=10)
        router.release(blocker, output_tokens=10)
        await _shutdown(router)

    run(scenario())


# ---------------------------------------------------------------------------
# Routing: spread, stickiness, KV watermark, real-time load
# ---------------------------------------------------------------------------
def test_same_prompt_samples_spread_across_dp_workers():
    async def scenario():
        workers = ["w0", "w1", "w2", "w3"]
        router = SeerRouter(
            SeerRouterConfig(enable=True, probe_k=2, max_running_per_worker=8),
            workers,
        )
        counts = {w: 0 for w in workers}
        tickets = []
        for sample_idx in range(8):
            ticket = await router.acquire(SeerRequestMeta("prompt-a", sample_idx, 0))
            worker = router.select_worker(ticket)
            counts[worker] += 1
            tickets.append(ticket)
        assert all(count == 2 for count in counts.values()), counts
        for ticket in tickets:
            router.release(ticket, output_tokens=50)
        await _shutdown(router)

    run(scenario())


def test_multi_turn_continuation_sticks_to_bound_worker():
    async def scenario():
        router = SeerRouter(
            SeerRouterConfig(enable=True, probe_k=0, max_running_per_worker=4),
            ["w0", "w1"],
        )
        first = await router.acquire(SeerRequestMeta("p", 0, 0))
        bound = router.select_worker(first)
        router.release(first, output_tokens=100)
        # Make the other worker much less loaded via live snapshot.
        router._snapshots["w0"].__dict__.update(
            running_output_tokens=0,
            kv_cache_usage=0.1,
            running_requests=0,
            updated_at=router._snapshots["w0"].updated_at,
            ok=True,
        )
        other = "w1" if bound == "w0" else "w0"
        router._snapshots[other].__dict__.update(
            running_output_tokens=0,
            kv_cache_usage=0.1,
            running_requests=0,
            updated_at=router._snapshots[other].updated_at,
            ok=True,
        )
        router._snapshots[bound].__dict__.update(
            running_output_tokens=5000,
            kv_cache_usage=0.95,
            running_requests=10,
        )
        continuation = await router.acquire(SeerRequestMeta("p", 0, 1))
        chosen = router.select_worker(continuation)
        assert chosen == bound
        assert router.stats_snapshot()["sticky_hits"] == 1
        router.release(continuation, output_tokens=20)
        await _shutdown(router)

    run(scenario())


def test_kv_high_watermark_avoids_overloaded_worker():
    async def scenario():
        loads = {
            "w0": {"running_output_tokens": 0, "kv_cache_usage": 0.95, "running_requests": 0},
            "w1": {"running_output_tokens": 0, "kv_cache_usage": 0.10, "running_requests": 0},
        }

        async def fetcher(addr):
            return loads[addr]

        router = SeerRouter(
            SeerRouterConfig(
                enable=True,
                probe_k=0,
                max_running_per_worker=4,
                kv_high_watermark=0.9,
                snapshot_interval=10.0,
                snapshot_timeout=0.2,
            ),
            ["w0", "w1"],
            snapshot_fetcher=fetcher,
        )
        await router.refresh_snapshots()
        for _ in range(4):
            ticket = await router.acquire(SeerRequestMeta("p", 0, 0))
            assert router.select_worker(ticket) == "w1"
            router.release(ticket, output_tokens=10)
        assert router.stats_snapshot()["kv_skipped"] >= 1

        # If every worker is over the watermark, routing still succeeds.
        loads["w1"]["kv_cache_usage"] = 0.99
        await router.refresh_snapshots()
        ticket = await router.acquire(SeerRequestMeta("p2", 0, 0))
        assert router.select_worker(ticket) in ("w0", "w1")
        assert router.stats_snapshot()["kv_overload_fallbacks"] >= 1
        router.release(ticket, output_tokens=10)
        await _shutdown(router)

    run(scenario())


def test_live_snapshot_selects_worker_with_fewest_remaining_tokens():
    async def scenario():
        loads = {
            "w0": {"running_output_tokens": 0, "kv_cache_usage": 0.1, "running_requests": 0},
            "w1": {"running_output_tokens": 0, "kv_cache_usage": 0.1, "running_requests": 0},
        }

        async def fetcher(addr):
            return loads[addr]

        router = SeerRouter(
            SeerRouterConfig(
                enable=True,
                probe_k=0,
                max_running_per_worker=8,
                snapshot_interval=10.0,
                snapshot_timeout=0.2,
            ),
            ["w0", "w1"],
            snapshot_fetcher=fetcher,
        )
        # Learn per-prompt lengths.
        for prompt, tokens in (("long", 1000), ("short", 500)):
            warm = await router.acquire(SeerRequestMeta(prompt, 0, 0))
            router.release(warm, output_tokens=tokens)

        # Put a long request on w0 and a short request on w1 manually using
        # selection with snapshots disabled? Use deterministic first choice.
        t_long = await router.acquire(SeerRequestMeta("long", 1, 0))
        w_long = router.select_worker(t_long)
        # Force the second request onto the other worker by binding spread.
        t_short = await router.acquire(SeerRequestMeta("short", 1, 0))
        w_short = router.select_worker(t_short)
        assert w_long != w_short

        # Live snapshot: long worker already generated 900 of its 1000 tokens,
        # short worker generated 0 of 500 -> long worker has 100 remaining.
        loads[w_long].update(
            running_output_tokens=900, running_requests=1, kv_cache_usage=0.1
        )
        loads[w_short].update(
            running_output_tokens=0, running_requests=1, kv_cache_usage=0.1
        )
        await router.refresh_snapshots()

        probe = await router.acquire(SeerRequestMeta("fresh", 0, 0))
        assert router.select_worker(probe) == w_long
        router.release(probe, output_tokens=10)
        router.release(t_long, output_tokens=1000)
        router.release(t_short, output_tokens=500)
        await _shutdown(router)

    run(scenario())


def test_inflight_probe_raises_estimate_from_running_output_tokens():
    async def scenario():
        loads = {
            "w0": {"running_output_tokens": 0, "kv_cache_usage": 0.1, "running_requests": 0},
        }

        async def fetcher(addr):
            return loads[addr]

        router = SeerRouter(
            SeerRouterConfig(
                enable=True,
                probe_k=0,
                max_running_per_worker=2,
                snapshot_interval=10.0,
                snapshot_timeout=0.2,
            ),
            ["w0"],
            snapshot_fetcher=fetcher,
        )
        # Another prompt has an 800-token history.
        warm = await router.acquire(SeerRequestMeta("known", 0, 0))
        router.release(warm, output_tokens=800)

        # Prompt "probe" has no history yet: default estimate 512.
        probe_ticket = await router.acquire(SeerRequestMeta("probe", 0, 0))
        router.select_worker(probe_ticket)
        assert router.estimate_length("probe") == 512.0

        loads["w0"].update(
            running_output_tokens=950, running_requests=1, kv_cache_usage=0.1
        )
        await router.refresh_snapshots()
        assert router.estimate_length("probe") == pytest.approx(950.0)

        # LPT now prefers "probe" (950) over "known" (800) although it queued later.
        gate_blocker = await router.acquire(SeerRequestMeta("block", 0, 0))
        known_task = asyncio.create_task(
            router.acquire(SeerRequestMeta("known", 1, 0))
        )
        await asyncio.sleep(0.01)
        probe_task = asyncio.create_task(
            router.acquire(SeerRequestMeta("probe", 1, 0))
        )
        await asyncio.sleep(0.01)
        router.release(gate_blocker, output_tokens=10)
        probe_next = await asyncio.wait_for(probe_task, timeout=1.0)
        assert probe_next.meta.prompt_id == "probe"
        assert not known_task.done()
        router.release(probe_next, output_tokens=10)
        known_next = await asyncio.wait_for(known_task, timeout=1.0)
        router.release(known_next, output_tokens=10)
        router.release(probe_ticket, output_tokens=100)
        await _shutdown(router)

    run(scenario())


def test_snapshot_timeout_and_errors_fall_back_silently():
    async def scenario():
        async def fetcher(addr):
            if addr == "w0":
                raise RuntimeError("connection refused")
            await asyncio.sleep(10)
            return {"running_output_tokens": 1}

        router = SeerRouter(
            SeerRouterConfig(
                enable=True,
                probe_k=0,
                max_running_per_worker=2,
                snapshot_interval=10.0,
                snapshot_timeout=0.02,
            ),
            ["w0", "w1"],
            snapshot_fetcher=fetcher,
        )
        await asyncio.wait_for(router.refresh_snapshots(), timeout=1.0)
        stats = router.stats_snapshot()
        assert stats["snapshot_errors"] == 2
        assert stats["fallback_routes"] == 0

        ticket = await router.acquire(SeerRequestMeta("p", 0, 0))
        chosen = router.select_worker(ticket)
        assert chosen in ("w0", "w1")
        assert router.stats_snapshot()["fallback_routes"] == 1
        router.release(ticket, output_tokens=10)
        await _shutdown(router)

    run(scenario())


# ---------------------------------------------------------------------------
# Online estimates & stats
# ---------------------------------------------------------------------------
def test_completion_tokens_update_prompt_history_and_worker_stats():
    async def scenario():
        router = SeerRouter(
            SeerRouterConfig(
                enable=True,
                probe_k=0,
                max_running_per_worker=4,
                ema_alpha=0.2,
                stats_log_interval=10.0,
            ),
            ["w0", "w1"],
        )
        t1 = await router.acquire(SeerRequestMeta("p", 0, 0))
        w1 = router.select_worker(t1)
        router.release(t1, output_tokens=200)
        assert router.estimate_length("p") == pytest.approx(200.0)

        t2 = await router.acquire(SeerRequestMeta("p", 1, 0))
        w2 = router.select_worker(t2)
        router.release(t2, output_tokens=400)
        assert router.estimate_length("p") == pytest.approx(0.2 * 400 + 0.8 * 200)

        stats = router.log_stats()
        assert stats["inflight"] == 0
        assert stats["worker_tokens"][w1] + stats["worker_tokens"][w2] == 600
        assert set(stats["worker_tokens"]) == {"w0", "w1"}
        assert stats["tok_skew"] >= 1.0
        assert stats["observed_samples"] == 2
        for key in (
            "inflight",
            "worker_tokens",
            "tok_skew",
            "queued_waits",
            "lpt_dispatches",
        ):
            assert key in stats
        await _shutdown(router)

    run(scenario())


def test_failed_request_releases_slot_without_updating_history():
    async def scenario():
        router = SeerRouter(
            SeerRouterConfig(enable=True, probe_k=0, max_running_per_worker=1),
            ["w0"],
        )
        ticket = await router.acquire(SeerRequestMeta("p", 0, 0))
        worker = router.select_worker(ticket)
        router.release(ticket, output_tokens=50, success=False)
        assert router.stats_snapshot()["inflight"] == 0
        assert router.estimate_length("p") == 512.0
        assert router.stats_snapshot()["worker_tokens"][worker] == 50
        assert router.stats_snapshot()["observed_samples"] == 0
        # The gate slot is free again.
        next_ticket = await asyncio.wait_for(
            router.acquire(SeerRequestMeta("p", 0, 0)), timeout=1.0
        )
        router.release(next_ticket, output_tokens=10)
        await _shutdown(router)

    run(scenario())


# ---------------------------------------------------------------------------
# Request metadata & RemoteInfEngine integration (no GPU / Ray / HTTP)
# ---------------------------------------------------------------------------
def test_model_request_copy_preserves_seer_fields():
    req = ModelRequest(
        rid="rid-1",
        input_ids=[1, 2, 3],
        prompt_id="prompt-1",
        sample_idx=3,
        turn_index=2,
    )
    copied = req.copy()
    assert copied.prompt_id == "prompt-1"
    assert copied.sample_idx == 3
    assert copied.turn_index == 2
    assert copied.rid == req.rid


def test_disabled_seer_keeps_original_routing():
    config = InferenceEngineConfig(backend="vllm:d2")
    engine = RemoteInfEngine(config, backend=object())
    engine.addresses = ["w0", "w1"]
    engine.server_idx = 0
    engine._init_seer_router()
    assert engine.seer_router is None
    assert [engine.choose_server() for _ in range(4)] == ["w0", "w1", "w0", "w1"]


def test_scheduler_load_unsupported_backend_reports_fallback():
    async def scenario():
        config = InferenceEngineConfig(backend="vllm:d2")
        engine = RemoteInfEngine(config, backend=object())
        engine.addresses = ["w0"]
        result = await engine.get_scheduler_load("w0")
        assert result["supported"] is False
        await _shutdown_if_any(engine)

    run(scenario())


def test_vllm_backend_scheduler_load_request_and_parser():
    from areal.engine.vllm_remote import VLLMBackend

    backend = VLLMBackend()
    req = backend.build_scheduler_load_request()
    assert req.method == "GET"
    assert req.endpoint == "/areal_get_scheduler_load"
    parsed = backend.parse_scheduler_load_response(
        {
            "running_output_tokens": 12,
            "kv_cache_usage": 0.5,
            "running_requests": 2,
        }
    )
    assert parsed == {
        "running_output_tokens": 12,
        "kv_cache_usage": 0.5,
        "running_requests": 2,
    }
    with pytest.raises(ValueError):
        backend.parse_scheduler_load_response({"error": "scheduler unavailable"})


def test_seer_request_meta_fallback_to_rid():
    config = InferenceEngineConfig(backend="vllm:d2")
    engine = RemoteInfEngine(config, backend=object())
    workflow_context.set(WorkflowContext())
    req = ModelRequest(rid="rid-fallback", input_ids=[1, 2], prompt_id=None)
    meta = engine._seer_request_meta(req)
    assert meta.prompt_id == "rid-fallback"
    assert meta.sample_idx == 0
    assert meta.turn_index == 0
    assert meta.prompt_len == 2


async def _shutdown_if_any(engine):
    if engine.seer_router is not None:
        await _shutdown(engine.seer_router)


def test_enabled_agenerate_admits_routes_and_records_completion():
    async def scenario():
        config = InferenceEngineConfig(
            backend="vllm:d2",
            seer_router=SeerRouterConfig(enable=True, probe_k=1),
        )
        engine = RemoteInfEngine(config, backend=object())
        engine.addresses = ["w0", "w1"]
        engine._init_seer_router()
        router = engine.seer_router
        assert router is not None
        assert router.global_concurrency == 32 * 2

        seen = []

        async def fake_impl(req, seer_ticket=None):
            worker = router.select_worker(seer_ticket)
            seen.append((req.prompt_id, seer_ticket, worker))
            return ModelResponse(
                input_tokens=[1, 2],
                output_tokens=[7, 8, 9, 10, 11],
                stop_reason="stop",
            )

        engine._agenerate_impl = fake_impl
        workflow_context.set(WorkflowContext(task_id=17, prompt_id="17", sample_idx=2))
        req = ModelRequest(rid="r1", input_ids=[1, 2], prompt_id=None, sample_idx=0)
        response = await engine._agenerate(req)
        assert len(response.output_tokens) == 5
        assert len(seen) == 1
        prompt_id, ticket, worker = seen[0]
        assert prompt_id is None
        assert worker in ("w0", "w1")
        assert ticket.worker == worker
        assert ticket.meta.prompt_id == "17"
        assert ticket.meta.sample_idx == 2  # resolved from workflow context
        assert router.stats_snapshot()["inflight"] == 0
        assert router.estimate_length("17") == pytest.approx(5.0)
        await _shutdown(router)

    run(scenario())


def test_enabled_agenerate_releases_slot_on_failure():
    async def scenario():
        config = InferenceEngineConfig(
            backend="vllm:d2",
            seer_router=SeerRouterConfig(enable=True, probe_k=0),
        )
        engine = RemoteInfEngine(config, backend=object())
        engine.addresses = ["w0"]
        engine._init_seer_router()
        router = engine.seer_router

        async def failing_impl(req, seer_ticket=None):
            router.select_worker(seer_ticket)
            router.note_ticket_progress(seer_ticket, 7)
            raise RuntimeError("boom")

        engine._agenerate_impl = failing_impl
        req = ModelRequest(rid="r2", input_ids=[1], prompt_id="p-fail", sample_idx=0)
        with pytest.raises(RuntimeError, match="boom"):
            await engine._agenerate(req)
        stats = router.stats_snapshot()
        assert stats["inflight"] == 0
        assert router._gate_inflight == 0
        assert stats["worker_tokens"]["w0"] == 7
        assert router.estimate_length("p-fail") == 512.0
        await _shutdown(router)

    run(scenario())


def test_multi_turn_workflow_passes_seer_metadata(monkeypatch):
    import areal.workflow.multi_turn as multi_turn_module
    from areal.api.cli_args import GenerationHyperparameters
    from areal.workflow.multi_turn import MultiTurnWorkflow

    monkeypatch.setattr(
        multi_turn_module, "apply_chat_template", lambda *a, **k: [10, 11]
    )

    class FakeTokenizer:
        eos_token_id = 2
        pad_token_id = 0

        def decode(self, ids):
            return "x"

    class FakeEngine:
        def __init__(self):
            self.requests = []

        async def agenerate(self, req):
            self.requests.append(req)
            return ModelResponse(
                input_tokens=list(req.input_ids),
                output_tokens=[42],
                output_logprobs=[0.0],
                output_versions=[0],
                stop_reason="length",
            )

    turns = {"count": 0}

    async def fake_async_reward(*args, **kwargs):
        turns["count"] += 1
        return 1.0 if turns["count"] >= 2 else 0.0

    workflow = MultiTurnWorkflow(
        reward_fn=lambda *a, **k: 0.0,
        gconfig=GenerationHyperparameters(),
        tokenizer=FakeTokenizer(),
        max_turns=3,
        turn_discount=1.0,
    )
    workflow.async_reward_fn = fake_async_reward
    engine = FakeEngine()
    workflow_context.set(WorkflowContext(task_id=42, prompt_id="42", sample_idx=3))
    result = run(
        workflow.arun_episode(
            engine, {"messages": [{"role": "user", "content": "q"}]}
        )
    )
    assert len(engine.requests) == 2
    first, second = engine.requests
    assert first.prompt_id == second.prompt_id == "42"
    assert first.sample_idx == second.sample_idx == 3
    assert first.turn_index == 0
    assert second.turn_index == 1
    assert "input_ids" in result


# ---------------------------------------------------------------------------
# Regression tests for review fixes
# ---------------------------------------------------------------------------
def test_cancelled_waiter_releases_pregranted_slot():
    async def scenario():
        router = SeerRouter(
            SeerRouterConfig(enable=True, probe_k=0, max_running_per_worker=1),
            ["w0"],
        )
        first = await router.acquire(SeerRequestMeta("p0", 0, 0))
        second_task = asyncio.create_task(
            router.acquire(SeerRequestMeta("p1", 0, 0))
        )
        await asyncio.sleep(0.01)
        third_task = asyncio.create_task(
            router.acquire(SeerRequestMeta("p2", 0, 0))
        )
        await asyncio.sleep(0.01)
        # Releasing `first` grants the slot to `second_task` (future resolved),
        # but cancel it before it resumes.
        router.release(first, output_tokens=10)
        second_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second_task
        # The slot granted then abandoned must be handed to `third_task`.
        third = await asyncio.wait_for(third_task, timeout=1.0)
        assert third.gate_granted
        assert router._gate_inflight == 1
        router.release(third, output_tokens=10)
        assert router._gate_inflight == 0
        assert router.stats_snapshot()["inflight"] == 0
        await _shutdown(router)

    run(scenario())


def test_inflight_progress_attributes_snapshot_across_prompts_and_untracked():
    async def scenario():
        loads = {
            "w0": {"running_output_tokens": 0, "kv_cache_usage": 0.1, "running_requests": 0},
        }

        async def fetcher(addr):
            return loads[addr]

        router = SeerRouter(
            SeerRouterConfig(
                enable=True,
                probe_k=0,
                max_running_per_worker=4,
                snapshot_interval=10.0,
                snapshot_timeout=0.2,
            ),
            ["w0"],
            snapshot_fetcher=fetcher,
        )
        # Two prompts with equal 1000-token history, both in flight on w0.
        for prompt in ("a", "b"):
            warm = await router.acquire(SeerRequestMeta(prompt, 0, 0))
            router.release(warm, output_tokens=1000)
        ta = await router.acquire(SeerRequestMeta("a", 1, 0))
        tb = await router.acquire(SeerRequestMeta("b", 1, 0))
        router.select_worker(ta)
        router.select_worker(tb)

        # Snapshot has 900 output tokens over the two tracked requests: each
        # prompt owns 450, not the full 900.
        loads["w0"].update(
            running_output_tokens=900, running_requests=2, kv_cache_usage=0.1
        )
        await router.refresh_snapshots()
        assert router._inflight_progress("a") == pytest.approx(450.0)
        assert router._inflight_progress("b") == pytest.approx(450.0)

        # With two additional untracked requests (4 running, 900 tokens), the
        # tracked tickets share only half the aggregate -> 225 each.
        loads["w0"].update(
            running_output_tokens=900, running_requests=4, kv_cache_usage=0.1
        )
        await router.refresh_snapshots()
        assert router._inflight_progress("a") == pytest.approx(225.0)

        # Completed segments observed by multi-segment requests are added.
        router.note_ticket_progress(ta, 100)
        assert router._inflight_progress("a") == pytest.approx(325.0)
        router.release(ta, output_tokens=1000)
        router.release(tb, output_tokens=1000)
        assert not router._inflight_by_prompt
        assert not router._inflight_on_worker
        await _shutdown(router)

    run(scenario())


def test_worker_remaining_tokens_accounts_for_untracked_output_tokens():
    async def scenario():
        loads = {
            "w0": {"running_output_tokens": 0, "kv_cache_usage": 0.1, "running_requests": 0},
            "w1": {"running_output_tokens": 0, "kv_cache_usage": 0.1, "running_requests": 0},
        }

        async def fetcher(addr):
            return loads[addr]

        router = SeerRouter(
            SeerRouterConfig(
                enable=True,
                probe_k=0,
                max_running_per_worker=8,
                snapshot_interval=10.0,
                snapshot_timeout=0.2,
            ),
            ["w0", "w1"],
            snapshot_fetcher=fetcher,
        )
        # Learn a 1000-token global/worker EMA and prompt history.
        warm = await router.acquire(SeerRequestMeta("long", 0, 0))
        router.select_worker(warm)
        router.release(warm, output_tokens=1000)
        # Put one tracked ticket on each worker.
        ta = await router.acquire(SeerRequestMeta("long", 1, 0))
        wa = router.select_worker(ta)
        tb = await router.acquire(SeerRequestMeta("long", 2, 0))
        wb = router.select_worker(tb)
        assert wa != wb

        # On w0: 1 tracked (est 1000) + 1 untracked, snapshot running 1500.
        # Remaining = 1000 + 1*1000 (untracked uses EMA 1000) - 1500 = 500.
        # The old formula clamped generated to tracked_est and gave 1000.
        loads["w0"].update(
            running_output_tokens=1500, running_requests=2, kv_cache_usage=0.1
        )
        # On w1: 1 tracked, 600 generated -> remaining 400.
        loads["w1"].update(
            running_output_tokens=600, running_requests=1, kv_cache_usage=0.1
        )
        await router.refresh_snapshots()
        now = router._snapshots["w0"].updated_at
        assert router._worker_remaining_tokens("w0", now) == pytest.approx(500.0)
        assert router._worker_remaining_tokens("w1", now) == pytest.approx(400.0)
        router.release(ta, output_tokens=10)
        router.release(tb, output_tokens=10)
        await _shutdown(router)

    run(scenario())


def test_snapshot_values_are_sanitized_and_invalid_rejected():
    async def scenario():
        payloads = {
            "w0": {
                "running_output_tokens": -50,
                "kv_cache_usage": 1.7,
                "running_requests": -3,
            },
            "w1": {"running_output_tokens": "not-an-int"},
        }

        async def fetcher(addr):
            return payloads[addr]

        router = SeerRouter(
            SeerRouterConfig(
                enable=True,
                probe_k=0,
                max_running_per_worker=2,
                snapshot_interval=10.0,
                snapshot_timeout=0.2,
            ),
            ["w0", "w1"],
            snapshot_fetcher=fetcher,
        )
        await router.refresh_snapshots()
        snap = router._snapshots["w0"]
        assert snap.ok
        assert snap.running_output_tokens == 0
        assert snap.running_requests == 0
        assert snap.kv_cache_usage == 1.0
        assert not router._snapshots["w1"].ok
        assert router.stats_snapshot()["snapshot_errors"] == 1
        await _shutdown(router)

    run(scenario())


def test_explicit_request_sample_idx_not_overridden_by_context():
    config = InferenceEngineConfig(backend="vllm:d2")
    engine = RemoteInfEngine(config, backend=object())
    workflow_context.set(WorkflowContext(task_id=7, prompt_id="7", sample_idx=5))

    explicit = ModelRequest(
        rid="r1", input_ids=[1], prompt_id="p-explicit", sample_idx=0
    )
    meta = engine._seer_request_meta(explicit)
    assert meta.prompt_id == "p-explicit"
    assert meta.sample_idx == 0

    from_context = ModelRequest(rid="r2", input_ids=[1], prompt_id=None, sample_idx=0)
    meta_ctx = engine._seer_request_meta(from_context)
    assert meta_ctx.prompt_id == "7"
    assert meta_ctx.sample_idx == 5


def test_queued_ticket_estimate_refreshed_at_admission():
    async def scenario():
        router = SeerRouter(
            SeerRouterConfig(enable=True, probe_k=0, max_running_per_worker=1),
            ["w0"],
        )
        for prompt, tokens in (("long", 1000), ("short", 100)):
            warm = await router.acquire(SeerRequestMeta(prompt, 0, 0))
            router.select_worker(warm)
            router.release(warm, output_tokens=tokens)
        router._global_ema_tokens = 300.0
        blocker = await router.acquire(SeerRequestMeta("blocker", 0, 0))
        short_task = asyncio.create_task(
            router.acquire(SeerRequestMeta("short", 1, 0))
        )
        await asyncio.sleep(0.01)
        long_task = asyncio.create_task(
            router.acquire(SeerRequestMeta("long", 1, 0))
        )
        await asyncio.sleep(0.01)
        router.release(blocker, output_tokens=1)
        long_ticket = await asyncio.wait_for(long_task, timeout=1.0)
        assert long_ticket.estimated_tokens == pytest.approx(1000.0)
        router.release(long_ticket, output_tokens=1000)
        short_ticket = await asyncio.wait_for(short_task, timeout=1.0)
        assert short_ticket.estimated_tokens == pytest.approx(100.0)
        router.release(short_ticket, output_tokens=100)
        await _shutdown(router)

    run(scenario())
