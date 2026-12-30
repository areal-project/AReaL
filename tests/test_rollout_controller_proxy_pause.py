# SPDX-License-Identifier: Apache-2.0

"""Pause/resume must reach proxy workers, not just rollout workers.

Proxy workers run their own ``RemoteInfEngine`` against the same inference
servers. If they are not paused, they keep issuing generation requests during
the weight-update window while ``pause_generation`` clears those servers'
caches — tokens get attributed to the wrong weight version, and VLM rollouts
crash outright on a stale multimodal cache reference.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from areal.api.cli_args import AgentConfig, InferenceEngineConfig
from areal.infra.controller.rollout_controller import RolloutController


class _RecordingController:
    """Minimal stand-in exercising only the pause/resume branch logic."""

    def __init__(self, proxy_started: bool):
        self.calls: list[str] = []
        self._proxy_started = proxy_started

        class _Dispatcher:
            def __init__(self, calls):
                self._calls = calls

            def pause(self):
                self._calls.append("dispatcher.pause")

            def resume(self):
                self._calls.append("dispatcher.resume")

        self.dispatcher = _Dispatcher(self.calls)

    def _collective_rpc(self, method, *args, **kwargs):
        self.calls.append(f"workers.{method}")

    def _proxy_collective_rpc(self, method, *args, **kwargs):
        self.calls.append(f"proxy.{method}")

    pause = RolloutController.pause
    resume = RolloutController.resume


def test_pause_reaches_proxy_workers_when_started():
    """Test that pause is broadcast to proxy workers once the proxy is up.

    Proxy workers are paused before rollout workers so the fewest requests are
    still in flight when ``pause_generation`` later aborts and clears caches.
    """
    controller = _RecordingController(proxy_started=True)

    controller.pause()

    assert controller.calls == [
        "dispatcher.pause",
        "proxy.pause",
        "workers.pause",
    ]


def test_resume_reaches_proxy_workers_when_started():
    """Test that resume is broadcast to proxy workers before dispatching resumes."""
    controller = _RecordingController(proxy_started=True)

    controller.resume()

    # Proxy engines must be un-paused before the dispatcher starts handing out
    # new episodes, otherwise the first requests stall on the pause gate.
    assert controller.calls == [
        "workers.resume",
        "proxy.resume",
        "dispatcher.resume",
    ]


def test_pause_skips_proxy_rpc_without_proxy_workers():
    """Test that plain RolloutWorkflow runs issue no proxy RPC."""
    controller = _RecordingController(proxy_started=False)

    controller.pause()
    controller.resume()

    assert controller.calls == [
        "dispatcher.pause",
        "workers.pause",
        "workers.resume",
        "dispatcher.resume",
    ]
    assert not any(call.startswith("proxy.") for call in controller.calls)


def test_destroy_cleans_proxy_before_parent_worker():
    """Destroy inference engines before deleting proxies and their parent guards."""
    calls = []
    scheduler = Mock()
    scheduler.delete_workers.side_effect = lambda role: calls.append(role)
    config = InferenceEngineConfig(
        backend="vllm:d1", agent=AgentConfig(agent_cls_path="test.Agent")
    )
    controller = RolloutController(Mock, config, scheduler)
    controller._worker_role = "rollout"
    controller._proxy_started = True
    controller._collective_rpc = Mock(
        side_effect=lambda method, http_timeout: calls.append(method)
    )

    controller.destroy()

    assert calls == ["destroy", "proxy-rollout", "rollout"]


def test_proxy_startup_forks_all_replicas_in_one_job():
    """A single fork creates 48 proxies with the original inference affinity."""
    config = InferenceEngineConfig(
        backend="vllm:d3",
        agent=AgentConfig(agent_cls_path="test.Agent", proxy_replicas_per_worker=16),
    )
    scheduler = Mock()
    scheduler.create_engine = AsyncMock()
    scheduler.async_call_engine = AsyncMock()
    workers = [
        SimpleNamespace(
            id=f"proxy-rollout/{i}", ip="127.0.0.1", worker_ports=[str(9000 + i)]
        )
        for i in range(48)
    ]
    scheduler.fork_workers.return_value = [worker.id for worker in workers]
    scheduler.get_workers.return_value = workers
    controller = RolloutController(Mock, config, scheduler)
    controller._worker_role = "rollout"
    controller.server_infos = [
        SimpleNamespace(host="d", port=8000 + i) for i in range(3)
    ]

    controller.start_proxy()

    scheduler.fork_workers.assert_called_once()
    job = scheduler.fork_workers.call_args.args[0]
    assert job.replicas == 48 and job.role == "proxy-rollout"
    assert job.scheduling_strategy.target == "rollout"
    assert [
        call.kwargs["addr"] for call in scheduler.async_call_engine.await_args_list
    ] == [f"d:{8000 + i % 3}" for i in range(48)]
    assert [controller._choose_proxy_addr(i % 3) for i in range(51)] == [
        f"http://127.0.0.1:{9000 + i % 48}" for i in range(51)
    ]
