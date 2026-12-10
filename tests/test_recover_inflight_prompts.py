# SPDX-License-Identifier: Apache-2.0

import asyncio
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from torch.utils.data import DistributedSampler
from torchdata.stateful_dataloader import StatefulDataLoader

from areal.api import FinetuneSpec, StepInfo, WeightUpdateMeta
from areal.api.cli_args import InferenceEngineConfig, RecoverConfig
from areal.dataset.mopd import MOPD_ROUTE_METADATA_KEY, DatasetRoute
from areal.infra.controller.rollout_controller import (
    RolloutController,
)
from areal.infra.controller.rollout_controller import (
    logger as rollout_controller_logger,
)
from areal.infra.remote_inf_engine import RemoteInfEngine
from areal.infra.staleness_manager import StalenessManager
from areal.infra.workflow_executor import (
    BatchTaskDispatcher,
    PendingPromptTracker,
    WorkflowExecutor,
    get_workflow_result_error,
)
from areal.utils import checkpoint_pointer
from areal.utils.recover import RecoverHandler, RecoverInfo
from areal.utils.saver import Saver


class _GatedWorkflow:
    """Workflow that holds selected prompt IDs in flight until released."""

    def __init__(
        self,
        hold_ids: set[int] | None = None,
        release_event: threading.Event | None = None,
        delay_ids: dict[int, float] | None = None,
        on_start: list[int] | None = None,
    ):
        self.hold_ids = hold_ids or set()
        self.release_event = release_event
        self.delay_ids = delay_ids or {}
        self.on_start = on_start
        self.current_running = 0
        self.max_running = 0
        self._lock = threading.Lock()

    async def arun_episode(self, engine, data):
        prompt_id = data["id"]
        with self._lock:
            self.current_running += 1
            self.max_running = max(self.max_running, self.current_running)
            if self.on_start is not None:
                self.on_start.append(prompt_id)
        try:
            if prompt_id in self.delay_ids:
                await asyncio.sleep(self.delay_ids[prompt_id])
            elif prompt_id in self.hold_ids and self.release_event is not None:
                while not self.release_event.is_set():
                    await asyncio.sleep(0.01)
            return {
                "input_ids": torch.tensor([[prompt_id]]),
                "attention_mask": torch.ones(1, 1, dtype=torch.bool),
            }
        finally:
            with self._lock:
                self.current_running -= 1


def _make_dataloader(
    n: int,
    batch_size: int,
    *,
    sampler: DistributedSampler | None = None,
) -> StatefulDataLoader:
    return StatefulDataLoader(
        [{"id": i} for i in range(n)],
        batch_size=batch_size,
        shuffle=False,
        sampler=sampler,
        collate_fn=lambda x: x,
    )


def _make_executor(
    version: list[int],
    *,
    batch_size: int,
    max_concurrent_rollouts: int,
    max_head_offpolicyness: int,
    deterministic_sampling: bool = False,
) -> WorkflowExecutor:
    engine = MagicMock()
    engine.get_version.side_effect = lambda: version[0]
    config = InferenceEngineConfig(
        backend="sglang:d1",
        consumer_batch_size=batch_size,
        max_concurrent_rollouts=max_concurrent_rollouts,
        max_head_offpolicyness=max_head_offpolicyness,
        deterministic_sampling=deterministic_sampling,
    )
    executor = WorkflowExecutor(config, engine)
    executor.initialize()
    return executor


def test_repro_2114_recover_skips_inflight_prompts():
    """Deterministic reproduction of #2114: prompts in flight at checkpoint must not be skipped."""
    n = 24
    batch_size = 4
    steps_per_epoch = n // batch_size
    ckpt_step = 2

    release_run1 = threading.Event()
    wf1 = _GatedWorkflow(
        hold_ids=set(range(batch_size * ckpt_step, n)),
        release_event=release_run1,
        delay_ids={0: 1.15},
    )

    version = [0]
    dl1 = _make_dataloader(n, batch_size)
    exec1 = _make_executor(
        version,
        batch_size=batch_size,
        max_concurrent_rollouts=12,
        max_head_offpolicyness=2,
    )
    trained_before: list[int] = []
    try:
        for _ in range(ckpt_step):
            batch = exec1.prepare_batch(dl1, wf1)
            trained_before.extend(int(t["input_ids"].flatten()[0]) for t in batch)
            version[0] += 1

        dl_state = dl1.state_dict()
        assert dl_state["_num_yielded"] * batch_size > len(trained_before)
        pending_prompts = exec1.get_pending_prompts()
        pending_ids = [p["id"] for p in pending_prompts]
        # Exact partition of all prompts pulled so far
        assert set(trained_before).isdisjoint(pending_ids)
        assert set(trained_before) | set(pending_ids) == set(
            range(dl_state["_num_yielded"] * batch_size)
        )
    finally:
        release_run1.set()
        exec1.destroy()

    wf2 = _GatedWorkflow()
    dl2 = _make_dataloader(n, batch_size)
    dl2.load_state_dict(dl_state)
    exec2 = _make_executor(
        version,
        batch_size=batch_size,
        max_concurrent_rollouts=12,
        max_head_offpolicyness=2,
    )
    exec2.staleness_manager.on_version_recovered(version[0])
    exec2.load_pending_prompts(pending_prompts)
    trained_after: list[int] = []
    try:
        for _ in range(steps_per_epoch - ckpt_step):
            batch = exec2.prepare_batch(dl2, wf2)
            trained_after.extend(int(t["input_ids"].flatten()[0]) for t in batch)
            version[0] += 1
    finally:
        exec2.destroy()

    all_trained = trained_before + trained_after
    missing = set(range(n)) - set(all_trained)
    assert missing == set(), (
        f"Skipped {len(missing)} in-flight prompts after recover: {sorted(missing)}"
    )
    assert len(all_trained) == len(set(all_trained)) == n


def test_repeated_recovers_preserve_order_without_drops_or_duplicates():
    """Repeated checkpoint/recover cycles (even before previous restored prompts drain) train each prompt once."""
    n = 32
    batch_size = 4
    steps_per_epoch = n // batch_size
    # Checkpoint after steps 1, 2, 4 (3 recoveries within a single 8-step epoch)
    segments = [1, 1, 2, steps_per_epoch - 4]

    version = [0]
    dl_state = None
    pending_prompts: list[dict] = []
    all_trained: list[int] = []
    trained_so_far = 0

    for seg_idx, seg_steps in enumerate(segments):
        is_last = seg_idx == len(segments) - 1
        release_event = threading.Event()
        # Hold prompts beyond this segment's target batch count so they stay in flight
        # at the checkpoint, and delay the first prompt of the segment once so
        # active_submit_and_wait prefetches ahead into the staleness window.
        target_end = trained_so_far + seg_steps * batch_size
        if not is_last:
            wf = _GatedWorkflow(
                hold_ids=set(range(target_end, n)),
                release_event=release_event,
                delay_ids={trained_so_far: 1.15},
            )
        else:
            wf = _GatedWorkflow()

        dl = _make_dataloader(n, batch_size)
        if dl_state is not None:
            dl.load_state_dict(dl_state)
        executor = _make_executor(
            version,
            batch_size=batch_size,
            max_concurrent_rollouts=16,
            max_head_offpolicyness=3,
            deterministic_sampling=True,
        )
        if seg_idx > 0:
            executor.staleness_manager.on_version_recovered(version[0])
            executor.load_pending_prompts(pending_prompts)

        try:
            for _ in range(seg_steps):
                batch = executor.prepare_batch(dl, wf)
                all_trained.extend(int(t["input_ids"].flatten()[0]) for t in batch)
                version[0] += 1
            trained_so_far += seg_steps * batch_size

            if not is_last:
                dl_state = dl.state_dict()
                pending_prompts = executor.get_pending_prompts()
                pending_ids = [p["id"] for p in pending_prompts]
                # Pending prompts stay strictly sorted in dataloader order
                assert pending_ids == sorted(pending_ids)
                assert len(pending_ids) > 0
                assert set(all_trained).isdisjoint(pending_ids)
                assert set(all_trained) | set(pending_ids) == set(
                    range(dl_state["_num_yielded"] * batch_size)
                )
        finally:
            release_event.set()
            executor.destroy()

    assert sorted(all_trained) == list(range(n))
    assert len(all_trained) == n


def test_empty_inflight_queue_recover():
    """Recovering with zero in-flight prompts (offpolicyness=0) works cleanly."""
    n = 16
    batch_size = 4
    version = [0]

    dl1 = _make_dataloader(n, batch_size)
    exec1 = _make_executor(
        version,
        batch_size=batch_size,
        max_concurrent_rollouts=batch_size,
        max_head_offpolicyness=0,
    )
    trained_before: list[int] = []
    try:
        for _ in range(2):
            batch = exec1.prepare_batch(dl1, _GatedWorkflow())
            trained_before.extend(int(t["input_ids"].flatten()[0]) for t in batch)
            version[0] += 1
        dl_state = dl1.state_dict()
        pending = exec1.get_pending_prompts()
        assert pending == []
    finally:
        exec1.destroy()

    dl2 = _make_dataloader(n, batch_size)
    dl2.load_state_dict(dl_state)
    exec2 = _make_executor(
        version,
        batch_size=batch_size,
        max_concurrent_rollouts=batch_size,
        max_head_offpolicyness=0,
    )
    exec2.staleness_manager.on_version_recovered(version[0])
    exec2.load_pending_prompts(pending)
    trained_after: list[int] = []
    try:
        for _ in range(2):
            batch = exec2.prepare_batch(dl2, _GatedWorkflow())
            trained_after.extend(int(t["input_ids"].flatten()[0]) for t in batch)
            version[0] += 1
    finally:
        exec2.destroy()

    all_trained = trained_before + trained_after
    assert sorted(all_trained) == list(range(n))
    assert len(all_trained) == n


def test_recover_respects_reduced_staleness_and_concurrency_capacity():
    """Restored prompts drain gradually through StalenessManager when capacity is reduced on recover."""
    n = 24
    batch_size = 4
    version = [0]

    # Checkpoint with 12 prompts in flight
    release_run1 = threading.Event()
    wf1 = _GatedWorkflow(
        hold_ids=set(range(4, n)),
        release_event=release_run1,
        delay_ids={0: 1.15},
    )
    dl1 = _make_dataloader(n, batch_size)
    exec1 = _make_executor(
        version,
        batch_size=batch_size,
        max_concurrent_rollouts=16,
        max_head_offpolicyness=3,
    )
    trained_before: list[int] = []
    try:
        batch = exec1.prepare_batch(dl1, wf1)
        trained_before.extend(int(t["input_ids"].flatten()[0]) for t in batch)
        version[0] += 1
        dl_state = dl1.state_dict()
        pending = exec1.get_pending_prompts()
        assert len(pending) >= 4
    finally:
        release_run1.set()
        exec1.destroy()

    # Recover with much tighter concurrency=2 and max_head_offpolicyness=0
    wf2 = _GatedWorkflow(delay_ids={i: 0.02 for i in range(n)})
    dl2 = _make_dataloader(n, batch_size)
    dl2.load_state_dict(dl_state)
    exec2 = _make_executor(
        version,
        batch_size=batch_size,
        max_concurrent_rollouts=2,
        max_head_offpolicyness=0,
    )
    exec2.staleness_manager.on_version_recovered(version[0])
    exec2.load_pending_prompts(pending)
    trained_after: list[int] = []
    try:
        for _ in range((n // batch_size) - 1):
            batch = exec2.prepare_batch(dl2, wf2)
            trained_after.extend(int(t["input_ids"].flatten()[0]) for t in batch)
            version[0] += 1
    finally:
        exec2.destroy()

    assert wf2.max_running <= 2
    all_trained = trained_before + trained_after
    assert sorted(all_trained) == list(range(n))
    assert len(all_trained) == n


def test_completed_unconsumed_pending_results_preserved_across_recover():
    """Prompts that finish and sit in _pending_results before checkpoint are still preserved."""
    n = 16
    batch_size = 4
    version = [0]

    release_run1 = threading.Event()
    wf1 = _GatedWorkflow(
        hold_ids=set(range(4, n)),
        release_event=release_run1,
        delay_ids={0: 1.15},
    )
    dl1 = _make_dataloader(n, batch_size)
    exec1 = _make_executor(
        version,
        batch_size=batch_size,
        max_concurrent_rollouts=8,
        max_head_offpolicyness=1,
    )
    trained_before: list[int] = []
    try:
        batch = exec1.prepare_batch(dl1, wf1)
        trained_before.extend(int(t["input_ids"].flatten()[0]) for t in batch)
        version[0] += 1

        # Simulate in-flight rollouts completing during actor.ppo_update() before checkpoint
        release_run1.set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with exec1.dispatcher._result_cv:
                if len(exec1.dispatcher._pending_results) >= batch_size:
                    break
            time.sleep(0.02)
        with exec1.dispatcher._result_cv:
            assert len(exec1.dispatcher._pending_results) >= batch_size

        dl_state = dl1.state_dict()
        pending = exec1.get_pending_prompts()
        assert len(pending) >= batch_size
    finally:
        release_run1.set()
        exec1.destroy()

    dl2 = _make_dataloader(n, batch_size)
    dl2.load_state_dict(dl_state)
    exec2 = _make_executor(
        version,
        batch_size=batch_size,
        max_concurrent_rollouts=8,
        max_head_offpolicyness=1,
    )
    exec2.staleness_manager.on_version_recovered(version[0])
    exec2.load_pending_prompts(pending)
    trained_after: list[int] = []
    try:
        for _ in range((n // batch_size) - 1):
            batch = exec2.prepare_batch(dl2, _GatedWorkflow())
            trained_after.extend(int(t["input_ids"].flatten()[0]) for t in batch)
            version[0] += 1
    finally:
        exec2.destroy()

    all_trained = trained_before + trained_after
    assert sorted(all_trained) == list(range(n))
    assert len(all_trained) == n


def test_partial_batch_buffer_preserved_across_recover():
    """When capacity < batch_size, unyielded items buffered from the last dataloader batch are preserved."""
    n = 16
    batch_size = 8
    dl1 = _make_dataloader(n, batch_size)
    tracker1 = PendingPromptTracker()
    batch_iter = iter(dl1)

    # Pull 3 items out of an 8-item batch (simulating capacity=3 < batch_size=8)
    pulled = [tracker1.acquire(tid, batch_iter) for tid in range(3)]
    assert [p["id"] for p in pulled] == [0, 1, 2]
    # Suppose task 0 completed & was consumed, tasks 1..2 are still in flight,
    # and items 3..7 sit in _batch_buffer while dl1 already yielded the full 8-item batch!
    tracker1.on_consumed(0)
    dl_state = dl1.state_dict()
    assert dl_state["_num_yielded"] == 1

    pending = tracker1.get_pending_prompts()
    assert [p["id"] for p in pending] == [1, 2, 3, 4, 5, 6, 7]

    # Recover into a fresh tracker + restored dataloader
    dl2 = _make_dataloader(n, batch_size)
    dl2.load_state_dict(dl_state)
    tracker2 = PendingPromptTracker()
    tracker2.load_pending_prompts(pending)
    batch_iter2 = iter(dl2)

    restored_stream = [tracker2.acquire(tid, batch_iter2) for tid in range(15)]
    assert [p["id"] for p in restored_stream] == list(range(1, n))


def test_rollout_controller_recover_preserves_inflight_prompts_and_mopd_route():
    """RolloutController preserves unconsumed prompts and MOPD route provenance across recover."""
    n = 16
    batch_size = 4

    def make_mopd_dataloader():
        rows = [
            {
                "id": i,
                MOPD_ROUTE_METADATA_KEY: DatasetRoute(
                    route=f"teacher-{i % 2}", source_index=i % 2
                ),
            }
            for i in range(n)
        ]
        return StatefulDataLoader(
            rows, batch_size=batch_size, shuffle=False, collate_fn=lambda x: x
        )

    def make_controller(
        version_val: int,
        hold_ids: set[int],
        release: threading.Event,
        delay_first: bool,
    ):
        controller = RolloutController(
            inf_engine=Mock,
            config=InferenceEngineConfig(
                backend="sglang:d1",
                consumer_batch_size=batch_size,
                max_concurrent_rollouts=8,
                max_head_offpolicyness=1,
                request_timeout=5,
            ),
            scheduler=Mock(),
        )
        controller.enable_mopd_routing()
        controller._worker_role = "rollout"
        controller._callback_host = "127.0.0.1"
        controller._callback_port = 12345
        controller._version = version_val
        controller._choose_worker = lambda: (SimpleNamespace(id="worker"), 0)
        controller._staleness_manager = StalenessManager(
            controller,
            max_concurrent_rollouts=8,
            consumer_batch_size=batch_size,
            max_staleness=1,
        )
        inputs = {}

        async def call_engine(worker_id, method, **kwargs):
            task_id = kwargs["task_id"]
            if method == "submit":
                inputs[task_id] = kwargs["data"]
                controller._pending_futures[task_id].set_result(None)
                return task_id
            data = inputs[task_id]
            prompt_id = data["id"]
            if delay_first and prompt_id == 0:
                await asyncio.sleep(1.15)
            elif prompt_id in hold_ids:
                while not release.is_set():
                    await asyncio.sleep(0.01)
            return {
                "trajectory": {
                    "input_ids": torch.tensor([[prompt_id]]),
                    "attention_mask": torch.ones(1, 1, dtype=torch.bool),
                },
                "metrics": {"rollout/accepted": [1.0]},
            }

        controller.scheduler.async_call_engine = call_engine
        controller._dispatcher = BatchTaskDispatcher(
            max_queue_size=32,
            task_factory=controller._create_submit_callback,
            staleness_manager=controller.staleness_manager,
            consume_result=controller.consumed_metrics.consume,
            terminal_error_fn=get_workflow_result_error,
            on_task_consumed=controller._pending_prompt_tracker.on_consumed,
        )
        controller.dispatcher.initialize(logger=rollout_controller_logger)
        return controller

    release1 = threading.Event()
    c1 = make_controller(
        0, hold_ids=set(range(4, n)), release=release1, delay_first=True
    )
    dl1 = make_mopd_dataloader()
    trained_before: list[tuple[int, str]] = []
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        res = pool.submit(
            c1.prepare_batch, dl1, workflow="tests.utils.TestWorkflow"
        ).result(timeout=10)
        trained_before.extend(
            (int(t["input_ids"].flatten()[0]), t["mopd_route"]) for t in res
        )
        dl_state = dl1.state_dict()
        pending = c1.get_pending_prompts()
        assert len(pending) >= batch_size
        # Raw MOPD metadata must still be intact on saved pending prompts
        assert all(MOPD_ROUTE_METADATA_KEY in p for p in pending)
    finally:
        release1.set()
        c1.dispatcher.destroy()

    release2 = threading.Event()
    release2.set()
    c2 = make_controller(1, hold_ids=set(), release=release2, delay_first=False)
    c2.staleness_manager.on_version_recovered(1)
    c2.load_pending_prompts(pending)
    dl2 = make_mopd_dataloader()
    dl2.load_state_dict(dl_state)
    trained_after: list[tuple[int, str]] = []
    try:
        for _ in range((n // batch_size) - 1):
            res = pool.submit(
                c2.prepare_batch, dl2, workflow="tests.utils.TestWorkflow"
            ).result(timeout=10)
            trained_after.extend(
                (int(t["input_ids"].flatten()[0]), t["mopd_route"]) for t in res
            )
            c2.set_version(c2.get_version() + 1)
    finally:
        pool.shutdown(wait=True)
        c2.dispatcher.destroy()

    all_trained = trained_before + trained_after
    assert sorted(all_trained) == [(i, f"teacher-{i % 2}") for i in range(n)]


def test_recover_handler_roundtrip_persists_and_restores_pending_prompts(tmp_path):
    """RecoverHandler.dump/load persists pending prompts via RecoverInfo and restores them on recover."""
    n = 16
    batch_size = 4
    version = [0]
    config = RecoverConfig(
        experiment_name="exp_inflight",
        trial_name="trial0",
        fileroot=str(tmp_path),
        mode="on",
        freq_steps=1,
    )
    ft_spec = FinetuneSpec(
        total_train_epochs=1,
        dataset_size=n,
        train_batch_size=batch_size,
    )

    # Run 1: execute step 0 while prompts 4..7 remain in flight, then dump via RecoverHandler
    release1 = threading.Event()
    wf1 = _GatedWorkflow(
        hold_ids=set(range(4, n)),
        release_event=release1,
        delay_ids={0: 1.15},
    )
    dl1 = _make_dataloader(n, batch_size)
    exec1 = _make_executor(
        version,
        batch_size=batch_size,
        max_concurrent_rollouts=8,
        max_head_offpolicyness=1,
    )

    def _make_fake_train_engine():
        eng = Mock()
        eng.config = SimpleNamespace(
            backend="fsdp:d1", megatron=SimpleNamespace(async_save=False)
        )
        eng.save.side_effect = lambda meta: os.makedirs(meta.path, exist_ok=True)
        return eng

    def _make_stateful_mocks():
        saver = Mock()
        saver.state_dict.return_value = {"s": 1}
        evaluator = Mock()
        evaluator.state_dict.return_value = {"e": 1}
        stats_logger = Mock()
        stats_logger.state_dict.return_value = {"l": 1}
        return saver, evaluator, stats_logger

    trained_before: list[int] = []
    try:
        batch = exec1.prepare_batch(dl1, wf1)
        trained_before.extend(int(t["input_ids"].flatten()[0]) for t in batch)
        version[0] += 1

        handler1 = RecoverHandler(config, ft_spec)
        step_info = StepInfo(
            epoch=0,
            epoch_step=0,
            global_step=0,
            steps_per_epoch=n // batch_size,
        )
        saver, evaluator, stats_logger = _make_stateful_mocks()
        handler1.dump(
            _make_fake_train_engine(),
            step_info,
            saver,
            evaluator,
            stats_logger,
            dl1,
            inference_engine=exec1,
        )
    finally:
        release1.set()
        exec1.destroy()

    # Run 2: recover via RecoverHandler.load with a fresh executor & dataloader
    dl2 = _make_dataloader(n, batch_size)
    exec2 = _make_executor(
        version,
        batch_size=batch_size,
        max_concurrent_rollouts=8,
        max_head_offpolicyness=1,
    )
    # Attach set_version (WorkflowExecutor delegates engine version to inference_engine)
    exec2.set_version = lambda v: version.__setitem__(0, v)

    handler2 = RecoverHandler(config, ft_spec)
    saver2, evaluator2, stats_logger2 = _make_stateful_mocks()
    recover_info = handler2.load(
        _make_fake_train_engine(),
        saver2,
        evaluator2,
        stats_logger2,
        dl2,
        inference_engine=exec2,
        weight_update_meta=WeightUpdateMeta(type="disk"),
    )
    assert recover_info is not None
    assert len(recover_info.rollout_info.get("pending_prompts", [])) >= batch_size
    exec2.staleness_manager.on_version_recovered(version[0])

    trained_after: list[int] = []
    try:
        for _ in range((n // batch_size) - 1):
            batch = exec2.prepare_batch(dl2, _GatedWorkflow())
            trained_after.extend(int(t["input_ids"].flatten()[0]) for t in batch)
            version[0] += 1
    finally:
        exec2.destroy()

    all_trained = trained_before + trained_after
    assert sorted(all_trained) == list(range(n))
    assert len(all_trained) == n


def test_recover_handler_backward_compat_missing_rollout_info_file(tmp_path):
    """Older checkpoints without rollout_info.pkl load cleanly with empty rollout_info."""
    config = RecoverConfig(
        experiment_name="exp_compat",
        trial_name="trial0",
        fileroot=str(tmp_path),
        mode="on",
        freq_steps=1,
    )
    ft_spec = FinetuneSpec(total_train_epochs=1, dataset_size=8, train_batch_size=2)
    handler = RecoverHandler(config, ft_spec)

    engine = Mock()
    engine.config = SimpleNamespace(
        backend="fsdp:d1", megatron=SimpleNamespace(async_save=False)
    )
    engine.save.side_effect = lambda meta: os.makedirs(meta.path, exist_ok=True)
    saver = Mock(state_dict=Mock(return_value={}))
    evaluator = Mock(state_dict=Mock(return_value={}))
    stats_logger = Mock(state_dict=Mock(return_value={}))
    dl = _make_dataloader(8, 2)

    handler.dump(
        engine,
        StepInfo(epoch=0, epoch_step=0, global_step=0, steps_per_epoch=4),
        saver,
        evaluator,
        stats_logger,
        dl,
    )

    save_root = Saver.get_save_root("exp_compat", "trial0", str(tmp_path))
    source = checkpoint_pointer.resolve_checkpoint(save_root, ["default"])
    assert source is not None
    rollout_info_file = os.path.join(source.manifest, "rollout_info.pkl")
    assert os.path.exists(rollout_info_file)
    os.remove(rollout_info_file)

    loaded = RecoverInfo.load(source.manifest)
    assert loaded.rollout_info == {}

    inf = Mock()
    dl2 = _make_dataloader(8, 2)
    recovered = RecoverHandler(config, ft_spec).load(
        engine,
        saver,
        evaluator,
        stats_logger,
        dl2,
        inference_engine=inf,
        weight_update_meta=WeightUpdateMeta(type="disk"),
    )
    assert recovered is not None
    assert recovered.rollout_info == {}
    inf.load_pending_prompts.assert_not_called()


def test_recover_across_epoch_boundary_with_distributed_sampler():
    """Prefetching across an epoch boundary with DistributedSampler recovers without skips or duplicates."""
    n = 12
    batch_size = 4
    steps_per_epoch = n // batch_size  # 3 steps per epoch

    def make_dist_dl():
        sampler = DistributedSampler(
            list(range(n)), num_replicas=1, rank=0, shuffle=True, seed=42
        )
        return _make_dataloader(n, batch_size, sampler=sampler)

    # Expected prompt order for epoch 0 and epoch 1
    expected_epochs = []
    for ep in (0, 1):
        s = DistributedSampler(
            list(range(n)), num_replicas=1, rank=0, shuffle=True, seed=42
        )
        s.set_epoch(ep)
        expected_epochs.append(list(iter(s)))

    # Run 1: complete 3 steps (end of epoch 0). Delaying the last prompt of epoch 0
    # forces prefetching into epoch 1 (advancing sampler.epoch to 1). Hold any prompt
    # seen a second time (i.e. epoch 1 prompts) so they remain in flight at checkpoint.
    version = [0]
    dl1 = make_dist_dl()
    release1 = threading.Event()
    epoch0_last_id = expected_epochs[0][-1]

    class _EpochBoundaryWorkflow:
        def __init__(self):
            self._seen: set[int] = set()
            self._lock = threading.Lock()

        async def arun_episode(self, engine, data):
            prompt_id = data["id"]
            with self._lock:
                is_second_epoch = prompt_id in self._seen
                self._seen.add(prompt_id)
            if is_second_epoch:
                while not release1.is_set():
                    await asyncio.sleep(0.01)
            elif prompt_id == epoch0_last_id:
                await asyncio.sleep(1.15)
            return {
                "input_ids": torch.tensor([[prompt_id]]),
                "attention_mask": torch.ones(1, 1, dtype=torch.bool),
            }

    wf1 = _EpochBoundaryWorkflow()
    exec1 = _make_executor(
        version,
        batch_size=batch_size,
        max_concurrent_rollouts=8,
        max_head_offpolicyness=1,
        deterministic_sampling=True,
    )
    trained_before: list[int] = []
    try:
        for _ in range(steps_per_epoch):
            batch = exec1.prepare_batch(dl1, wf1)
            trained_before.extend(int(t["input_ids"].flatten()[0]) for t in batch)
            version[0] += 1
        dl_state = dl1.state_dict()
        sampler_epoch = dl1.sampler.epoch
        pending = exec1.get_pending_prompts()
        assert len(pending) > 0
    finally:
        release1.set()
        exec1.destroy()

    # Run 2: recover and finish epoch 1
    dl2 = make_dist_dl()
    dl2.load_state_dict(dl_state)
    dl2.sampler.set_epoch(sampler_epoch)
    exec2 = _make_executor(
        version,
        batch_size=batch_size,
        max_concurrent_rollouts=8,
        max_head_offpolicyness=1,
        deterministic_sampling=True,
    )
    exec2.staleness_manager.on_version_recovered(version[0])
    exec2.load_pending_prompts(pending)
    trained_after: list[int] = []
    try:
        for _ in range(steps_per_epoch):
            batch = exec2.prepare_batch(dl2, _GatedWorkflow())
            trained_after.extend(int(t["input_ids"].flatten()[0]) for t in batch)
            version[0] += 1
    finally:
        exec2.destroy()

    assert trained_before == expected_epochs[0]
    assert trained_after == expected_epochs[1]


def test_load_pending_prompts_rejects_active_inflight_tasks():
    """Restoring pending prompts while tasks are already in flight raises RuntimeError."""
    tracker = PendingPromptTracker()
    batch_iter = iter([[{"id": 0}, {"id": 1}]])
    assert tracker.acquire(0, batch_iter) == {"id": 0}
    with pytest.raises(RuntimeError, match="already in flight"):
        tracker.load_pending_prompts([{"id": 99}])


def test_pending_prompt_tracker_unit_invariants_and_remote_inf_delegation():
    """Unit tests for PendingPromptTracker edge cases and RemoteInfEngine delegation."""
    tracker = PendingPromptTracker()
    # Skips empty batches gracefully
    batch_iter = iter([[], [{"id": 10}, {"id": 11}]])
    assert tracker.acquire(1, batch_iter) == {"id": 10}
    # Releasing a failed pre-submit task removes it from in-flight
    tracker.release(1)
    assert [p["id"] for p in tracker.get_pending_prompts()] == [11]

    # RemoteInfEngine delegates cleanly before and after workflow_executor init
    engine = object.__new__(RemoteInfEngine)
    engine._workflow_executor = None
    assert engine.get_pending_prompts() == []

    fake_executor = WorkflowExecutor(
        InferenceEngineConfig(
            backend="sglang:d1",
            consumer_batch_size=2,
            max_concurrent_rollouts=2,
            max_head_offpolicyness=0,
        ),
        MagicMock(),
    )
    engine._workflow_executor = fake_executor
    engine.load_pending_prompts([{"id": 7}, {"id": 8}])
    assert engine.get_pending_prompts() == [{"id": 7}, {"id": 8}]


def _gloo_multiprocess_recover_worker(
    rank: int,
    world_size: int,
    store_path: str,
    phase: str,
    ckpt1_dir: str,
    ckpt2_dir: str,
    legacy_dir: str,
):
    import os
    import pickle

    import torch.distributed as dist

    from areal.utils.recover import RecoverInfo

    store = dist.FileStore(store_path, world_size)
    dist.init_process_group(
        backend="gloo", store=store, rank=rank, world_size=world_size
    )
    try:
        base_id = 1 if rank == 0 else 101
        if phase == "phase1_dump":
            tracker = PendingPromptTracker()
            batch_iter = iter(
                [[{"id": base_id}, {"id": base_id + 1}, {"id": base_id + 2}]]
            )
            assert tracker.acquire(0, batch_iter) == {"id": base_id}
            assert tracker.acquire(1, batch_iter) == {"id": base_id + 1}
            assert tracker.acquire(2, batch_iter) == {"id": base_id + 2}
            info = RecoverInfo(
                last_step_info=StepInfo(
                    epoch=0, epoch_step=0, global_step=0, steps_per_epoch=4
                ),
                saver_info={},
                evaluator_info={},
                stats_logger_info={},
                dataloader_info={"rank": rank, "cursor": 3},
                checkpoint_info={},
                rollout_info={"pending_prompts": tracker.get_pending_prompts()},
            )
            info.dump(ckpt1_dir)
            dist.barrier()
            if rank == 0:
                with open(os.path.join(ckpt1_dir, "rollout_info.pkl"), "rb") as f:
                    saved = pickle.load(f)
                assert [
                    [p["id"] for p in entry["pending_prompts"]] for entry in saved
                ] == [[1, 2, 3], [101, 102, 103]]

        elif phase == "phase2_recover_consume_and_dump":
            loaded = RecoverInfo.load(ckpt1_dir)
            assert loaded.dataloader_info == {"rank": rank, "cursor": 3}
            restored = loaded.rollout_info["pending_prompts"]
            assert [p["id"] for p in restored] == [base_id, base_id + 1, base_id + 2]

            tracker = PendingPromptTracker()
            tracker.load_pending_prompts(restored)
            empty_iter = iter([])
            first = tracker.acquire(10, empty_iter)
            assert first == {"id": base_id}
            tracker.release(10)

            info2 = RecoverInfo(
                last_step_info=StepInfo(
                    epoch=0, epoch_step=1, global_step=1, steps_per_epoch=4
                ),
                saver_info={},
                evaluator_info={},
                stats_logger_info={},
                dataloader_info={"rank": rank, "cursor": 3},
                checkpoint_info={},
                rollout_info={"pending_prompts": tracker.get_pending_prompts()},
            )
            info2.dump(ckpt2_dir)
            dist.barrier()
            if rank == 0:
                with open(os.path.join(ckpt2_dir, "rollout_info.pkl"), "rb") as f:
                    saved2 = pickle.load(f)
                assert [
                    [p["id"] for p in entry["pending_prompts"]] for entry in saved2
                ] == [[2, 3], [102, 103]]

        elif phase == "phase3_drain_and_legacy":
            loaded2 = RecoverInfo.load(ckpt2_dir)
            assert loaded2.dataloader_info == {"rank": rank, "cursor": 3}
            tracker = PendingPromptTracker()
            tracker.load_pending_prompts(loaded2.rollout_info["pending_prompts"])

            fresh_iter = iter([[{"id": base_id + 3}, {"id": base_id + 4}]])
            drained_ids = []
            for tid in range(4):
                item = tracker.acquire(tid, fresh_iter)
                assert item is not None
                drained_ids.append(item["id"])
                tracker.release(tid)
            assert drained_ids == [
                base_id + 1,
                base_id + 2,
                base_id + 3,
                base_id + 4,
            ]
            assert tracker.get_pending_prompts() == []

            legacy = RecoverInfo.load(legacy_dir)
            assert legacy.dataloader_info == {"rank": rank, "cursor": 3}
            assert legacy.rollout_info == {}
    finally:
        dist.destroy_process_group()


def test_multiprocess_gloo_recover_preserves_per_rank_pending_prompts(tmp_path):
    """Real 2-process Gloo collective roundtrip across fresh process restarts."""
    import shutil

    import torch.multiprocessing as mp

    ckpt1_dir = str(tmp_path / "ckpt1")
    ckpt2_dir = str(tmp_path / "ckpt2")
    legacy_dir = str(tmp_path / "legacy_ckpt")

    mp.spawn(
        _gloo_multiprocess_recover_worker,
        args=(
            2,
            str(tmp_path / "store_phase1"),
            "phase1_dump",
            ckpt1_dir,
            ckpt2_dir,
            legacy_dir,
        ),
        nprocs=2,
        join=True,
    )
    mp.spawn(
        _gloo_multiprocess_recover_worker,
        args=(
            2,
            str(tmp_path / "store_phase2"),
            "phase2_recover_consume_and_dump",
            ckpt1_dir,
            ckpt2_dir,
            legacy_dir,
        ),
        nprocs=2,
        join=True,
    )

    shutil.copytree(ckpt2_dir, legacy_dir)
    os.remove(os.path.join(legacy_dir, "rollout_info.pkl"))

    mp.spawn(
        _gloo_multiprocess_recover_worker,
        args=(
            2,
            str(tmp_path / "store_phase3"),
            "phase3_drain_and_legacy",
            ckpt1_dir,
            ckpt2_dir,
            legacy_dir,
        ),
        nprocs=2,
        join=True,
    )
