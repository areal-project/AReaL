# SPDX-License-Identifier: Apache-2.0

import sys
import uuid
from types import SimpleNamespace
from unittest.mock import Mock

import orjson
import pytest
import torch
from datasets import Dataset

from areal.dataset.packed_sft import PackedSFTDataset
from areal.infra.controller.train_controller import TrainController, _dispatch_tensors
from areal.infra.rpc import rdma_tensor_batch as transport
from areal.infra.rpc import rtensor, rtensor_publisher
from areal.infra.rpc.serialization import deserialize_value, serialize_value
from areal.trainer.sft_trainer import SFTTrainer
from areal.utils.data import collate_samples_to_list


@pytest.fixture
def trainer(monkeypatch, tmp_path):
    token = tmp_path / "token"
    token.write_text(uuid.uuid4().hex)
    monkeypatch.setenv("AREAL_SPMD_MODE", "0")
    monkeypatch.setenv("AREAL_RTENSOR_TRANSPORT", "rdma")
    monkeypatch.setenv("AREAL_RTENSOR_RDMA_TOKEN_FILE", str(token))
    monkeypatch.setattr(rtensor_publisher, "gethostip", lambda: "127.0.0.1")
    monkeypatch.setattr(
        transport, "runtime", transport.RTensorTransport(capacity=65536)
    )
    monkeypatch.setattr(rtensor, "_storage", {})
    monkeypatch.setattr(rtensor, "_storage_stats", {})
    monkeypatch.setattr(rtensor, "_fetch_buffer", {})
    monkeypatch.setattr(rtensor, "_backend", rtensor.HttpRTensorBackend())
    trainer = SFTTrainer.__new__(SFTTrainer)
    trainer._train_rdataset = trainer._valid_rdataset = trainer._publisher = None
    trainer.actor = TrainController(
        Mock(), SimpleNamespace(backend="megatron:d1"), Mock()
    )
    trainer.actor._custom_function_call = Mock()
    try:
        yield trainer
    finally:
        if trainer._publisher is not None:
            trainer._publisher.close()
        transport.runtime.shutdown()


def _batch():
    pixels = torch.arange(65536, dtype=torch.float32).reshape(-1, 128)
    return collate_samples_to_list(
        [
            dict(
                input_ids=[1, 2],
                loss_mask=[0, 1],
                segment_lengths=[2],
                multi_modal_input=[],
            ),
            dict(
                input_ids=[3, 4, 5, 6],
                loss_mask=[0, 1, 0, 1],
                segment_lengths=[2, 2],
                multi_modal_input=[
                    dict(pixel_values=pixels, image_grid_thw=[[1, 16, 32]])
                ],
            ),
        ]
    )


@pytest.mark.skipif(sys.platform != "linux", reason="RTensor SHM requires Linux")
def test_sft_rpc_round_trip(trainer):
    batch = _batch()
    pixels = batch[1]["multi_modal_input"][0]["pixel_values"]
    original = _dispatch_tensors(batch, 2)[1]
    for evaluation in (False, True):
        with trainer._rpc_batch(batch, evaluation=evaluation) as published:
            assert _dispatch_tensors(published, 2)[1] == original
            assert published[1]["segment_lengths"] is batch[1]["segment_lengths"]
            wire = orjson.dumps(serialize_value(published))
            assert len(wire) < pixels.nbytes // 10
            remote = deserialize_value(orjson.loads(wire))
            ids = rtensor.flatten_shard_ids(remote)
            assert len(ids) == 1
            assert torch.is_tensor(remote[1]["multi_modal_input"][0]["image_grid_thw"])
            local = rtensor.RTensor.localize(remote, preserve_tensor_aliases=True)
            torch.testing.assert_close(local, batch, rtol=0, atol=0)
            assert not transport.runtime.exports.live
        assert rtensor.storage_stats()["num_tensors"] == 0
        assert rtensor.fetch_buffer_stats()["num_entries"] == 0
        trainer.actor._custom_function_call.assert_any_call(
            "clear_batches", ids, rpc_meta={"broadcast": False}
        )
    assert transport.runtime.stats()["shm_bytes"] >= 2 * pixels.nbytes
    assert transport.runtime.stats().get("http_bytes", 0) == 0


@pytest.mark.skipif(sys.platform != "linux", reason="RTensor SHM requires Linux")
def test_packed_sft_preserves_image_order_and_segments(trainer):
    def image(i):
        return {"pixel_values": [[float(i)]], "image_grid_thw": [[1, 1, 1]]}

    rows = Dataset.from_dict(
        dict(
            input_ids=[[1, 2, 3], [4, 5], [6, 7]],
            loss_mask=[[0, 0, 1], [0, 1], [0, 1]],
            mm_token_type_ids=[[1, 0, 1], [0, 0], [1, 0]],
            multi_modal_input=[[image(1), image(2)], [], [image(3)]],
        )
    )
    batch = collate_samples_to_list([PackedSFTDataset(rows, 7, 1, 1)[0]])
    with trainer._rpc_batch(batch) as published:
        assert published[0]["segment_lengths"] is batch[0]["segment_lengths"]
        assert published[0]["loss_mask"] is batch[0]["loss_mask"]
        media = published[0]["multi_modal_input"][0]
        assert isinstance(media["pixel_values"], rtensor.RTensor)
        remote = deserialize_value(
            orjson.loads(orjson.dumps(serialize_value(published)))
        )
        actual = rtensor.RTensor.localize(remote, preserve_tensor_aliases=True)
        torch.testing.assert_close(actual, batch, rtol=0, atol=0)
    assert rtensor.storage_stats()["num_tensors"] == 0


def test_sft_grid_metadata_stays_inline(trainer):
    pixels = torch.arange(12, dtype=torch.uint8).view(4, 3)
    grid = torch.tensor([[1, 2, 2]])
    media = dict(
        pixel_values=pixels,
        image_grid_thw=grid,
        pixel_values_videos=pixels,
        video_grid_thw=grid,
    )
    batch = collate_samples_to_list(
        [dict(input_ids=[1, 2], loss_mask=[0, 1], multi_modal_input=[media])]
    )
    with trainer._rpc_batch(batch) as inputs:
        item = inputs[0]["multi_modal_input"][0]
        assert item["image_grid_thw"] is grid
        assert item["video_grid_thw"] is grid
        assert isinstance(item["pixel_values"], rtensor.RTensor)
        assert item["pixel_values"] is item["pixel_values_videos"]


@pytest.mark.parametrize("case", ["text", "spmd", "remote", "http"])
def test_sft_inline_paths(trainer, monkeypatch, case):
    batch = _batch()
    if case == "text":
        batch = batch[:1]
    elif case == "spmd":
        monkeypatch.setenv("AREAL_SPMD_MODE", "1")
    elif case == "remote":
        trainer._train_rdataset = object()
    else:
        monkeypatch.setenv("AREAL_RTENSOR_TRANSPORT", "http")
    with trainer._rpc_batch(batch) as inputs:
        assert inputs is batch
    assert trainer._publisher is None
    trainer.actor._custom_function_call.assert_not_called()


@pytest.mark.parametrize("remote_validation", [False, True])
def test_sft_eval_selects_transport_per_split(trainer, remote_validation):
    """Remote training must not disable publication for a local validation set."""
    trainer._train_rdataset = object()
    trainer._valid_rdataset = object() if remote_validation else None
    batch = _batch()
    trainer.valid_dataloader = [batch]
    trainer.actor.evaluate_lm = Mock()

    trainer._evaluate_fn()

    trainer.actor.evaluate_lm.assert_called_once()
    inputs = trainer.actor.evaluate_lm.call_args.args[0]
    if remote_validation:
        assert inputs is batch
        assert trainer._publisher is None
    else:
        assert isinstance(
            inputs[-1]["multi_modal_input"][0]["pixel_values"], rtensor.RTensor
        )
        assert inputs[-1]["loss_mask"] is batch[-1]["loss_mask"]
    assert rtensor.storage_stats()["num_tensors"] == 0


@pytest.mark.parametrize("failure", ["publish", "train", "cleanup"])
def test_sft_releases_only_owned_shards(trainer, monkeypatch, failure):
    backend = rtensor.get_backend()
    keep = backend.store(torch.ones(1))
    if failure == "publish":
        store = backend.store

        def fail_second(tensor):
            if rtensor.storage_stats()["num_tensors"] == 2:
                raise RuntimeError("publish")
            return store(tensor)

        monkeypatch.setattr(backend, "store", fail_second)
    elif failure == "cleanup":
        trainer.actor.clear_batches = Mock(side_effect=RuntimeError("cleanup"))
    # Use two distinct images so the second publication can fail.
    batch = _batch() + _batch()
    with pytest.raises(RuntimeError, match=failure):
        with trainer._rpc_batch(batch):
            if failure == "train":
                raise RuntimeError("train")
    assert set(rtensor._storage) == {keep}


def test_sft_timeout_survives_cleanup_failure(trainer):
    trainer.actor.clear_batches = Mock(side_effect=RuntimeError("worker unavailable"))
    with pytest.raises(TimeoutError, match="timed out") as error:
        with trainer._rpc_batch(_batch(), evaluation=True):
            raise TimeoutError("timed out")
    assert "worker unavailable" in error.value.__notes__[0]
    assert rtensor.storage_stats()["num_tensors"] == 0


def _run_shared_rpc(rank, init_method, requests):
    from datetime import timedelta

    import torch.distributed as dist
    from flask import Flask

    from areal.infra.rpc.guard import engine_blueprint as guard
    from areal.infra.rpc.guard.app import GuardState

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=45),
    )
    try:
        source = 1
        guard._node_shared_vision.node_name = f"node-{rank // 2}"
        guard._submit_to_engine_thread = lambda name, fn: fn()
        received = []
        guard._engines["actor"] = SimpleNamespace(
            is_vision_model=True,
            cpu_staged_rpc_methods={"train_lm", "evaluate_lm", "ppo_update"},
            current_data_parallel_head=lambda: source,
            cpu_model_parallel_group=dist.group.WORLD,
            train_lm=received.append,
            evaluate_lm=received.append,
            ppo_update=received.append,
        )
        app = Flask(__name__)
        app.config["guard_state"] = GuardState()
        app.register_blueprint(guard.engine_bp)
        client = app.test_client()
        backend = rtensor.get_backend()
        fetch = backend.fetch
        calls = []

        def record(shards):
            calls.extend(shard.shard_id for shard in shards)
            if rank == failing_rank:
                raise RuntimeError("injected read failure")
            return fetch(shards)

        backend.fetch = record

        def call(method):
            args, _ = requests[method]
            return client.post(
                "/call",
                json={
                    "method": method,
                    "engine_name": "actor",
                    "args": args if rank == source else [],
                    "rpc_meta": {"broadcast": True},
                },
            )

        # Non-shared inputs are fetched only by the DP head. A failed fetch
        # must leave all ranks ready for another call on the same group.
        with guard.envs.AREAL_NODE_SHARED_VISION.override("0"):
            for method in ("train_lm", "ppo_update"):
                failing_rank = source
                response = call(method)
                assert response.status_code == 500
                assert "injected read failure" in response.json["error"]
                assert not received
                failing_rank = None
                assert call(method).status_code == 200
                pixels = received.pop()[-1]["multi_modal_input"][0]["pixel_values"]
                expected = _batch()[-1]["multi_modal_input"][0]["pixel_values"]
                torch.testing.assert_close(pixels, expected, rtol=0, atol=0)
                rtensor.clear_fetch_buffer()

        shared = guard._node_shared_vision
        shared._open_vision_mapping = Mock(wraps=shared._open_vision_mapping)
        for method, readers, leaders, failing_rank in (
            ("train_lm", None, {1, 2}, 2),
            ("train_lm", None, {1, 2}, None),
            ("evaluate_lm", None, {1, 2}, None),
            # PPO also fetches non-pixel tensors on the DP head before broadcast.
            ("ppo_update", None, {1, 2}, source),
            ("ppo_update", None, {1, 2}, None),
            # One node hosts only later stages, then both host mixed stages.
            ("train_lm", {0, 1}, {1}, None),
            ("evaluate_lm", {0, 1}, {1}, None),
            ("ppo_update", {1, 3}, {1, 3}, 3),
            ("ppo_update", {1, 3}, {1, 3}, None),
            ("train_lm", {2, 3}, {2}, None),
            ("train_lm", None, {1, 2}, None),
        ):
            if rank == source:
                guard._engines["actor"].vision_pixel_ranks = (
                    None if readers is None else tuple(sorted(readers))
                )
            calls.clear()
            shared._open_vision_mapping.reset_mock()
            _, pixel_id = requests[method]
            response = call(method)
            if failing_rank is not None:
                assert response.status_code == 500
                assert "injected read failure" in response.json["error"]
                if failing_rank == source:
                    assert "Vision input preparation failed" in response.json["error"]
                    assert not shared._open_vision_mapping.called
                assert not received
                continue
            assert response.status_code == 200, response.json
            # One fetch per node, even for two references to the same RL image.
            assert calls.count(pixel_id) == int(rank in leaders)
            reads = readers is None or rank in readers
            assert shared._open_vision_mapping.call_count == int(reads)
            stats = rtensor.fetch_buffer_matching_stats([pixel_id])
            assert stats["matching_entries"] == 0
            batch = received.pop()
            images = batch[-1]["multi_modal_input"]
            pixels = images[0].get("pixel_values")
            expected = _batch()
            if method == "ppo_update":
                expected = expected[-1:]
                expected[0]["multi_modal_input"] *= 2
                if reads:
                    assert pixels is images[1]["pixel_values"]
            if not reads:
                for image in expected[-1]["multi_modal_input"]:
                    image.pop("pixel_values", None)
            torch.testing.assert_close(batch, expected, rtol=0, atol=0)
            rtensor.clear_fetch_buffer()
            if readers is not None:
                continue
            dist.barrier()
            if rank % 2 == 0:
                pixels[0, 0] = rank + 1
            dist.barrier()
            assert pixels[0, 0].item() == (1 if rank < 2 else 3)
        assert transport.runtime.stats().get("http_bytes", 0) == 0
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
@pytest.mark.ci
@pytest.mark.skipif(sys.platform != "linux", reason="RTensor SHM requires Linux")
def test_shared_vision_rpc_fetches_once_per_node_and_recovers(
    trainer, monkeypatch, tmp_path
):
    shared = tmp_path / "shared"
    shared.mkdir()
    monkeypatch.setenv("AREAL_NODE_SHARED_VISION", "1")
    monkeypatch.setenv("AREAL_VISION_SHM_DIR", str(shared))
    with trainer._rpc_batch(_batch()) as sft:
        row = _batch()[-1]
        row["multi_modal_input"] *= 2
        rl = rtensor.RTensor.remotize(
            [row], trainer._publisher.address, preserve_tensor_aliases=True
        )
        requests = {
            method: (
                serialize_value([batch]),
                batch[-1]["multi_modal_input"][0]["pixel_values"].shard.shard_id,
            )
            for method, batch in (("train_lm", sft), ("ppo_update", rl))
        }
        requests["evaluate_lm"] = requests["train_lm"]
        torch.multiprocessing.spawn(
            _run_shared_rpc,
            args=(f"file://{tmp_path / 'gloo'}", requests),
            nprocs=4,
        )
        trainer.actor.clear_batches(rl)
    assert not list(shared.iterdir())
    assert not transport.runtime.exports.live
    assert rtensor.storage_stats()["num_tensors"] == 0
