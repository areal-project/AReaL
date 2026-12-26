# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from datasets import Dataset

from areal.api import FinetuneSpec
from areal.api.alloc_mode import ModelAllocation
from areal.api.cli_args import MicroBatchSpec, TrainDatasetConfig
from areal.dataset.packed_sft import (
    PackedSFTReader,
    PackIndexDataset,
    PackSchedule,
    packed_sft_microbatches,
    plan_packs,
)
from areal.infra.controller.train_controller import _dispatch_tensors, _item_weight
from areal.infra.rpc.rtensor import RTensor, TensorShardInfo
from areal.trainer.sft_trainer import (
    _prepare_train_dataset,
    _restore_sampler_epoch_for_recovery,
)
from areal.utils.data import (
    align_mb_list_sequences,
    collate_samples_to_list,
    concat_batch,
    cycle_dataloader,
)
from areal.utils.dataloader import create_dataloader
from areal.utils.training_metrics import TrainingMetrics


@pytest.mark.parametrize("controller", [True, False])
def test_ordinary_sft_counts_trajectories_with_model_options(
    tmp_path, monkeypatch, controller
):
    from areal.trainer import sft_trainer as trainer

    csv = tmp_path / "placement.csv"
    csv.write_text("placement snapshot")
    config = Mock(
        actor=SimpleNamespace(backend="megatron:d1"),
        total_train_epochs=5,
        valid_dataset=None,
        train_dataset=SimpleNamespace(
            batch_size=4,
            num_workers=0,
            shuffle=False,
            drop_last=False,
            dataset_kwargs=dict(supervised_lm_head=True, expert_placement=str(csv)),
        ),
    )
    actor = Mock(data_parallel_rank=0, data_parallel_world_size=1)
    monkeypatch.setattr(trainer, "is_single_controller", lambda: controller)
    monkeypatch.setattr(trainer.logging, "setup_file_logging", Mock())
    monkeypatch.setattr(trainer.seeding, "set_random_seed", Mock())
    monkeypatch.setattr(
        trainer, "load_hf_processor_and_tokenizer", lambda _: (None, None)
    )
    monkeypatch.setattr(trainer.SFTTrainer, "_init_scheduler", Mock())
    monkeypatch.setattr(trainer.SFTTrainer, "_create_actor", lambda *_: actor)
    monkeypatch.setattr(trainer.SFTTrainer, "_config_perf_tracer", Mock())
    for name in ("Evaluator", "Saver", "RecoverHandler", "StatsLogger"):
        monkeypatch.setattr(trainer, name, Mock())
    monkeypatch.setattr(trainer.dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(trainer.dist, "get_global_rank", lambda group, rank: 0)
    broadcast = Mock()
    monkeypatch.setattr(trainer.dist, "broadcast_object_list", broadcast)
    # No Arrow backing or prepacking. The last two samples form a short batch.
    dataset = [dict(input_ids=[i, i + 1], loss_mask=[0, 1]) for i in range(10)]
    run = trainer.SFTTrainer(config, dataset)
    spec = actor.initialize.call_args.kwargs["ft_spec"]
    assert spec.is_sft and not spec.packed_sft_files and spec.supervised_lm_head
    assert spec.expert_placement_csv == csv.read_text()
    assert broadcast.call_count == int(not controller)
    assert spec.steps_per_epoch == 3 and spec.total_train_steps == 15
    assert run.train_dataloader.dataset is dataset
    for _ in range(2):
        batches = list(run.train_dataloader)
        assert list(map(len, batches)) == [4, 4, 2]
        assert [int(x["input_ids"][0, 0]) for b in batches for x in b] == list(
            range(10)
        )


def test_prepacked_trainer_checks_actual_dp_before_creating_workers(monkeypatch):
    from areal.trainer import sft_trainer as trainer

    config = Mock(
        actor=SimpleNamespace(
            backend="megatron:(attn:d2p4t4c1|ffn:d1p4t1e8)",
            mb_spec=MicroBatchSpec(max_tokens_per_mb=256),
        ),
        train_dataset=SimpleNamespace(batch_size=3, dataset_kwargs={"packing": True}),
    )
    monkeypatch.setattr(trainer, "is_single_controller", lambda: True)
    monkeypatch.setattr(trainer.logging, "setup_file_logging", Mock())
    monkeypatch.setattr(trainer.StatsLogger, "get_log_path", Mock())
    monkeypatch.setattr(trainer.seeding, "set_random_seed", Mock())
    monkeypatch.setattr(
        trainer, "load_hf_processor_and_tokenizer", lambda _: (None, None)
    )
    monkeypatch.setattr(trainer.SFTTrainer, "_init_scheduler", Mock())
    create_actor = Mock()
    monkeypatch.setattr(trainer.SFTTrainer, "_create_actor", create_actor)
    with pytest.raises(ValueError, match=r"batch size \(3\).*DP size \(2\)"):
        trainer.SFTTrainer(config, [])
    create_actor.assert_not_called()


def test_packed_dispatch_balances_tokens_and_preserves_single_replica_order():
    # Row 1 deliberately occurs twice. Dispatch must preserve every
    # occurrence, even when the row IDs happen to match a different pack.
    items = collate_samples_to_list(
        [
            dict(sft_pack_indices=[0], sft_row_lengths=[96]),
            dict(sft_pack_indices=[1, 2], sft_row_lengths=[6, 10]),
            dict(sft_pack_indices=[3], sft_row_lengths=[80]),
            dict(sft_pack_indices=[1, 4], sft_row_lengths=[6, 26]),
        ]
    )
    assert [_item_weight(item) for item in items] == [96, 16, 80, 32]
    assert _dispatch_tensors(items, 1)[1] == [[1, 3, 0, 2]]
    shards, indices = _dispatch_tensors(items, 2)
    assert indices == [[0, 1], [2, 3]]
    for shard in shards:
        batch, _ = concat_batch(shard)
        batch["sft_row_lengths"][~batch["attention_mask"]] = 999
        assert _item_weight(batch) == 112
        metrics = TrainingMetrics(lambda n: n * n)
        with metrics.measure(batch, lambda: None):
            pass
        result = metrics.export(dp_group=None, timing_group=None)
        assert result["train_perf/tokens"] == 112
        assert result["train_perf/estimated_flops"] == sum(
            int(n) ** 2 for item in shard for n in item["sft_row_lengths"][0]
        )
    with pytest.raises(ValueError, match="divisible by DP"):
        _dispatch_tensors(items[:3], 2)


def test_pack_dispatch_checks_local_lengths_and_never_fetches_remote_tensors():
    item = dict(
        sft_pack_indices=torch.tensor([[0, 1]]), attention_mask=torch.tensor([[1, 0]])
    )
    with pytest.raises(ValueError, match="sft_row_lengths"):
        _item_weight(item)
    item["sft_row_lengths"] = torch.tensor([[96]])
    with pytest.raises(ValueError, match="same shape"):
        _item_weight(item)
    remote = RTensor(
        shard=TensorShardInfo(shard_id="lengths", node_addr="node:1"),
        data=torch.empty(1, 2, device="meta"),
    )
    item["sft_row_lengths"] = remote
    assert _item_weight(item) == 1
    item["attention_mask"] = remote
    assert _item_weight(item) == 2


def test_reader_keeps_images_lazy_and_row_zero_valid(tmp_path, monkeypatch):
    from areal.dataset import packed_sft

    Dataset.from_dict(
        dict(input_ids=[[1, 2, 3], [4, 5]], loss_mask=[[0, 1, 1], [0, 1]])
    ).save_to_disk(str(tmp_path))
    files = tuple(str(p) for p in tmp_path.glob("*.arrow"))
    reader = PackedSFTReader(files, alignment=4)
    load = Mock(return_value={"image_grid_thw": torch.tensor([[1, 2, 2]])})
    monkeypatch.setattr(packed_sft, "load_pack_vision", load)
    batch = dict(
        sft_pack_indices=torch.tensor([[1, 0, 0]]),
        attention_mask=torch.tensor([[1, 1, 0]]),
    )
    batches = reader.microbatches(
        batch,
        MicroBatchSpec(max_tokens_per_mb=16),
        pack_align_to=8,
        preferred_pack_align_to=None,
    )
    source = next(iter(batches))
    assert source.orig_mb["input_ids"].tolist() == [4, 5, 1, 2, 3]
    assert source.padded_mb["cu_seqlens"].tolist() == [0, 4, 8]
    assert "sft_pack_indices" not in source.orig_mb
    load.assert_not_called()
    for pixels in (False, True):
        planner = Mock() if pixels else None
        item = reader.prepare_vision(source, pixels=pixels, plan_vision=planner)
        load.assert_called_with(files, [1, 0], pixels=pixels, plan_vision=planner)
        assert "sft_pack_indices" not in item.padded_mb
        assert "image_grid_thw" in item.padded_mb
        assert "image_grid_thw" not in source.padded_mb
        assert source.padded_mb["sft_pack_indices"] == [1, 0]


def test_full_batches_keep_each_row_once(tmp_path):
    rows = [[1, 2, 3], [4, 5], [6, 7], [8, 9, 10], [11, 12]]
    Dataset.from_dict(
        dict(input_ids=rows, loss_mask=[[0] + [1] * (len(r) - 1) for r in rows])
    ).save_to_disk(str(tmp_path))
    ds = PackIndexDataset(str(tmp_path), 16, 4, 2)
    assert len(ds) == 2
    batch, _ = concat_batch(collate_samples_to_list([ds[0], ds[1]]))
    assert batch["sft_row_lengths"][batch["attention_mask"].bool()].sum() == 12
    batches, groups = packed_sft_microbatches(
        batch, str(tmp_path), SimpleNamespace(max_tokens_per_mb=16), 4
    )
    assert sorted(groups[0] + groups[1]) == list(range(len(rows)))
    align_mb_list_sequences(batches, seq_align_to=4, pack_align_to=8)
    for mb in batches.padded_mbs:
        assert len(mb["input_ids"]) % 8 == 0
        for a, b in zip(mb["cu_seqlens"][:-1], mb["cu_seqlens"][1:], strict=True):
            assert not mb["input_token_loss_mask"][a]
            assert not mb["loss_mask"][b - 1]
            assert torch.equal(
                mb["loss_mask"][a:b], mb["input_token_loss_mask"][a:b].roll(-1)
            )


def test_no_silent_truncation():
    with pytest.raises(ValueError):
        plan_packs([3, 17], 16, 4, 1)
    with pytest.raises(ValueError):
        plan_packs([3], 16, 4, 2)


@pytest.mark.parametrize("fixed", [False, True])
def test_shuffle_before_window_packing_replays_unequal_epochs(tmp_path, fixed):
    # Four-row windows naturally produce 9, 8, 9, 8 packs across the four seeds.
    lengths = [8, 7, 6, 5, 5, 4, 3, 2, 2, 2, 2, 2, 1]
    Dataset.from_dict(
        dict(input_ids=[[i] * (16 * n) for i, n in enumerate(lengths)])
    ).save_to_disk(str(tmp_path))
    options = dict(pack_window_size=4)
    if fixed:
        options["fixed_pack_token_budget"] = 128
    config = TrainDatasetConfig(
        batch_size=4, shuffle=True, num_workers=0, dataset_kwargs=options
    )
    run = SimpleNamespace(
        train_dataset=config,
        actor=SimpleNamespace(mb_spec=MicroBatchSpec(max_tokens_per_mb=128)),
        seed=0,
        total_train_epochs=4,
    )

    def loader(rank=0, replicas=1):
        from datasets import load_from_disk

        index, _ = _prepare_train_dataset(
            load_from_disk(str(tmp_path)), run, ModelAllocation.from_str("megatron:d2")
        )
        assert index.epoch_steps == (3, 2, 3, 2)
        return create_dataloader(
            index, rank, replicas, config, collate_fn=collate_samples_to_list
        )

    def pack_ids(batch):
        return [item["sft_pack_indices"].flatten().tolist() for item in batch]

    dl = loader()
    stream = cycle_dataloader(dl)
    reference = []
    checkpoints = []
    for epoch, count in enumerate(dl.dataset.epoch_steps):
        rows = []
        for step in range(count):
            batch = pack_ids(next(stream))
            assert len(batch) == 4 and len(dl) == count
            assert all(pack and sum(lengths[i] for i in pack) <= 8 for pack in batch)
            rows.extend(sum(batch, []))
            reference.append(batch)
            if step == 0 or step == count - 1:
                checkpoints.append((len(reference), epoch, dl.state_dict()))
        order = np.random.RandomState(epoch).permutation(len(rows))
        assert sorted(rows) == list(range(len(lengths)))
        for start in range(0, len(rows), 4):
            assert sorted(rows[start : start + 4]) == sorted(order[start : start + 4])
    for start, epoch, state in checkpoints:
        restored = loader()
        restored.load_state_dict(state)
        _restore_sampler_epoch_for_recovery(
            restored, SimpleNamespace(last_step_info=SimpleNamespace(epoch=epoch))
        )
        resumed = cycle_dataloader(restored)
        assert [pack_ids(next(resumed)) for _ in reference[start:]] == reference[start:]
    for rank in range(2):
        local = cycle_dataloader(loader(rank, 2))
        for batch in reference:
            assert pack_ids(next(local)) == batch[rank::2]


def test_shuffled_windows_reject_impossible_batch_counts():
    for steps in (1, 4):
        with pytest.raises(ValueError, match="without skipping or repeating"):
            PackSchedule(
                [5] * 5,
                8,
                1,
                2,
                window_size=3,
                batches_per_epoch=steps,
                shuffle_epochs=2,
            )
    with pytest.raises(ValueError, match="without skipping or repeating"):
        PackSchedule([5] * 5, 8, 1, 2, window_size=3, shuffle_epochs=2)
    plan = PackSchedule(
        [2] * 8, 16, 1, 2, window_size=8, batches_per_epoch=3, shuffle_epochs=2
    )
    assert plan.epoch_steps == (3, 3)
    assert len(plan.packs) == 6 and sorted(sum(plan.packs, [])) == list(range(8))


def test_epoch_schedule_drives_optimizer_saves_and_evaluation(tmp_path):
    from areal.api.cli_args import EvaluatorConfig, SaverConfig
    from areal.infra.rpc.serialization import deserialize_value, serialize_value
    from areal.utils.evaluator import Evaluator
    from areal.utils.saver import Saver

    spec = FinetuneSpec(4, 12, 4, is_sft=True, epoch_steps=(3, 2, 3, 2))
    spec = deserialize_value(serialize_value(spec))
    assert spec.total_train_steps == 10
    config = dict(
        experiment_name="exp", trial_name="trial", fileroot=str(tmp_path), freq_epochs=1
    )
    saver = Saver(SaverConfig(**config), spec)
    evaluator = Evaluator(EvaluatorConfig(**config), spec)
    saves, evaluations = [], []
    global_step = 0
    for epoch in range(4):
        for step in range(spec.steps_in_epoch(epoch)):
            if saver._should_save(epoch, step, global_step):
                saves.append(global_step)
            evaluator.evaluate(
                lambda: evaluations.append(global_step), epoch, step, global_step
            )
            global_step += 1
    assert evaluations == saves == [2, 4, 7, 9]
    with pytest.raises(ValueError, match="one positive"):
        FinetuneSpec(4, 12, 4, epoch_steps=(3, 2))


def test_cp_vision_selects_whole_images_and_backpropagates():
    from areal.models.mcore.ling_vision import local_image_features

    pixels = torch.arange(24, dtype=torch.float32).reshape(-1, 1).requires_grad_()
    grid = torch.tensor([[1, 2, 4], [1, 2, 4], [1, 2, 4]])
    mask = torch.tensor([0, 1, 1, 0, 1, 1, 0, 1, 1, 0], dtype=torch.bool)

    def encode(x, g):
        assert len(g) == 2
        return x.view(-1, 4).sum(1, keepdim=True)

    where, features = local_image_features(
        encode, pixels, grid, 2, mask, torch.tensor([0, 2, 7, 9])
    )
    assert where.tolist() == [1, 2]
    assert features.flatten().tolist() == [22, 70]
    features.sum().backward()
    assert pixels.grad.view(-1, 4).sum(1).tolist() == [0, 4, 0, 0, 4, 0]


def test_windowed_pack_stream_resume(tmp_path):
    rows = [[1] * n for n in [4, 3, 6, 2, 5]]
    Dataset.from_dict(dict(input_ids=rows)).save_to_disk(str(tmp_path))
    ds = PackIndexDataset(
        str(tmp_path), 8, 2, 2, window_size=4, batches_per_epoch=1, seed=12345
    )
    # First permutation [0,4,3,1,2], second [2,1,3,0,4]. Windows span passes.
    assert ds.packs == [[4, 3], [0, 1]]
    ds.set_epoch(1)
    second = ds.packs
    assert second == [[2, 3], [2]]
    ds.set_epoch(0)
    assert ds.packs == [[4, 3], [0, 1]]
    ds.set_epoch(1)
    assert ds.packs == second
    ds.set_epoch(4)
    fourth = ds.packs
    ds.set_epoch(0)
    for i in range(1, 5):
        ds.set_epoch(i)
    assert ds.packs == fourth


def test_fixed_windows_shuffle_packs_not_rows(tmp_path):
    Dataset.from_dict(dict(input_ids=[[i] * 5 for i in range(5)])).save_to_disk(
        str(tmp_path)
    )
    ds = PackIndexDataset(
        str(tmp_path),
        8,
        4,
        3,
        window_size=4,
        batches_per_epoch=2,
        fixed_pack_token_budget=8,
        seed=12345,
    )
    # Initial shuffle is [0,4,3,1,2]. Equal lengths pop from the right.
    # The partial window is sealed, then the next pass uses [1,2,3,0,4].
    assert ds.packs == [[1], [3], [4], [0], [2], [3]]
    ds.set_epoch(1)
    assert ds.packs[:4] == [[4], [0], [1], [2]]
    first_plan = ds.packs
    ds.set_epoch(1)
    assert ds.packs is first_plan
    ds.set_epoch(8)
    resumed = ds.packs
    ds.set_epoch(0)
    for epoch in range(1, 9):
        ds.set_epoch(epoch)
    assert ds.packs == resumed


def test_fixed_pack_padding_budget(tmp_path):
    Dataset.from_dict(dict(input_ids=[[1] * 5, [2] * 3, [3] * 2])).save_to_disk(
        str(tmp_path)
    )
    opts = dict(window_size=8, batches_per_epoch=1, fixed_pack_token_budget=8)
    with pytest.raises(ValueError, match="12 aligned tokens"):
        PackIndexDataset(str(tmp_path), 8, 4, 2, **opts)
    ds = PackIndexDataset(str(tmp_path), 12, 4, 2, **opts)
    assert ds.packs == [[0, 1], [2]]
    with pytest.raises(ValueError, match="fit"):
        PackIndexDataset(
            str(tmp_path), 12, 4, 2, **{**opts, "fixed_pack_token_budget": 4}
        )


def test_implicit_epoch_size_matches_explicit_across_wraparound(tmp_path):
    Dataset.from_dict(dict(input_ids=[[i] * 5 for i in range(5)])).save_to_disk(
        str(tmp_path)
    )
    opts = dict(window_size=4, fixed_pack_token_budget=8, seed=12345)
    implicit = PackIndexDataset(str(tmp_path), 8, 4, 3, **opts)
    explicit = PackIndexDataset(str(tmp_path), 8, 4, 3, batches_per_epoch=2, **opts)
    assert len(implicit) == 6
    for epoch in (0, 1, 9, 2):
        implicit.set_epoch(epoch)
        explicit.set_epoch(epoch)
        assert implicit.packs == explicit.packs
    with pytest.raises(ValueError, match="positive"):
        PackIndexDataset(str(tmp_path), 8, 4, 3, batches_per_epoch=0, **opts)


@pytest.mark.parametrize("fixed_budget", [None, 8])
@pytest.mark.parametrize("checkpoint_step", [1, 2, 3, 4])
def test_packed_loader_recovery_replays_dp_shards(
    tmp_path, fixed_budget, checkpoint_step
):
    # Seven single-row packs cross a pass boundary in a two-step epoch.
    rows = [[i] * n for i, n in enumerate([5, 6, 7, 8, 6, 7, 8])]
    Dataset.from_dict(dict(input_ids=rows)).save_to_disk(str(tmp_path))

    def make_loader():
        index = PackIndexDataset(
            str(tmp_path),
            8,
            4,
            4,
            window_size=4,
            batches_per_epoch=2,
            fixed_pack_token_budget=fixed_budget,
            seed=12345,
        )
        config = TrainDatasetConfig(
            batch_size=4, shuffle=False, num_workers=0, drop_last=False
        )
        return create_dataloader(
            index, 0, 1, config, collate_fn=collate_samples_to_list
        )

    def dispatch(batch):
        rows = [item["sft_pack_indices"].flatten().tolist() for item in batch]
        return rows, _dispatch_tensors(batch, 2)[1]

    loader = make_loader()
    stream = cycle_dataloader(loader)
    prefix = [dispatch(next(stream)) for _ in range(checkpoint_step)]
    state = loader.state_dict()
    epoch = loader.sampler.epoch
    expected = [dispatch(next(stream)) for _ in range(6 - checkpoint_step)]
    # Guard against replaying epoch zero on both sides.
    all_steps = prefix + expected
    assert all_steps[:2] != all_steps[2:4]

    restored = make_loader()
    restored.load_state_dict(state)
    _restore_sampler_epoch_for_recovery(
        restored, SimpleNamespace(last_step_info=SimpleNamespace(epoch=epoch))
    )
    resumed = cycle_dataloader(restored)
    assert [dispatch(next(resumed)) for _ in expected] == expected


def test_packed_spmd_samplers_keep_strided_shards_across_epochs(tmp_path):
    Dataset.from_dict(dict(input_ids=[[i] * 5 for i in range(7)])).save_to_disk(
        str(tmp_path)
    )
    config = TrainDatasetConfig(batch_size=4, shuffle=False, num_workers=0)
    options = dict(window_size=4, fixed_pack_token_budget=8, seed=12345)
    reference = PackIndexDataset(str(tmp_path), 8, 4, 4, **options)
    for rank in range(2):
        local = PackIndexDataset(str(tmp_path), 8, 4, 4, **options)
        loader = create_dataloader(
            local, rank, 2, config, collate_fn=collate_samples_to_list
        )
        stream = cycle_dataloader(loader)
        for epoch in range(3):
            reference.set_epoch(epoch)
            rows = [
                item["sft_pack_indices"].flatten().tolist()
                for _ in range(len(loader))
                for item in next(stream)
            ]
            assert rows == reference.packs[rank::2]


def test_preferred_fp8_alignment_respects_short_packs_and_budget(tmp_path):
    # TP8 CP1. The extra tail fits on the first pack. The second crosses
    # the budget after row alignment, and the third would grow by 33%.
    lengths = [5001, 5095, 131065, 131079, 2276, 1024]
    rows = [[i + 1] * n for i, n in enumerate(lengths)]
    Dataset.from_dict(
        dict(input_ids=rows, loss_mask=[[0] + [1] * (n - 1) for n in lengths])
    ).save_to_disk(str(tmp_path))
    batch = dict(
        sft_pack_indices=torch.tensor([[0, 1], [2, 3], [4, 0], [5, 0]]),
        attention_mask=torch.tensor([[1, 1], [1, 1], [1, 0], [1, 0]]),
    )
    batches, groups = packed_sft_microbatches(
        batch, str(tmp_path), SimpleNamespace(max_tokens_per_mb=262400), 16
    )
    align_mb_list_sequences(
        batches, seq_align_to=16, pack_align_to=128, preferred_pack_align_to=1024
    )
    assert batches.padded_to_lengths == [10240, 262272, 2304, 1024]
    assert groups == [[0, 1], [2, 3], [4], [5]]
    for item in batches:
        cu = item.padded_mb["cu_seqlens"]
        assert cu.numel() == item.old_cu_seqlens.numel()
        assert (cu.diff() % 16 == 0).all()
        for key in ("input_ids", "loss_mask", "input_token_loss_mask"):
            for a, b, x, y in zip(
                cu[:-1],
                cu[1:],
                item.old_cu_seqlens[:-1],
                item.old_cu_seqlens[1:],
                strict=True,
            ):
                actual = item.padded_mb[key][a:b]
                assert torch.equal(actual[: y - x], item.orig_mb[key][x:y])
                assert not actual[y - x :].any()
