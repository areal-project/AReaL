# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from datasets import Dataset

from areal.dataset.packed_sft import (
    PackIndexDataset,
    packed_sft_microbatches,
    plan_packs,
)
from areal.utils.data import (
    align_mb_list_sequences,
    collate_samples_to_list,
    concat_batch,
)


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
    assert run._packed_dataset is None
    for _ in range(2):
        batches = list(run.train_dataloader)
        assert list(map(len, batches)) == [4, 4, 2]
        assert [int(x["input_ids"][0, 0]) for b in batches for x in b] == list(
            range(10)
        )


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
