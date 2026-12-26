# SPDX-License-Identifier: Apache-2.0

import pytest
from datasets import Dataset

from areal.dataset.packed_sft import (
    PackedSFTDataset,
    PackSampler,
)
from areal.utils.data import (
    collate_samples_to_list,
    concat_batch,
)


@pytest.mark.parametrize("size", [1, 2, 3, 5, 8, 13, 16, 31, 421])
def test_pack_permutation_is_bijective(size):
    from areal.dataset.packed_sft import _permuted_index

    assert sorted(_permuted_index(i, size, 12346) for i in range(size)) == list(
        range(size)
    )


@pytest.mark.parametrize("types", [None, [0, 1, 0], [[0, 1, 0]]])
def test_optional_token_types(types):
    rows = Dataset.from_dict(
        dict(input_ids=[[4, 5, 6]], loss_mask=[[0, 1, 1]], mm_token_type_ids=[types])
    )
    item = PackedSFTDataset(rows, 16, 16, 1)[0]
    if types is None:
        assert "mm_token_type_ids" not in item
    else:
        assert item["mm_token_type_ids"].tolist() == [0, 1, 0]


def test_mixed_missing_token_types():
    rows = Dataset.from_dict(dict(input_ids=[[1], [2]], mm_token_type_ids=[None, [0]]))
    with pytest.raises(ValueError, match="all rows or none"):
        PackedSFTDataset(rows, 16, 16, 1)


@pytest.mark.parametrize("lengths", [[111, 113], [113, 111]])
def test_default_placement_accounts_for_padding(lengths):
    rows = Dataset.from_dict({"input_ids": [[i] * n for i, n in enumerate(lengths)]})
    ds = PackedSFTDataset(rows, 224, 16, 1)
    assert sorted(ds.packs) == [[0], [1]]
    assert ds.lengths == lengths
    with pytest.raises(ValueError, match="240 aligned tokens"):
        PackedSFTDataset(rows, 224, 16, 1, fixed_pack_token_budget=224)


def test_segments_follow_fixed_pack_order():
    rows = [[1, 2, 3], [4, 5], [6, 7], [8, 9, 10], [11, 12]]
    data = Dataset.from_dict(
        dict(input_ids=rows, loss_mask=[[0] + [1] * (len(r) - 1) for r in rows])
    )
    ds = PackedSFTDataset(data, 16, 4, 2, fixed_pack_token_budget=10)
    assert len(ds) == 2
    batch, _ = concat_batch(collate_samples_to_list([ds[0], ds[1]]))
    assert batch["segment_lengths"].sum() == 12
    assert sorted(sum(ds.packs, [])) == list(range(len(rows)))
    for i, group in enumerate(ds.packs):
        assert ds[i]["input_ids"].tolist() == [v for j in group for v in rows[j]]
        assert ds[i]["segment_lengths"].tolist() == [len(rows[j]) for j in group]


def test_default_packing_completes_batch_from_next_pass():
    lengths = [128, 128, 128, 80, 48, 48, 48, 32, 32]
    data = Dataset.from_dict({"input_ids": [[1] * n for n in lengths]})
    ds = PackedSFTDataset(data, 144, 16, 5, seed=12345)
    assert len(ds) == 6
    sampler = PackSampler(ds, 1, 0)
    assert len(sampler) == len(list(sampler)) == 10
    assert sorted(sum(ds.packs, [])) == list(range(len(lengths)))
    assert list(sampler)[:6] == list(range(6))


def test_default_placement_keeps_every_row_within_budget():
    import random

    from areal.dataset.packed_sft import _fixed_packs
    from areal.utils.math import align

    rng = random.Random(12345)
    for _ in range(80):
        alignment = rng.choice([1, 16, 32, 128])
        budget = alignment * rng.randint(1, 32)
        lengths = [rng.randint(1, budget) for _ in range(rng.randint(1, 65))]
        packs = _fixed_packs(lengths, rng.randint(1, 12), 42, None, alignment, budget)
        assert sorted(i for pack in packs for i in pack) == list(range(len(lengths)))
        assert all(
            sum(align(lengths[i], alignment) for i in pack) <= budget for pack in packs
        )


def test_pack_window_size_controls_boundaries():
    # All rows fit together, so only the window limits membership.
    data = Dataset.from_dict({"input_ids": [[i, i] for i in range(9)]})
    default = PackedSFTDataset(data, 32, 1, 1)
    assert [len(pack) for pack in default.packs] == [8, 1]
    assert default.packs == PackedSFTDataset(data, 32, 1, 1, window_size=8).packs
    smaller = PackedSFTDataset(data, 32, 1, 1, window_size=4)
    assert [len(pack) for pack in smaller.packs] == [4, 4, 1]
    assert sorted(sum(smaller.packs, [])) == list(range(9))


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_pack_window_size(size):
    data = Dataset.from_dict({"input_ids": [[1, 2]]})
    with pytest.raises(ValueError, match="window_size"):
        PackedSFTDataset(data, 32, 1, 1, window_size=size)


def test_pack_images_follow_sample_order():
    def image(i):
        return {"pixel_values": [[float(i)]], "image_grid_thw": [[1, 1, 1]]}

    dataset = Dataset.from_dict(
        dict(
            input_ids=[[1, 2], [3, 4], [5, 6]],
            loss_mask=[[0, 1]] * 3,
            multi_modal_input=[[image(1), image(2)], [], [image(3)]],
        )
    )
    pack = PackedSFTDataset(dataset, 6, 1, 1)[0]
    assert pack["multi_modal_input"]["pixel_values"].flatten().tolist() == [1, 2, 3]
    assert pack["multi_modal_input"]["image_grid_thw"].shape == (3, 3)
    assert pack["loss_mask"].tolist() == [False, True] * 3


@pytest.mark.parametrize("mixed", [False, True])
def test_reject_video_before_packing(mixed):
    item = {"pixel_values_videos": [[1.0]], "video_grid_thw": [[1, 1, 1]]}
    if mixed:
        item.update(pixel_values=[[2.0]], image_grid_thw=[[1, 1, 1]])
    data = Dataset.from_dict(dict(input_ids=[[1, 2]], multi_modal_input=[[item]]))
    with pytest.raises(ValueError, match="video"):
        PackedSFTDataset(data, 8, 1, 1)


def test_reject_top_level_video_before_packing():
    rows = Dataset.from_dict(dict(input_ids=[[1, 2]], video_grid_thw=[[[1, 1, 1]]]))
    with pytest.raises(ValueError, match="video"):
        PackedSFTDataset(rows, 8, 1, 1)


def test_epoch_shuffles_packs_not_rows():
    data = Dataset.from_dict(dict(input_ids=[[i] * 5 for i in range(5)]))
    ds = PackedSFTDataset(data, 8, 4, 6, seed=12345)
    sampler = PackSampler(ds, 1, 0)
    assert list(sampler) == [0, 1, 2, 3, 4, 1]
    with pytest.raises(ValueError, match="nonnegative"):
        sampler.set_epoch(-1)
    sampler.set_epoch(1)
    assert list(sampler)[:4] == [2, 3, 0, 4]
    for epoch in (8, 0, 1, 8):
        sampler.set_epoch(epoch)
        for rank in range(2):
            resumed = PackSampler(ds, 2, rank)
            resumed.set_epoch(epoch)
            assert list(resumed) == list(sampler)[rank::2]
    assert ds.packs == [[2], [1], [3], [4], [0]]


def test_fixed_pack_padding_budget():
    data = Dataset.from_dict(dict(input_ids=[[1] * 5, [2] * 3, [3] * 2]))
    with pytest.raises(ValueError, match="12 aligned tokens"):
        PackedSFTDataset(data, 8, 4, 2, fixed_pack_token_budget=8)
    ds = PackedSFTDataset(data, 12, 4, 2, fixed_pack_token_budget=8)
    assert ds.packs == [[0, 1], [2]]
    with pytest.raises(ValueError, match="fit"):
        PackedSFTDataset(data, 12, 4, 2, fixed_pack_token_budget=4)
