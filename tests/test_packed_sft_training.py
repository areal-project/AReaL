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


def _text_dataset(rows):
    return Dataset.from_dict(
        dict(input_ids=rows, loss_mask=[[0] + [1] * (len(row) - 1) for row in rows])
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
    if types is not None:
        image = {"image_grid_thw": [[1, 1, 1]], "pixel_values": [[2.0]]}
        rows = rows.add_column("multi_modal_input", [[image]])
    item = PackedSFTDataset(rows, 16, 16, 1)[0]
    if types is None:
        assert "mm_token_type_ids" not in item
    else:
        assert item["mm_token_type_ids"].tolist() == [0, 1, 0]


@pytest.mark.parametrize("missing", ["column", "null", "empty"])
def test_visual_tokens_require_images_in_the_same_row(missing):
    rows = _text_dataset([[1, 2], [3, 4]]).add_column(
        "mm_token_type_ids", [[0, 1], [0, 1]]
    )
    if missing != "column":
        image = {"image_grid_thw": [[1, 1, 1]], "pixel_values": [[2.0]]}
        rows = rows.add_column(
            "multi_modal_input", [None if missing == "null" else [], [image]]
        )
    dataset = PackedSFTDataset(rows, 8, 1, 1)
    with pytest.raises(ValueError, match="Missing image data in row 0"):
        dataset[0]


@pytest.mark.parametrize("token_types", [None, [None, None]], ids=["missing", "null"])
def test_packed_images_require_token_types_before_sampling(token_types):
    image = {"image_grid_thw": [[1, 1, 1]], "pixel_values": [[1.0]]}
    rows = _text_dataset([[1, 2], [3, 4]]).add_column(
        "multi_modal_input", [[], [image]]
    )
    if token_types is not None:
        rows = rows.add_column("mm_token_type_ids", token_types)
    with pytest.raises(ValueError, match="mm_token_type_ids"):
        PackedSFTDataset(rows, 8, 1, 1)


def test_image_counts_cannot_cancel_across_packed_rows():
    rows = _text_dataset([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]).add_column(
        "mm_token_type_ids", [[0, 1, 0, 0, 0], [0, 1, 0, 1, 0]]
    )
    image = {"image_grid_thw": [[1, 2, 2]], "pixel_values": [[1.0]] * 4}
    rows = rows.add_column("multi_modal_input", [[image, image], [image]])
    dataset = PackedSFTDataset(rows, 16, 1, 1)
    assert len(dataset) == 1
    with pytest.raises(ValueError, match="image spans.*row"):
        dataset[0]


def test_multiple_grids_in_one_image_record_match_distinct_spans():
    rows = _text_dataset([[1, 2, 3, 4, 5]]).add_column(
        "mm_token_type_ids", [[1, 1, 0, 1, 0]]
    )
    images = {"image_grid_thw": [[1, 1, 2], [1, 1, 1]], "pixel_values": [[1.0]] * 3}
    rows = rows.add_column("multi_modal_input", [[images]])
    item = PackedSFTDataset(rows, 8, 1, 1)[0]
    assert (
        item["multi_modal_input"]["image_grid_thw"].tolist() == images["image_grid_thw"]
    )


def test_mixed_missing_token_types():
    rows = Dataset.from_dict(dict(input_ids=[[1], [2]], mm_token_type_ids=[None, [0]]))
    with pytest.raises(ValueError, match="all rows or none"):
        PackedSFTDataset(rows, 16, 16, 1)


@pytest.mark.parametrize("lengths", [[111, 113], [113, 111]])
def test_default_placement_accounts_for_padding(lengths):
    rows = _text_dataset([[i] * n for i, n in enumerate(lengths)])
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
    data = _text_dataset([[1] * n for n in lengths])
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
    data = _text_dataset([[i, i] for i in range(9)])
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


def test_pack_rejects_patch_counts_that_only_match_in_total():
    images = [
        [dict(pixel_values=[[1.0]] * n, image_grid_thw=[[1, 2, 2]])] for n in (3, 5)
    ]
    dataset = _text_dataset([[1, 2], [3, 4]]).add_column("multi_modal_input", images)
    dataset = dataset.add_column("mm_token_type_ids", [[1, 0], [1, 0]])
    with pytest.raises(ValueError, match="image_grid_thw.*pixel_values"):
        PackedSFTDataset(dataset, 4, 1, 1)[0]


def test_pack_images_follow_sample_order():
    def image(i):
        return {"pixel_values": [[float(i)]], "image_grid_thw": [[1, 1, 1]]}

    dataset = Dataset.from_dict(
        dict(
            input_ids=[[1, 2, 3, 4], [5, 6], [7, 8]],
            loss_mask=[[0, 0, 0, 1], [0, 1], [0, 1]],
            mm_token_type_ids=[[1, 0, 1, 0], [0, 0], [1, 0]],
            multi_modal_input=[[image(1), image(2)], [], [image(3)]],
        )
    )
    pack = PackedSFTDataset(dataset, 8, 1, 1)[0]
    assert pack["multi_modal_input"]["pixel_values"].flatten().tolist() == [1, 2, 3]
    assert pack["multi_modal_input"]["image_grid_thw"].shape == (3, 3)
    assert pack["loss_mask"].tolist() == [0, 0, 0, 1, 0, 1, 0, 1]


@pytest.mark.parametrize("mixed", [False, True])
def test_reject_video_before_packing(mixed):
    item = {"pixel_values_videos": [[1.0]], "video_grid_thw": [[1, 1, 1]]}
    if mixed:
        item.update(pixel_values=[[2.0]], image_grid_thw=[[1, 1, 1]])
    data = Dataset.from_dict(dict(input_ids=[[1, 2]], multi_modal_input=[[item]]))
    with pytest.raises(ValueError, match="video"):
        PackedSFTDataset(data, 8, 1, 1)


def test_reject_top_level_images_before_packing():
    rows = Dataset.from_dict(
        dict(
            input_ids=[[1, 19, 2]],
            loss_mask=[[0, 0, 1]],
            mm_token_type_ids=[[0, 1, 0]],
            pixel_values=[[[1.0]]],
            image_grid_thw=[[[1, 1, 1]]],
        )
    )
    with pytest.raises(ValueError, match="top-level .*multi_modal_input"):
        PackedSFTDataset(rows, 8, 1, 1)


@pytest.mark.parametrize("media", [None, []])
def test_empty_image_columns_allow_text_packs(media):
    rows = Dataset.from_dict(
        dict(
            input_ids=[[1, 2]],
            loss_mask=[[0, 1]],
            pixel_values=[None],
            image_grid_thw=[[]],
            multi_modal_input=[media],
        )
    )
    assert PackedSFTDataset(rows, 8, 1, 1)[0]["input_ids"].tolist() == [1, 2]


def test_reject_top_level_video_before_packing():
    rows = Dataset.from_dict(dict(input_ids=[[1, 2]], video_grid_thw=[[[1, 1, 1]]]))
    with pytest.raises(ValueError, match="video"):
        PackedSFTDataset(rows, 8, 1, 1)


def test_epoch_shuffles_packs_not_rows():
    data = _text_dataset([[i] * 5 for i in range(5)])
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


@pytest.mark.parametrize(
    "key,value",
    [
        ("budget", True),
        ("alignment", None),
        ("batch_size", 1.5),
        ("fixed_pack_token_budget", False),
        ("seed", None),
        ("seed", -1),
        ("seed", 2**32),
    ],
)
def test_invalid_pack_options(key, value):
    options = dict(budget=8, alignment=1, batch_size=1)
    options[key] = value
    with pytest.raises(ValueError, match=key):
        PackedSFTDataset(_text_dataset([[1, 2]]), **options)


@pytest.mark.parametrize(
    "column,rows",
    [
        ("input_ids", None),
        ("input_ids", [None]),
        ("input_ids", [[1, None]]),
        ("input_ids", [[1]]),
        ("loss_mask", None),
        ("loss_mask", [[0, None]]),
        ("loss_mask", [[0]]),
        ("mm_token_type_ids", [[None]]),
        ("mm_token_type_ids", [[[0, 0], [0, 0]]]),
        ("mm_token_type_ids", [[[0, None]]]),
    ],
)
def test_invalid_tokens_fail_before_sampling(column, rows):
    data = dict(input_ids=[[1, 2]], loss_mask=[[0, 1]])
    if rows is None:
        del data[column]
    else:
        data[column] = rows
    with pytest.raises(ValueError, match=column):
        PackedSFTDataset(Dataset.from_dict(data), 8, 1, 1)


@pytest.mark.parametrize("media", [{"pixel_values": []}, [None]])
def test_invalid_media_container(media):
    data = _text_dataset([[1, 2]]).add_column("multi_modal_input", [media])
    with pytest.raises(ValueError, match="multi_modal_input"):
        PackedSFTDataset(data, 8, 1, 1)


@pytest.mark.parametrize("mixed", [False, True])
def test_null_media_rows_are_text(mixed):
    image = {"image_grid_thw": [[1, 1, 1]], "pixel_values": [[2.0]]}
    data = _text_dataset([[1, 2], [3, 4]]).add_column(
        "multi_modal_input", [None, [image] if mixed else None]
    )
    data = data.add_column("mm_token_type_ids", [[0, 0], [0, int(mixed)]])
    media = PackedSFTDataset(data, 8, 1, 1)[0]["multi_modal_input"]
    if mixed:
        assert media["pixel_values"].tolist() == [[2.0]]
    else:
        assert media == {}


@pytest.mark.parametrize(
    "item,field",
    [
        ({"pixel_values": [[1.0]]}, "image_grid_thw"),
        ({"image_grid_thw": [1, 1, 1]}, "image_grid_thw"),
        ({"image_grid_thw": [[1, 1]]}, "image_grid_thw"),
        *[
            ({"image_grid_thw": [[1, 1, 1]], "pixel_values": v}, "pixel_values")
            for v in [None, [], [[[[1.0]]]], [[1.0], [1.0, 2.0]]]
        ],
    ],
)
def test_invalid_image_layout_fails_before_sampling(item, field):
    data = _text_dataset([[1, 2]]).add_column("multi_modal_input", [[item]])
    with pytest.raises(ValueError, match=field):
        PackedSFTDataset(data, 8, 1, 1)


def test_fixed_pack_padding_budget():
    data = _text_dataset([[1] * 5, [2] * 3, [3] * 2])
    with pytest.raises(ValueError, match="12 aligned tokens"):
        PackedSFTDataset(data, 8, 4, 2, fixed_pack_token_budget=8)
    ds = PackedSFTDataset(data, 12, 4, 2, fixed_pack_token_budget=8)
    assert ds.packs == [[0, 1], [2]]
    with pytest.raises(ValueError, match="fit"):
        PackedSFTDataset(data, 12, 4, 2, fixed_pack_token_budget=4)


def test_pack_rejects_padding_and_nested_segments():
    data = _text_dataset([[1, 2, 3, 4]])
    for field, value in (("attention_mask", [1, 1, 0, 0]), ("segment_lengths", [2, 2])):
        with pytest.raises(ValueError, match=field):
            PackedSFTDataset(data.add_column(field, [value]), 8, 1, 1)
    full = data.add_column("attention_mask", [[True] * 4])
    assert PackedSFTDataset(full, 8, 1, 1)[0]["segment_lengths"].tolist() == [4]
