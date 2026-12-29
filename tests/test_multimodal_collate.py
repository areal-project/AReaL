# SPDX-License-Identifier: Apache-2.0
import pytest
import torch


def test_text_only_row_preserves_mixed_batch_image_alignment():
    from areal.utils.data import collate_samples_to_list, concat_batch

    text = dict(
        input_ids=[1, 2],
        loss_mask=[0, 1],
        mm_token_type_ids=[0, 0],
        multi_modal_input=[],
    )
    image = dict(
        input_ids=[3, 4, 5],
        loss_mask=[0, 0, 1],
        mm_token_type_ids=[0, 1, 0],
        multi_modal_input=[{"pixel_values": torch.ones(4, 3)}],
    )
    batch, _ = concat_batch(collate_samples_to_list([text, image]))
    assert batch["multi_modal_input"][0] == {}
    assert batch["multi_modal_input"][1]["pixel_values"].shape == (4, 3)


@pytest.mark.parametrize("layout", ["two_rows", "one_row", "dict"])
@pytest.mark.parametrize(
    "grid,pixels",
    [("image_grid_thw", "pixel_values"), ("video_grid_thw", "pixel_values_videos")],
)
def test_collate_checks_patch_counts_before_concatenating(layout, grid, pixels):
    """A missing patch in one image cannot be supplied by the next image."""
    from areal.utils.data import collate_samples_to_list

    images = [{pixels: [[1.0]] * n, grid: [[1, 2, 2]]} for n in (3, 5)]
    media = {"two_rows": [[x] for x in images], "one_row": [images], "dict": images}
    rows = [dict(input_ids=[1, 2], multi_modal_input=m) for m in media[layout]]
    with pytest.raises(ValueError, match=f"{grid}.*{pixels}"):
        collate_samples_to_list(rows)


@pytest.mark.parametrize(
    "records",
    [
        [{"image_grid_thw": [[1, 1, 1]]}],
        [
            {"pixel_values": [[1.0]]},
            {"pixel_values": [[2.0]], "image_grid_thw": [[1, 1, 1]]},
        ],
        [
            {"pixel_values": None, "image_grid_thw": [[1, 1, 1]]},
            {"pixel_values": [[2.0]], "image_grid_thw": [[1, 1, 1]]},
            {"pixel_values": [[3.0]], "image_grid_thw": None},
        ],
    ],
)
def test_collate_rejects_incomplete_image_records(records):
    """Pixels and grids from different records must not be paired by position."""
    from areal.utils.data import collate_samples_to_list

    row = dict(input_ids=[1, 2], multi_modal_input=records)
    with pytest.raises(ValueError, match="image_grid_thw.*pixel_values.*row 0"):
        collate_samples_to_list([row])


def test_collate_image_grid_check_skips_video_records():
    """An image grid does not require image fields on a video-only record."""
    from areal.utils.data import collate_samples_to_list

    image = dict(pixel_values=[[1.0]], image_grid_thw=[[1, 1, 1]])
    video = dict(pixel_values_videos=[[2.0]], video_grid_thw=[[1, 1, 1]])
    row = dict(input_ids=[1, 2], multi_modal_input=[image, video])
    (media,) = collate_samples_to_list([row])[0]["multi_modal_input"]
    assert media["pixel_values"].tolist() == [[1.0]]
    assert media["pixel_values_videos"].tolist() == [[2.0]]


def test_collate_keeps_one_media_slot_per_sample():
    from areal.utils.data import collate_samples_to_list, concat_batch

    def image(i):
        return dict(pixel_values=[[float(i)]], image_grid_thw=[[1, 1, 1]])

    rows = [
        dict(input_ids=[1, 2], multi_modal_input=media)
        for media in ([image(1), image(2)], [], [image(3)])
    ]
    batch, _ = concat_batch(collate_samples_to_list(rows))
    first, text, last = batch["multi_modal_input"]
    assert first["pixel_values"].tolist() == [[1.0], [2.0]]
    assert first["image_grid_thw"].tolist() == [[1, 1, 1]] * 2
    assert text == {}
    assert last["pixel_values"].tolist() == [[3.0]]
    assert len(rows[0]["multi_modal_input"]) == 2


def test_collate_preserves_auxiliary_records_and_processor_metadata():
    from areal.utils.data import collate_samples_to_list

    images = [dict(pixel_values=[[float(i)]], index=i) for i in (1, 2)]
    row = dict(input_ids=[1, 2], multi_modal_input=images, multi_modal_input_aux=images)
    sample = collate_samples_to_list([row])[0]
    (media,) = sample["multi_modal_input"]
    assert media["index"] == [1, 2]
    assert [item["index"] for item in sample["multi_modal_input_aux"]] == [1, 2]


@pytest.mark.parametrize(
    "grid,pixels",
    [("image_grid_thw", "pixel_values"), ("video_grid_thw", "pixel_values_videos")],
)
@pytest.mark.parametrize("missing_first", [False, True])
def test_collate_rejects_inconsistent_grids_across_rows(grid, pixels, missing_first):
    """The order of rows cannot hide a missing grid, including Arrow nulls."""
    from areal.utils.data import collate_samples_to_list

    complete = {pixels: [[1.0]], grid: [[1, 1, 1]]}
    missing = {pixels: [[2.0]]}
    if not missing_first:
        missing[grid] = None
    rows = [missing, complete] if missing_first else [complete, missing]
    with pytest.raises(ValueError, match=f"{grid}.*{pixels}.*row"):
        collate_samples_to_list([dict(multi_modal_input=r) for r in rows])


@pytest.mark.parametrize(
    "grid,pixels",
    [
        ([[0, -1, 2]], torch.ones(1, 4, 3)),
        ([[1, 2]], []),
        ([[1.5, 2, 2]], torch.ones(6, 3)),
        ([[True, True, True]], [[1.0]]),
        ([[1 + 0j, 1, 1]], [[1.0]]),
    ],
)
def test_collate_rejects_invalid_grid_for_any_pixel_layout(grid, pixels):
    from areal.utils.data import collate_samples_to_list

    image = dict(image_grid_thw=grid, pixel_values=pixels)
    with pytest.raises(ValueError, match="image_grid_thw.*pixel_values.*row 0"):
        collate_samples_to_list([dict(multi_modal_input=image)])


def test_collate_keeps_grid_policy_independent_per_modality():
    from areal.utils.data import collate_samples_to_list

    image = dict(pixel_values=torch.ones(1, 3, 8, 8), image_grid_thw=[[1, 2, 2]])
    video = dict(pixel_values_videos=torch.ones(2, 3))
    rows = [dict(multi_modal_input=r) for r in (image, video, [])]
    result = collate_samples_to_list(rows)
    assert result[0]["multi_modal_input"][0]["pixel_values"].shape == (1, 3, 8, 8)
    assert result[1]["multi_modal_input"][0]["pixel_values_videos"].shape == (2, 3)
    assert result[2]["multi_modal_input"] == [{}]


def test_collate_rejects_non_dict_media_but_preserves_auxiliary_tensors():
    from areal.utils.data import collate_samples_to_list

    pixels = torch.ones(4, 3)
    with pytest.raises(TypeError, match="multi_modal_input.*dict.*row 0"):
        collate_samples_to_list([dict(multi_modal_input=[pixels])])
    (sample,) = collate_samples_to_list([dict(multi_modal_input_aux=[pixels])])
    assert sample["multi_modal_input_aux"][0] is pixels


def test_mixed_media_follow_microbatch_reordering(monkeypatch):
    from areal.utils import data

    rows = [
        dict(input_ids=[1, 2], multi_modal_input=[]),
        dict(input_ids=[3, 4], multi_modal_input=[{"pixel_values": [[11.0]]}]),
        dict(input_ids=[5, 6], multi_modal_input=[{"pixel_values": [[22.0]]}]),
    ]
    batch, _ = data.concat_batch(data.collate_samples_to_list(rows))
    # Fix only the scheduling decision to exercise the real split without a process group.
    monkeypatch.setattr(
        data, "allocate_balanced_mbs_synced", lambda *a, **kw: [[2, 0], [1]]
    )
    first, second = data.split_padded_tensor_dict_into_mb_list(
        batch, data.MicroBatchSpec(n_mbs=2)
    ).mbs
    assert first["input_ids"].tolist() == [[5, 6], [1, 2]]
    assert first["multi_modal_input"][0]["pixel_values"].tolist() == [[22.0]]
    assert first["multi_modal_input"][1] == {}
    assert second["input_ids"].tolist() == [[3, 4]]
    assert second["multi_modal_input"][0]["pixel_values"].tolist() == [[11.0]]
