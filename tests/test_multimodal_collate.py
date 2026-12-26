# SPDX-License-Identifier: Apache-2.0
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
