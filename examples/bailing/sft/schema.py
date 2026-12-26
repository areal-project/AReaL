# SPDX-License-Identifier: Apache-2.0

"""Arrow schema for pretokenized SFT data."""

from datasets import Features, Value

SFT_FEATURES = Features(
    {
        "input_ids": [Value("int32")],
        "loss_mask": [Value("int8")],
        "mm_token_type_ids": [Value("int8")],
        "multi_modal_input": [
            {
                "pixel_values": [[Value("float32")]],
                "image_grid_thw": [[Value("int64")]],
            }
        ],
    }
)
