# Qwen3.8-27B multimodal SFT on Ray

Run three optimizer steps with Megatron on two eight-GPU nodes. Each node holds one
tensor-parallel replica (TP8), and the two replicas train on different examples (DP2).
The model consumes image patches with the vision encoder and projector frozen. The
language head computes loss in chunks of 1,024 tokens.

## Inputs

Use a Qwen3.8-27B checkpoint with its tokenizer and image processor and a matching
Megatron Bridge implementation. Install the same AReaL checkout and GPU training
environment on both nodes. The checkout, checkpoint, dataset and writable output
directory must be visible at identical absolute paths.

Prepare a Hugging Face `Dataset` with one complete conversation per row, using the
checkpoint's processor and assistant-generation template. Keep images in conversation
order. Save the dataset with `dataset.with_format("torch").save_to_disk(path)` and write
`.areal_swe_sft.json` into that directory with the following contents:

```json
{"format": "areal.swe_sft.pretokenized", "version": 1}
```

| Column              | Contents of one row                                                                                                                                               |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `input_ids`         | Token IDs after image-placeholder expansion                                                                                                                       |
| `loss_mask`         | Aligned binary mask with at least one supervised assistant token. Mask prompt, tool returns and image positions with zero.                                        |
| `mm_token_type_ids` | Aligned image-position indicators (1 for image, 0 for text)                                                                                                       |
| `multi_modal_input` | A one-element list containing a dict with the processor's `pixel_values` (patches by feature width) and `image_grid_thw` (one time/height/width triple per image) |

Provide at least six trainable conversations within the configured length limit. The
controller loads the local Arrow dataset, filters overlength rows and drops a final
incomplete batch. A global batch of two supplies one conversation to each DP replica.

## Launch

Start Ray on the two nodes with their training environment active. For example, run
`ray start --head --port=6379 --num-gpus=8` on the head, then
`ray start --address="$HEAD_IP:6379" --num-gpus=8` on the second node. On the head,
confirm that `ray status` shows both nodes and 16 GPUs, then run from the checkout:

```bash
export MODEL_PATH=/shared/models/qwen38-27b
export SFT_DATASET_PATH=/shared/data/multimodal-conversations
export AREAL_FILEROOT=/shared/experiments
examples/swe/sft/qwen38_27b/submit.sh
```

Each invocation generates a fresh trial name. Set `TRIAL_NAME` to choose one. To log
online, authenticate W&B in the controller environment and pass Hydra overrides:

```bash
examples/swe/sft/qwen38_27b/submit.sh \
  stats_logger.wandb.mode=online \
  stats_logger.wandb.entity="$WANDB_ENTITY" \
  stats_logger.wandb.project="$WANDB_PROJECT"
```

The default length limit is 49,152 expanded tokens. Override
`train_dataset.max_length=8192`, for example, to use a smaller memory budget. The
microbatch token limit follows that setting. The controller log under
`$AREAL_FILEROOT/logs/<user>/<experiment>/<trial>/` reports `sft/loss/avg`,
`sft/n_valid_tokens`, `sft/update_successful` and the completed step count.
