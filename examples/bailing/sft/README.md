# Prepare multimodal SFT data

Convert OpenAI messages or AntLLM JSONL into a Hugging Face DatasetDict before training.
Run from the repository root.

```bash
python -m examples.bailing.sft.prepare \
  --input first.jsonl second.jsonl --validation valid.jsonl \
  --model /path/to/model --max-length 262144 \
  --cache-dir /path/to/cache --output /path/to/prepared
```

Inputs follow argument order. Directories expand in sorted order. The converter resolves
relative media paths against each JSONL file, supports ordered `multi_modal_sources` and
`--path-map FROM TO`, and skips whole conversations over the token limit. Assistant
turns with `learnable=false` or `weight=0` are excluded from supervision. Use
`--chat-template` and `--pixels MIN MAX` to match the source model. HTTP images require
`--allow-remote-images` and trusted inputs. Omit `--cache-dir` in that mode.

The four columns are `input_ids`, `loss_mask`, `mm_token_type_ids` and
`multi_modal_input`. Use the same tokenizer and image processor for training. Point the
standard local dataset loader at the output directory.

For unpacked batches that mix text-only and image rows, use a loader that includes
[AReaL #2251](https://github.com/areal-project/AReaL/pull/2251). It preserves an empty
image slot for each text-only row so later images stay aligned with their samples.

```yaml
train_dataset:
  type: sft
  path: /path/to/prepared
  split: train
  scheduling_spec: null
```
