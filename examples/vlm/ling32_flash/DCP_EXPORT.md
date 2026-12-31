# Export a Megatron distributed checkpoint to Hugging Face

Use [the CPU converter](convert_ling32_dcp_to_hf.py) with a trusted checkpoint. PyTorch
unpickles DCP metadata. Set `DCP` to the directory containing `.metadata` and the
distributed shards (typically `payloads/default` in an AReaL checkpoint generation). Set
`BASE` to the matching local HF model directory with its safetensors index, shards,
tokenizer, processor, and model code. Choose a new directory for `OUT`.

```bash
args=(--dcp_path "$DCP" --hf_config_path "$BASE" --output_path "$OUT"
      --num_workers 4 --fp8 --mtp_from_hf)
python examples/vlm/ling32_flash/convert_ling32_dcp_to_hf.py "${args[@]}" --dry_run
python examples/vlm/ling32_flash/convert_ling32_dcp_to_hf.py "${args[@]}"
```

The dry run checks names and shapes and estimates output size. Each worker needs RAM for
the largest DCP tensor, the output shard buffer and temporary copies. Decrease
`--num_workers` for smaller hosts. The converter writes into `OUT.incomplete` and
renames it on success. Inspect `conversion_manifest.json` for the source of MTP weights.

- By default the converter retains DCP precision. `--fp8` quantizes the matrices
  identified by the template's scales using 128 × 128 E4M3 blocks.
- DCP weights take precedence. `--mtp_from_hf` fills entirely absent MTP layers from the
  matching base. It copies FP8 weights and scales in FP8 mode and dequantizes them to
  BF16 otherwise. Omit this flag to leave missing MTP disabled, or use `--skip_mtp` to
  drop MTP even when present. The DCP must include the vision tower and projector.
- Use `--code_path` to supply missing Python modules from a compatible HF model.
