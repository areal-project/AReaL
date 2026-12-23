---
name: add-dataset
description: Implement a dataset loader and connect it to AReaL dataset dispatch for RL, SFT or preference training.
---

# Add a dataset loader

1. Trace `get_custom_dataset` in `areal/dataset/__init__.py`. Identify whether the
   recipe uses routed sources, remote workers, a preprocessed artifact or a local
   loader. Reuse an existing format if the only difference is the input path.
1. Match the closest loader's arguments and output. See `areal/dataset/gsm8k.py` for
   text RL and SFT, `areal/dataset/geometry3k.py` for vision and `areal/dataset/mopd.py`
   for routed data. Keep optional imports local. Respect split, tokenizer or processor,
   length limits and caller-supplied dataset kwargs.
1. For RL preserve the fields consumed by the workflow and reward, including messages,
   labels and routing metadata as applicable. Filter using the same chat template and
   generation prompt as inference. For tokenized SFT align `input_ids` and `loss_mask`
   after tokenization and check the prompt boundary.
1. For built-in path dispatch add a narrow path and type match in `_get_custom_dataset`,
   use a lazy import and update `VALID_DATASETS` for diagnostics. Preserve fallback
   loading for unrelated paths.
1. Test a tiny local fixture through both loader and dispatch. Cover train/eval splits,
   edge lengths, missing fields and a similar path that must fall through. See
   `tests/test_gsm8k_rl_dataset.py` and `tests/test_dataset_swe_path_dispatch.py`.
