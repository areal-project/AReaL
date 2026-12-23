# Qwen4 Arena 3D training

This is the two-stream, non-MTP R3 training profile. It uses eight colocated TP1 SGLang
workers, a D2T4 actor with EP8, TP4 cuDNN QSA, 32 prompt groups per batch, 12 samples
per group, token rewards as advantages, and HF saves every five steps. The two pinned
streams have equal sampling weights. The controller requires both snapshots and reward
mappings and rejects terminal task failures.

## Prepare an isolated runtime

Use a single eight-GPU Blackwell node with Python 3.12 and CUDA 13. Follow the
[base runtime](../README.md#runtime) and [TP4 prerequisites](../runtime/TP4.md).
Provision the following versions before starting Ray. The repository lock alone does not
supply this GPU stack.

| Component                                  | Version or revision                                                   |
| ------------------------------------------ | --------------------------------------------------------------------- |
| PyTorch, Transformer Engine, FlashInfer    | 2.14.1+cu130, 2.21.0, 0.7.4                                           |
| Transformers, tokenizers, safetensors      | 5.26.0, 0.23.2, 0.8.0                                                 |
| SGLang, SGLang Kernel                      | b69214f35e86050e9e7663fefb0836c2b630b323, 0.4.11                      |
| AWEX                                       | aeec8a87c2ad113fa78cfadef22f33b0a0f5224f                              |
| Megatron Core, MCore Bridge                | 0.19.0, 1.7.2                                                         |
| FlashQLA, flash-linear-attention, fla-core | be1dd8e6862cfd6b9a3b86a8de3d4fe380eaacb9, 0.4.2, 0.4.2                |
| cuDNN frontend                             | 9fcfa0e86cff618778fcfb9eb0e96b541dcf2cef with CUTLASS DSL for CUDA 13 |

Use fresh, writable private copies of the installed site packages and SGLang source. Run
these commands from the repository root. The script first tests all five patches on
temporary copies, including Bridge before TP4. Apply once per fresh installation. If you
already applied the runtime patches, skip this step.

```bash
recipe=examples/swe/rl/qwen4_35b_a3b/arena_3d
site=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
bash "$recipe/patch_runtime.sh" --check "$site" "${SGLANG_CHECKOUT:?}"
bash "$recipe/patch_runtime.sh" --apply "$site" "$SGLANG_CHECKOUT"
export PYTHONPATH="$PWD:$SGLANG_CHECKOUT/python${PYTHONPATH:+:$PYTHONPATH}"
```

Install SGLang from the pinned checkout in this Python environment so both the source
and its package metadata are available. The controller and all Ray workers need this
same environment, including the checkout with the Qwen4 HF exporter. This branch uses
the standard tensor transport. It does not include the RDMA extension of the original
cluster. The profile inherits D2T4 deadlines and does not change the scheduler. Verify
transport capacity before attempting long-context production batches.

## Configure a run

- Set `AREAL_QWEN4_HF_WEIGHTS_ROOT` to the absolute trusted original sharded HF
  directory. Set `QWEN4_MODEL_PATH` to an unused absolute path outside it. The model
  view links the original configuration, index and shards and sets the processor limit
  to 1,048,576 pixels. The actor receives the original root independently of the view.
- Set `ARENA_STORYBOOK_STREAM` and `ARENA_MODELING_STREAM` to different stream IDs. Set
  `ARENA_3D_HARNESS` to the shared versioned Harness reference. Provide the absolute
  snapshot and reward mapping paths for each stream in `ARENA_STORYBOOK_SNAPSHOT`,
  `ARENA_STORYBOOK_REWARDS`, `ARENA_MODELING_SNAPSHOT` and `ARENA_MODELING_REWARDS`. Use
  trusted files generated for those exact streams. They must be accessible on all
  workers.
- Provide `QWEN4_TRIAL_NAME`, `AREAL_OUTPUT_ROOT`, `AREAL_LOCAL_RECOVERY_ROOT` and
  `ARENA_OPENAPI_BASE` as in the [parent recipe](../README.md#launch). Use a fresh trial
  and output directory. Recovery is automatic when a previous checkpoint exists. Choose
  `WANDB_MODE=disabled` for local logging.
- Supply Arena and logging credentials at runtime as described in the parent recipe.
  Keep them outside the checkout and command line.

Create the view once. The check validates the local paths and imports the GPU
dependencies without starting a trainer. Start the prepared Ray cluster before invoking
the training command on its controller.

```bash
python "$recipe/model_view.py" "$AREAL_QWEN4_HF_WEIGHTS_ROOT" "$QWEN4_MODEL_PATH" --create
bash "$recipe/launch.sh" --check
bash "$recipe/launch.sh" --train
```

## Verify checkpoint export

Every actor rank must see the same absolute `AREAL_QWEN4_HF_WEIGHTS_ROOT` and the same
model view. Keep the output directory outside both. The view must reuse the original
config, index and all indexed shards. At each HF save, ranks report path validation
errors through their CPU group before Bridge writes any shards. The exporter retains
trained tensors, restores required fixed assets from the trusted source and uses
processor metadata from the view. A preflight failure should be resolved on all ranks
before retrying.

Run `python -m pytest tests/test_qwen4_hf_weights_root.py tests/test_saver.py` to
exercise synthetic checkpoint saves and the two-process CPU preflight. The Bridge tests
require the matching MCore Bridge package.

For CPU-only checks run `python -m pytest tests/test_qwen4_arena_3d.py`. These tests use
synthetic paths and a stub dataset. They do not verify GPU kernels, optimizer steps,
checkpoint export or cluster throughput.
