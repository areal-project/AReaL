# Optional Qwen4 TP4 actor

Use the eight-GPU [recipe](../README.md) with two data-parallel replicas and four
sequence-parallel tensor ranks per replica. The actor uses the same QKV projections,
normalization, rotary embeddings, gating and output projection as compact QSA. The
indexed attention kernel can change floating-point rounding and training trajectories.

## Installation

1. Apply the recipe's `mcore-bridge-1.7.2.patch` to MCore Bridge 1.7.2. In that same
   source tree, run `git apply --check` and `git apply` on
   `mcore-bridge-1.7.2-tp4.patch`. Make the AReaL checkout importable on every actor
   worker so Bridge can import `examples.swe.rl.qwen4_35b_a3b.runtime.tp4_qsa`.
1. Build and install the Python package from
   [cuDNN frontend](https://github.com/NVIDIA/cudnn-frontend/tree/9fcfa0e86cff618778fcfb9eb0e96b541dcf2cef)
   with CUDA 13 and `nvidia-cutlass-dsl[cu13]>=4.8.0` on Blackwell SM100 or SM103. Check
   the actor environment with
   `python -c 'from cudnn.ops import qsa_indexed_forward, qsa_indexed_backward'`.

## Actor settings

Use the [D2T4 configuration](../D2T4.md) and retain sequence parallelism, CP1, BF16 and
full uniform recomputation with one layer per checkpoint. Keep `QWEN4_ACTOR_COMPACT_QSA`
and `QWEN4_ACTOR_PACKED_GDN_FLASHQLA` enabled. To opt in, append this Hydra override to
the D2T4 launch command. It adds one variable to the inherited actor worker environment.

```bash
'+actor.scheduling_spec.0.env_vars.QWEN4_ACTOR_CUDNN_QSA="1"'
```

Omit the override to use the original compact QSA implementation.

The indexer distributes whole query chunks after checking that projected queries,
compressed keys and sequence boundaries match byte for byte on all four ranks. Full
recomputation reuses selections only when the replayed inputs still match. Otherwise
each rank scores its own inputs. Attention pairs ranks sharing one KV head and exchanges
query heads at document boundaries. Single-document batches, layer 32 and mismatched
peer inputs use four local heads padded with four zero heads. Unsupported packed layouts
use the recipe's compact Triton kernel.
