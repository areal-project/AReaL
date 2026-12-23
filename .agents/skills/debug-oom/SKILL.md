---
name: debug-oom
description: Identify the phase and memory owner behind AReaL GPU or host OOMs and select a targeted experiment.
---

# Locate a memory peak

Read `docs/en/best_practices/handling_oom.md`. Capture the earliest failing rank, phase,
device, worker placement and effective lengths. Distinguish a device allocator error
from a host or container kill using worker and scheduler evidence. Compare allocated,
reserved and peak bytes for the same phase across steps. Check for other processes
sharing the device.

| First peak              | Inspect                                                                                                                                 |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| Generation              | Active requests, actual prompt and decode lengths, prefix/KV cache, multimodal inputs and the selected backend's memory controls        |
| Forward or backward     | Packed token count, longest sample, `actor.mb_spec.max_tokens_per_mb`, attention layout, activation checkpointing and transient gathers |
| Optimizer step          | First-step state allocation, master weights, sharding and staged optimizer buffers                                                      |
| Weight update or resume | Overlap of training and inference allocations, transfer buckets, full-state materialization, offload and release ordering               |
| Host memory             | Worker multiplicity, prefetch, pinned buffers, image decoding and retained dataset or trajectory objects                                |

Test one hypothesis at a time with the same inputs and topology. A smaller token budget
must still fit the longest required sample. If a measurement is available, report memory
headroom, throughput and any effect on training semantics. Never silently truncate
samples or rebuild drivers. See `docs/en/best_practices/perf_profiling.md` for
profiling.
