# CPU vision memory

Long multimodal trajectories can exhaust host memory while GPU memory remains available.
These changes address three separate allocation lifetimes:

- **Image sharing:** preserve immutable image aliases through RTensor token compaction,
  and optionally broadcast CPU vision tensors into one mapped backing store per node
  instead of allocating a copy on every model-parallel rank.
- **RPC encoding:** encode a contiguous NumPy buffer directly, avoiding a full temporary
  `bytes` copy before Base64 encoding. The wire format is unchanged, including the
  existing BF16-to-FP32 wire representation.
- **Historical image decoding:** decode full-resolution Qwen images inside the per-image
  resize cache factory. Cache hits reuse resized images without decoding the originals
  again. Consumers still receive independent PIL copies.

## Optional RTensor transport for large CPU tensors

The default transport is HTTP. To transfer tensors between rollout and actor workers
over RDMA, install the Mooncake TransferEngine wheel matching the worker's CUDA and
Python versions on **both** peers. AReaL's lockfiles do not install it. A package in the
base SGLang image may be invisible inside the AReaL virtual environment. The helper runs
with the worker's `sys.executable`.

For example, for a CUDA 13 deployment using `/opt/.venv`, run the following after
syncing the environment. Repeat the import check in the actual rollout and actor
containers, substituting their respective Python paths.

```bash
uv pip install --python /opt/.venv/bin/python mooncake-transfer-engine-cuda13
/opt/.venv/bin/python -c 'import sys; from mooncake.engine import TransferEngine; print(sys.executable, TransferEngine)'
```

Use trusted Linux peers with accessible RDMA devices. Set
`AREAL_RTENSOR_TRANSPORT=rdma`, `AREAL_RTENSOR_RDMA_DEVICE` (local device selection) and
`AREAL_RTENSOR_RDMA_TOKEN_FILE` (a private file containing the same random ASCII token
for this job) on both sides. Control requests carry the token over plaintext HTTP.
Workers on the same host need a common writable `/dev/shm` mount and the same effective
user ID. This transport is separate from actor-side node-local sharing below.

Set these variables before the first RTensor operation. Each worker reads them once. In
RDMA mode, the first cross-host fetch checks the local device setting before requesting
a window. Both peers register buffers with Mooncake on first use. Missing device access,
registration errors and failed remote transfers stop the fetch without retrying the
tensor over HTTP. Check for `RTENSOR_TRANSFER mode=rdma` and a nonzero byte count. Large
tensors span multiple transfer windows.

Same-host and loopback transfers use shared memory (`mode=shm`) and do not require an
RDMA device. Only these transfers can trigger `RTENSOR_HTTP_FALLBACK`, which limits the
encoded response to 1 GiB per shard.

Each producer reserves two 256 MiB windows for each transport, or 1 GiB total. When a
request needs a new window and both are busy, the producer returns HTTP 503 with a retry
hint. Clients back off for up to 30 seconds so the server can still process release
requests. A completed read can release its window even if the checksum fails. If a
native READ might still be in flight, the producer quarantines the registration until
lease expiry (90 seconds). Budget separately for import buffers, live tensors and
actor-side mappings. Treat stored tensors as immutable. Replacing a shard invalidates
outstanding multi-window fetches, which must restart from the beginning.

## Enable node-local sharing

Set `AREAL_NODE_SHARED_VISION=1` consistently on every actor rank before RPC calls. The
default is disabled. Local ranks must share a writable mapping directory, selected by
`AREAL_VISION_SHM_DIR` (default `/dev/shm`). Provision enough shared memory for the live
vision tensors; the mapping remains charged to host/cgroup memory after unlinking its
filename.

Sharing applies to CPU-staged vision RPCs on Gloo groups. Each model-parallel group
shares one mapping per participating node for its batch. Independent DP replicas can
progress separately. All ranks in a group must call the same collectives in order. Token
tensors and integer image grids use the regular broadcast.

For Ling VL, only the first pipeline stage (the DP head's TP × CP group) reads image and
video pixels. Other stages still receive grids and token types for mRoPE. Models without
grid-only support continue to share pixels on all ranks.

With `AREAL_RTENSOR_TRANSPORT=rdma`, the DP head broadcasts references for image
RTensors. One leader per participating node fetches each distinct shard directly from
its producer and copies it into the shared mapping. Repeated image references share a
view within the call. Leaders bypass the persistent fetch cache, so later calls can
fetch the same shard again. Each leader releases temporary tensors before fetching the
next group. A single large shard still needs its full size in temporary memory. Allow
every node to reach the producer. Inline images and HTTP-only jobs still send pixels
from the DP head to the other node leaders. Non-Gloo groups use the regular broadcast.

For local multimodal SFT, configure the RTensor transport on the controller as well as
the actor workers. The controller publishes image tensors during each training or
evaluation RPC. The publisher rejects HTTP requests without a response size limit. If an
actor still uses the default HTTP transport, set `AREAL_RTENSOR_TRANSPORT=rdma` on that
actor. Image and video grids stay inline for the regular broadcast. Keep the controller
reachable from all actor nodes on a trusted job network. SPMD and remote datasets do not
use this publisher.

Concurrent RDMA reads of the same ordered shard versions and byte range share one staged
window on the SFT controller. The controller copies the data and computes its checksum
once. Each reader verifies the checksum and acknowledges its own lease. A window admits
up to 32 concurrent readers. Expiry closes admission and retires the registration after
the last reader finishes. The controller keeps no cache across windows or training
steps.

Receivers validate the mapping header before reading. If a leader fails to fetch a shard
or a rank cannot open the mapping, all ranks in the group raise before using the images.
Fatal process exits still require distributed job failure handling.

Mappings are unlinked after all local readers open them, before copying data. Their
lifetime is owned by live tensor references. Do not delete active shared-memory mappings
as an OOM workaround. This feature does not increase cgroup limits or release
model/optimizer memory.

## Compare a single workload

`tests/benchmarks/vision_memory.py` runs a synthetic proxy-to-actor pipeline in fresh
processes: two prompts reuse the same eight images, PIL resizes 2048-square images to
512-square images, and 12 trajectories reference the same 24 MiB float32 vision tensor.
Actual RTensor compaction uses an in-memory storage adapter. The unique stored image
shards are encoded and transferred through a pipe, and eight real Gloo ranks receive
them. A separate sampler reads the proxy and all actor processes' PSS approximately
every 20 ms plus sampling overhead. Shared pages are counted proportionally instead of
summing duplicate RSS.

Five variants use identical input, sizes and rank counts:

| Variant       | Alias fix + node sharing | Direct RPC buffer | Lazy decode |
| ------------- | ------------------------ | ----------------- | ----------- |
| `main`        | No                       | No                | No          |
| `shared`      | Yes                      | No                | No          |
| `shared-rpc`  | Yes                      | Yes               | No          |
| `shared-lazy` | Yes                      | No                | Yes         |
| `all`         | Yes                      | Yes               | Yes         |

All variants must produce the same output SHA256. Main produces 12 distinct image shards
during compaction; all sharing variants produce one. `original_decodes` should be 16
without lazy decode and 8 with it. The benchmark fixes the image policy explicitly and
uses dense RGB float32 storage; it does not invoke a model-specific HF processor, HTTP
server, GPU model or optimizer. The storage adapter retains actual tensors without
networking; token shard transfers are excluded. The benchmark therefore measures the
combined image-processing/compaction/encoding/broadcast path, not a production training
run.

Export the unchanged serializer from the tested main revision and run each variant in a
fresh interpreter, from the repository root with its dependencies installed:

```bash
baseline_dir=$(mktemp -d)
git show 7fb167a30:areal/infra/rpc/serialization.py > "$baseline_dir/serialization.py"
git show 7fb167a30:areal/infra/rpc/rtensor.py > "$baseline_dir/rtensor.py"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
for variant in main shared shared-rpc shared-lazy all; do
  python tests/benchmarks/vision_memory.py \
    --variant "$variant" --baseline-root "$baseline_dir" \
    --output "/tmp/vision-memory-$variant.json"
done
```

Compare both `peak_pss_mib` (maximum simultaneous aggregate PSS) and the `resident`
phase after broadcasting. Repeat runs and report ranges: process initialization,
allocator retention and PSS sampling cause variation. Phase peaks cannot be added:
reducing encoding allocations may leave the JSON serialization/transfer stage as the
global peak. Likewise, the node-shared source still holds its original tensor. The
sampler excludes its own process and samples processes sequentially, so these are
sampled estimates rather than atomic kernel high-water marks.

## Measured example

Measured on 2026-11-17 against main `7fb167a30`, using Python 3.12.3, PyTorch 2.9.1, the
default workload above and three fresh runs per variant. All 15 runs produced identical
image hashes. Units below are MiB.

| Variant       | Median total peak PSS | Three-run range |
| ------------- | --------------------: | --------------: |
| `main`        |                7790.7 |   7779.8–7816.3 |
| `shared`      |                5345.8 |   5341.3–5349.3 |
| `shared-rpc`  |                5350.3 |   5335.7–5365.7 |
| `shared-lazy` |                5278.4 |   5263.3–5278.9 |
| `all`         |                5279.4 |   5238.9–5286.7 |

The combined reduction is 2511.4 MiB (32.2%). Most comes from sharing; adding both copy
optimizations to sharing reduces this workload's median total peak by 66.5 MiB (1.2%).
The RPC-only incremental difference is within run variation: avoiding an encoding
allocation does not guarantee a reduction in the maximum of later JSON/transfer phases.
Lazy decode accounts for the measurable additional reduction here. Do not add isolated
microbenchmark savings or extrapolate these percentages to a full training job.

The initial version passed 173 targeted CPU tests and a real two-node/four-rank Gloo
run. The DP-capable transport passes 175 targeted CPU tests. Additional real
two-node/eight-rank tests cover both node-local DP replicas and two DP replicas that
each span both nodes. They verify staggered startup, unequal stream lengths, changing
source ranks, singleton groups, repeated aliases, actual shared storage, isolation
between replicas and nodes, and removal of mapping filenames. These are CPU transport
tests; they do not validate a full GPU training run or establish DP-specific savings
percentages.
