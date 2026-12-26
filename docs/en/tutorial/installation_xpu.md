# Installation (Intel XPU)

**Note**: There is no published Intel XPU image yet, so you build one from
[`Dockerfile.xpu`](https://github.com/areal-project/AReaL/blob/main/Dockerfile.xpu) as
described below. Like the CUDA and ROCm images, it has a vLLM and an SGLang variant, and
both variants support the FSDP2 training engine.

## Prerequisites

### Hardware Requirements

The following hardware configurations have been tested:

- **GPU**: 4x Intel Arc Pro B60 (24 GB) in one node (vLLM variant)
- **GPU**: 2x Intel Arc Pro B70 (32 GB) in one node (vLLM and SGLang variants)

### Software Requirements

Each variant of `Dockerfile.xpu` builds on the inference engine's official XPU image and
keeps its XPU builds of PyTorch, the inference engine, Triton and oneCCL.

| Component     | vLLM variant                           | SGLang variant                        |
| ------------- | -------------------------------------- | ------------------------------------- |
| Host OS (B60) | Ubuntu 25.10, kernel 6.17, `xe` driver | -                                     |
| Host OS (B70) | Ubuntu 24.04, kernel 6.8, `xe` driver  | Ubuntu 24.04, kernel 6.8, `xe` driver |
| Docker        | 29.5.3 (B60), 29.1.3 (B70)             | 29.1.3 (B70)                          |
| Base image    | `vllm/vllm-openai-xpu:v0.33.0`         | `lmsysorg/sglang:v0.5.20-xpu`         |
| Container OS  | Ubuntu 24.04                           | Ubuntu 24.04                          |
| PyTorch       | 2.14.0+xpu                             | 2.13.0+xpu                            |
| vLLM          | 0.33.0+xpu                             | -                                     |
| SGLang        | -                                      | 0.5.20                                |
| oneCCL        | 2022.1                                 | 2022.0                                |
| Transformers  | 5.20.2                                 | 5.12.1                                |
| Ray           | 2.59.0                                 | 2.55.1                                |

**Note**: This tutorial does not cover the installation of the GPU driver. See the
[Intel GPU driver documentation](https://dgpu-docs.intel.com/) for the driver.

## Runtime Environment

The pinned Python packages that the image adds to the base image are listed in
[`requirements-xpu.txt`](https://github.com/areal-project/AReaL/blob/main/requirements-xpu.txt)
for the vLLM variant and in
[`requirements-xpu-sglang.txt`](https://github.com/areal-project/AReaL/blob/main/requirements-xpu-sglang.txt)
for the SGLang variant.

### Build the Image

Run the build from the root of the AReaL repository. The `VARIANT` build argument
selects the inference engine, `vllm` by default:

```bash
git clone https://github.com/areal-project/AReaL
cd AReaL
docker build -f Dockerfile.xpu -t areal-runtime:dev-xpu-vllm .
docker build -f Dockerfile.xpu --build-arg VARIANT=sglang -t areal-runtime:dev-xpu-sglang .
```

Nothing is compiled, so the build takes a few minutes after the base image is pulled. At
the end, it checks that the XPU PyTorch was not replaced and that AReaL's vLLM server or
SGLang engine imports.

### Create Container

```bash
docker run -it --name areal-xpu \
   --device=/dev/dri \
   --ipc=host --network host \
   --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
   --ulimit nofile=65536:65536 \
   -v /path/to/mount:/path/to/mount \
   areal-runtime:dev-xpu-vllm \
   /bin/bash
```

For the SGLang variant, use `areal-runtime:dev-xpu-sglang` instead.

- `--device=/dev/dri` exposes all GPUs to the container. To give the container only some
  of them, pass their `card*` and `renderD*` nodes one by one instead, for example
  `--device=/dev/dri/card1 --device=/dev/dri/renderD129`. `ls -l /dev/dri/by-path` shows
  which nodes belong to which PCI device.
- `--ipc=host` gives the container the host's shared memory, so `--shm-size` is not
  needed.
- Keep `--cap-add=SYS_PTRACE` and `--security-opt seccomp=unconfined`. oneCCL shares GPU
  memory between processes with the `pidfd_getfd` system call. Without them, oneCCL logs
  `pidfd is not supported, fallbacks to drmfd exchange mode`, and the first collective
  between training processes fails with `onecclCommInitRank failed with code 11`.
- `--ulimit nofile=65536:65536` raises the open-file limit, which is 1024 in a container
  by default. With 1024, rollout requests fail with `[Errno 24] Too many open files`.
- With `--network host`, AReaL's services listen on the node IP instead of the loopback
  address. Read [Required Settings](#xpu-required-settings) before launching a job.

### Use Your Own AReaL Checkout

The image installs the AReaL source it was built from under `/AReaL`. To use a different
checkout, reinstall from it to override the bundled copy:

```bash
cd /path/to/mount/AReaL
# vLLM variant only; skip for SGLang. This modifies the checkout's project file.
cp pyproject.vllm.toml pyproject.toml
uv pip install --no-deps -e .
```

Keep `--no-deps`. `pyproject.toml` pins a CUDA PyTorch, and resolving dependencies would
replace the image's XPU build.

### Custom Environment Installation

The Docker image is the validated installation path. For custom XPU environments:

- Do not run `uv sync --extra cuda`, and do not use plain `uv run` in the repository:
  both install the CUDA PyTorch from the lock file. Activate the environment and run
  `python` directly. If using `uv run`, activate the intended environment and use
  `uv run --active --no-sync` to select it without changing its packages.
- `requirements-xpu.txt` and `requirements-xpu-sglang.txt` are dependency deltas for the
  pinned base images, not complete standalone requirements files. Installing PyTorch and
  the vLLM or SGLang XPU packages alone does not reproduce those environments; a
  standalone recipe is not yet validated.
- Put the environment's `lib` directory on `LD_LIBRARY_PATH`, as the base image does.
  oneCCL loads its plugins by file name, and without it XCCL initialization fails with
  `oneCCL could not be initialized! Could not load any plugin`.

## Required Settings

<a id="xpu-required-settings"></a>

1. **Admin API key.** AReaL refuses to start a service on a non-loopback address with
   the default admin API key, which is in the public source. Set a unique key, for
   example `+rollout.agent.admin_api_key=<your-key>`, or, on a trusted network only,
   `export AREAL_ALLOW_DEFAULT_ADMIN_KEY=1`.
1. **Tensor parallelism.** With `t2` or more in the vLLM backend, add
   `+vllm.enforce_eager=true`. With XPU graphs, vLLM 0.33's tensor-parallel all-reduce
   fails (`ext_oneapi_get_graph() can only be called on recording queues`) and the
   generated text is garbage.
1. **Device visibility.** AReaL sets `ZE_AFFINITY_MASK` for each worker itself. If
   `ZE_AFFINITY_MASK` is already set in your shell or container, `unset` it before
   launching.
1. **SGLang attention backend (SGLang variant).** Add `+sglang.attention_backend=null`
   so that SGLang selects its XPU attention backend. The default, `fa3`, is
   FlashAttention 3 for NVIDIA GPUs, and the SGLang server fails at startup with
   `FlashAttention v3 Backend requires SM>=80 and SM<=90`.
1. **Training attention (SGLang variant).** Add
   `+actor.attn_impl=kernels-community/flash-attn2@v3`, and the same for `ref` when the
   config has a reference model. The SGLang variant's Transformers loads
   `flash_attention_2` from `kernels-community/flash-attn2` without a version, which has
   no XPU build for PyTorch 2.13, and the trainer fails with
   `Cannot find a build variant for this system in kernels-community/flash-attn2`.
   Version 3 of the kernel has one.
1. **SGLang memory pool (SGLang variant).** Set `sglang.mem_fraction_static=0.5`. With
   the `0.8` of the example configs, the SGLang server ran out of GPU memory during the
   first rollout on a 32 GB GPU and exited with
   `level_zero backend failed with error: 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES)`. AReaL
   then keeps retrying the server instead of exiting, so stop the job if you see this
   error.

## Limitations

- Each image includes one inference engine: use `vllm:` for rollout with the vLLM
  variant and `sglang:` with the SGLang variant. Use `fsdp:` for training. Neither image
  includes Megatron-Core or Transformer Engine.
- The vLLM variant does not include `torch_memory_saver`, so features that need it, such
  as colocating rollout and training on the same GPUs, are not available. The SGLang
  variant's base image includes `torch_memory_saver`, but colocation has not been
  validated on XPU.

## Run an Example

Once the environment is ready, start with the GSM8K GRPO example from the
[Quickstart](quickstart.md). On a node with 4 GPUs, use 2 for inference and 2 for
training. Micro-batches of 4096 tokens keep the trainer within 24 GB per GPU:

```bash
python3 examples/math/gsm8k_rl.py --config examples/math/gsm8k_grpo.yaml \
    scheduler.type=local cluster.n_gpus_per_node=4 \
    rollout.backend=vllm:d2p1t1 actor.backend=fsdp:d2p1t1 \
    "+rollout.agent.admin_api_key=${AREAL_ADMIN_API_KEY:?Set AREAL_ADMIN_API_KEY to a unique key}" \
    actor.mb_spec.max_tokens_per_mb=4096 ref.mb_spec.max_tokens_per_mb=4096 \
    +total_train_steps=3
```

With the SGLang variant, add the SGLang settings from
[Required Settings](#xpu-required-settings). The following run was validated on a node
with 2 GPUs (32 GB each), 1 for inference and 1 for training, with a smaller model and
batch size:

```bash
python3 examples/math/gsm8k_rl.py --config examples/math/gsm8k_grpo.yaml \
    scheduler.type=local cluster.n_gpus_per_node=2 \
    rollout.backend=sglang:d1p1t1 actor.backend=fsdp:d1p1t1 \
    actor.path=Qwen/Qwen3-0.6B \
    "+rollout.agent.admin_api_key=${AREAL_ADMIN_API_KEY:?Set AREAL_ADMIN_API_KEY to a unique key}" \
    +sglang.attention_backend=null sglang.mem_fraction_static=0.5 \
    +actor.attn_impl=kernels-community/flash-attn2@v3 \
    +ref.attn_impl=kernels-community/flash-attn2@v3 \
    train_dataset.batch_size=64 valid_dataset.batch_size=64 \
    actor.mb_spec.max_tokens_per_mb=4096 ref.mb_spec.max_tokens_per_mb=4096 \
    +total_train_steps=3
```

After each training step, the log prints `Train step N/M done.`. Seeing that line means
inference, training and weight updates all work. Keep the leading `+` on
`total_train_steps`, because the example YAML files have no such key.
