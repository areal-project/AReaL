# Installation (Intel XPU)

**Note**: There is no published Intel XPU image yet, so you build one from
[`Dockerfile.xpu`](https://github.com/areal-project/AReaL/blob/main/Dockerfile.xpu) as
described below. The image supports the vLLM inference backend and the FSDP2 training
engine.

## Prerequisites

### Hardware Requirements

The following hardware configurations have been tested:

- **GPU**: 4x Intel Arc Pro B60 (24 GB) in one node
- **GPU**: 2x Intel Arc Pro B70 (32 GB) in one node

### Software Requirements

`Dockerfile.xpu` builds on vLLM's official XPU image, `vllm/vllm-openai-xpu:v0.33.0`,
and keeps its XPU builds of PyTorch, vLLM, Triton and oneCCL.

| Component     | Version                                |
| ------------- | -------------------------------------- |
| Host OS (B60) | Ubuntu 25.10, kernel 6.17, `xe` driver |
| Host OS (B70) | Ubuntu 24.04, kernel 6.8, `xe` driver  |
| Docker        | 29.5.3 (B60), 29.1.3 (B70)             |
| Base image    | `vllm/vllm-openai-xpu:v0.33.0`         |
| Container OS  | Ubuntu 24.04                           |
| PyTorch       | 2.14.0+xpu                             |
| vLLM          | 0.33.0+xpu                             |
| oneCCL        | 2022.1                                 |
| Transformers  | 5.20.2                                 |
| Ray           | 2.59.0                                 |

**Note**: This tutorial does not cover the installation of the GPU driver. See the
[Intel GPU driver documentation](https://dgpu-docs.intel.com/) for the driver.

## Runtime Environment

The pinned Python packages that the image adds to the base image are listed in
[`requirements-xpu.txt`](https://github.com/areal-project/AReaL/blob/main/requirements-xpu.txt).

### Build the Image

Run the build from the root of the AReaL repository:

```bash
git clone https://github.com/areal-project/AReaL
cd AReaL
docker build -f Dockerfile.xpu -t areal-runtime:dev-xpu-vllm .
```

Nothing is compiled, so the build takes a few minutes after the base image is pulled. At
the end, it checks that the XPU PyTorch was not replaced and that AReaL's vLLM server
imports.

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
- `requirements-xpu.txt` is a dependency delta for the pinned base image, not a complete
  standalone requirements file. Installing PyTorch and the vLLM XPU wheel alone does not
  reproduce that environment; a standalone recipe is not yet validated.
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

## Limitations

- The image includes neither SGLang nor Megatron-Core, Transformer Engine or
  `torch_memory_saver`. Use `vllm:` for rollout and `fsdp:` for training. Features that
  need `torch_memory_saver`, such as colocating rollout and training on the same GPUs,
  are not available.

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

After each training step, the log prints `Train step N/M done.`. Seeing that line means
inference, training and weight updates all work. Keep the leading `+` on
`total_train_steps`, because the example YAML files have no such key.
