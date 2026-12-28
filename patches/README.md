# Third-party patches

Patches applied to pinned third-party sources during the NPU image build
(`Dockerfile.a2`, `Dockerfile.a3`). Each patch is applied with `git apply` at an
explicit point in the target's installation, so a patch that no longer applies fails the
build instead of silently dropping the fix. The vLLM and FLA-NPU patches run after
installation. The Megatron-Bridge patch runs immediately after checkout.

| Patch                                       | Applies to               | Image     | Upstream                                                                                                                                                                                                           | Delete when                                     |
| ------------------------------------------- | ------------------------ | --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------- |
| `vllm-exact-token-validation.patch`         | vLLM `v0.34.0`           | A2 and A3 | none — AReaL-local                                                                                                                                                                                                 | upstream exposes an equivalent prompt assertion |
| `fla-npu-l2norm-tail.patch`                 | FLA-NPU `26.11.0`        | A2 and A3 | [L2Norm backward](https://github.com/flashserve/flash-linear-attention-npu/blob/v26.11.0-release/fla/ops/triton/triton_core/l2norm.py#L104)                                                                        | both wheels handle partial blocks               |
| `megatron-bridge.v0.5.1-vision-dp-cp.patch` | Megatron-Bridge `v0.5.1` | A2 and A3 | [Bridge#4784](https://github.com/NVIDIA-NeMo/Megatron-Bridge/pull/4784), [Qwen3-ASR guard](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/main/src/megatron/bridge/models/qwen3_asr/hf_qwen3_asr/__init__.py) | the pin contains both upstream fixes            |

## vLLM 0.34 and vllm-ascend

The vllm-ascend pin includes
[#15981](https://github.com/vllm-project/vllm-ascend/pull/15981), which repairs cached
upstream MoE factory bindings in already imported model modules. The local Qwen3-MoE
import-order workaround is no longer needed. This is separate from the Megatron-Bridge
Qwen3-ASR registration guard below, which is still required.

The vLLM patch preserves AReaL's exact-token generation contract, so that a multimodal
rollout computes behavior logprobs from the same token sequence it trains on. See issue
#1612 for the problem statement and the staged plan.

- **vllm#51478** — merged upstream on 2026-08-11, after the `v0.23.0` and `v0.26.0` tags
  and included in `v0.30.0`. Adds `content_parts` to `/inference/v1/generate` so one
  request carries caller-supplied token ids together with raw media. Python frontend
  only: AReaL launches vLLM through `areal.engine.vllm_ext.areal_vllm_server`, which
  patches Python vLLM's `build_app`.
- **exact-token-validation** — AReaL-local, no upstream equivalent. vLLM expands
  multimodal placeholders itself, so the caller sends the collapsed prompt in
  `token_ids` and its locally expanded prompt in `expected_token_ids`; the server
  refuses to generate unless its expansion matches. The patch must not reference AReaL's
  pause event — weight-update policy stays in AReaL source.

## FLA-NPU backward pass

The
[26.11.0 release](https://github.com/flashserve/flash-linear-attention-npu/releases/tag/v26.11.0-release)
still has
[issue #958](https://github.com/flashserve/flash-linear-attention-npu/issues/958). For
head dimensions up to 512, the Triton L2Norm backward kernel divides the flattened row
count by 16 and rounds down. It leaves the last partial block of the gradient
uninitialized. Both wheels have bounds checks, so rounding up schedules the missing rows
safely. The patch applies to the installed wheel. AReaL's runtime L2Norm shim covers
MindSpeed's fallback implementation separately.

Run `pytest tests/test_fla_npu_l2norm.py` on each device before retiring this patch.

## Runtime shims with PyTorch 2.13

- The
  [torch-npu 2.13.0.post2 source](https://github.com/Ascend/pytorch/blob/92de852d2b4072094870221f4492b3bc814eb4a1/torch_npu/csrc/distributed/ProcessGroupHCCL.cpp)
  still indexes a static rank vector in the **HCCL** coalescing path. Keep the fused P2P
  fallback in `torch_npu_compat.py` until mixed-size root groups pass on A2 and A3. The
  object gather workaround in Megatron addresses a separate serialization issue.
- Preserve the application's signal handlers when the adaptor imports **TorchAir** and
  keep the guard for native **MSTX** `range_end()` calls without an ID. Transformers
  5.19 no longer needs the global image-processor warning filter.
- The **Qwen3.5** FSDP patch calls MindSpeed directly for uncached training and
  delegates cached calls to Transformers. Packed training requires a sequence-aware
  convolution because ordinary convolution mixes adjacent samples.
- [MindSpeed 26.3](https://github.com/Ascend/MindSpeed/blob/157a43551dc6c44487cafe519e4e8b6e32f279fa/mindspeed/features_manager/moe/fb_overlap.py)
  counts stages in parsed MCore pipeline layouts directly. AReaL no longer patches its
  validator.

## AWEX source override

The ARM64 images install AWEX from `HwVanICI/asystem-awex` at
`f3e6f53ae41442995e37e154dff80e6e2daf5888`, immediately after vLLM installation. This
revision includes expert-name normalization and in-place refresh of derived Ascend
inference weights. No local AWEX patches are applied.

Build with `--build-arg AWEX_COMMIT=` to use the AWEX version in `pyproject.npu.toml`
instead. That fallback does not receive these source fixes. `AWEX_REPO` and
`AWEX_COMMIT` select the source override. When enabled, the application dependency
install filters AWEX from a temporary manifest, preserving the source installation. The
final dependency check skips the source override and checks the manifest requirement
only when the override is disabled.

## Megatron-Bridge compatibility fixes

**Megatron-Bridge#4784** fixes the autograd collective used when
`vision_dp_when_cp=True`. Its backward pass must sum gradients from every CP rank before
slicing the local image range. It also keeps empty-image and frozen-vision ranks in the
collective and creates empty outputs in the model parameter dtype. Without the complete
fix, training can silently compute incomplete vision gradients or hang when ranks do not
participate symmetrically.

The vision portion contains the two production-source changes from upstream commit
`1d65d5756f2bf9f7f8734467a72272901bfcb4e3`. Those hunks apply directly to the pinned
Megatron-Bridge `v0.5.1` revision and do not require Megatron-Core 0.19. Remove the
vision portion when the Bridge pin contains that commit.

The same patch also carries the current upstream Qwen3-ASR registration guard.
Transformers 5.19 includes a native `qwen3_asr` config, so Bridge must skip all three
vendored Auto-class registrations when that native mapping exists. Without the guard,
importing `megatron.bridge` fails before actor model construction.

## Preserving version metadata

vLLM and vllm-ascend use setuptools-scm, which adds a development suffix to a dirty
checkout. Install vLLM in editable mode before patching it so the generated
`vllm/_version.py` records the clean tag and Python loads the patched source. The build
checks the recorded tag after applying the patch.

The vllm-ascend build captures the clean version before editing its requirements and
passes it to setuptools-scm during installation. Upstream pins `torch-npu==2.13.0.post2`
and `triton-ascend==3.6.0.post3` in both build and runtime requirements. The images omit
the standalone `mindie-motor-coord` package for disaggregated prefill because it
requires protobuf 7 and SwanLab requires protobuf below 7. The build checks the
installed vllm-ascend version against the clean version.

## Bumping vLLM

The patch contents follow the versions in `VLLM_TAG` / `VLLM_ASCEND_BRANCH`. Keep the
vLLM patch filenames stable across upgrades; update their contents, header provenance,
and the target versions in the table above. If a fix has landed, delete the patch and
its `COPY` / `git apply` lines from both Dockerfiles.
