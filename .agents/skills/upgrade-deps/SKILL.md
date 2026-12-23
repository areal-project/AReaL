---
name: upgrade-deps
description: Audit or upgrade AReaL runtime dependencies across the SGLang and vLLM manifests, locks, Docker stages and package-specific API contracts.
---

# Audit or upgrade dependencies

Accept package targets such as `name==version`, a backend-qualified target
(`name==version@sglang` or `name==version@vllm`), or a Git revision for mbridge. For a
read-only audit, stop after inspection and report discrepancies. Do not resolve,
install, build or publish just to inspect the current state.

## Establish the baseline

From the repository root, use Python 3.11 or 3.12. No runtime packages are imported.

```bash
python .agents/skills/upgrade-deps/scripts/inspect_deps.py
python .agents/skills/upgrade-deps/scripts/inspect_deps.py --imports sglang vllm
```

The first command reports declarations and all locked resolutions for the eight
checklist packages and Torch. For other packages inspect both manifests and locks
directly. The second command adds file, line and symbol for direct imports of the
selected packages. Save the first output outside the checkout for comparison after
locking. Review platform markers, indexes, source revisions and wheel hashes as well as
versions. Use [checklist maintenance](CHECKLIST_MAINTENANCE.md) for dynamic and indirect
uses.

| Backend | Manifest              | Lock           | CUDA image                                                              |
| ------- | --------------------- | -------------- | ----------------------------------------------------------------------- |
| SGLang  | `pyproject.toml`      | `uv.lock`      | Default `VARIANT=sglang`, inspect `SGLANG_BASE_IMAGE`                   |
| vLLM    | `pyproject.vllm.toml` | `uv.vllm.lock` | `VARIANT=vllm`, inspect builder, explicit Torch install and final image |

Both current CUDA builds use cu130. Check `Dockerfile` directly for the selected stages.
`Dockerfile.rocm` and `requirements-rocm.txt` have separate pins and builds. Retain
compatibility paths needed by those installations.

## Resolve scope

Check `ESCAPABLE_PACKAGES` and `BACKEND_EXTRAS` in
`areal/tools/check_pyproject_consistency.py`. An exception permits divergence. It does
not require changing both variants or making their pins identical.

| Package and checklist                            | Declaration sites and coupling                                                                                                                          |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [sglang](checklists/sglang.md)                   | Default manifest's `sglang` extra. Check the image, Torch, FlashInfer, server patches and plugins.                                                      |
| [vllm](checklists/vllm.md)                       | vLLM manifest's `vllm` extra. Check the image, Torch, worker extension and server entry points.                                                         |
| [megatron-core](checklists/megatron-core.md)     | Both `megatron` extras and uv overrides. Review both bridges, checkpoint layout and optimizer guards.                                                   |
| [megatron-bridge](checklists/megatron-bridge.md) | Both extras, `tool.uv.sources` wheel and `tool.uv.dependency-metadata`. Verify the patched distribution and its requirements.                           |
| [mbridge](checklists/mbridge.md)                 | Both `megatron` extras use a Git pin. Compare the full resolved SHA, including when package metadata is unchanged.                                      |
| [transformers](checklists/transformers.md)       | Backend-specific project constraints and uv overrides. Check Bridge metadata and each marker-specific lock result.                                      |
| [peft](checklists/peft.md)                       | Backend-specific project constraints. Check Bridge metadata, LoRA export and both servers.                                                              |
| [torchao](checklists/torchao.md)                 | Default `cuda-train` extra vs vLLM project dependencies. Check against the selected Torch build.                                                        |
| torch                                            | Inspect project requirements, extras, indexes and Docker pins. Check compiled extensions, torchao and the selected server. No separate Torch checklist. |

For an ambiguous target with different backend constraints, clarify the intended variant
before changing pins. Preserve the Intel macOS Torch exception. For a package outside
the table inspect its actual declaration, consumers and upstream constraints. Ask before
adding dependencies.

## Check compatibility and apply the change

1. Inspect the corresponding checklist and its live import inventory for every requested
   package. Include coupled packages. Confirm the actual source and compare the current
   and proposed artifacts as described in
   [checklist maintenance](CHECKLIST_MAINTENANCE.md). Check signatures, return shapes,
   private attributes, version guards and protocol semantics.
1. Edit the applicable manifest locations together. Distinguish project constraints, uv
   overrides, extra dependencies and mirrored wheel requirements. Preserve markers and
   intentional differences. Inspect `tool.uv.sources` for source changes. Never relax a
   guard or force an override just to make resolution succeed.
1. Run `python areal/tools/check_pyproject_consistency.py` and then
   `bash scripts/uv_lock.sh` once. The script regenerates **both** locks and temporarily
   swaps the default files. Protect unrelated changes and avoid concurrent writers. If
   resolution fails, identify the conflicting constraints within that variant, agree on
   any out-of-scope changes and repeat.
1. Compare the inspection output and both lock diffs with the baseline. Audit transitive
   changes too, including new or removed platform resolutions. Investigate unexpected
   updates in the other backend.
1. Adapt affected callers and tests. Review build stages and matching runtime libraries
   for ABI changes, including the extension build and Torch Memory Saver. Check
   backend-specific compatibility branches before removing old code. Refresh the
   relevant checklist with new contracts and guards.
1. Run targeted tests with the matching backend and the relevant GPU or server checks
   when available. Follow the [verification guide](../verify-change/SKILL.md) and run
   `pre-commit run --all-files` before committing. Review lock changes again after
   hooks.

## Report

Summarize requested and resolved changes per variant, artifact sources, transitive
changes, conflicts, Docker impact, compatibility findings, test results and remaining
gaps. Keep summaries out of the working tree unless a file is requested. For a requested
PR use [create-pr](../create-pr/SKILL.md). For an explicitly requested image build
inspect `.github/workflows/build-docker-image.yml` for its current inputs and test
triggers.
