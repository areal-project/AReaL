# Maintaining dependency checklists

## Locate the real dependency

Use `scripts/inspect_deps.py` from the [upgrade guide](SKILL.md) to compare declarations
and resolutions. A universal lock can contain several versions for one package. Match
the deployment's platform, Python version and selected extras. Inspect the lock diff for
any changes outside the focused package list.

- For an index distribution, inspect the wheel matching the deployed build or its
  matching source distribution. Verify the downloaded artifact against the lock hash.
  Read Python files without executing setup code. A repository tag alone cannot
  establish what a patched or platform-specific wheel contains.
- For a direct URL, check the exact artifact, source URL, hash and any
  `tool.uv.dependency-metadata` entries. Compare mirrored requirements against the wheel
  metadata. In particular the Megatron Bridge wheel can differ from the NVIDIA tag of
  the same version.
- For a Git source, use the full resolved revision after the fragment in the lock. Fetch
  the commit into a temporary checkout and verify its object ID. A commit hash is not a
  branch name. Clean up only files created by this audit.

Checklist `upstream_paths` are relative to the import root in the unpacked distribution.
Locate that root first in source checkouts, for example `python/` for SGLang or `src/`
for Transformers. `github` and `branch_template` are navigation hints when available.
The installed source wins on discrepancies.

## Discover uses

Run the helper with `--imports` and the package names under review. Without explicit
names it scans all checklist packages and omits the broad Torch import inventory. It
parses Python files under `areal/`, `tests/`, `examples/` and `r3/`, including nested
and type-checking imports. It reports direct imports, including aliases, without loading
any target package. Follow aliases and callers in the current source. Do not count
imports as verified API signatures.

Search separately for string-based imports, CLI launches, function globals, monkey
patches, registration, stubs, HTTP requests and schema-only consumers. For example, from
the repository root:

```bash
rg -n 'import_module|find_spec|__globals__|__version__|version_is_' areal tests examples
rg -n 'logprob_start_len|/generate|/v1/(chat/)?completions|/areal_' areal
rg -n 'adapter_config.json|peft_config|lora_alpha|target_modules' areal
rg -n 'megatron|mbridge|sglang|vllm|torchao|transformers|peft' Dockerfile* requirements-rocm.txt
```

## Check and update the contracts

1. Start with the affected engines and services. Trace each sensitive call into model
   adapters, configuration, launchers and the output consumer. Inspect tests and
   examples for unique uses and conditional fallbacks.
1. Compare signatures including defaults, keyword-only arguments and returned objects.
   Inspect serialization, device placement, numerical units, async ownership and
   teardown. For protocols check method, path, payload, response layout, failure status
   and retry behavior on both sides.
1. Exercise enabled and fallback paths. Recheck exact-version gates, private APIs,
   source patch fingerprints and optional hardware branches. Document any branch that
   could not be exercised.
1. Maintain the manual catalog by **behavior**. For a new contract add an AReaL file and
   symbol, the upstream module and an observable check. Point at live code instead of
   copying entire call sites, line numbers or lists of every importer. Group callers
   only when their behavior matches.
1. List newly covered, changed, removed and unverified contracts in the audit. Check
   resource paths in each affected artifact. Run the harness tests after editing
   checklists.

## Add a package

Copy the [checklist template](checklists/_TEMPLATE.md), name the file after the
distribution, and replace its metadata, example paths and checks. Link it from the
upgrade guide. The discovery helper maps hyphens to module separators, for example
`megatron-core` to `megatron.core`. Extend the mapping and its tests if the distribution
uses a different import name. Keep version thresholds only when they express a guard in
the actual implementation.
