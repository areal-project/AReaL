---
name: modify-config
description: Change AReaL configuration dataclasses, YAML defaults or CLI overrides while preserving existing recipes.
---

# Change configuration

1. Read `.agents/rules/api-config.md`. Identify the entry script, config class and
   actual reader. Distinguish experiment configuration in `areal/api/cli_args.py` from
   service CLI flags under `areal/v2/cli/`. Trace nested overrides, serializers and the
   final consumer.
1. Compare an existing recipe before and after. For compatible additions provide a
   default, help metadata and validation. Check omitted values, explicit overrides and
   invalid combinations. Get authorization for breaking changes. Preserve old names
   through deprecation when renaming.
1. For experiment parsing test `parse_cli_args`, `to_structured_cfg` and
   `OmegaConf.to_object` as appropriate. `load_expr_config` also reconfigures name
   resolution and can write a config on rank zero. Isolate these effects in a temporary
   directory. Preserve redaction in saved YAML and logs.
1. Inspect affected examples. Run the relevant config tests and
   `tests/test_generate_cli_docs.py` for generator changes. Regenerate CLI docs with
   `python docs/generate_cli_docs.py` in the target backend's configured environment
   after dataclass changes and review the output.
