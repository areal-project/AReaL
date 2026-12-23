---
package: example-package
github: owner/repository
branch_template: v${VERSION}
upstream_paths:
  - example/package/api.py
---

# Package compatibility checklist

Replace all examples when adding a package. Omit the branch template when there is no
reliable release tag. See [maintenance](../CHECKLIST_MAINTENANCE.md).

## Affected Files

Use the live import inventory. Name the engine, service and indirect consumers that
require review, including protocol-only clients and test fixtures.

## API Usage Catalog

### 1. Operation and upstream symbol

Identify the local file and enclosing function. Record which arguments, return values,
side effects and failure behavior the caller depends on. Specify a focused regression
check and its prerequisites.

## Version-Guarded Code

Identify exact pins, feature probes and fallback paths. Describe the evidence needed to
change them. Include tests for supported variants.
