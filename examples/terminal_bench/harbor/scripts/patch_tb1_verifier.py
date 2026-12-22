# SPDX-License-Identifier: Apache-2.0
"""Adapt the pinned TB1 integral verifier to Harbor's mounted test directory."""

import argparse
import hashlib
from pathlib import Path

TASK = "multistep-definite-integral"
# Harbor 0.27.0 migration of terminal-bench d28711d0. Keep the setup and tests
# untouched. Never rewrite a different version of the benchmark script.
_BROKEN_SHA256 = "35bd3743ba74cca60c8a5994685eb1d5a53145e9e4433f35ce4c379a1e19de84"

# Invoke pytest directly in the venv created by the original setup. A launcher
# failure must not look like pytest status 1 (a measured test failure). Harbor
# captures stdout, so no tee pipeline or subsequent echo can mask the status.
_RUNNER = b"""# Run pytest
status=0
.tbench-testing/bin/pytest /tests/test_outputs.py -rA -v --capture=no || status=$?
case "$status" in
    0) reward=1 ;;
    1) reward=0 ;;
    *) exit "$status" ;;
esac
echo "$reward" > /logs/verifier/reward.txt
"""


def needs_patch(script: bytes) -> bool:
    return hashlib.sha256(script).hexdigest() == _BROKEN_SHA256


def patch_verifier(pool: Path) -> None:
    """Repair a fresh migration or a copy of a previously migrated training split."""
    tests = pool / TASK / "tests"
    script = tests / "test.sh"
    if any(path.is_symlink() for path in (tests.parent, tests, script)):
        raise ValueError(f"Refusing to patch a symlink: {script}")
    if not (tests / "test_outputs.py").is_file():
        raise FileNotFoundError(tests / "test_outputs.py")
    original = script.read_bytes()
    if original.endswith(_RUNNER):
        return
    if not needs_patch(original):
        raise ValueError(f"Unexpected {TASK} verifier. Check the pinned migration.")
    setup, _ = original.split(b"# Run pytest\n", 1)
    script.write_bytes(setup + _RUNNER)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path, help="Directory of migrated TB1 tasks")
    patch_verifier(parser.parse_args().pool)
