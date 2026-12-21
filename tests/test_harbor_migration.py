# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the migrated TB1 integral verifier."""

import hashlib
import os
import shlex
import subprocess
import sys

import pytest

from examples.harbor import tasks
from examples.harbor.scripts import patch_tb1_verifier as migration
from examples.harbor.scripts.run_experiment import _fixture


@pytest.fixture
def integral(tmp_path, monkeypatch):
    """Stand in for the pinned setup without downloading packages or task content."""
    task = _fixture(tmp_path, migration.TASK, "Write an answer.", "false")
    script = task / "tests/test.sh"
    script.write_text("#!/bin/bash\nset -euo pipefail\n# Run pytest\nexit 42\n")
    (task / "tests/test_outputs.py").write_text(
        "from pathlib import Path\n"
        "def test_output():\n"
        "    assert Path('answer').read_text() == 'correct'\n"
    )
    monkeypatch.setattr(
        migration, "_BROKEN_SHA256", hashlib.sha256(script.read_bytes()).hexdigest()
    )
    return task


def test_strict_split_requires_corrected_integral_verifier(integral):
    """Reject a stale split, then accept the same task after an idempotent repair."""
    row = {"task_id": migration.TASK, "task_path": str(integral)}
    with pytest.raises(ValueError, match="prepare_tb1.sh"):
        tasks._identities(row, strict=True)
    script = integral / "tests/test.sh"
    migration.patch_verifier(integral.parent)
    fixed = script.read_bytes()
    migration.patch_verifier(integral.parent)
    assert script.read_bytes() == fixed
    assert os.access(script, os.X_OK)
    tasks._identities(row, strict=True)


def test_migration_refuses_unknown_integral_script(integral):
    """A different benchmark revision must not be silently rewritten."""
    script = integral / "tests/test.sh"
    script.write_text("#!/bin/bash\nexit 77\n")
    with pytest.raises(ValueError, match="Unexpected"):
        migration.patch_verifier(integral.parent)
    assert script.read_text() == "#!/bin/bash\nexit 77\n"


@pytest.mark.parametrize(
    "answer,expected", [("correct", "1"), ("wrong", "0"), (None, None)]
)
def test_integral_verifier_grades_only_completed_tests(
    tmp_path, integral, answer, expected
):
    """Execute the repaired shell and pytest from a separate workspace like Harbor."""
    migration.patch_verifier(tmp_path)
    workspace = tmp_path / "app"
    binary = workspace / ".tbench-testing/bin/pytest"
    binary.parent.mkdir(parents=True)
    binary.write_text(
        f'#!/bin/bash\nexec {shlex.quote(sys.executable)} -m pytest "$@"\n'
    )
    binary.chmod(0o755)
    test_file = integral / "tests/test_outputs.py"
    if answer is None:
        test_file.unlink()  # A missing verifier must not produce a measured zero.
    else:
        (workspace / "answer").write_text(answer)
    reward = tmp_path / "reward.txt"
    script = (integral / "tests/test.sh").read_text()
    script = script.replace("/tests/test_outputs.py", shlex.quote(str(test_file)))
    script = script.replace("/logs/verifier/reward.txt", shlex.quote(str(reward)))
    result = subprocess.run(
        ["bash", "-c", script],
        cwd=workspace,
        env={"PATH": os.environ["PATH"], "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        check=False,
    )
    if expected is None:
        assert result.returncode == 4
        assert not reward.exists()
    else:
        assert result.returncode == 0
        assert reward.read_text().strip() == expected
