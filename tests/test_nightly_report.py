# SPDX-License-Identifier: Apache-2.0

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml


@pytest.mark.skipif(
    shutil.which("node") is None, reason="github-script requires Node.js"
)
def test_nightly_report_includes_failure_annotation_when_runner_disconnects() -> None:
    """Replay a lost runner (#2129), an OOM failure, and a pytest failure."""
    workflow = Path(__file__).parents[1] / ".github/workflows/nightly.yml"
    report = yaml.safe_load(workflow.read_text())["jobs"]["report"]
    script = report["steps"][0]["with"]["script"]
    # Run the actual actions/github-script body against local GitHub API fixtures.
    fixtures = r"""
    process.env.CI_RESULT = 'failure';
    const context = {repo: {}, sha: 'abc123'};
    const core = {info: () => {}, warning: console.warn};
    const jobs = [1, 2, 3, 4].map(id => ({
      id, name: 'job-' + id, conclusion: 'failure',
      steps: [{name: 'pytest', conclusion: (id === 2 || id === 4) ? 'failure' : null}],
      check_run_url: '/check-runs/' + (id + 10),
    }));
    const github = {
      paginate: (method, params) => method(params),
      rest: {
        issues: {
          listForRepo: () => [],
          createLabel: () => {},
          create: ({body}) => { process.stdout.write(body); return {data: {number: 1}}; },
        },
        actions: {
          listJobsForWorkflowRunAttempt: () => jobs,
          downloadJobLogsForWorkflowRun: ({job_id}) => ({
            data: job_id === 2 ? 'FAILED tests/test_one.py'
              : job_id === 4 ? 'torch.OutOfMemoryError: CUDA out of memory'
              : 'test_' + job_id + ' PASSED',
          }),
        },
        checks: {
          listAnnotations: ({check_run_id}) => {
            console.error('lookup ' + check_run_id);
            if (check_run_id === 13) throw new Error('unavailable');
            if (check_run_id === 14) {
              return [{annotation_level: 'failure', message: 'Out of memory'}];
            }
            return [
              {annotation_level: 'warning', message: 'unrelated warning'},
              {annotation_level: 'failure', message: 'Runner lost communication'},
            ];
          },
        },
      },
    };
    """
    result = subprocess.run(
        ["node", "--input-type=module"],
        input=fixtures + "await (async () => {" + script + "})();",
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )

    assert "Runner lost communication" in result.stdout
    assert "unrelated warning" not in result.stdout
    assert "FAILED tests/test_one.py" in result.stdout
    assert "Check annotation: Out of memory" in result.stdout
    assert "torch.OutOfMemoryError" in result.stdout
    assert "lookup 11" in result.stderr
    assert "lookup 12" not in result.stderr
    assert "lookup 14" in result.stderr
    assert "lookup 13" in result.stderr and "test_3 PASSED" in result.stdout
