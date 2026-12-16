# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from areal.trainer.ppo import drift_audit


def test_audit_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AREAL_LOGP_AUDIT_DIR", raising=False)
    assert drift_audit.start() is None


@pytest.mark.parametrize("capture", [False, True])
def test_audit_aligns_versions_and_excludes_masked_positions(
    tmp_path: Path, capture: bool
) -> None:
    observer = drift_audit.Observer(tmp_path, capture)
    data = {
        "input_ids": torch.arange(8).reshape(1, 8),
        "versions": torch.tensor([[-1, 3, 2, 1, 0, 4, -1, 3]]),
    }
    gap = torch.tensor([[0.5, 0.6, 1.0, 3.0, 2.0, 1.5, 8.0, 9.0]], requires_grad=True)
    valid = torch.tensor([[True] * 6 + [False, False]])
    totals = {}

    def record(mask, reduce_type, **metrics):
        for key, metric in metrics.items():
            assert not metric.requires_grad
            totals[key] = metric[mask].sum().item()

    with patch.object(drift_audit.stats_tracker, "stat_compact", record):
        drift_audit.collect(observer, data, 3, valid, -gap, gap * 0, gap + 1)
    assert totals["audit_current_diff"] == 0.5
    assert totals["audit_current_tail"] == 0.0
    assert totals["audit_one_tail"] == pytest.approx(0.6)
    assert totals["audit_two_diff"] == 1.0
    assert totals["audit_older_diff"] == 3.0
    assert totals["audit_unknown_n"] == 2
    assert totals["audit_unknown_diff"] == 3.5
    drift_audit.finish(observer, 3)
    assert not observer.capture_rows
    assert not (tmp_path / "v3.tmp").exists()
    output = tmp_path / "v3.pt"
    assert output.exists() == capture
    if capture:
        rows = torch.load(output, weights_only=True)["microbatches"][0]
        assert rows[0, :4].tolist() == [3, 1, 4, 0]
