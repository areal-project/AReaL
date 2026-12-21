# SPDX-License-Identifier: Apache-2.0
"""Check one-step update evidence using tiny local CPU checkpoints."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from examples.harbor.scripts.update_evidence import verify_update

from areal.utils.printing import tabulate_stats

_A = "model.language_model.layers.0.mlp.gate_proj.weight"
_B = "model.language_model.layers.7.self_attn.v_proj.weight"
_SAVED = "runuser/smoke/trial0/default/epoch0epochstep0globalstep0"
_SYNC = "Loading weights from disk done in 10.05s. Respond time: 6.12s."


def _console(*, lr=1e-6, grad=9.1368):
    table = tabulate_stats(
        {
            "ppo_actor/update/grad_norm": grad,
            "ppo_actor/update/lr": lr,
            "ppo_actor/task_reward/avg": 0.0 if grad == 0 else 0.5,
        }
    )
    return (
        "Train step 0/20 done.\n"  # Evaluation before training
        f"{_SYNC}\n"
        "\x1b[32mEpoch 1/20 Step 1/1 Train step 1/20 done.\x1b[0m\n"
        f"Stats (1/1):\n{table}\n"
        "Training completes! Total time elapsed 65.00.\n"
    )


def _weights(path: Path, values, *, sharded=False):
    path.mkdir(parents=True, exist_ok=True)
    if not sharded:
        save_file(values, path / "model.safetensors")
        return
    owners = {}
    for i, (key, tensor) in enumerate(values.items(), 1):
        name = f"model-{i:05d}-of-{len(values):05d}.safetensors"
        owners[key] = name
        save_file({key: tensor}, path / name)
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": owners})
    )


def _run(tmp_path: Path, *, grad=9.1368, updated=None, sharded_base=True):
    base, saves, log = (
        tmp_path / "base",
        tmp_path / "checkpoints",
        tmp_path / "console.log",
    )
    log.write_text(_console(grad=grad))
    before = {_A: torch.zeros(12, 3, dtype=torch.bfloat16), _B: torch.ones(2, 4)}
    after = dict(before)
    if updated:
        after.update(updated)
    _weights(base, before, sharded=sharded_base)
    _weights(saves / _SAVED, after, sharded=not sharded_base)
    return base, saves, log


@pytest.mark.parametrize("sharded_base", [True, False])
def test_verify_update_reads_actual_stats_and_both_hf_layouts(tmp_path, sharded_base):
    paths = _run(tmp_path, updated={_B: torch.zeros(2, 4)}, sharded_base=sharded_base)
    result = verify_update(*paths)
    assert result["checkpoint"] == _SAVED
    assert result["grad_norm"] == pytest.approx(9.1368)
    assert result["lr"] == pytest.approx(1e-6)
    assert result["disk_sync"]
    assert result["sampled_tensors"] == 2
    assert result["sampled_elements"] == 44
    assert result["changed_elements"] == 8


def test_control_and_unexpected_noop(tmp_path):
    paths = _run(tmp_path, grad=0)
    assert verify_update(*paths, control=True)["changed_elements"] == 0
    with pytest.raises(ValueError, match="grad_norm"):
        verify_update(*paths)
    paths[-1].write_text(_console())
    with pytest.raises(ValueError, match="No sampled weights"):
        verify_update(*paths)
    with pytest.raises(ValueError, match="grad_norm"):
        verify_update(*paths, control=True)


def test_control_catches_weight_drift(tmp_path):
    paths = _run(tmp_path, grad=0, updated={_B: torch.zeros(2, 4)})
    with pytest.raises(ValueError, match="control changed"):
        verify_update(*paths, control=True)


@pytest.mark.parametrize(
    ("updated", "error"),
    [
        (torch.ones(2, 3), "shape"),
        (torch.ones(2, 4).double(), "dtype"),
        (torch.full((2, 4), float("nan")), "Invalid projection"),
    ],
)
def test_rejects_incomparable_slices(tmp_path, updated, error):
    with pytest.raises(ValueError, match=error):
        verify_update(*_run(tmp_path, updated={_B: updated}))


@pytest.mark.parametrize(
    ("text", "error"),
    [
        (_console().replace(_SYNC, ""), "disk sync"),
        (_console().replace("Training completes!", ""), "training completion"),
        (_console() + _console(), "exactly one"),
        (_console(lr=0), "learning rate"),
        (_console(lr=float("nan")), "Non-finite"),
        (_console(grad=float("inf")), "Non-finite"),
        (_console().replace("ppo_actor/update/lr", "other/update/lr"), "metric"),
    ],
)
def test_rejects_insufficient_log_evidence(tmp_path, text, error):
    paths = _run(tmp_path, updated={_B: torch.zeros(2, 4)})
    paths[-1].write_text(text)
    with pytest.raises(ValueError, match=error):
        verify_update(*paths)


def test_wrong_shard_owner_and_multiple_runs(tmp_path):
    paths = _run(tmp_path, updated={_B: torch.zeros(2, 4)})
    index = paths[0] / "model.safetensors.index.json"
    manifest = json.loads(index.read_text())
    owners = manifest["weight_map"]
    owners[_A], owners[_B] = owners[_B], owners[_A]
    index.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="checkpoint shard"):
        verify_update(*paths)
    (paths[1] / _SAVED.replace("smoke", "another")).mkdir(parents=True)
    with pytest.raises(ValueError, match="exactly one"):
        verify_update(*paths)


def test_partial_projection_overlap_rejects_isolated_match(tmp_path):
    base, saves, log = (
        tmp_path / "base",
        tmp_path / "checkpoints",
        tmp_path / "console.log",
    )
    log.write_text(_console())
    keys = [f"model.layers.{i}.mlp.up_proj.weight" for i in range(6)]
    _weights(base, {name: torch.zeros(2, 3) for name in keys})
    _weights(saves / _SAVED, {name: torch.ones(2, 3) for name in keys[:5]})
    assert verify_update(base, saves, log)["changed_elements"] == 30
    _weights(saves / _SAVED, {keys[0]: torch.ones(2, 3)})
    with pytest.raises(ValueError, match="Insufficient shared projection"):
        verify_update(base, saves, log)


@pytest.mark.parametrize("control", [True, False])
def test_run_gate_joins_trial_trace_version_and_update(tmp_path, control):
    import getpass

    from examples.harbor.scripts.run_experiment import check_run

    mode = "control" if control else "smoke"
    model, _, _ = _run(
        tmp_path,
        grad=0 if control else 1.5,
        updated={} if control else {_B: torch.zeros(2, 4)},
    )
    logs = tmp_path / "logs" / getpass.getuser() / "test" / "trial0"
    trials = tmp_path / "test/trial0/harbor_trials"
    (tmp_path / "eval_ids.txt").write_text("smoke-marker\n")

    def write(file, rows):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("".join(json.dumps(row) + "\n" for row in rows))

    write(
        logs / "session_tracer/rollout/sessions-r0.jsonl",
        [
            {"task_id": 0, "session_id": i, "role": "rollout", "status": "accepted"}
            for i in range(4)
        ],
    )
    for split, policy, size in [
        ("rollout", 0, 4),
        ("eval-rollout", 0, 2),
        ("eval-rollout", 1, 2),
    ]:
        evaluation = split == "eval-rollout"
        task = "smoke-marker" if evaluation else "smoke-draw"
        rows = []
        for slot in range(size):
            sid = f"{policy}:{slot}-session{policy}"
            name = f"{task}-{sid.replace(':', '-')}-12345678"
            path = (trials / "eval" if evaluation else trials) / name
            (path / "verifier").mkdir(parents=True)
            grade = 1 if evaluation else (0 if control else slot % 2)
            (path / "verifier/reward.txt").write_text(str(grade))
            (path / "result.json").write_text(
                json.dumps(
                    {
                        "task_name": task,
                        "trial_name": name,
                        "verifier_result": {"rewards": {"all_passed": grade}},
                    }
                )
            )
            rows.append(
                {
                    "task_id": policy,
                    "session_id": sid,
                    "sample_idx": slot,
                    "head_version": policy,
                    "tail_version": policy,
                    "reward": grade,
                    "prompt_len": 4,
                    "seqlen": 10,
                    "completion": "done",
                    "metadata": {
                        "harbor_task_id": task,
                        "harbor_trial_name": name,
                        "harbor_rewards": {"all_passed": grade},
                    },
                }
            )
        write(logs / split / str(policy) / "batch.jsonl", rows)
    report = check_run(mode, tmp_path, model, "test")
    assert report["verified_episodes"] == 8
    assert (report["changed_elements"] == 0) == control

    # Even if the scalar scores agree, evidence belonging to another slot fails.
    rows[0]["metadata"], rows[1]["metadata"] = rows[1]["metadata"], rows[0]["metadata"]
    write(logs / "eval-rollout/1/batch.jsonl", rows)
    with pytest.raises(ValueError, match="proxy session"):
        check_run(mode, tmp_path, model, "test")
