# SPDX-License-Identifier: Apache-2.0

import io

import pytest
import torch
from torch.distributed.checkpoint import save

from areal.models.mcore.ling_placement import (
    ExpertPlacement,
    check_checkpoint_placement,
)

_HEADER = (
    "layer_0_based,logical_expert_id,current_ep_rank,current_local_slot,"
    "proposed_ep_rank,proposed_local_slot\n"
)
# A three-cycle catches mistakes that a self-inverse swap would hide.
_MOVES = "1,1,0,1,1,0\n1,2,1,0,1,1\n1,3,1,1,0,1\n"


def _placement(moves=_MOVES):
    return ExpertPlacement.from_csv(
        _HEADER + moves, layers=3, first_moe=1, experts=4, ep=2
    )


@pytest.mark.parametrize(
    "moves",
    [
        "",
        _MOVES + _MOVES,
        _MOVES.replace("1,1,0,1,1,0", "0,1,0,1,1,0"),
        _MOVES.replace("1,1,0,1,1,0", "3,1,0,1,1,0"),
        _MOVES.replace("1,1,0,1,1,0", "1,1,1,1,1,0"),
        _MOVES.replace("1,1,0,1,1,0", "1,1,0,1,1,1"),
        _MOVES.replace("1,1,0,1,1,0", "1,1,0,1,2,0"),
        _MOVES.replace("1,1,0,1,1,0", "1,1,0,1,0,2"),
        "1,1,0,1,1,0\n",
        "1,1,0,1,1,\n",
    ],
)
def test_invalid_placement(moves):
    with pytest.raises(ValueError):
        _placement(moves)


def test_global_names():
    placement = _placement()
    assert placement.order[1] == (0, 3, 1, 2)
    for layer in range(1, 3):
        prefix = f"decoder.layers.{layer}.mlp."
        for suffix in (
            "router.weight",
            "router.expert_bias",
            "shared_experts.linear_fc2.weight",
        ):
            assert placement.logical_name(prefix + suffix) == prefix + suffix
        for fc in (1, 2):
            key = prefix + f"experts.linear_fc{fc}.weight"
            names = [placement.logical_name(key + str(i)) for i in range(4)]
            assert names == [key + str(i) for i in placement.order[layer]]
    with pytest.raises(ValueError):
        placement.logical_name("decoder.layers.1.mlp.experts.linear_fc1.weight")


def test_checkpoint_placement(tmp_path, monkeypatch):
    meta = _placement().checkpoint(tp=2, cp=1, pp=1, etp=1)
    payload = io.BytesIO()
    torch.save([meta], payload)
    placed, plain = tmp_path / "placed", tmp_path / "plain"
    save({"ling_expert_placement/shard_0_1": payload}, checkpoint_id=placed)
    save({"weight": torch.ones(1)}, checkpoint_id=plain)
    from torch.distributed.checkpoint import FileSystemReader

    reads = []
    original = FileSystemReader.read_metadata

    def read(reader):
        reads.append(reader)
        return original(reader)

    monkeypatch.setattr(FileSystemReader, "read_metadata", read)
    check_checkpoint_placement(str(plain), None)
    check_checkpoint_placement(str(placed), meta)
    assert len(reads) == 2
    for path, expected in (
        (plain, meta),
        (placed, None),
        (placed, dict(meta, topology=(1, 2, 1, 2, 1))),
        (placed, dict(meta, physical_to_logical=(tuple(range(4)),) * 3)),
    ):
        with pytest.raises(ValueError, match="differs"):
            check_checkpoint_placement(str(path), expected)


@pytest.mark.parametrize("reordered", [False, True])
def test_checkpoint_manager_rejects_different_physical_layout(
    tmp_path, monkeypatch, reordered
):
    pytest.importorskip("megatron.core")
    pytest.importorskip("mbridge")
    from types import SimpleNamespace

    from areal.api import MegatronParallelStrategy
    from areal.engine.megatron_utils import checkpointer
    from areal.models.mcore.ling_vl_bridge import LingVLBridge
    from areal.models.mcore.registry import checkpoint_metadata_for

    parallel = MegatronParallelStrategy(tensor_parallel_size=2, expert_parallel_size=2)
    hf = SimpleNamespace(model_type="bailing_moe_v3_vl")
    if reordered:
        save({"weight": torch.ones(1)}, checkpoint_id=tmp_path)
        bridge = object.__new__(LingVLBridge)
        bridge.packed_sft_adapter = SimpleNamespace(placement=_placement())
    else:
        # A different backend still needs the guard when no layout was requested.
        payload = io.BytesIO()
        torch.save([_placement().checkpoint(tp=2, cp=1, pp=1, etp=1)], payload)
        save({"ling_expert_placement/shard_0_1": payload}, checkpoint_id=tmp_path)
        bridge = None

    extra = checkpoint_metadata_for(bridge, hf, parallel)
    assert extra.key == "ling_expert_placement"
    assert (extra.value is not None) == reordered
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    manager = checkpointer.MegatronCheckpointManager(
        [], None, None, model_metadata=extra
    )
    monkeypatch.setattr(
        manager,
        "generate_state_dict",
        lambda *a, **kw: pytest.fail("loaded tensors before preflight"),
    )
    with pytest.raises(RuntimeError, match="placement or topology differs"):
        manager._load_checkpoint(str(tmp_path))


@pytest.mark.parametrize(
    "case",
    [
        "native",
        "reordered",
        "unknown_key",
        "malformed",
        "wrong_version",
        "invalid_permutation",
    ],
)
def test_cpu_export_and_resume_validate_same_checkpoint(tmp_path, case):
    from examples.vlm.ling32_flash import convert_ling32_dcp_to_hf as export

    expected = _placement().checkpoint(tp=2, cp=1, pp=1, etp=1)
    config = dict(num_hidden_layers=3, num_experts=4, first_k_dense_replace=1)
    key = "ling_expert_placement/shard_0_1"
    value = expected
    if case == "unknown_key":
        key += "_other"
    elif case == "malformed":
        value = "corrupt"
    elif case == "wrong_version":
        value = dict(expected, version=2)
    elif case == "invalid_permutation":
        value = dict(expected, physical_to_logical=((0, 0, 0, 0),) * 3)
    payload = io.BytesIO()
    torch.save([value], payload)
    save(
        {"weight": torch.ones(1)} if case == "native" else {key: payload},
        checkpoint_id=tmp_path,
    )
    reader = export.CachedFileSystemReader(tmp_path)
    if case in ("native", "reordered"):
        stored = None if case == "native" else expected
        check_checkpoint_placement(str(tmp_path), stored)
        assert export.load_expert_order(reader, config) == (
            stored and stored["physical_to_logical"]
        )
    else:
        with pytest.raises(ValueError):
            check_checkpoint_placement(str(tmp_path), expected)
        with pytest.raises(ValueError):
            export.load_expert_order(reader, config)


def test_fit_local_tables(tmp_path):
    import json

    import numpy as np

    from examples.vlm.ling32_flash.fit_expert_placement import (
        fit,
        read_loads,
        write_csv,
    )

    for i in range(2):
        rows = [[1, j, count * (i + 1)] for j, count in enumerate([13, 11, 3, 1])]
        (tmp_path / f"expert_loads_{i}_test.table.json").write_text(
            json.dumps(dict(columns=["layer", "expert", "tokens"], data=rows[::-1]))
        )
    first, loads = read_loads(tmp_path, 1, 2)
    order = fit(loads, 2, 3)
    path = tmp_path / "placement.csv"
    write_csv(path, first, order, 2)
    placement = ExpertPlacement.from_csv(
        path.read_text(), layers=2, first_moe=1, experts=4, ep=2
    )
    assert first == 1
    np.testing.assert_array_equal(placement.order[1], order[0])
    np.testing.assert_allclose(loads[0, order[0]].reshape(2, 2).sum(1), [2, 2])
    with pytest.raises(ValueError, match="exactly one"):
        read_loads(tmp_path, 1, 3)
    with pytest.raises(ValueError, match="No beneficial"):
        write_csv(path, first, fit(np.ones((1, 4)), 2, 3), 2)


def _check_placement_on_two_ranks(rank, url, path, meta):
    from datetime import timedelta

    import torch.distributed as dist

    from areal.engine.megatron_utils.checkpointer import _run_checkpoint_action
    from areal.trainer.sft_trainer import _placement_snapshot

    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=url, timeout=timedelta(seconds=45)
    )
    try:
        group = dist.group.WORLD
        csv_path = str(path) + ".csv"
        # A stale or inaccessible file on a peer must not change its mapping.
        assert (
            _placement_snapshot(csv_path if rank == 0 else "missing.csv", group)
            == _HEADER + _MOVES
        )
        assert _placement_snapshot(None, group) is None
        with pytest.raises(ValueError, match="Cannot read expert placement"):
            _placement_snapshot(csv_path + ".missing" if rank == 0 else csv_path, group)

        def check(expected):
            assert rank == 0
            check_checkpoint_placement(path, expected)

        _run_checkpoint_action(rank, "placement validation", lambda: check(meta))
        with pytest.raises(RuntimeError, match="placement or topology differs"):
            _run_checkpoint_action(rank, "placement validation", lambda: check(None))
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
def test_placement_failure_reaches_every_rank(tmp_path):
    """Nonreaders must exit the same failed preflight before model load."""
    pytest.importorskip("megatron.core")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Requires Gloo")
    path = tmp_path / "checkpoint"
    (tmp_path / "checkpoint.csv").write_text(_HEADER + _MOVES)
    meta = _placement().checkpoint(tp=2, cp=1, pp=1, etp=1)
    payload = io.BytesIO()
    torch.save([meta], payload)
    save({"ling_expert_placement/shard_0_1": payload}, checkpoint_id=path)
    torch.multiprocessing.start_processes(
        _check_placement_on_two_ranks,
        args=((tmp_path / "group").as_uri(), str(path), meta),
        nprocs=2,
        start_method="fork",
    )
