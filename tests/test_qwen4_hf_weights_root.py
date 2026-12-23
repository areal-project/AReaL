# SPDX-License-Identifier: Apache-2.0

import json
import os
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import load_file, save_file
from transformers import PretrainedConfig

from areal.models.mcore.mcore_bridge_checkpoint import (
    _qwen4_weight_source,
    finalize_mcore_bridge_checkpoint,
    preflight_qwen4_hf_export,
)

ROOT = "AREAL_QWEN4_HF_WEIGHTS_ROOT"
INDEX = "model.safetensors.index.json"
VISION = "model.visual.patch_embed.weight"
TEXT = "lm_head.weight"


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    root = tmp_path / "original"
    view = tmp_path / "view"
    out = tmp_path / "export"
    for directory in (root, view, out):
        directory.mkdir()
    (root / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    save_file({TEXT: torch.ones(2)}, root / "text.safetensors")
    save_file({VISION: torch.arange(3)}, root / "vision.safetensors")
    mapping = {TEXT: "text.safetensors", VISION: "vision.safetensors"}
    (root / INDEX).write_text(json.dumps({"weight_map": mapping}))
    for path in root.iterdir():
        (view / path.name).symlink_to(path)
    for directory, limit in ((root, 16777216), (view, 1048576)):
        (directory / "preprocessor_config.json").write_text(
            json.dumps({"size": {"shortest_edge": 65536, "longest_edge": limit}})
        )
    monkeypatch.setenv(ROOT, str(root))
    return root, view, out


@pytest.mark.parametrize(
    "name", ["config.json", INDEX, "text.safetensors", "vision.safetensors"]
)
def test_mismatched_view_rejected(checkpoint, name):
    root, view, out = checkpoint
    (view / name).unlink()
    (view / name).write_bytes((root / name).read_bytes())
    with pytest.raises(ValueError, match="does not match"):
        _qwen4_weight_source(str(view), str(out))


@pytest.mark.parametrize("name", ["config.json", INDEX, "vision.safetensors"])
def test_file_escaping_trusted_root_rejected(checkpoint, name):
    root, view, out = checkpoint
    outside = root.parent / name
    (root / name).rename(outside)
    (root / name).symlink_to(outside)
    with pytest.raises(ValueError, match="Invalid Qwen4 HF source file"):
        _qwen4_weight_source(str(view), str(out))


@pytest.mark.parametrize(
    "name", ["/tmp/x.safetensors", "../x.safetensors", "weights.bin"]
)
def test_untrusted_index_entry_rejected(checkpoint, name):
    root, view, out = checkpoint
    (root / INDEX).write_text(json.dumps({"weight_map": {TEXT: name}}))
    with pytest.raises(ValueError, match="Invalid Qwen4 HF shard name"):
        _qwen4_weight_source(str(view), str(out))


def test_missing_extra_and_aliased_output_rejected(checkpoint):
    root, view, out = checkpoint
    assert _qwen4_weight_source(str(view), str(out)) == str(root)
    for source in (root, view):
        with pytest.raises(ValueError, match="overwrite"):
            _qwen4_weight_source(str(view), str(source))
    (out / "model.safetensors").symlink_to(root / "text.safetensors")
    with pytest.raises(ValueError, match="Linked"):
        _qwen4_weight_source(str(view), str(out))
    (out / "model.safetensors").unlink()
    (view / "unindexed.safetensors").touch()
    with pytest.raises(ValueError, match="shard set"):
        _qwen4_weight_source(str(view), str(out))
    (view / "vision.safetensors").unlink()
    with pytest.raises(FileNotFoundError):
        _qwen4_weight_source(str(view), str(out))


@pytest.mark.parametrize("case", ["root_child", "view_child", "link", "dangling_link"])
def test_engine_rejects_unsafe_output_before_mkdir(checkpoint, case, monkeypatch):
    engine_module = pytest.importorskip("areal.engine.megatron_engine")
    root, view, out = checkpoint
    third = out.parent / "third"
    if case != "dangling_link":
        third.mkdir()
        (third / "marker").write_text("unchanged")
    if case in ("link", "dangling_link"):
        target = out.parent / "output-link"
        target.symlink_to(third, target_is_directory=True)
        message = "must not be a symlink"
    else:
        target = (root if case == "root_child" else view) / "new-child" / "step"
        message = "overwrite"

    def gather(statuses, value, group):
        statuses[0] = value

    monkeypatch.setattr(dist, "get_world_size", Mock(return_value=1))
    monkeypatch.setattr(dist, "all_gather_object", gather)
    writer = Mock()
    engine = SimpleNamespace(
        model=[],
        bridge_cls="mcore-bridge",
        config=SimpleNamespace(is_critic=False),
        hf_config=SimpleNamespace(model_type="qwen4_moe"),
        bridge=SimpleNamespace(model_path=str(view), save_weights=writer),
        cpu_group=None,
    )
    with pytest.raises(RuntimeError, match=message):
        engine_module.MegatronEngine._save_model_to_hf(engine, str(target))
    writer.assert_not_called()
    for source in (root, view):
        assert not (source / "new-child").exists()
    if case == "dangling_link":
        assert not third.exists()
    else:
        assert list(third.iterdir()) == [third / "marker"]
        assert (third / "marker").read_text() == "unchanged"


@pytest.mark.parametrize("include_vision", [False, True])
def test_restore_uses_trusted_weights_and_view_processor(
    checkpoint, monkeypatch, include_vision
):
    pytest.importorskip("mcore_bridge.utils.qwen4_exp_checkpoint")
    root, view, out = checkpoint
    config = PretrainedConfig()
    config.model_type = "qwen4_moe"
    trained = {TEXT: torch.full((2,), 7.0)}
    if include_vision:
        trained[VISION] = torch.arange(3) + 5
    save_file(trained, out / "model.safetensors")
    monkeypatch.setattr(dist, "get_rank", Mock(return_value=0))
    monkeypatch.setattr(dist, "get_global_rank", Mock(return_value=0))
    monkeypatch.setattr(dist, "broadcast_object_list", Mock())

    def finalize():
        return finalize_mcore_bridge_checkpoint(
            str(view),
            str(out),
            hf_config=config,
            language_model_only=not include_vision,
            mtp_enabled=False,
            cpu_group=None,
        )

    monkeypatch.delenv(ROOT)
    with pytest.raises(RuntimeError, match="index escapes"):
        finalize()
    monkeypatch.setenv(ROOT, str(root))
    result = finalize()
    assert result["restored_keys"] == ([] if include_vision else [VISION])
    mapping = json.loads((out / INDEX).read_text())["weight_map"]
    torch.testing.assert_close(
        load_file(out / mapping[TEXT])[TEXT], trained[TEXT], rtol=0, atol=0
    )
    torch.testing.assert_close(
        load_file(out / mapping[VISION])[VISION],
        trained.get(VISION, torch.arange(3)),
        rtol=0,
        atol=0,
    )
    assert (out / "preprocessor_config.json").read_bytes() == (
        view / "preprocessor_config.json"
    ).read_bytes()


def _preflight_worker(rank, directory):
    base = Path(directory)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{base}/gloo",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:

        def preflight(output):
            preflight_qwen4_hf_export(str(base / "view"), str(output), dist.group.WORLD)

        preflight(base / "export")
        with pytest.raises(RuntimeError, match="overwrite"):
            preflight(base / "original")
        for bad in (base / "occupied", base / "occupied" / "child"):
            with pytest.raises(RuntimeError, match="on rank 1: .*not a directory"):
                preflight(bad if rank == 1 else base / "export")
        if rank == 1:
            del os.environ[ROOT]
        with pytest.raises(RuntimeError, match="differs across ranks"):
            preflight(base / "export")
        os.environ.pop(ROOT, None)
        preflight(base / "export")
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
def test_preflight_fails_all_writers_together(checkpoint):
    root, _, _ = checkpoint
    (root.parent / "occupied").touch()
    mp.spawn(_preflight_worker, args=(str(root.parent),), nprocs=2)


@pytest.mark.parametrize(
    "case, match",
    [
        ("missing_text", "missing required non-restorable"),
        ("missing_visual", "missing required non-restorable"),
        ("unknown", "unknown checkpoint tensors"),
        ("bad_shape", "shape differs"),
        ("bad_type", "dtype differs"),
        ("other_root", "does not match"),
        ("linked_index", "Linked"),
        ("linked_output", "Linked"),
        ("relative_root", "absolute path"),
    ],
)
def test_strict_export_guards(checkpoint, monkeypatch, case, match):
    pytest.importorskip("mcore_bridge.utils.qwen4_exp_checkpoint")
    root, view, out = checkpoint
    config = PretrainedConfig()
    config.model_type = "qwen4_moe"
    trained = {TEXT: torch.ones(2), VISION: torch.arange(3)}
    if case == "missing_text":
        del trained[TEXT]
    elif case == "missing_visual":
        del trained[VISION]
    elif case == "unknown":
        trained["other"] = torch.ones(1)
    elif case == "bad_shape":
        trained[TEXT] = torch.ones(3)
    elif case == "bad_type":
        trained[TEXT] = torch.ones(2, dtype=torch.float64)
    elif case == "other_root":
        wrong = out.parent / "wrong"
        wrong.mkdir()
        (wrong / "config.json").write_bytes((root / "config.json").read_bytes())
        monkeypatch.setenv(ROOT, str(wrong))
    elif case == "linked_index":
        (out / INDEX).symlink_to(root / INDEX)
    elif case == "linked_output":
        (out / "extra.safetensors").hardlink_to(root / "text.safetensors")
    elif case == "relative_root":
        monkeypatch.setenv(ROOT, "relative")
    save_file(trained, out / "model.safetensors")
    monkeypatch.setattr(dist, "get_rank", Mock(return_value=0))
    monkeypatch.setattr(dist, "get_global_rank", Mock(return_value=0))
    monkeypatch.setattr(dist, "broadcast_object_list", Mock())
    with pytest.raises(RuntimeError, match=match):
        finalize_mcore_bridge_checkpoint(
            str(view),
            str(out),
            hf_config=config,
            language_model_only=False,
            mtp_enabled=False,
            cpu_group=None,
        )
    assert not (out / "config.json").exists()


@pytest.mark.parametrize("case", ["source", "view", "link", "dangling", "valid"])
def test_periodic_export_checks_before_directory_creation(
    checkpoint, monkeypatch, case
):
    """Run the public training save path with the override only in the actor."""
    engine_module = pytest.importorskip("areal.engine.megatron_engine")
    pytest.importorskip("mcore_bridge.utils.qwen4_exp_checkpoint")
    from areal.api.cli_args import SaverConfig
    from areal.api.io_struct import FinetuneSpec
    from areal.infra.controller.train_controller import TrainController
    from areal.utils.saver import Saver

    source, view, out = checkpoint
    monkeypatch.delenv(ROOT)
    fileroot = {"source": source, "view": view}.get(case, out)
    target = Path(
        Saver.get_model_save_path("exp", "run", str(fileroot), 0, 0, 0, create=False)
    )
    third = out.parent / "third"
    if case in ("link", "dangling"):
        if case == "link":
            third.mkdir()
            (third / "marker").write_bytes(b"untouched")
        target.parent.mkdir(parents=True)
        target.symlink_to(third, target_is_directory=True)

    def gather(statuses, value, group):
        statuses[0] = value

    monkeypatch.setattr(dist, "get_world_size", Mock(return_value=1))
    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(dist, "get_rank", Mock(return_value=0))
    monkeypatch.setattr(dist, "get_global_rank", Mock(return_value=0))
    monkeypatch.setattr(dist, "broadcast_object_list", Mock())
    monkeypatch.setattr(dist, "barrier", Mock())
    monkeypatch.setattr(engine_module, "current_platform", Mock())

    def save_weights(models, path, cpu_group):
        save_file({TEXT: torch.full((2,), 7.0)}, Path(path) / "model.safetensors")

    writer = Mock(side_effect=save_weights)
    engine = object.__new__(engine_module.MegatronEngine)
    engine._weight_residency = None
    engine._checkpoint_aware_context = Mock(side_effect=lambda **kwargs: nullcontext())
    engine.model = []
    engine.config = SimpleNamespace(is_critic=False)
    engine.hf_config = PretrainedConfig()
    engine.hf_config.model_type = "qwen4_moe"
    engine.bridge_cls = "mcore-bridge"
    engine.bridge = SimpleNamespace(model_path=str(view), save_weights=writer)
    engine.mcore_config = SimpleNamespace(language_model_only=True, enable_mtp=False)
    engine.process_group_initialized = True
    engine._cpu_group = None

    def rpc(operation, meta):
        assert operation == "save" and ROOT not in os.environ
        assert Path(meta.path) == target
        with patch.dict(os.environ, {ROOT: str(source)}):
            engine.save(meta)

    controller = object.__new__(TrainController)
    controller.config = SimpleNamespace(
        path=str(view),
        megatron=SimpleNamespace(bridge_type="mcore-bridge"),
        scheduling_spec=(SimpleNamespace(env_vars={ROOT: str(source)}),),
    )
    controller._custom_function_call = rpc
    saver = Saver(
        SaverConfig(
            experiment_name="exp",
            trial_name="run",
            fileroot=str(fileroot),
            freq_steps=1,
            mode="sync",
        ),
        FinetuneSpec(total_train_epochs=1, dataset_size=1, train_batch_size=1),
    )
    if case == "valid":
        saver.save(controller, epoch=0, step=0, global_step=0)
        writer.assert_called_once()
        mapping = json.loads((target / INDEX).read_text())["weight_map"]
        torch.testing.assert_close(
            load_file(target / mapping[TEXT])[TEXT],
            torch.full((2,), 7.0),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            load_file(target / mapping[VISION])[VISION], torch.arange(3), rtol=0, atol=0
        )
        assert (target / "preprocessor_config.json").read_bytes() == (
            view / "preprocessor_config.json"
        ).read_bytes()
        return

    message = "symlink" if case in ("link", "dangling") else "overwrite"
    with patch("areal.utils.saver.os.makedirs", wraps=os.makedirs) as mkdir:
        with pytest.raises(RuntimeError, match=message):
            saver.save(controller, epoch=0, step=0, global_step=0)
        mkdir.assert_not_called()
    writer.assert_not_called()
    assert not (source / "checkpoints").exists()
    assert not (view / "checkpoints").exists()
    if case == "link":
        assert list(third.iterdir()) == [third / "marker"]
        assert (third / "marker").read_bytes() == b"untouched"
    else:
        assert not third.exists()
