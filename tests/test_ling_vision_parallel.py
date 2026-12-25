# SPDX-License-Identifier: Apache-2.0
"""CPU checks for packed Ling vision and sequence parallelism."""

from datetime import timedelta
from functools import partial
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from areal.models.mcore.ling_vision import (
    insert_local_image_features,
    insert_sharded_image_features,
    local_image_features,
    packed_vision_ddp_config,
    plan_packed_images,
)


@pytest.mark.parametrize(
    "tower,projection", [(False, False), (True, False), (False, True), (True, True)]
)
def test_packed_vision_overlap_requires_frozen_parameters(tower, projection):
    """All PP stages must agree even when the final microbatch has no images."""
    from areal.api.cli_args import MegatronEngineConfig

    config = MegatronEngineConfig()
    config.freeze_vision_model = tower
    config.freeze_vision_projection = projection
    assert packed_vision_ddp_config(config) is config
    config.ddp.overlap_grad_reduce = config.ddp.overlap_param_gather = True
    config.ddp.align_param_gather = config.overlap_param_gather_with_optimizer_step = (
        True
    )
    effective = packed_vision_ddp_config(config)
    frozen = tower and projection
    assert effective.ddp.overlap_grad_reduce == frozen
    assert effective.ddp.overlap_param_gather == frozen
    assert effective.ddp.align_param_gather == frozen
    assert effective.overlap_param_gather_with_optimizer_step == frozen
    assert config.ddp.overlap_grad_reduce and config.ddp.overlap_param_gather
    config.wrap_with_ddp = False
    assert packed_vision_ddp_config(config) is config


@pytest.mark.parametrize(
    "overlap_step,overlap_gather", [(False, False), (False, True), (True, True)]
)
def test_packed_vision_preserves_mcore_adam_buckets_before_sync(
    monkeypatch, overlap_step, overlap_gather
):
    """Build the original optimizer layout, then stop relying on vision hooks."""
    from types import SimpleNamespace

    pytest.importorskip("megatron.core")
    from megatron.core import parallel_state as mpu
    from megatron.core.distributed import DistributedDataParallel as DDP
    from megatron.core.distributed.distributed_data_parallel_config import (
        DistributedDataParallelConfig,
    )
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    from areal.api.cli_args import MegatronEngineConfig
    from areal.models.mcore.ling_sft import LingPackedSFT

    config = MegatronEngineConfig(
        bridge_type="mbridge", freeze_vision_model=True, freeze_vision_projection=False
    )
    config.ddp.bucket_size = 128
    config.ddp.overlap_grad_reduce = True
    config.ddp.overlap_param_gather = overlap_gather
    config.overlap_param_gather_with_optimizer_step = overlap_step
    runtime = LingPackedSFT()
    build = runtime.configure(
        SimpleNamespace(supervised_lm_head=False, expert_placement_csv=None),
        SimpleNamespace(megatron=config, is_critic=False),
        None,
        None,
    )
    if not overlap_gather:
        # The build config compares equal and still needs the post-wrap action.
        assert build.ddp == config.ddp and build.ddp is not config.ddp
    params = [torch.nn.Parameter(torch.zeros(128)) for _ in range(4)]

    def layout(bucket_size):
        result = DistributedOptimizer.compute_full_param_layout(
            params, bucket_size, 2, ddp
        )
        return [part.per_bucket_numel_unpadded for part in result.layouts.values()]

    ddp = DistributedDataParallelConfig(
        use_distributed_optimizer=True,
        overlap_grad_reduce=build.ddp.overlap_grad_reduce,
        bucket_size=build.ddp.bucket_size,
    )
    saved = layout(None if overlap_step else config.ddp.bucket_size)
    actual = layout(ddp.bucket_size if ddp.overlap_grad_reduce else None)
    assert actual == saved
    assert len(saved[0]) == (1 if overlap_step else 4)

    model = DDP.__new__(DDP)
    torch.nn.Module.__init__(model)
    model.ddp_config = ddp
    model.bucket_groups = [SimpleNamespace(ddp_config=ddp)]
    model.expert_parallel_bucket_groups = [SimpleNamespace(ddp_config=ddp)]
    monkeypatch.setattr(mpu, "is_pipeline_first_stage", lambda: False)
    runtime.on_model_built(model, (), build)
    assert not build.ddp.overlap_grad_reduce and not ddp.overlap_grad_reduce
    assert not build.ddp.overlap_param_gather
    assert config.ddp.overlap_grad_reduce
    assert config.ddp.overlap_param_gather == overlap_gather
    # One real backward hook. Skipped visual parameters never fire theirs.
    param = params[0]
    param.main_grad = torch.zeros_like(param)
    param.grad = torch.ones_like(param)
    param.grad_added_to_main_grad = False
    model.param_to_bucket_group = {param: model.bucket_groups[0]}
    model._make_backward_post_hook(param)()
    torch.testing.assert_close(param.main_grad, torch.ones_like(param), rtol=0, atol=0)


def test_vision_reuses_all_pixels_and_reorders_local_vectors():
    pixels = torch.arange(16, dtype=torch.float32).view(16, 1)
    grid = torch.tensor([[1, 2, 4], [1, 2, 4]])
    image_mask = torch.tensor([False, True, True, False, True, True])
    local = torch.tensor([0, 5, 2])

    def encode(x, g):
        assert x.data_ptr() == pixels.data_ptr()
        torch.testing.assert_close(g, grid, rtol=0, atol=0)
        return x.reshape(-1, 4).sum(1, keepdim=True)

    where, features = local_image_features(encode, pixels, grid, 2, image_mask, local)
    hidden = torch.zeros(3, 1, 1)
    result = insert_local_image_features(hidden, where, features, tp_group=None)
    torch.testing.assert_close(
        result.flatten(), torch.tensor([0.0, 54.0, 22.0]), rtol=0, atol=0
    )


def _compare_sp_gradients(rank: int, url: str) -> None:
    dist.init_process_group(
        "gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        # First case spans both SP slices. In the second, rank 1 owns no image
        # tokens but must still receive the full gradient for its vision replica.
        for indices in ([0, 3, 4, 7], [0, 1]):
            locations = torch.tensor(indices)
            visual = torch.arange(len(indices) * 3, dtype=torch.float64).reshape(-1, 3)
            coeff = torch.arange(24, dtype=torch.float64).reshape(8, 1, 3) / 8
            text = torch.ones_like(coeff)
            full = text.clone().requires_grad_()
            reference = visual.clone().requires_grad_()
            merged = full.index_copy(0, locations, reference.unsqueeze(1))
            (merged * coeff).sum().backward()

            hidden = text.chunk(2)[rank].clone().requires_grad_()
            features = visual.clone().requires_grad_()
            result = insert_local_image_features(
                hidden, locations, features, tp_group=dist.group.WORLD
            )
            (result * coeff.chunk(2)[rank]).sum().backward()
            torch.testing.assert_close(result, merged.chunk(2)[rank], rtol=0, atol=0)
            torch.testing.assert_close(
                hidden.grad, full.grad.chunk(2)[rank], rtol=0, atol=0
            )
            torch.testing.assert_close(features.grad, reference.grad, rtol=0, atol=0)
        # A single whole image is assigned to rank 1. Its vectors may
        # all belong to rank 0, leaving both ranks with an empty split.
        for start in (0, 3, 6):
            ids = torch.zeros(8, dtype=torch.long)
            ids[start : start + 2] = 1
            grid = torch.tensor([[1, 2, 4]])
            plan = plan_packed_images(
                grid,
                input_ids=ids,
                cu_seqlens=torch.tensor([0, 8]),
                image_token_id=1,
                merge_size=2,
                rank=rank,
                tp_size=2,
                cp_size=1,
            )
            pixels = torch.arange(8, dtype=torch.float64).view(8, 1)
            for frozen in (False, True):
                weight = torch.tensor(
                    2.0, dtype=torch.float64, requires_grad=not frozen
                )

                def encode(x, g):
                    assert rank == 1 and len(g) == 1 and len(x) == 8
                    return x.view(2, 4).sum(1, keepdim=True) * weight

                hidden = torch.zeros(4, 1, 1, dtype=torch.float64, requires_grad=True)
                result = insert_sharded_image_features(
                    hidden,
                    encode,
                    pixels[plan.patches],
                    grid,
                    plan,
                    dist.group.WORLD,
                    trainable=not frozen,
                )
                expected = torch.zeros(8, dtype=torch.float64)
                expected[start : start + 2] = torch.tensor(
                    [12.0, 44.0], dtype=torch.float64
                )
                torch.testing.assert_close(result.flatten(), expected.chunk(2)[rank])
                coeff = torch.arange(1, 9, dtype=torch.float64).chunk(2)[rank]
                (result.flatten() * coeff).sum().backward()
                torch.testing.assert_close(
                    hidden.grad.flatten(), coeff * (ids.chunk(2)[rank] == 0)
                )
                if rank == 1 and not frozen:
                    assert weight.grad == 6 * (start + 1) + 22 * (start + 2)
                else:
                    assert weight.grad is None
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
def test_sp_image_gradients_with_sharded_and_replicated_vision(tmp_path: Path):
    pytest.importorskip("megatron.core")
    if not dist.is_gloo_available():
        pytest.skip("Requires Gloo")
    torch.multiprocessing.spawn(
        _compare_sp_gradients, args=((tmp_path / "pg").as_uri(),), nprocs=2
    )


@pytest.mark.parametrize(("tp", "cp"), [(1, 1), (1, 4), (2, 1), (2, 2), (3, 2), (2, 4)])
def test_arrow_to_sp_preserves_all_image_vectors(tmp_path: Path, tp: int, cp: int):
    pytest.importorskip("megatron.core")

    from datasets import Dataset

    from areal.dataset.packed_sft import load_pack_vision, packed_sft_has_images
    from areal.utils.data import tensor_container_to

    # Unequal rows, multiple images per Arrow cell, empty owners, and an
    # image crossing the CP boundary in the first sample.
    rows = [
        [
            dict(
                image_grid_thw=[[1, 2, 14], [1, 2, 4]],
                pixel_values=[[i] for i in range(36)],
            )
        ],
        [],
        [dict(image_grid_thw=[[1, 2, 8]], pixel_values=[[i] for i in range(36, 52)])],
    ]
    Dataset.from_dict({"multi_modal_input": rows}).save_to_disk(str(tmp_path))
    ids = torch.zeros(96, dtype=torch.long)
    ids[4:11] = ids[20:22] = ids[60:64] = 1
    lengths = [24, 24, 48]
    cu = torch.tensor([0, 24, 48, 96], dtype=torch.int32)
    image_tokens = torch.where(ids == 1)[0]
    full = load_pack_vision(str(tmp_path), [0, 1, 2], pixels=True)
    assert packed_sft_has_images(tuple(str(p) for p in tmp_path.glob("*.arrow")))
    assert load_pack_vision(str(tmp_path), [1], pixels=True) == {}
    later_stage = load_pack_vision(str(tmp_path), [0, 1, 2], pixels=False)
    assert set(later_stage) == {"image_grid_thw"}
    parts, sends, plans = [], [], []
    for rank in range(tp * cp):
        planner = partial(
            plan_packed_images,
            input_ids=ids,
            cu_seqlens=cu,
            image_token_id=1,
            merge_size=2,
            rank=rank,
            tp_size=tp,
            cp_size=cp,
        )
        payload = load_pack_vision(
            str(tmp_path), [0, 1, 2], pixels=True, plan_vision=planner
        )
        payload = tensor_container_to(payload, "cpu")
        torch.testing.assert_close(payload["image_grid_thw"], full["image_grid_thw"])
        plan = payload["packed_image_plan"]
        plans.append(plan)
        pixels = payload["pixel_values"]
        assert len(pixels) == full["image_grid_thw"][plan.images].prod(1).sum()
        parts.append(pixels)
        sent = pixels[::4, 0].long()[plan.send_order] // 4
        sends.append(sent.split(plan.send_counts))

    torch.testing.assert_close(torch.cat(parts), full["pixel_values"])
    for rank, plan in enumerate(plans):
        assert plan.recv_counts == [p.send_counts[rank] for p in plans]
        received = torch.cat([sender[rank] for sender in sends])
        c, t = divmod(rank, tp)
        chunks = [row.chunk(2 * cp) for row in torch.arange(len(ids)).split(lengths)]
        local = torch.cat([part for row in chunks for part in (row[c], row[-c - 1])])
        expected = local.chunk(tp)[t]
        torch.testing.assert_close(expected[plan.locations], image_tokens[received])
        assert len(received) == ids[expected].sum()


def test_grid_mismatch_fails_before_exchange():
    pytest.importorskip("megatron.core")

    with pytest.raises(ValueError, match="image token counts"):
        plan_packed_images(
            torch.tensor([[1, 2, 4]]),
            input_ids=torch.zeros(8),
            cu_seqlens=torch.tensor([0, 8]),
            image_token_id=1,
            merge_size=2,
            rank=0,
            tp_size=2,
            cp_size=2,
        )


def test_text_only_arrow_skips_vision_gradient_sync(tmp_path: Path):
    from datasets import Dataset

    from areal.dataset.packed_sft import packed_sft_has_images

    Dataset.from_dict({"multi_modal_input": [[], []]}).save_to_disk(str(tmp_path))
    assert not packed_sft_has_images(tuple(str(p) for p in tmp_path.glob("*.arrow")))


@pytest.mark.parametrize(
    "ling, prepacked", [(False, True), (True, True), (True, False)]
)
@pytest.mark.parametrize("rank", [0, 1])
def test_forward_keeps_image_plan_on_every_rank(monkeypatch, ling, prepacked, rank):
    """Rank 0 gets no pixels but must receive both image vectors from rank 1."""
    pytest.importorskip("megatron.core")
    from datasets import Dataset

    from areal.dataset import packed_sft
    from areal.engine.megatron_utils import packed_context_parallel as packing
    from areal.models.mcore.ling_sft import LingPackedSFT
    from areal.models.mcore.packed_sft import PackedSFTAdapter
    from areal.utils.data import MicroBatchItem, tensor_container_to

    grid = torch.tensor([[1, 2, 4]])
    pixels = torch.arange(24).reshape(8, 3)
    ds = Dataset.from_dict(
        {
            "multi_modal_input": [
                [dict(image_grid_thw=grid.tolist(), pixel_values=pixels.tolist())]
            ]
        }
    )
    monkeypatch.setattr(packed_sft, "_open_split", lambda path: ds)
    monkeypatch.setattr(packing.mpu, "is_pipeline_last_stage", lambda **kw: False)
    monkeypatch.setattr(packing.mpu, "is_pipeline_first_stage", lambda: True)
    monkeypatch.setenv("AREAL_LING_PACKED_ROPE", "0")
    adapter = LingPackedSFT() if ling else PackedSFTAdapter()
    adapter.image_planner = partial(
        plan_packed_images,
        image_token_id=1,
        merge_size=2,
        rank=rank,
        tp_size=2,
        cp_size=1,
    )
    ids = torch.tensor([1, 1, 0, 0, 0, 0, 0, 0])
    batch = dict(
        input_ids=ids, cu_seqlens=torch.tensor([0, 8], dtype=torch.int32), max_seqlen=8
    )
    if prepacked:
        batch.update(
            packed_sft.load_pack_vision(
                (), [0], pixels=True, plan_vision=adapter.plan_images(batch)
            )
        )
        item = MicroBatchItem({}, batch, 0, None)
    else:
        batch["multi_modal_input"] = [dict(image_grid_thw=grid, pixel_values=pixels)]
        item = packing.prepare_vision_microbatch(MicroBatchItem({}, batch, 0, None))
        batch = item.padded_mb
    forward_plan = adapter.plan_forward(item, training=True, gather_cp_output=False)
    assert "packed_image_plan" not in batch

    def forward(**kwargs):
        plan = kwargs["packed_image_plan"]
        assert plan.send_counts == ([0, 0] if rank == 0 else [2, 0])
        assert plan.recv_counts == ([0, 2] if rank == 0 else [0, 0])
        torch.testing.assert_close(
            kwargs["pixel_values"], pixels[:0] if rank == 0 else pixels
        )
        torch.testing.assert_close(kwargs["image_grid_thw"], grid)
        return kwargs["input_ids"]

    output = packing.packed_context_parallel_forward(
        forward,
        batch,
        forward_plan=tensor_container_to(forward_plan, "cpu"),
        is_vision_model=True,
        use_model_packed_seq=True,
    )
    torch.testing.assert_close(output, ids.unsqueeze(0))
