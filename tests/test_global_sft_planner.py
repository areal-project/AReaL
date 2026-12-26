# SPDX-License-Identifier: Apache-2.0
"""Global SFT update boundaries, transport and replay on CPU."""

from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset, load_from_disk

from areal.api.alloc_mode import ModelAllocation, ParallelStrategy
from areal.api.cli_args import MicroBatchSpec, TrainDatasetConfig, TrainEngineConfig
from areal.dataset.packed_sft import PackedSFTReader
from areal.dataset.sft_planner import GlobalMicrobatchPlanner
from areal.engine.core.train_engine import compute_microbatch_loss_weight
from areal.infra.controller.train_controller import _dispatch_tensors
from areal.trainer.sft_trainer import (
    _prepare_train_dataset,
    _restore_sampler_epoch_for_recovery,
)
from areal.utils.data import (
    TRANSPORT_DUMMY_KEY,
    concat_batch,
    cycle_dataloader,
    packed_row_lengths,
)
from areal.utils.dataloader import create_dataloader

BUDGET = 262144


@pytest.mark.parametrize("algorithm", ["ffd", "kk"])
@pytest.mark.parametrize(
    ("lengths", "vpp", "slots", "dummy"),
    [
        ([BUDGET] * 33, 1, 34, 1),
        # Enough total space, but three rows over half the limit cannot pair.
        ([BUDGET // 2 + 1] * 3, 1, 4, 1),
        ([BUDGET] * 31 + [BUDGET // 2] * 2, 1, 32, 0),
        ([BUDGET] * 22, 1, 22, 0),
        ([BUDGET] * 22, 2, 24, 2),
        ([BUDGET], 1, 2, 1),
        ([BUDGET], 2, 8, 7),
        ([512] * 22, 1, 16, 0),
        ([BUDGET // 2 + 1, BUDGET // 2 - 1, BUDGET], 1, 4, 1),
    ],
)
def test_plan_uses_only_necessary_transport(algorithm, lengths, vpp, slots, dummy):
    planner = GlobalMicrobatchPlanner(
        lengths,
        MicroBatchSpec(max_tokens_per_mb=BUDGET, packing_algorithm=algorithm),
        ParallelStrategy(
            data_parallel_size=2, pipeline_parallel_size=4, tensor_parallel_size=4
        ),
        vpp,
    )
    result = planner.plan([[i] for i in range(len(lengths))], prepacked=False)
    assert len(result) == slots and result.count([]) == dummy
    assert sorted(i for pack in result for i in pack) == list(range(len(lengths)))
    assert all(
        sum((lengths[i] + 15) // 16 * 16 for i in pack) <= BUDGET for pack in result
    )


def _data(tmp_path, sizes):
    Dataset.from_dict(
        dict(
            input_ids=[[i + 1] * n for i, n in enumerate(sizes)],
            loss_mask=[[0] * (n - 1) + [1] for n in sizes],
        )
    ).save_to_disk(tmp_path)
    return load_from_disk(tmp_path)


def _loader(
    dataset,
    *,
    batch_size=4,
    rank=None,
    shuffle=False,
    drop_last=False,
    seed=17,
    **options,
):
    config = TrainDatasetConfig(
        microbatch_planner="global",
        batch_size=batch_size,
        num_workers=0,
        shuffle=shuffle,
        drop_last=drop_last,
        dataset_kwargs=options,
    )
    spec = MicroBatchSpec(max_tokens_per_mb=64)
    actor = TrainEngineConfig(mb_spec=spec, pad_to_maximum=False)
    index, files = _prepare_train_dataset(
        dataset,
        SimpleNamespace(
            train_dataset=config, actor=actor, total_train_epochs=3, seed=seed
        ),
        ModelAllocation.from_str("megatron:d2p4t4", name="actor"),
    )
    loader = create_dataloader(index, rank or 0, 2 if rank is not None else 1, config)
    return loader, PackedSFTReader(files, 16), spec


def _ids(batch):
    return [
        i
        for item in batch
        for i in item["sft_pack_indices"][item["attention_mask"]].tolist()
    ]


@pytest.mark.parametrize("packed", [False, True])
def test_partial_update_preserves_real_rows_on_empty_replica(tmp_path, packed):
    dataset = _data(tmp_path, [64] * 65)
    loader, reader, spec = _loader(dataset, batch_size=64, packing=packed)
    full, tail = list(loader)
    assert sorted(_ids(full) + _ids(tail)) == list(range(65)) and len(_ids(tail)) == 1
    shards, _ = _dispatch_tensors(tail, 2)
    for rank, shard in enumerate(shards):
        batch = concat_batch(shard)[0]
        assert packed_row_lengths(batch).tolist() == ([] if rank else [64])
        mbs = reader.microbatches(
            batch, spec, pack_align_to=64, preferred_pack_align_to=512
        )
        assert mbs.transport_dummy_count == rank
        assert mbs.data["sft_pack_counts"] == (1, 2)
        item = next(iter(mbs))
        assert item.padded_to_length == 64
        assert item.orig_mb.get(TRANSPORT_DUMMY_KEY, False) == bool(rank)
        assert TRANSPORT_DUMMY_KEY not in item.padded_mb
        assert item.padded_mb["sft_pack_indices"] == ([] if rank else _ids(tail))
        assert (
            compute_microbatch_loss_weight(
                item.orig_mb, lambda mb: mb["loss_mask"].sum()
            )
            == 1 - rank
        )
        assert not item.orig_mb["loss_mask"][-1]
        if rank:
            assert not item.padded_mb["input_ids"].any()
            assert not item.padded_mb["input_token_loss_mask"].any()
            for invalid in (
                {"sft_pack_counts": torch.tensor([[2, 2]])},
                {"sft_pack_indices": torch.tensor([[0]])},
            ):
                with pytest.raises(ValueError, match="Invalid packed"):
                    reader.microbatches(
                        batch | invalid,
                        spec,
                        pack_align_to=None,
                        preferred_pack_align_to=None,
                    )
    dropped, _, _ = _loader(dataset, batch_size=64, packing=packed, drop_last=True)
    assert len(list(dropped)) == 1


@pytest.mark.parametrize("options", [{}, {"pack_window_size": 4}, {"packing": True}])
def test_shuffle_recovery_and_spmd_match_controller(tmp_path, options):
    dataset = _data(tmp_path, [16, 32, 32, 64, 16, 48, 16, 64] * 4 + [64])

    def make(rank=None):
        return _loader(dataset, batch_size=5, rank=rank, shuffle=True, **options)[0]

    loader = make()
    cycles = cycle_dataloader(loader)
    replicas = [cycle_dataloader(make(rank)) for rank in range(2)]
    previous = None
    for epoch in range(3):
        rows = []
        steps = loader.dataset.epoch_steps[epoch] if options else len(loader)
        for step in range(steps):
            if step == 1:
                state = loader.state_dict()
                loader = make()
                loader.load_state_dict(state)
                _restore_sampler_epoch_for_recovery(
                    loader, SimpleNamespace(last_step_info=SimpleNamespace(epoch=epoch))
                )
                cycles = cycle_dataloader(loader)
            batch = next(cycles)
            shards, _ = _dispatch_tensors(batch, 2)
            assert loader.sampler.epoch == epoch
            assert len(shards[0]) == len(shards[1])
            assert [_ids(next(it)) for it in replicas] == list(map(_ids, shards))
            rows.extend(_ids(batch))
        assert sorted(rows) == list(range(len(dataset))) and rows != previous
        previous = rows


def test_window_tail_can_use_an_earlier_whole_trajectory(tmp_path):
    dataset = _data(tmp_path, [32, 32, 64, 64, 64, 64])
    loader, _, _ = _loader(dataset, pack_window_size=2)
    # Five natural packs become six real packs, preserving the windows
    # and the update count. The last singleton cannot itself be split.
    assert loader.dataset.epoch_steps == (2, 2, 2)
    assert [sorted(_ids(b)) for b in loader] == [[0, 1, 2, 3], [4, 5]]
    assert [len(b) for b in loader] == [4, 2]
    with pytest.raises(ValueError, match="pack_batches_per_epoch"):
        _loader(dataset, pack_window_size=2, pack_batches_per_epoch=2)
    with pytest.raises(ValueError, match="empty"):
        _loader(dataset, batch_size=7, drop_last=True)
    with pytest.raises(ValueError, match="microbatch_planner"):
        TrainDatasetConfig(microbatch_planner="unknown")
    assert TrainDatasetConfig().microbatch_planner == "local"


def _check_dummy_rank(rank, rendezvous, path):
    from datetime import timedelta

    import torch.distributed as dist

    from areal.engine.core.train_engine import compute_total_loss_weight
    from areal.engine.megatron_utils.loss import compute_global_token_count
    from areal.engine.megatron_utils.transport import validate_transport_padding
    from areal.utils.training_metrics import TrainingMetrics

    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        loader, reader, spec = _loader(load_from_disk(path), rank=rank)
        batch = concat_batch(next(iter(loader)))[0]
        mbs = reader.microbatches(
            batch, spec, pack_align_to=16, preferred_pack_align_to=None
        )
        assert mbs.transport_dummy_count == rank
        weight = compute_total_loss_weight(
            mbs, lambda x: x["loss_mask"].count_nonzero(), dist.group.WORLD
        )
        assert weight.item() == 1
        assert compute_global_token_count(mbs.mbs, dist.group.WORLD, "cpu") == 1
        metrics = TrainingMetrics(None)
        with metrics.measure(batch, lambda: None):
            pass
        result = metrics.export(
            dp_group=dist.group.WORLD, timing_group=dist.group.WORLD
        )
        assert result["train_perf/tokens"] == 64
        # One unsupported stage must veto padding everywhere.
        with pytest.raises(ValueError, match="All training ranks stopped"):
            validate_transport_padding(
                mbs, has_internal_objectives=not rank, cpu_group=dist.group.WORLD
            )
        validate_transport_padding(
            mbs, has_internal_objectives=False, cpu_group=dist.group.WORLD
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
@pytest.mark.ci
def test_global_sft_empty_shard_contributes_no_token_or_loss_mass(tmp_path):
    if not torch.distributed.is_gloo_available():
        pytest.skip("Requires Gloo")
    _data(tmp_path / "ds", [64])
    torch.multiprocessing.spawn(
        _check_dummy_rank,
        args=(f"file://{tmp_path / 'sync'}", tmp_path / "ds"),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("per_token", [False, True])
def test_dummy_uses_connected_zero_through_megatron_forward(
    tmp_path, monkeypatch, per_token
):
    pytest.importorskip("megatron.core")
    from areal.api import MegatronParallelStrategy
    from areal.engine import megatron_engine as mod
    from areal.models.mcore.ling_sft import LingPackedSFT

    loader, reader, spec = _loader(_data(tmp_path, [64]), rank=1)
    batch = concat_batch(next(iter(loader)))[0]
    monkeypatch.setenv("AREAL_LING_PACKED_ROPE", "1")
    monkeypatch.setattr(mod.mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mod.mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(mod.mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mod.mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mod.mpu, "get_tensor_and_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(mod.mpu, "is_pipeline_last_stage", lambda **kw: True)
    monkeypatch.setattr(mod.mpu, "is_pipeline_first_stage", lambda **kw: False)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
    engine = mod.MegatronEngine(
        TrainEngineConfig(path="example", mb_spec=spec, pad_to_maximum=False)
    )
    engine._ensure_ready = lambda: None
    engine.parallel_strategy = MegatronParallelStrategy(data_parallel_size=2)
    engine.tf_config = SimpleNamespace(
        num_moe_experts=8,
        moe_router_load_balancing_type="none",
        sequence_parallel=False,
    )
    adapter = engine._packed_sft_adapter = LingPackedSFT()
    engine.mcore_config = adapter.configure(
        SimpleNamespace(expert_placement_csv=None, supervised_lm_head=True),
        engine.config,
        engine.tf_config,
        engine.parallel_strategy,
    )
    engine.process_group_initialized = True
    engine._cpu_group = object()
    engine.device = "cpu"
    engine.is_vision_model = True
    engine._pack_reader = reader
    engine.enable_fp8 = False
    engine.sequence_packing_mode = mod.SequencePackingMode.MODEL_THD
    engine.use_model_packed_seq = True
    engine.use_padded_seq = False
    engine.enable_tree_training = False
    logits = torch.randn(1, 16, 8, requires_grad=True)

    def model(**kwargs):
        assert kwargs["padding_mask"].all() and kwargs["pack_nonpad_token_count"] == 0
        assert kwargs["pack_z_loss_scale"] == 2
        return logits

    def schedule(**kwargs):
        output, callback = kwargs["forward_step_func"](
            kwargs["data_iterator"], kwargs["model"]
        )
        loss, *rest = callback(output)
        assert loss.requires_grad and loss.item() == 0
        if per_token:
            assert rest[0].item() == 0
        loss.backward()

    engine.model = [model]
    monkeypatch.setattr(mod, "get_forward_backward_func", lambda: schedule)
    mbs = engine._prepare_mb_list(batch, allow_transport_padding=True)

    def reject(*a, **kw):
        pytest.fail("dummy reached real objective")

    def compute(output, inputs):
        return engine._compute_logprobs_and_loss(
            output, inputs, reject, reject, torch.tensor(1.0), per_token_loss=per_token
        )

    engine.forward_backward_batch(mbs, compute)
    assert logits.grad is not None and not logits.grad.any()
    engine.mcore_config.enable_mtp_training = True
    with pytest.raises(ValueError, match="Megatron transport"):
        engine.forward_backward_batch(mbs, compute)
    engine.mcore_config.enable_mtp_training = False
    mbs.data.clear()
    with pytest.raises(ValueError, match="Megatron transport"):
        engine.forward_backward_batch(mbs, compute)


def test_global_shift_preserves_first_token_provenance(tmp_path):
    Dataset.from_dict(
        dict(input_ids=[[1, 2, 3], [4, 5]], loss_mask=[[1, 0, 1], [1, 1]])
    ).save_to_disk(tmp_path)
    _, reader, spec = _loader(load_from_disk(tmp_path), pack_window_size=2)
    # Read one explicitly grouped pack to exercise a causal boundary.
    batch = {
        "sft_pack_indices": torch.tensor([[0, 1]]),
        "sft_row_lengths": torch.tensor([[3, 2]]),
        "attention_mask": torch.ones((1, 2), dtype=torch.bool),
        "sft_pack_counts": torch.tensor([[2, 2]]),
    }
    mbs = reader.microbatches(
        batch, spec, pack_align_to=None, preferred_pack_align_to=None
    )
    assert mbs.mbs[0]["input_token_loss_mask"].tolist() == [1, 0, 1, 1, 1]
    assert mbs.mbs[0]["loss_mask"].tolist() == [0, 1, 0, 1, 0]


@pytest.mark.parametrize(
    "backend",
    [
        "megatron:(attn:d2p4t4c1|ffn:d1p4t1e8)",
        "megatron:(attn:d3p1t4c1|ffn:d4p1t1e3)",
    ],
)
def test_cross_replica_moe_rejects_fixed_shape_dispatch_before_launch(backend):
    actor = TrainEngineConfig(pad_to_maximum=False)
    actor.megatron.moe_token_dispatcher_type = "allgather"
    config = SimpleNamespace(
        train_dataset=TrainDatasetConfig(microbatch_planner="global"), actor=actor
    )
    alloc = ModelAllocation.from_str(backend, name="actor")
    with pytest.raises(ValueError, match="variable-size MoE"):
        _prepare_train_dataset(None, config, alloc)


@pytest.mark.parametrize("algorithm", ["ffd", "kk"])
@pytest.mark.parametrize(("divisor", "vpp"), [(4, 1), (1, 2)])
def test_regroup_short_rows_before_padding(algorithm, divisor, vpp):
    lengths = [160] * 6 + [32, 32, 32, 32, 48, 64, 80]
    planner = GlobalMicrobatchPlanner(
        lengths,
        MicroBatchSpec(
            max_tokens_per_mb=160, n_mbs_divisor=divisor, packing_algorithm=algorithm
        ),
        ParallelStrategy(
            data_parallel_size=2, pipeline_parallel_size=4, tensor_parallel_size=4
        ),
        vpp,
    )
    plan = planner.plan([[i] for i in range(len(lengths))], prepacked=False)
    assert sorted(i for pack in plan for i in pack) == list(range(len(lengths)))
    assert [sum(lengths[i] for i in pack) for pack in plan] == [160] * 8


def test_global_trajectory_shuffle_uses_experiment_seed(tmp_path):
    dataset = _data(tmp_path, [64] * 13)
    for seed in (17, 29):
        loader, _, _ = _loader(dataset, shuffle=True, seed=seed)
        for epoch in range(2):
            loader.sampler.set_epoch(epoch)
            order = torch.randperm(
                len(dataset), generator=torch.Generator().manual_seed(seed + epoch)
            ).tolist()
            assert [sorted(_ids(batch)) for batch in loader] == [
                sorted(order[i : i + 4]) for i in range(0, len(order), 4)
            ]
        ordered, _, _ = _loader(dataset, shuffle=False, seed=seed)
        assert [sorted(_ids(batch)) for batch in ordered] == [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [8, 9, 10, 11],
            [12],
        ]


def test_local_shuffle_preserves_default_sampler_order():
    config = TrainDatasetConfig(batch_size=4, shuffle=True, drop_last=False)
    loader = create_dataloader(list(range(13)), 0, 1, config)
    for epoch in (0, 1):
        loader.sampler.set_epoch(epoch)
        expected = torch.randperm(13, generator=torch.Generator().manual_seed(epoch))
        assert [i for batch in loader for i in batch] == expected.tolist()


def test_final_window_balances_short_tail_without_moving_earlier_rows(tmp_path):
    # The last window packs as 64, 48+16, 32+32, 16. Put 32+32 in the
    # short update instead of dispatching 64 and 16 to separate replicas.
    dataset = _data(tmp_path, [64, 64, 64, 64, 32, 32, 64, 32, 32, 48, 16, 16])
    loader, _, _ = _loader(dataset, batch_size=4, pack_window_size=6)
    batches = list(loader)
    assert sorted(i for batch in batches for i in _ids(batch)) == list(range(12))
    assert [len(batch) for batch in batches] == [4, 4, 2]
    assert sorted(_ids(batches[0])) == [0, 1, 2, 3]
    assert all(i >= 6 for i in _ids(batches[-1]))
    assert [int(packed_row_lengths(x).sum()) for x in batches[-1]] == [32, 32]
