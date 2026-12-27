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
    planner="global",
    rank=None,
    shuffle=False,
    drop_last=False,
    seed=17,
    num_workers=0,
    **options,
):
    config = TrainDatasetConfig(
        microbatch_planner=planner,
        batch_size=batch_size,
        num_workers=num_workers,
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


@pytest.mark.parametrize("packed", [False, True])
def test_arrow_right_padding_is_excluded_from_planning_and_supervision(
    tmp_path, packed
):
    Dataset.from_dict(
        dict(
            input_ids=[[5, 6, 0, 0], [1, 2, 3, 0]],
            attention_mask=[[1, 1, 0, 0], [1, 1, 1, 0]],
            loss_mask=[[0, 1, 1, 1], [0, 1, 1, 1]],
        )
    ).save_to_disk(tmp_path)
    loader, reader, spec = _loader(load_from_disk(tmp_path), packing=packed)
    items = next(iter(loader))
    assert sorted(int(packed_row_lengths(x).sum()) for x in items) == [2, 3]
    mbs = reader.microbatches(
        concat_batch(items)[0], spec, pack_align_to=16, preferred_pack_align_to=None
    )
    assert sorted(mbs.group_lens) == [2, 3]
    assert sum(mb["loss_mask"].sum().item() for mb in mbs.mbs) == 3
    for mb in mbs.mbs:
        assert mb["input_ids"].ne(0).all() and not mb["loss_mask"][-1]


@pytest.mark.parametrize(
    "mask", [[1, 0, 1, 0], [0, 1, 1, 1], [1, 2, 1, 0], [1, 1], [0, 0, 0, 0]]
)
def test_invalid_arrow_attention_mask_fails_at_planning(tmp_path, mask):
    Dataset.from_dict(
        dict(input_ids=[[5, 6, 7, 8]], attention_mask=[mask], loss_mask=[[0, 1, 1, 1]])
    ).save_to_disk(tmp_path)
    with pytest.raises(ValueError, match="attention_mask"):
        _loader(load_from_disk(tmp_path))


@pytest.mark.parametrize("rank", [None, 0, 1])
def test_global_eval_keeps_validation_split_and_short_tail(tmp_path, monkeypatch, rank):
    from unittest.mock import Mock

    from areal.api.cli_args import ValidDatasetConfig
    from areal.trainer import sft_trainer as trainer
    from areal.trainer.sft.lm_engine import LMEngine

    train = _data(tmp_path / "train", [64] * 4)
    valid = _data(tmp_path / "valid", [17] * 5)
    config = Mock(
        actor=TrainEngineConfig(
            backend="megatron:d2p4t4",
            mb_spec=MicroBatchSpec(max_tokens_per_mb=64),
            pad_to_maximum=False,
        ),
        train_dataset=TrainDatasetConfig(
            microbatch_planner="global", batch_size=4, shuffle=False, drop_last=False
        ),
        valid_dataset=ValidDatasetConfig(batch_size=4),
        total_train_epochs=2,
        seed=17,
    )
    actor = Mock(
        data_parallel_rank=rank or 0, data_parallel_world_size=1 if rank is None else 2
    )
    monkeypatch.setattr(trainer, "is_single_controller", lambda: rank is None)
    monkeypatch.setattr(trainer.logging, "setup_file_logging", Mock())
    monkeypatch.setattr(trainer.seeding, "set_random_seed", Mock())
    monkeypatch.setattr(
        trainer, "load_hf_processor_and_tokenizer", lambda _: (None, None)
    )
    monkeypatch.setattr(trainer.SFTTrainer, "_init_scheduler", Mock())
    monkeypatch.setattr(trainer.SFTTrainer, "_create_actor", lambda *_: actor)
    monkeypatch.setattr(trainer.SFTTrainer, "_config_perf_tracer", Mock())
    for name in ("Evaluator", "Saver", "RecoverHandler", "StatsLogger"):
        monkeypatch.setattr(trainer, name, Mock())
    run = trainer.SFTTrainer(config, train, valid)
    spec = run.ft_spec
    assert spec.total_train_steps == 2
    full, tail = list(run.valid_dataloader)
    assert len(tail) == (2 if rank is None else 1)
    assert _ids(tail) == ([] if rank == 1 else [4])
    assert spec.packed_sft_files != spec.packed_sft_eval_files
    reader = PackedSFTReader(spec.packed_sft_eval_files, 16)
    worker = Mock(stream_microbatches_from_cpu=True)
    LMEngine(worker).evaluate_lm(tail)
    batch = worker.eval_batch.call_args.kwargs["input_"]
    mbs = reader.microbatches(
        batch, config.actor.mb_spec, pack_align_to=64, preferred_pack_align_to=None
    )
    assert [
        m["input_ids"].numel() for m in mbs.mbs if not m.get(TRANSPORT_DUMMY_KEY)
    ] == ([] if rank == 1 else [17])
    assert mbs.transport_dummy_count == int(rank != 0)
    assert mbs.data["sft_pack_counts"] == (1, 2)


@pytest.mark.parametrize("loss", [[0, 0, 1], [0, 1], [0, None, 1]])
def test_global_rejects_invalid_supervision_before_dp_dispatch(tmp_path, loss):
    Dataset.from_dict(
        dict(
            input_ids=[[1, 2, 3], [6, 7, 0]],
            attention_mask=[[1, 1, 1], [1, 1, 0]],
            loss_mask=[[0, 1, 1], loss],
        )
    ).save_to_disk(tmp_path)
    with pytest.raises(ValueError, match="row 1"):
        _loader(load_from_disk(tmp_path), batch_size=2)


@pytest.mark.parametrize("global_plan", [False, True])
def test_reader_rejects_null_loss_mask(tmp_path, global_plan):
    Dataset.from_dict(
        dict(input_ids=[[1, 2, 3]], loss_mask=[[0, None, 0]])
    ).save_to_disk(tmp_path)
    reader = PackedSFTReader(tuple(map(str, tmp_path.glob("*.arrow"))), 16)
    batch = dict(
        sft_pack_indices=torch.tensor([[0]]),
        attention_mask=torch.ones(1, 1, dtype=torch.bool),
    )
    if global_plan:
        batch.update(
            sft_pack_counts=torch.tensor([[1, 1]]), sft_row_lengths=torch.tensor([[3]])
        )
    with pytest.raises(ValueError, match="row 0"):
        reader.microbatches(
            batch,
            MicroBatchSpec(max_tokens_per_mb=64),
            pack_align_to=None,
            preferred_pack_align_to=None,
        )


@pytest.mark.parametrize("padded", [False, True])
def test_reader_rejects_stale_planned_lengths(tmp_path, padded):
    rows = dict(input_ids=[[1, 2, 3, 0]], loss_mask=[[0, 1, 1, 0]])
    if padded:
        rows["attention_mask"] = [[1, 1, 1, 0]]
    Dataset.from_dict(rows).save_to_disk(tmp_path)
    loader, reader, spec = _loader(load_from_disk(tmp_path))
    batch = concat_batch(next(iter(loader)))[0]
    batch["sft_row_lengths"][0, 0] = 2
    with pytest.raises(ValueError, match="row 0"):
        reader.microbatches(
            batch, spec, pack_align_to=None, preferred_pack_align_to=None
        )


def test_global_blockwise_checks_pack_alignment_before_launch(tmp_path):
    from areal.api.cli_args import FP8EngineConfig

    actor = TrainEngineConfig(
        mb_spec=MicroBatchSpec(max_tokens_per_mb=80), pad_to_maximum=False
    )
    actor.megatron.fp8_config = FP8EngineConfig(recipe="blockwise")
    cfg = SimpleNamespace(
        train_dataset=TrainDatasetConfig(microbatch_planner="global", batch_size=2),
        actor=actor,
        total_train_epochs=1,
        seed=1,
    )
    allocation = ModelAllocation.from_str("megatron:d2p4t4", name="actor")
    dataset = _data(tmp_path, [48, 48])
    with pytest.raises(ValueError, match="divisible by 64"):
        _prepare_train_dataset(dataset, cfg, allocation)
    actor.megatron.fp8_config.only_routed_experts_fp8 = True
    _prepare_train_dataset(dataset, cfg, allocation)


@pytest.mark.parametrize("change", ["rename", "replace", "transform", "nested"])
def test_shared_sft_rejects_changes_that_workers_cannot_reopen(tmp_path, change):
    from datasets import concatenate_datasets

    raw = dict(input_ids=[[1, 2, 3]], loss_mask=[[0, 0, 1]], other=[[0, 1, 0]])
    Dataset.from_dict(raw).save_to_disk(tmp_path)
    original = load_from_disk(tmp_path)
    if change == "transform":
        view = original.with_transform(
            lambda batch: {**batch, "loss_mask": batch["other"]}
        )
    elif change == "replace":
        view = original.remove_columns("loss_mask").add_column(
            "loss_mask", raw["other"]
        )
    else:
        view = original.rename_columns({"loss_mask": "other", "other": "loss_mask"})
        if change == "nested":
            view = concatenate_datasets([original, view])
    assert view[len(view) - 1]["loss_mask"] == [0, 1, 0]
    with pytest.raises(ValueError, match="save_to_disk"):
        _loader(view)


def test_shared_sft_accepts_persisted_transform_and_multiple_shards(tmp_path):
    original = _data(tmp_path / "original", [8, 9])
    view = original.remove_columns("loss_mask").add_column(
        "loss_mask", [[0, 1] + [0] * 6, [0, 1] + [0] * 7]
    )
    view.save_to_disk(tmp_path / "replacement", num_shards=2)
    loader, reader, spec = _loader(
        load_from_disk(tmp_path / "replacement").with_format("torch")
    )
    batch = concat_batch(next(iter(loader)))[0]
    mbs = reader.microbatches(
        batch, spec, pack_align_to=None, preferred_pack_align_to=None
    )
    assert len(mbs) == 2 and all(mb["loss_mask"][0].item() for mb in mbs.mbs)


def test_shared_sft_allows_projection_of_unrelated_columns(tmp_path):
    from areal.dataset.packed_sft import shared_arrow_files

    Dataset.from_dict(
        dict(
            input_ids=[[1, 2, 0]],
            loss_mask=[[0, 1, 0]],
            attention_mask=[[1, 1, 0]],
            note=["example"],
        )
    ).save_to_disk(tmp_path)
    source = load_from_disk(tmp_path)
    assert shared_arrow_files(
        source.remove_columns("note"), strict=True
    ) == shared_arrow_files(source, strict=True)
    selected = source.select_columns(["input_ids", "loss_mask", "attention_mask"])
    assert shared_arrow_files(selected, strict=True) == shared_arrow_files(source)
    with pytest.raises(ValueError, match="save_to_disk"):
        shared_arrow_files(source.remove_columns("attention_mask"), strict=True)


def test_megatron_eval_reads_both_tokens_and_images_from_validation(tmp_path):
    pytest.importorskip("megatron.core")
    from areal.api import MegatronParallelStrategy
    from areal.engine.megatron_engine import MegatronEngine

    def split(name, token):
        path = tmp_path / name
        media = dict(image_grid_thw=[[1, 1, 1]], pixel_values=[[float(token)]])
        Dataset.from_dict(
            dict(
                input_ids=[[1, token, 2]],
                loss_mask=[[0, 0, 1]],
                multi_modal_input=[[media]],
            )
        ).save_to_disk(path)
        return _loader(load_from_disk(path), rank=0)

    _, train, _ = split("train", 3)
    loader, valid, spec = split("eval", 7)
    engine = MegatronEngine(
        TrainEngineConfig(path="example", mb_spec=spec, pad_to_maximum=False)
    )
    engine.parallel_strategy = MegatronParallelStrategy(data_parallel_size=2)
    engine._pack_reader = train
    engine._eval_pack_reader = valid
    batch = concat_batch(next(iter(loader)))[0]
    for evaluation, expected in [(True, 7), (False, 3)]:
        mbs = engine._prepare_mb_list(batch, evaluation=evaluation)
        item = mbs.data["sft_reader"].prepare_vision(
            next(iter(mbs)), pixels=True, plan_vision=None
        )
        assert item.orig_mb["input_ids"].tolist() == [1, expected, 2]
        assert item.padded_mb["pixel_values"].item() == expected


@pytest.mark.parametrize("policy", ["keep", "drop", "split", "rollover"])
@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("window", [None, 4])
def test_pack_tail_policy_is_independent_of_planner(tmp_path, policy, shuffle, window):
    # Nine long rows and 24 short rows. Even the tightest split has enough
    # trajectories for a full batch without ever cutting a trajectory.
    ds = _data(tmp_path, [64, 16, 16, 16] * 8 + [64])
    opts = dict(packing=True, pack_tail_policy=policy)
    if window:
        opts["pack_window_size"] = window

    def make(planner, rank=None):
        return _loader(
            ds,
            planner=planner,
            rank=rank,
            shuffle=shuffle,
            drop_last=policy == "keep",
            **opts,
        )[0]

    local, glob = make("local"), make("global")
    assert local.dataset.epoch_steps == glob.dataset.epoch_steps
    loaders = [local, glob]
    streams = [cycle_dataloader(dl) for dl in loaders]
    replicas = [
        [cycle_dataloader(make(p, r)) for r in [0, 1]] for p in ["local", "global"]
    ]
    for epoch in range(3):
        seen = []
        for _ in range(glob.dataset.epoch_steps[epoch]):
            a, b = [next(it) for it in streams]
            assert _ids(a) == _ids(b)
            assert [x["sft_pack_indices"].tolist() for x in a] == [
                x["sft_pack_indices"].tolist() for x in b
            ]
            for ranks in replicas:
                assert sorted(r for it in ranks for r in _ids(next(it))) == sorted(
                    _ids(a)
                )
            real = sum(bool(x["attention_mask"].any()) for x in a)
            assert real == 4 or policy == "keep"
            seen.extend(_ids(a))
        if policy in ("keep", "split"):
            assert sorted(seen) == list(range(len(ds)))
        elif policy == "drop":
            assert len(set(seen)) == len(seen) <= len(ds)
        assert glob.sampler.epoch == local.sampler.epoch == epoch


@pytest.mark.parametrize("planner", ["local", "global"])
@pytest.mark.parametrize("workers", [0, 1])
def test_explicit_rollover_preserves_antllm_stream_and_recovery(
    tmp_path, planner, workers
):
    ds = _data(tmp_path, [64] * 5)
    # Seed 17, five physical packs. Each training epoch consumes eight packs.
    expected = [
        [3, 2, 0, 4, 1, 0, 2, 4],
        [3, 1, 4, 1, 0, 2, 3, 1],
        [2, 4, 0, 3, 2, 1, 0, 4],
    ]

    def make():
        return _loader(
            ds,
            planner=planner,
            pack_window_size=4,
            fixed_pack_token_budget=64,
            num_workers=workers,
            pack_tail_policy="rollover",
        )[0]

    dl = make()
    stream = cycle_dataloader(dl)
    for ep in range(3):
        assert len(dl) == 2
        for offset in [0, 4]:
            if ep == 1:
                state = dl.state_dict()
                new = make()
                new.load_state_dict(state)
                _restore_sampler_epoch_for_recovery(
                    new,
                    SimpleNamespace(
                        last_step_info=SimpleNamespace(epoch=dl.sampler.epoch)
                    ),
                )
                dl = new
                stream = cycle_dataloader(new)
            assert _ids(next(stream)) == expected[ep][offset : offset + 4]


@pytest.mark.parametrize("planner", ["local", "global"])
def test_explicit_keep_preserves_natural_packs_on_short_tail(tmp_path, planner):
    ds = _data(tmp_path, [32, 32, 64, 64, 64, 64])
    loader, reader, spec = _loader(
        ds, planner=planner, pack_window_size=2, pack_tail_policy="keep"
    )
    batches = list(loader)
    assert len(batches) == 2
    # Best fit pops the last row first on equal lengths.
    assert sorted(_ids(batches[0])) == [0, 1, 2, 3, 5]
    assert _ids(batches[1]) == [4]
    mbs = reader.microbatches(
        concat_batch(batches[1])[0],
        spec,
        pack_align_to=64,
        preferred_pack_align_to=None,
    )
    assert mbs.data["sft_pack_counts"] == (1, 2)
    assert mbs.transport_dummy_count == 1


@pytest.mark.parametrize("planner", ["local", "global"])
@pytest.mark.parametrize(
    "options",
    [
        {"packing": True, "pack_tail_policy": "unknown"},
        {"pack_window_size": 2, "fixed_pack_token_budget": 63.5},
        {"pack_window_size": 2, "fixed_pack_token_budget": True},
        {"pack_tail_policy": "split"},
        {"packing": True, "pack_tail_policy": "keep", "pack_batches_per_epoch": 2},
        {"pack_window_size": 1, "pack_tail_policy": "split"},
        {"pack_window_size": 0, "pack_tail_policy": "drop"},
    ],
)
def test_pack_tail_policy_rejects_invalid_recipe(tmp_path, planner, options):
    ds = _data(tmp_path, [64] * 5)
    with pytest.raises(ValueError):
        _loader(ds, planner=planner, **options)


@pytest.mark.parametrize("planner", ["local", "global"])
def test_explicit_drop_overrides_loader_and_split_honors_batch_count(tmp_path, planner):
    ds = _data(tmp_path, [16] * 20)
    options = dict(planner=planner, pack_window_size=4, drop_last=False)
    dropped, _, _ = _loader(ds, pack_tail_policy="drop", **options)
    assert dropped.dataset.epoch_steps == (1, 1, 1)
    assert len(dropped) == 1
    assert sorted(_ids(next(iter(dropped)))) == list(range(16))
    split, _, _ = _loader(
        ds, pack_tail_policy="split", pack_batches_per_epoch=3, **options
    )
    assert split.dataset.epoch_steps == (3, 3, 3)
    assert sorted(row for batch in split for row in _ids(batch)) == list(range(20))


def test_shuffled_rollover_slices_consecutive_passes():
    from areal.dataset.sft_packing import PackSchedule

    lengths = [64, 33, 19, 18, 16, 16, 16, 15, 15, 15, 15]
    options = dict(window_size=4, seed=17, shuffle=True)
    natural = PackSchedule(lengths, 64, 16, 4, policy="keep", epochs=10, **options)
    stream = []
    for ep in range(10):
        natural.set_epoch(ep)
        stream.extend(natural.packs)
    schedule = PackSchedule(
        lengths, 64, 16, 4, policy="rollover", epochs=5, batches_per_epoch=2, **options
    )
    assert schedule.epoch_steps == (2,) * 5
    for ep in [0, 4, 2, 1, 3, 0]:
        schedule.set_epoch(ep)
        assert schedule.packs == stream[ep * 8 : ep * 8 + 8]


@pytest.mark.parametrize("planner", ["local", "global"])
def test_legacy_pack_budget_accepts_integral_yaml_float(tmp_path, planner):
    ds = _data(tmp_path, [32, 32, 64, 64, 64])

    def batches(budget):
        loader, _, _ = _loader(
            ds,
            planner=planner,
            batch_size=2,
            pack_window_size=2,
            fixed_pack_token_budget=budget,
        )
        return [
            [item["sft_pack_indices"].tolist() for item in batch] for batch in loader
        ]

    assert batches(64.0) == batches(64)


def test_global_trajectory_dataset_has_no_precomputed_packs(tmp_path):
    loader, _, _ = _loader(_data(tmp_path, [32, 64, 64]))
    assert loader.dataset.packs == []
    assert not loader.dataset.prepacked and loader.dataset.epoch_steps == ()
